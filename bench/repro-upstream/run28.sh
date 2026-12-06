#!/usr/bin/env bash
# run28 (2026-12-06): test sgl-project/sglang#55754 (Kylinny, head 5f265d91, "Bound pre-merge patches per ViT forward",
# fixes our #55738) on our #55738 repro: lmsysorg/sglang:dev (bba82113) + PR qwen3_vl.py verbatim + its EnvInt hand-added
# to environ.py (hunk context differs), Qwen3.8-27B-FP8, --context-length 262144 --mem-fraction-static 0.91, ~245K
# prompt then 2 x (1 + 4 parallel 4096^2). Arms: PR default (65536) and SGLANG_VIT_MAX_PATCHES=0 (= stock single call).
# Results: /srv/qwen4/results/gap-<arm>.{txt,log,hostmem}
cd /srv/BlackwellQwen4; D=/srv/qwen4/results; M=/srv/qwen4/mm-media
Q38=$(ls -d /data/vllm/hf-cache/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/* | head -1)
alive() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
arm() {  # $1 tag, $2 compose args, $3 profile, $4 container, $5 port, $6 test: "seq K" | bench | none
  local O=$D/gap-$1 ok=0 t0=$(date +%s)
  python3 membudget.py 64 | tee "$O.txt" | grep -q OK || return 1
  docker compose $2 --profile "$3" up -d "$4"
  for _ in $(seq 400); do
    curl -sf -m 30 127.0.0.1:$5/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":1}' >/dev/null && { ok=1; break; }
    alive "$4" || break; sleep 5
  done
  echo "boot ok=$ok $(( $(date +%s) - t0 ))s gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" | tee -a "$O.txt"
  docker logs "$4" 2>&1 | grep -E "max_total_num_tokens|available_gpu_mem|GPU KV cache size|Available KV cache memory|for peak activation|Memory after warmup|Graph capturing finished|max_cudagraph_capture_size|Model loading took" \
    | sed -E 's/.*(max_cudagraph_capture_size[^,]*).*/\1/' | cut -c1-420 | tee -a "$O.txt"
  if [ $ok = 1 ]; then
    ./hostmem.sh "$4" > "$O.hostmem" 2>&1
    case "$6" in
      seq*) python3 repro-upstream/req.py "http://127.0.0.1:$5/v1" text "${6#seq }" 2>&1 | tee -a "$O.txt"
            nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | tee -a "$O.txt"
            for r in 1 2; do alive "$4" || break
              python3 repro-upstream/req.py "http://127.0.0.1:$5/v1" images $M 4 2>&1 | sed "s/^/round$r /" | tee -a "$O.txt"; done ;;
      bench) python3 qwen4bench.py "http://127.0.0.1:$5/v1" "gap-$1" "$O.jsonl" --phases decode,depth,conc --depths 8,128,512,1000 --reps 1 2>&1 | tee -a "$O.txt" ;;
    esac
    sleep 5; echo "alive after: $(alive "$4" && echo yes || echo NO)" | tee -a "$O.txt"
  fi
  docker logs "$4" > "$O.log" 2>&1
  grep -nE "Traceback|Error:|KeyError|OutOfMemory" "$O.log" | grep -vE "CancelledError|TimeoutError" | head -8 | cut -c1-300 | tee -a "$O.txt"
  docker compose $2 --profile "$3" rm -fs "$4"
}
GC="-f repro-upstream/compose.gaps.yaml -f repro-upstream/compose.gaps-p55754.yaml --project-directory ."
export SGL_REPRO_IMAGE=lmsysorg/sglang:dev REPRO_MODEL=$Q38
SGL_ARGS="--context-length 262144 --mem-fraction-static 0.91" arm p55754-mem91 "$GC" sglang-min repro-sglang-min 15187 "seq 245"
SGL_VIT_MAX_PATCHES=0 SGL_ARGS="--context-length 262144 --mem-fraction-static 0.91" arm p55754-mem91-budget0 "$GC" sglang-min repro-sglang-min 15187 "seq 245"
echo "run28 done $(date -Is)"
