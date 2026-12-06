#!/usr/bin/env bash
# Repro gaps (2026-12-05): the arms behind docs/upstream/packets/*. Stock images, no file mounts except the *-patched
# SGLang arms (compose.gaps-vitchunk.yaml). One engine at a time. Needs QWEN4_ROOT (Qwen4 checkpoint dir) and HF_HUB
# (HF hub cache holding Qwen/Qwen3.8-27B-FP8 and nvidia/Gemma-4-31B-IT-NVFP4); REPRO_MODEL must sit under one of them.
# Results: ${RESULTS:-results/raw}/repro/gap-<arm>.{txt,log,hostmem,jsonl}
cd "$(dirname "$0")/../.."; D=${RESULTS:-results/raw}/repro; M=${MEDIA:-data/mm-media}; mkdir -p "$D"
: "${QWEN4_ROOT:?}" "${HF_HUB:?}"; export QWEN4_ROOT HF_HUB
export SGL_MOE_DIR=${SGL_MOE_DIR:-$QWEN4_ROOT/empty-moe}; mkdir -p "$SGL_MOE_DIR/configs"  # stock MoE configs on the stock-compose arm
Q4=$QWEN4_ROOT/Qwen4-35B-A3B-FP8
Q38=$(ls -d "$HF_HUB"/models--Qwen--Qwen3.8-27B-FP8/snapshots/* | head -1)
G4=$(ls -d "$HF_HUB"/models--nvidia--Gemma-4-31B-IT-NVFP4/snapshots/* | head -1)
alive() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
arm() {  # $1 tag, $2 compose args, $3 profile, $4 container, $5 port, $6 test: "seq K" | bench | none
  local O=$D/gap-$1 ok=0 t0=$(date +%s)
  : > "$O.txt"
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
    bench/hostmem.sh "$4" > "$O.hostmem" 2>&1
    case "$6" in
      seq*) python3 bench/repro-upstream/req.py "http://127.0.0.1:$5/v1" text "${6#seq }" 2>&1 | tee -a "$O.txt"
            nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | tee -a "$O.txt"
            for r in 1 2; do alive "$4" || break
              python3 bench/repro-upstream/req.py "http://127.0.0.1:$5/v1" images $M 4 2>&1 | sed "s/^/round$r /" | tee -a "$O.txt"; done ;;
      bench) python3 bench/qwen4bench.py "http://127.0.0.1:$5/v1" "gap-$1" "$O.jsonl" --phases decode,depth,conc --depths 8,128,512,1000 --reps 1 2>&1 | tee -a "$O.txt" ;;
    esac
    sleep 5; echo "alive after: $(alive "$4" && echo yes || echo NO)" | tee -a "$O.txt"
  fi
  docker logs "$4" > "$O.log" 2>&1
  grep -nE "Traceback|Error:|KeyError|OutOfMemory" "$O.log" | grep -vE "CancelledError|TimeoutError" | head -8 | cut -c1-300 | tee -a "$O.txt"
  docker compose $2 --profile "$3" rm -fs "$4"
}
SC="-f bench/repro-upstream/compose.stock-sglang.yaml --project-directory ."
GC="-f bench/repro-upstream/compose.gaps.yaml --project-directory ."
GCP="-f bench/repro-upstream/compose.gaps.yaml -f bench/repro-upstream/compose.gaps-vitchunk.yaml --project-directory ."
NC="-f bench/repro-upstream/compose.vllm-nightly.yaml --project-directory ."
FP8=--kv-cache-dtype=fp8

# SGLang ViT batch OOM
arm sgl-mtp-stock "$SC" sglang qwen4-sglang 15182 "seq 1000"
for MF in "" 0.91; do
  T=${MF:+-mem91}
  export REPRO_MODEL=$Q4 SGL_ARGS="--context-length 1048576${MF:+ --mem-fraction-static $MF}"
  arm sgl-min-qwen4$T-stock "$GC" sglang-min repro-sglang-min 15187 "seq 1000"
  arm sgl-min-qwen4$T-patched "$GCP" sglang-min repro-sglang-min 15187 "seq 1000"
  export REPRO_MODEL=$Q38 SGL_ARGS="--context-length 262144${MF:+ --mem-fraction-static $MF}"
  arm sgl-min-qwen38$T-stock "$GC" sglang-min repro-sglang-min 15187 "seq 245"
  arm sgl-min-qwen38$T-patched "$GCP" sglang-min repro-sglang-min 15187 "seq 245"
done

# vLLM max_num_seqs: max_model_len scaling, non-M-RoPE model, dense all_token_ids (ngram_gpu), throughput
for L in 262144 524288; do
  VLLM_REPRO_MAXLEN=$L VLLM_REPRO_EXTRA2=$FP8 arm vllm-len$L-auto "$NC" vllm-repro qwen4-vllm-repro 15181 none
  VLLM_REPRO_MAXLEN=$L VLLM_REPRO_EXTRA2=$FP8 VLLM_REPRO_EXTRA1=--max-num-seqs=128 arm vllm-len$L-seqs128 "$NC" vllm-repro qwen4-vllm-repro 15181 none
done
export REPRO_MODEL=$G4
VLLM_ARGS="--max-model-len 262144 --enable-prefix-caching --disable-flashinfer-autotune" arm vllm-gemma4-auto "$GC" vllm-gen repro-vllm-gen 15188 none
VLLM_ARGS="--max-model-len 262144 --enable-prefix-caching --disable-flashinfer-autotune --max-num-seqs 128" arm vllm-gemma4-seqs128 "$GC" vllm-gen repro-vllm-gen 15188 none
export REPRO_MODEL=$Q4
NG='--speculative-config {"method":"ngram_gpu","num_speculative_tokens":3,"prompt_lookup_max":4,"prompt_lookup_min":2}'
VLLM_ARGS="--max-model-len 1048576 $FP8 --enable-prefix-caching --disable-flashinfer-autotune $NG" arm vllm-ngram-auto "$GC" vllm-gen repro-vllm-gen 15188 none
VLLM_ARGS="--max-model-len 1048576 $FP8 --enable-prefix-caching --disable-flashinfer-autotune --max-num-seqs 128 $NG" arm vllm-ngram-seqs128 "$GC" vllm-gen repro-vllm-gen 15188 none
VLLM_REPRO_EXTRA2=$FP8 arm vllm-bench-auto "$NC" vllm-repro qwen4-vllm-repro 15181 bench
VLLM_REPRO_EXTRA2=$FP8 VLLM_REPRO_EXTRA1=--max-num-seqs=128 arm vllm-bench-seqs128 "$NC" vllm-repro qwen4-vllm-repro 15181 bench

# Draft fix (default max_num_seqs <= 2**27 // max_model_len) on nightly: boot only, auto max_num_seqs
NCF="$NC -f bench/repro-upstream/compose.vllm-maxseqs.yaml"
for L in 1048576 524288 262144; do
  VLLM_REPRO_MAXLEN=$L VLLM_REPRO_EXTRA2=$FP8 arm vllm-fix-len$L-auto "$NCF" vllm-repro qwen4-vllm-repro 15181 none
done

# Smallest SGLang repro on the latest release image (crash-path code = main HEAD as of 2026-12-05)
export SGL_REPRO_IMAGE=lmsysorg/sglang:latest SGL_VITCHUNK_FILE=./patches/sglang-vitchunk/qwen3_vl.v1.0.0.py REPRO_MODEL=$Q38
SGL_ARGS="--context-length 262144 --mem-fraction-static 0.91" arm sglmain-qwen38-mem91-stock "$GC" sglang-min repro-sglang-min 15187 "seq 245"
SGL_ARGS="--context-length 262144 --mem-fraction-static 0.91" arm sglmain-qwen38-mem91-patched "$GCP" sglang-min repro-sglang-min 15187 "seq 245"
SGL_ARGS="--context-length 262144" arm sglmain-qwen38-stock "$GC" sglang-min repro-sglang-min 15187 "seq 245"
docker run --rm --gpus all --entrypoint python3 "$SGL_REPRO_IMAGE" -m sglang.check_env | sed 's/\x1b\[[0-9;]*m//g' > "$D/gap-sglmain-check_env.txt"

# Same on main (dev image) + output equivalence of the grouped path (eqv.py; budget 0 = stock single ViT call)
export SGL_REPRO_IMAGE=lmsysorg/sglang:dev SGL_VITCHUNK_FILE=./patches/sglang-vitchunk/qwen3_vl.main.osenv.py REPRO_MODEL=$Q38
SGL_ARGS="--context-length 262144 --mem-fraction-static 0.91" arm sgldev-qwen38-mem91-stock "$GC" sglang-min repro-sglang-min 15187 "seq 245"
SGL_ARGS="--context-length 262144 --mem-fraction-static 0.91" arm sgldev-qwen38-mem91-patched "$GCP" sglang-min repro-sglang-min 15187 "seq 245"
SGL_ARGS="--context-length 262144" arm sgldev-qwen38-stock "$GC" sglang-min repro-sglang-min 15187 "seq 245"
for B in 0 0 65536; do T=sgldev-eqv-budget$B; [ -f "$D/gap-$T.json" ] && T=$T-rep
  SGL_VIT_MAX_PATCHES=$B SGL_ARGS="--context-length 262144" docker compose $GCP --profile sglang-min up -d repro-sglang-min
  until curl -sf -m 30 127.0.0.1:15187/v1/models >/dev/null; do sleep 5; done; sleep 30
  python3 bench/repro-upstream/eqv.py http://127.0.0.1:15187/v1 "$D/gap-$T.json" 3
  docker compose $GCP --profile sglang-min rm -fs repro-sglang-min
done
python3 bench/repro-upstream/eqv.py --compare "$D/gap-sgldev-eqv-budget0.json" "$D/gap-sgldev-eqv-budget0-rep.json"
python3 bench/repro-upstream/eqv.py --compare "$D/gap-sgldev-eqv-budget0.json" "$D/gap-sgldev-eqv-budget65536.json"

# Upstream (EnvInt) form of the patch on main: default budget passes; budget 0 OOMs like stock (knob read via envs)
GCE="$GCP -f bench/repro-upstream/compose.gaps-envint.yaml"
export SGL_VITCHUNK_FILE=./patches/sglang-vitchunk/qwen3_vl.main.py
SGL_ARGS="--context-length 262144 --mem-fraction-static 0.91" arm sgldev-envint-mem91-patched "$GCE" sglang-min repro-sglang-min 15187 "seq 245"
SGL_VIT_MAX_PATCHES=0 SGL_ARGS="--context-length 262144 --mem-fraction-static 0.91" arm sgldev-envint-mem91-budget0 "$GCE" sglang-min repro-sglang-min 15187 "seq 245"
