#!/usr/bin/env bash
# Upstream repro pass (2026-12-05): stock SGLang :qwen4 (= branch qwen4 @b69214f3, no file mounts) and vLLM nightly with
# no 'ours' fixes. Results: ${RESULTS:-results/raw}/repro/repro-<arm>.{txt,log,hostmem}
cd "$(dirname "$0")/../.."; D=${RESULTS:-results/raw}/repro; M=${MEDIA:-data/mm-media}
alive() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
arm() {  # $1 tag, $2 compose file, $3 profile, $4 container, $5 port, $6 test ("text 8,32,128" | "images 4" | "none"); env passed through
  local O=$D/repro-$1 F=bench/repro-upstream/$2 ok=0 t0=$(date +%s)
  : > "$O.txt"
  docker compose -f "$F" --project-directory . --profile "$3" up -d "$4"
  for _ in $(seq 400); do
    curl -sf -m 30 127.0.0.1:$5/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":1}' >/dev/null && { ok=1; break; }
    alive "$4" || break; sleep 5
  done
  echo "boot ok=$ok $(( $(date +%s) - t0 ))s gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" | tee -a "$O.txt"
  docker logs "$4" 2>&1 | grep -E "max_total_num_tokens|GPU KV cache size|max_num_seqs|kv_cache_dtype'|Using fa4|multimodal attention" | cut -c1-300 | tee -a "$O.txt"
  if [ $ok = 1 ]; then
    bench/hostmem.sh "$4" > "$O.hostmem" 2>&1
    [ "$6" != none ] && python3 bench/repro-upstream/req.py "http://127.0.0.1:$5/v1" $6 2>&1 | tee -a "$O.txt"
    sleep 5; echo "alive after: $(alive "$4" && echo yes || echo NO)" | tee -a "$O.txt"
  fi
  docker logs "$4" > "$O.log" 2>&1
  grep -nE "Traceback|Error:|KeyError|OutOfMemory" "$O.log" | grep -vE "CancelledError|TimeoutError" | head -8 | cut -c1-300 | tee -a "$O.txt"
  docker compose -f "$F" --project-directory . --profile "$3" rm -fs "$4"
}
S="compose.stock-sglang.yaml sglang-dflash qwen4-sglang-dflash 15184"
arm sglang-fp4-stock     $S "text 8,32,128"
SGL_DFLASH_KV=nvfp4 arm sglang-nvfp4-stock $S "text 8,32"
SGL_DFLASH_KV=fp8_e4m3 arm sglang-vit-stock $S "images ${MEDIA:-data/mm-media} 4"
until docker image inspect -f '{{.Created}}' vllm/vllm-openai:nightly 2>/dev/null | grep -q '^2026-12-0[5-9]'; do sleep 30; done
V="compose.vllm-nightly.yaml vllm-repro qwen4-vllm-repro 15181"
arm vllm-nightly-stock   $V "images ${MEDIA:-data/mm-media} 4"
VLLM_REPRO_EXTRA1=--max-num-seqs=128 arm vllm-nightly-seqs128 $V none
