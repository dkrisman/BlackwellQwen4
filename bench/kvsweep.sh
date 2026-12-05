#!/usr/bin/env bash
# Boot-only KV-pool sweep for qwen4-sglang-dflash (2026-12-04): boot each config, record pool/mamba/graph lines, stop.
# Usage: kvsweep.sh  (configs below as "tag|ENV=... ENV=...")
cd "$(dirname "$0")/.."
O=${RESULTS:-results/raw}/kvsweep-sglang-dflash.txt
for cfg in "base|" "req16|SGL_DFLASH_MAXREQ=16" "req16-m90|SGL_DFLASH_MAXREQ=16 SGL_DFLASH_MEM=0.90" \
           "req16-m92|SGL_DFLASH_MAXREQ=16 SGL_DFLASH_MEM=0.92" "req8-m92-nopfg|SGL_DFLASH_MAXREQ=8 SGL_DFLASH_MEM=0.92 SGL_EXTRA1=--disable-prefill-cuda-graph"; do
  tag=${cfg%%|*}; envs=${cfg#*|}
  env $envs docker compose --profile sglang-dflash up -d qwen4-sglang-dflash >/dev/null 2>&1
  ok=no
  for _ in $(seq 120); do
    curl -sf -m 20 127.0.0.1:15184/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":4}' >/dev/null && { ok=yes; break; }
    [ "$(docker inspect -f '{{.State.Running}}' qwen4-sglang-dflash 2>/dev/null)" = true ] || break
    sleep 5
  done
  { echo "== $tag [$envs] ready=$ok gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
    docker logs qwen4-sglang-dflash 2>&1 | grep -a -E 'Mamba Cache is allocated|KV Cache is allocated|CUDA graph end|max_total_num_tokens=|Error|out of memory' | sed 's/^\[[^]]*\] //' | cut -c1-230
  } >> $O
  docker compose --profile sglang-dflash rm -fs qwen4-sglang-dflash >/dev/null 2>&1
done
