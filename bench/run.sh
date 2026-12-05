#!/usr/bin/env bash
# One stack end to end: cold boot (timed) -> bench -> warm reboot (timed) -> stop.
# Usage: ./run.sh vllm|vllm-dflash|sglang|tokenspeed|sglang-dflash|tokenspeed-dflash [TAG]
# Results: ${RESULTS:-results/raw}/<stack>-<tag>.{jsonl,log,boot}. Run via systemd-run --user (long).
set -uo pipefail
S=$1; TAG=${2:-base}
declare -A PORT=([vllm]=15181 [vllm-dflash]=15186 [sglang]=15182 [tokenspeed]=15183 [sglang-dflash]=15184 [tokenspeed-dflash]=15185)
P=${PORT[$S]}; C=qwen4-$S
D=${RESULTS:-results/raw}; mkdir -p "$D" ${QWEN4_ROOT:-data}/cache-$S
OUT=$D/$S-$TAG; cd "$(dirname "$0")/.."

ready() {  # a real 1-token completion: TokenSpeed's gateway answers /health and /v1/models before its engine loads
  curl -sf -m 30 "127.0.0.1:$P/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":1}' >/dev/null
}

boot() {  # $1 = cold|warm -> seconds to /health 200 (or fail after 60 min / container exit)
  local t0=$(date +%s)
  docker compose --profile "$S" up -d "$C" >/dev/null 2>&1 || return 1
  for _ in $(seq 720); do
    ready && break
    [ "$(docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)" = true ] || { echo "$1 boot: container exited" >> "$OUT.boot"; return 1; }
    sleep 5
  done
  ready || { echo "$1 boot: timeout" >> "$OUT.boot"; return 1; }
  echo "$1 boot: $(( $(date +%s) - t0 ))s, gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader), host $(docker stats --no-stream --format '{{.MemUsage}}' "$C")" >> "$OUT.boot"
}

echo "== $S $TAG $(date -Is)" >> "$OUT.boot"
# Memory gate: the engine cap (64g) + margin must fit beside every running capped container's worst case.
# (our host also ran a memory-budget gate here: the 64g engine cap + margin must fit beside other capped containers)
if boot cold; then
  bench/hostmem.sh "$C" > "$OUT.hostmem" 2>&1  # host-RAM breakdown after boot (ours, 2026-12-04)
  python3 bench/qwen4bench.py "http://127.0.0.1:$P/v1" "$S-$TAG" "$OUT.jsonl" ${BENCH_ARGS:-} 2>&1 | tee -a "$OUT.bench.txt"
  echo "after bench: gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader), host $(docker stats --no-stream --format '{{.MemUsage}}' "$C")" >> "$OUT.boot"
  bench/hostmem.sh "$C" >> "$OUT.hostmem" 2>&1  # and after the bench
  docker logs "$C" > "$OUT.log" 2>&1
  docker compose --profile "$S" stop "$C" >/dev/null 2>&1
  boot warm && docker compose --profile "$S" stop "$C" >/dev/null 2>&1
else
  docker logs "$C" > "$OUT.log" 2>&1
fi
docker compose --profile "$S" rm -fs "$C" >/dev/null 2>&1
cat "$OUT.boot"
