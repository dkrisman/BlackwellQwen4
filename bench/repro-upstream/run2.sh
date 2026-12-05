#!/usr/bin/env bash
# Follow-up (2026-12-05): stock SGLang (no mounts) fp4_e4m3_block16 at depth 8K/128K/512K/1M + needle: is sglang-fp4kv needed at all?
cd "$(dirname "$0")/../.."
while systemctl --user is-active -q qwen4-repro; do sleep 30; done
D=${RESULTS:-results/raw}/repro; O=$D/repro-sglang-fp4-stock-1m; C=qwen4-sglang-dflash
F="-f bench/repro-upstream/compose.stock-sglang.yaml --project-directory ."
: > $O.txt
docker compose $F --profile sglang-dflash up -d $C
for _ in $(seq 400); do curl -sf -m 30 127.0.0.1:15184/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":1}' >/dev/null && break; sleep 5; done
python3 bench/qwen4bench.py http://127.0.0.1:15184/v1 repro-fp4-stock $O.jsonl --phases func,depth,needle --depths 8,128,512,1000 2>&1 | tee -a $O.txt
echo "alive after: $(docker inspect -f '{{.State.Running}}' $C)" | tee -a $O.txt
docker logs $C > $O.log 2>&1; grep -nE "Traceback|KeyError|OutOfMemory" $O.log | head -5 | tee -a $O.txt
docker compose $F --profile sglang-dflash rm -fs $C
