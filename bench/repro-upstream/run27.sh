#!/usr/bin/env bash
# run27 (2026-12-06): main compose qwen4-vllm moved off the non-public :qwen4 build to the public nightly c0e35334
# (Docker Hub tag nightly-c0e35334b8c4...) + the hostmem overlay regenerated for it (ngram_embedding.nightly.py).
# All 'ours' flags kept (128 slots, util 0.95, THP PLE, frontend limits). Boot, bench func/decode/depth/needle/conc,
# host memory, 2 x (1 + 4 parallel 4096^2 images), mm_test (incl. 120 s video). Compare: :qwen4 default (runbook).
cd ~/docker/qwen4-bench; D=<bench>/results; M=<bench>/mm-media
O=$D/run27-vllm-nightly; C=qwen4-vllm; P=15181; ok=0; t0=$(date +%s)
alive() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
python3 membudget.py 64 | tee "$O.txt" | grep -q OK || exit 1
docker compose --profile vllm config | grep -E "image: vllm|ngram_embedding" | tee -a "$O.txt"
docker compose --profile vllm up -d $C
for _ in $(seq 500); do
  curl -sf -m 30 127.0.0.1:$P/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":1}' >/dev/null && { ok=1; break; }
  alive $C || break; sleep 5
done
echo "boot ok=$ok $(( $(date +%s) - t0 ))s gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" | tee -a "$O.txt"
docker logs $C 2>&1 | grep -E "GPU KV cache size|Available KV cache memory|for peak activation|Model loading took|PLE table|QSA|nvfp4" \
  | cut -c1-300 | head -20 | tee -a "$O.txt"
if [ $ok = 1 ]; then
  ./hostmem.sh $C > "$O.hostmem" 2>&1; tail -n 5 "$O.hostmem" | tee -a "$O.txt"
  python3 qwen4bench.py "http://127.0.0.1:$P/v1" run27-vllm-nightly "$O.jsonl" --phases func,decode,depth,needle,conc --depths 8,128,1000 2>&1 | tee -a "$O.txt"
  for r in 1 2; do alive $C || break
    python3 repro-upstream/req.py "http://127.0.0.1:$P/v1" images $M 4 2>&1 | sed "s/^/img round$r /" | tee -a "$O.txt"; done
  alive $C && python3 mm_test.py "http://127.0.0.1:$P/v1" $M 2>&1 | tee -a "$O.txt"
  sleep 5; echo "alive after: $(alive $C && curl -sf -m 10 127.0.0.1:$P/health >/dev/null && echo yes || echo NO)" | tee -a "$O.txt"
fi
docker logs $C > "$O.log" 2>&1
grep -nE "Traceback|Error:|KeyError|OutOfMemory|NotImplementedError" "$O.log" | grep -vE "CancelledError|TimeoutError" | head -8 | cut -c1-300 | tee -a "$O.txt"
docker compose --profile vllm rm -fs $C
echo "run27 done $(date -Is)"
