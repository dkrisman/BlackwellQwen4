#!/usr/bin/env bash
# Follow-up (2026-12-05): the 05:11 ViT OOM came AFTER the full text bench (1M prefills); fresh-boot bursts pass stock.
# Arms: 1M prompt, then 4 distinct 4096^2 images in parallel, twice. stock = no mounts; patched = current compose.
cd "$(dirname "$0")/../.."
while systemctl --user is-active -q qwen4-repro || systemctl --user is-active -q qwen4-repro2; do sleep 30; done
D=${RESULTS:-results/raw}/repro; C=qwen4-sglang-dflash; M=${MEDIA:-data/mm-media}
arm() {  # $1 tag, $2 compose args
  local O=$D/repro-$1
  : > $O.txt
  docker compose $2 --profile sglang-dflash up -d $C
  for _ in $(seq 400); do curl -sf -m 30 127.0.0.1:15184/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":1}' >/dev/null && break; sleep 5; done
  docker logs $C 2>&1 | grep -E "max_total_num_tokens" | cut -c1-200 | tee -a $O.txt
  python3 bench/repro-upstream/req.py http://127.0.0.1:15184/v1 text 1000 2>&1 | tee -a $O.txt
  nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | tee -a $O.txt
  for r in 1 2; do python3 bench/repro-upstream/req.py http://127.0.0.1:15184/v1 images $M 4 2>&1 | sed "s/^/round$r /" | tee -a $O.txt
    sed -i 's/big\([0-3]\)\.png/big\1.png/' /dev/null; done
  echo "alive after: $(docker inspect -f '{{.State.Running}}' $C)" | tee -a $O.txt
  docker logs $C > $O.log 2>&1; grep -nE "Traceback|OutOfMemory" $O.log | head -4 | cut -c1-250 | tee -a $O.txt
  docker compose $2 --profile sglang-dflash rm -fs $C
}
arm sglang-vit-after1m-stock "-f bench/repro-upstream/compose.stock-sglang.yaml --project-directory ."
arm sglang-vit-after1m-patched "-f compose.yaml"
