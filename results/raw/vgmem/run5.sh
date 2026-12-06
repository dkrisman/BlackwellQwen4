#!/usr/bin/env bash
# run5 (2026-12-06): ViT CUDA graph memory growth + the 120 s video OOM (side finding of run3). Qwen3-VL-4B, fa4,
# stock lmsysorg/sglang:dev, vgmem.py series per arm. Arms: off (graph off), on (graph on), on-p52138 (graph on +
# PR #52138 bucketed graphs, fa4 allowed), on-p54445 (graph on + PR #54445 CPU retry after GPU video OOM).
# Results: <bench>/results/vgmem.jsonl + vgmem-{arm}.{txt,log}
cd ~/docker/qwen4-bench; D=<bench>/results; V=fa4vision/vgmem
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/* | tail -1)
BASE="-f repro-upstream/compose.gaps.yaml -f fa4vision/compose.yaml --project-directory ."
for arm in ${ARMS:-off on on-p52138 on-p54445}; do
  GC="$BASE"
  case $arm in on*) GC="$GC -f fa4vision/compose.vitgraph.yaml";; esac
  case $arm in *-p*) GC="$GC -f $V/compose.${arm#on-}.yaml";; esac
  O=$D/vgmem-$arm
  export SGL_REPRO_IMAGE=lmsysorg/sglang:dev REPRO_MODEL=$M SGL_ARGS="--context-length 131072 --mm-attention-backend fa4"
  python3 membudget.py 64 | tee "$O.txt" | grep -q OK || exit 1
  echo "arm=$arm model=$M compose=$GC" | tee -a "$O.txt"
  docker compose $GC --profile sglang-min up -d repro-sglang-min
  for _ in $(seq 240); do curl -sf -m 10 127.0.0.1:15187/v1/models >/dev/null && break
    [ "$(docker inspect -f '{{.State.Running}}' repro-sglang-min)" = true ] || break; sleep 5; done
  python3 $V/vgmem.py http://127.0.0.1:15187/v1 $arm $D/vgmem.jsonl 2>&1 | tee -a "$O.txt"
  sleep 2; docker logs repro-sglang-min > "$O.log" 2>&1
  docker exec repro-sglang-min env 2>/dev/null | grep VIT_ENABLE | tee -a "$O.txt"
  grep -nE "Captured .* ViT CUDA graphs|Traceback|OutOfMemory|retry|Retry" "$O.log" | head -8 | cut -c1-300 | tee -a "$O.txt"
  docker compose $GC --profile sglang-min rm -fs repro-sglang-min
done
echo "run5 done $(date -Is)"
