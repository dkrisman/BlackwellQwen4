#!/usr/bin/env bash
# SGLang Triton fused-MoE tuning for Qwen4-35B-A3B-FP8 on the RTX PRO 6000 (2026-12-04). Image local/sglang:qwen4-tune
# (sglang-moe-tune/: + ray). The checkpoint's arch name (Qwen4MoeForConditionalGeneration) is not in the tuner's table,
# so it reads a config-only copy renamed to SGLang's Qwen4ExpForConditionalGeneration. Groups of batch sizes tune
# separately (the tuner saves only at the end); merge.py joins them into one
# E=256,N=512,...,dtype=fp8_w8a8,block_shape=[128, 128].json. Run under systemd-run --user (hours).
set -uo pipefail
# Kernel cache: SGLang compiles into /root/.cache/sglang/triton; mounted from $T so groups 2+ skip the ~20 min compile pass.
T=${QWEN4_ROOT:-data}/moe-tune
cd "$(dirname "$0")"
# (our host gated this on a memory budget: 24g tuner cap)
i=0
for g in "1 2 4 8 16 24 32 48 64" "96 128 256 512 1024" "1536 2048 3072 4096" "8192 16384"; do
  i=$((i+1)); mkdir -p $T/out/g$i
  ls $T/out/g$i/E=*.json >/dev/null 2>&1 && { echo "== group $i done already"; continue; }
  echo "== group $i [$g] $(date -Is)"
  docker run --rm --gpus all --memory 24g --memory-swap 24g --ulimit core=0 --ipc host --name qwen4-moe-tune \
    -v $T:/t -v $T/sglang-cache:/root/.cache/sglang -w /t/out/g$i --entrypoint python3 local/sglang:qwen4-tune \
    /sgl-workspace/sglang/benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py \
    --model /t/model --tp-size 1 --dtype fp8_w8a8 --tune --batch-sizes $g 2>&1 | grep -v -i -E 'rope_parameters|torch_dtype'
done
echo "== tune done $(date -Is)"
