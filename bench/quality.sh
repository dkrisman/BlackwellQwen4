#!/usr/bin/env bash
# Judge-free quality suite (heretic-cloud/quality-suite, inspect_ai) against one live Qwen4 stack (ours, 2026-12-05).
# Same items, sampler and seed for every stack -> compare.py pairs them item by item.
# Usage: quality.sh BASE_URL NAME [OUT_ROOT=results/quality/runs]
# Non-thinking screen (Qwen recipe OFF sampling, 4096 tok): MMLU-Pro 2002, IFEval 541, MATH 500, GPQA x4, IFBench x2;
# thinking (ON sampling, 32768 tok): GPQA x1.
set -uo pipefail
B=$1; N=$2; O=$(realpath -m ${3:-results/quality/runs}); mkdir -p "$O"
cd "$(dirname "$0")/quality"   # suite.py + compare.py (judge-free paired suite)
Q=${QUALITY_ROOT:-$HOME/.cache/qwen4-quality}   # venv (inspect_ai 0.3.291 + inspect_evals 0.29.0), HF/NLTK caches
export HF_HOME=$Q/hf INSPECT_EVALS_CACHE_PATH=$Q/cache \
  NLTK_DATA=$Q/nltk_data HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} QWEN4_BASE_URL=$B QWEN4_API_KEY=none
QV=$Q/venv/bin
C="--model openai-api/qwen4/qwen4 --seed 1 --log-format json --display plain --fail-on-error 0.05"
OFF='--temperature 0.7 --top-p 0.8'; EB_OFF='{"top_k":20,"min_p":0,"presence_penalty":1.5,"chat_template_kwargs":{"enable_thinking":false}}'
ON='--temperature 1.0 --top-p 0.95';  EB_ON='{"top_k":20,"min_p":0,"chat_template_kwargs":{"enable_thinking":true}}'
t0=$(date +%s)
$QV/inspect eval suite.py@mmlu_pro_s suite.py@ifeval_s suite.py@math_s $C $OFF --max-connections 16 --max-tokens 4096 \
  --extra-body "$EB_OFF" --log-dir "$O/$N-nothink"
$QV/inspect eval suite.py@gpqa_s --epochs 4 $C $OFF --max-connections 16 --max-tokens 4096 --extra-body "$EB_OFF" --log-dir "$O/$N-nothink"
$QV/inspect eval suite.py@ifbench_s --epochs 2 $C $OFF --max-connections 16 --max-tokens 4096 --extra-body "$EB_OFF" --log-dir "$O/$N-nothink"
echo "quality nothink done $(( $(date +%s) - t0 ))s"
$QV/inspect eval suite.py@gpqa_s --epochs 1 $C $ON --max-connections 8 --max-tokens 32768 --extra-body "$EB_ON" --log-dir "$O/$N-think"
echo "quality done $(( $(date +%s) - t0 ))s"
