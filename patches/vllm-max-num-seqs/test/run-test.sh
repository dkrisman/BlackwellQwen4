#!/bin/bash
# Run the default-max_num_seqs test in the vLLM nightly image: stock (test patch only) vs patched (fix + test).
# Builds engine configs only (facebook/opt-125m config from the Hub, no weights). Needs a GPU for platform detection.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
img=${VLLM_TEST_IMAGE:-vllm/vllm-openai:nightly}
pkg=/usr/local/lib/python3.14/dist-packages/vllm
hf=${VLLM_TEST_HF_HOME:-$here/test/.hf}
mkdir -p "$hf"
sel=${VLLM_TEST_SELECT:-"test_default_max_num_seqs_bounded_by_max_model_len or test_get_batch_defaults"}
for arm in stock patched; do
  echo "== $arm"
  extra=()
  [ "$arm" = patched ] && extra=(-v "$here/arg_utils.py:$pkg/engine/arg_utils.py:ro")
  docker run --rm --gpus all --memory 16g --entrypoint bash -e HF_HOME=/hf -v "$hf:/hf" \
    -v "$here/test/test_arg_utils.py:/t/tests/engine/test_arg_utils.py:ro" "${extra[@]}" "$img" \
    -c "cd /t && python3 -m pytest -q -p no:cacheprovider tests/engine/test_arg_utils.py -k '$sel' 2>&1 | tail -15"
done
