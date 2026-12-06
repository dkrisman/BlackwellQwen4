#!/bin/bash
# LLM-level regression test for the default max_num_seqs bound, in the vLLM nightly image, stock vs patched.
# Needs the vLLM main tests/ tree (conftest + vllm_runner): VLLM_TESTS_DIR=/path/to/vllm/tests (with the test patch).
# Downloads only Qwen/Qwen2.5-0.5B-Instruct config + tokenizer (dummy weights) and pip-installs tblib in the container.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
img=${VLLM_TEST_IMAGE:-vllm/vllm-openai:nightly}
tests=${VLLM_TESTS_DIR:?set VLLM_TESTS_DIR to a vLLM main tests/ dir with vllm-max-num-seqs-test.patch applied}
pkg=/usr/local/lib/python3.14/dist-packages/vllm
hf=$here/test/.hf; mkdir -p "$hf"
for arm in stock patched; do
  echo "== $arm"
  m=(); [ "$arm" = patched ] && m=(-v "$here/arg_utils.py:$pkg/engine/arg_utils.py:ro")
  docker run --rm --gpus all --memory 32g --ipc host --entrypoint bash -e HF_HOME=/hf -v "$hf:/hf" \
    -v "$tests:/t/tests:ro" "${m[@]}" "$img" -c "
      pip install -q --target /tmp/lt tblib >/dev/null 2>&1; export PYTHONPATH=/tmp/lt
      cd /t && timeout 1200 python3 -m pytest -q -p no:cacheprovider -rfE tests/engine/test_arg_utils.py \
        -k 'test_llm_default_max_num_seqs or test_default_max_num_seqs' 2>&1 \
        | grep -E '^(FAILED|ERROR|E  )|passed|failed|GPU KV cache size' | cut -c1-250"
done
# Break that only the LLM-level test can catch: the bound applied to API-server engines only.
echo "== break: bound only for OPENAI_API_SERVER (LLM test must fail, unit tests pass)"
docker run --rm --gpus all --memory 32g --ipc host --entrypoint bash -e HF_HOME=/hf -v "$hf:/hf" \
  -v "$tests:/t/tests:ro" -v "$here/arg_utils.py:/a.py:ro" "$img" -c "
    cp /a.py $pkg/engine/arg_utils.py
    python3 -c \"p='$pkg/engine/arg_utils.py'; s=open(p).read(); o='                max(1, 2**27 // model_config.max_model_len),\\n'; assert s.count(o) == 1; open(p, 'w').write(s.replace(o, '                max(1, 2**27 // model_config.max_model_len)\\n                if getattr(usage_context, \\\"name\\\", None) == \\\"OPENAI_API_SERVER\\\"\\n                else self.max_num_seqs,\\n'))\" || exit 1
    pip install -q --target /tmp/lt tblib >/dev/null 2>&1; export PYTHONPATH=/tmp/lt
    cd /t && timeout 1200 python3 -m pytest -q -p no:cacheprovider -rfE tests/engine/test_arg_utils.py \
      -k 'test_llm_default_max_num_seqs or test_default_max_num_seqs' 2>&1 | grep -E '^(FAILED|ERROR)|passed|failed'"
