#!/bin/bash
# Run the Qwen3-VL feature unit tests in the SGLang dev image (CPU only), against stock and patched qwen3_vl.py.
set -u
here=$(cd "$(dirname "$0")" && pwd)
img=${SGL_TEST_IMAGE:-lmsysorg/sglang:dev}
t=/sgl-workspace/sglang/test/registered/unit/models/test_qwen3_vl_feature_materialization.py
m=/sgl-workspace/sglang/python/sglang/srt/models/qwen3_vl.py
for arm in stock patched; do
  echo "== $arm"
  extra=()
  [ "$arm" = patched ] && extra=(-v "$here/../qwen3_vl.main.py:$m:ro")
  docker run --rm --memory 16g --network none --entrypoint bash \
    -v "$here/test_qwen3_vl_feature_materialization.py:$t:ro" "${extra[@]}" "$img" \
    -c "cd /sgl-workspace/sglang && python3 $t 2>&1 | grep -E '^(test_|Ran |OK|FAILED|AssertionError|ERROR|FAIL:)'"
done
