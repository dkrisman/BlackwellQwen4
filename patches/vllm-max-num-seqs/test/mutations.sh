#!/bin/bash
# Full tests/engine/test_arg_utils.py on stock vs patched (no new failures), then one deliberate break per arm
# of the default bound; each must turn a case of test_default_max_num_seqs_bounded_by_max_model_len red.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
img=${VLLM_TEST_IMAGE:-vllm/vllm-openai:nightly}
pkg=/usr/local/lib/python3.14/dist-packages/vllm
hf=$here/test/.hf; mkdir -p "$hf"
t=tests/engine/test_arg_utils.py
run() {  # name, mount-patched(0/1), python edit or "", pytest -k
  echo "== $1"
  local m=(); [ "$2" = 1 ] && m=(-v "$here/arg_utils.py:/a.py:ro")
  docker run --rm --gpus all --memory 16g --entrypoint bash -e HF_HOME=/hf -v "$hf:/hf" \
    -v "$here/test/test_arg_utils.py:/t/$t:ro" "${m[@]}" "$img" -c "
      [ -f /a.py ] && cp /a.py $pkg/engine/arg_utils.py
      ${3:+python3 -c \"$3\" || exit 1}
      cd /t && python3 -m pytest -q -p no:cacheprovider -rfE $t ${4:+-k '$4'} 2>&1 | grep -E '^(FAILED|ERROR)|passed|failed'"
}
edit() { echo "p='$pkg/engine/arg_utils.py'; s=open(p).read(); assert s.count('$1') == 1; open(p, 'w').write(s.replace('$1', '$2'))"; }
run "full file, stock" 0 "" ""
run "full file, patched" 1 "" ""
k=test_default_max_num_seqs_bounded_by_max_model_len
run "break: bound replaces the default instead of capping it" 1 \
  "$(edit 'self.max_num_seqs = min(' 'self.max_num_seqs = max(1, 2**27 // model_config.max_model_len) or min(')" $k
run "break: bound also applied to an explicit value" 1 \
  "$(edit '        if orig_max_num_seqs is None:\n            assert' '        self.max_num_seqs = min(self.max_num_seqs, 2**27 // model_config.max_model_len)\n        if orig_max_num_seqs is None:\n            assert')" $k
run "break: bound 2**26" 1 "$(edit '2**27 //' '2**26 //')" $k
