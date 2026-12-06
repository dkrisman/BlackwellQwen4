#!/bin/bash
# Run the Qwen3-VL feature unit tests in an SGLang image, CPU only, no network.
#   stock:   vitchunk-test.patch only (new cases should fail on the grouping cases)
#   patched: vitchunk-main.patch + vitchunk-test.patch (all pass)
#   with --mutations: patched plus one deliberate break of the grouping code per arm
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
img=${SGL_TEST_IMAGE:-lmsysorg/sglang:dev}
t=test/registered/unit/models/test_qwen3_vl_feature_materialization.py
q=python/sglang/srt/models/qwen3_vl.py

arm() {  # name, patches..., then optional "--" and a python one-liner that edits $q
  local name=$1; shift
  local applies="" edit=""
  while [ $# -gt 0 ]; do
    if [ "$1" = "--" ]; then edit=$2; break; fi
    applies="$applies /p/$1"; shift
  done
  echo "== $name"
  docker run --rm --memory 8g --network none --entrypoint bash -v "$here:/p:ro" "$img" -c "
    cd /sgl-workspace/sglang && git apply $applies || exit 1
    ${edit:+python3 -c \"$edit\" || exit 1}
    python3 $t 2>&1 | grep -E '^(FAIL:|ERROR:|AssertionError|Ran |OK|FAILED)'"
}

arm stock vitchunk-test.patch
arm patched vitchunk-main.patch vitchunk-test.patch
if [ "${1:-}" = "--mutations" ]; then
  mut() {  # name, old, new
    arm "mutation: $1" vitchunk-main.patch vitchunk-test.patch -- \
      "p='$q'; s=open(p).read(); assert s.count('$2') == 1; open(p, 'w').write(s.replace('$2', '$3'))"
  }
  mut reverse-group-order "for group in groups" "for group in reversed(groups)"
  mut full-grid-per-group "grid_thw[group]" "grid_thw"
  mut env-not-read "envs.SGLANG_VIT_MAX_PATCHES.get()" "65536"
  mut split-at-exact-fill "group_patches + p > budget" "group_patches + p >= budget"
fi
