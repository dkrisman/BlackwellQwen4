#!/usr/bin/env bash
# Rebuild the per-PR overlay files (2026-12-06): source tree = lmsysorg/sglang:dev (bba82113) python/sglang, PR diffs
# from `gh pr diff N --repo sgl-project/sglang` (pr52138.diff, pr54445.diff). p52138 also adds "fa4" to the PR's
# SUPPORTED_ATTENTION_BACKENDS. Writes <bench>/vgmem-overlay/pN/ and compose.pN.yaml next to this script.
set -e; H=$(cd "$(dirname "$0")" && pwd); S=<bench>/vgmem-src; O=<bench>/vgmem-overlay
if [ ! -d $S/.git ]; then
  cid=$(docker create lmsysorg/sglang:dev); mkdir -p $S; docker cp $cid:/sgl-workspace/sglang/python/sglang $S/ >/dev/null; docker rm $cid >/dev/null
  cd $S && git init -q && git add -A && git -c user.email=x@x -c user.name=x commit -qm bba82113
fi
rm -rf $O; mkdir -p $O
for n in 52138 54445; do
  cd $S && git checkout -q -- . && git clean -qfd
  git apply -p2 --include='sglang/*' $H/pr$n.diff
  [ $n = 52138 ] && sed -i 's/^SUPPORTED_ATTENTION_BACKENDS = ("fa3",)$/SUPPORTED_ATTENTION_BACKENDS = ("fa3", "fa4")/' sglang/srt/multimodal/vit_bucketed_cuda_graph_runner.py
  y=$H/compose.p$n.yaml
  printf '# Overlay (2026-12-06): PR #%s files (applied to the dev image bba82113 source) mounted over the image.\nservices:\n  repro-sglang-min:\n    volumes:\n' $n > $y
  for f in $( (git diff --name-only; git ls-files --others --exclude-standard) | sort -u); do
    mkdir -p $O/p$n/$(dirname $f); cp $f $O/p$n/$f; echo "      - $O/p$n/$f:/sgl-workspace/sglang/python/$f:ro" >> $y
  done
done
cd $S && git checkout -q -- . && git clean -qfd
