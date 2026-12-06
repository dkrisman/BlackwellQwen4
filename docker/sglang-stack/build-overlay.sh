#!/usr/bin/env bash
# Build the SGLang overlay image from the fork branch qwen4-stack.
# Usage: docker/sglang-stack/build-overlay.sh [TAG=local/sglang:qwen4-stack-3] [REF=bq4-2] [REPO_URL=https://github.com/dkrisman/sglang]
# Base image = lmsysorg/sglang:qwen4 pinned by digest (its python/ tree == sglang branch qwen4 @ b69214f3). Only the
# python/ files the ref changes vs b69214f3 are copied in: a COPY-only layer, no compile.
set -euo pipefail
TAG=${1:-local/sglang:qwen4-stack-3}; REF=${2:-bq4-2}; URL=${3:-https://github.com/dkrisman/sglang}; BASE=b69214f3
HERE=$(cd "$(dirname "$0")" && pwd); SRC=$HERE/src
[ -d "$SRC/.git" ] || git clone --filter=blob:none --no-checkout "$URL" "$SRC"
git -C "$SRC" fetch --filter=blob:none origin "$REF"   # the fork has the full history, b69214f3 included
sha=$(git -C "$SRC" rev-parse --short=10 "FETCH_HEAD^{commit}")   # tag or branch, as fetched above
git -C "$SRC" merge-base --is-ancestor "$BASE" "$sha" || { echo "$REF is not based on $BASE: needs a new base image" >&2; exit 1; }
deleted=$(git -C "$SRC" diff --name-only --diff-filter=DR "$BASE" "$sha" -- python/)
[ -z "$deleted" ] || { echo "deleted/renamed files need explicit handling: $deleted" >&2; exit 1; }
mapfile -t files < <(git -C "$SRC" diff --name-only --diff-filter=AM "$BASE" "$sha" -- python/)
rm -rf "$HERE/tree"; mkdir -p "$HERE/tree"
git -C "$SRC" archive "$sha" "${files[@]}" | tar -x -C "$HERE/tree"
printf '%s\n' "${files[@]}" > "$HERE/tree.files"
docker build --build-arg STACK_REF="$sha" -t "$TAG" "$HERE"
echo "built $TAG from $REF @ $sha (${#files[@]} files)"
