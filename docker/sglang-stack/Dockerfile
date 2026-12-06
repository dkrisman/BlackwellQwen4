# Qwen4 SGLang personal stack overlay (2026-12-06). Base = lmsysorg/sglang:qwen4 as pulled 2026-12-04; its python/
# tree == upstream sglang branch qwen4 @ b69214f3 (editable install). tree/ = files the fork branch qwen4-stack changes
# vs b69214f3, exported by build-overlay.sh. A base bump needs a rebase of qwen4-stack first.
FROM lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd
ARG STACK_REF
COPY tree/ /sgl-workspace/sglang/
LABEL org.opencontainers.image.source="sglang qwen4-stack" stack.base="b69214f3" stack.ref="${STACK_REF}"
