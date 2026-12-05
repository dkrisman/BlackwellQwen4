# vLLM qwen4 + Qwen4 DFLASH taps (ours, 2026-12-04): the image ships the DFlash2 drafter but its Qwen4 target exposes no
# aux hidden states, config.py gates Qwen4 to mtp/ngram, and the QSA ring (4 + 7 drafts -> 12) must divide the
# 2240 block size. qwen4-dflash.patch = diffs against the image copies.
FROM vllm/vllm-openai:qwen4
COPY model.py /usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/model.py
COPY config.py /usr/local/lib/python3.14/dist-packages/vllm/model_executor/models/config.py
COPY qsa_indexer.py /usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/common/qsa_indexer.py
