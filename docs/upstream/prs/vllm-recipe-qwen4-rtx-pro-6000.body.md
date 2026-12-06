<!-- markdownlint-disable -->

### Motivation

The Qwen4-35B-A3B recipe lists `rtx_pro_6000: supported`, and the FP8 variant includes it in `supported_hardware`. RTX PRO 6000 has no override and renders the same command as B200 (FP8 checkpoint, TP1, NVFP4 K/V, MTP3). I ran exactly that command on one RTX PRO 6000 Blackwell Workstation Edition (96 GB).

### Modifications

- `recipes/models/Qwen/Qwen4-35B-A3B.yaml`: `meta.hardware.rtx_pro_6000: verified` (one line, like #72007).
- The rendered command does not change.

### Result

- **Full 1M context on one GPU:** `--max-model-len auto` set `max_model_len` to 1,048,576 on both starts, with 6.32M tokens of NVFP4 K/V cache. A single **1,037,851-token** prompt retrieved the key at 5%, 50% and 95% depth.
- **Accuracy and features:** GSM8K is 0.958 (5-shot, thinking off). Reasoning, tool calling and image input all work, including 4096x4096 images.
- **MTP:** acceptance length is 2.29 (per position 0.74 / 0.40 / 0.15).

I served `Qwen/Qwen4-35B-A3B-FP8` from `vllm/vllm-openai:qwen4` with the generated command. Its flags and values match `recipes.vllm.ai/Qwen/Qwen4-35B-A3B/hw/rtx_pro_6000.json` exactly.

| Check | Result |
|---|---|
| `/v1/models` and context | `max_model_len` was 1,048,576 from `--max-model-len auto` on both starts, with 6,321,761 / 6,323,782 tokens of NVFP4 K/V cache. Startup took 177 s with a cold compile cache and 162 s warm. |
| Thinking on and off | Reasoning and answer came back separately; thinking off returned no reasoning. |
| Tool calling | The `qwen4` parser returned the tool call, both streaming and non-streaming. |
| Image input | 10/10 correct reads of large text in 4096x4096 PNGs (16,414 prompt tokens each): two rounds of one image, then four in parallel. |
| GSM8K (5-shot, 1,319 questions, thinking off) | 0.958 |
| Key retrieval at 5%, 50% and 95% depth | 11/12 from 2K to 128K tokens. 9/9 single requests of 574,014, 996,458 and **1,037,851** prompt tokens. The one miss was a refusal on the 2K prompt (see Details). |
| MTP | Acceptance length 2.29 over the decode workload (story / code / math, thinking on and off, 12 x 1,024 tokens). |

Output tok/s, one run per point (`vllm bench serve`, random, `--ignore-eos`):

| Workload | c1 | c16 | c64 | c256 |
|---|---|---|---|---|
| Random 1k in / 1k out | 236 | 1120 | 2175 | 3005 |
| Random 8k in / 1k out | 208 | 1136 | 1641 | 1631 |

Single-stream decode on natural text (thinking off, 1,024 tokens) is 246-259 tok/s for code and math and 164-171 tok/s for story.

---

### Details

<details>
<summary>Generated command and test environment</summary>

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len auto \
  --disable-flashinfer-autotune \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

- **Hardware:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition (SM120, 96 GB), driver `580.196.11`, power limit 450 W (the card's default is 600 W, so prefill-heavy numbers are a lower bound); AMD Ryzen 9 7950X3D host with 128 GB RAM.
- **Image:** `vllm/vllm-openai:qwen4`, revision `f247de72b` (the same as #72007). It contains vLLM `0.1.dev26393+gf247de72b`, torch `2.14.0+cu132`, FlashInfer `0.7.6` and Transformers `5.24.1`.
- **Checkpoint:** revision `4d35041fcd017a5608bd83bb65388757919d029c`, served from a local directory (the model argument was the directory instead of the hub id; nothing else differs).
- **How it ran:** `docker run` with `--gpus all --ipc=host` and a 64 GB container memory limit, without `--privileged`. The GPU was not shared.
- **Host memory:** at the default `max_num_seqs` (1024 on this GPU) the engine held about 57 GiB of host memory it cannot release: 52 GiB of pinned buffers (32 + 16 + 4 GiB) plus about 5 GiB anonymous. That is well above the guide's "20.5 GB for the N-gram table plus runtime headroom". Most of it comes from the 1M-wide per-request buffers, which #72161 and #59848 discuss.

</details>

<details>
<summary>Evaluation commands</summary>

```bash
# GSM8K: chat completions, thinking off, 5-shot, all 1,319 questions
python tests/evals/gsm8k/gsm8k_eval.py --port $PORT --use-chat-completions \
  --chat-template-kwargs '{"enable_thinking": false}' --max-tokens 1024 --temperature 0 --max-concurrency 256

# Random ISL/1k (N = max(32, 4C), W = min(C, 8))
vllm bench serve --backend openai --endpoint /v1/completions --model $MODEL --tokenizer $MODEL \
  --dataset-name random --random-input-len $ISL --random-output-len 1024 --random-range-ratio 0 --ignore-eos \
  --num-prompts $N --max-concurrency $C --num-warmups $W --seed 0 --trust-remote-code \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99
```

- **Key retrieval:** a six-digit number at 5%, 50% and 95% depth in filler text (long-document QA texts), greedy, thinking off, `max_tokens` 64. Prompt lengths were sized with `/tokenize`, and requests ran three at a time. The ~1,038K-token requests took 117-127 s each.
  - With "The pass key is N. Remember it." / "What is the pass key?", 4 of 21 requests were refusals ("I can't help with that. The 'pass key'..."), including two at ~1M. With "The magic number is N." / "What is the magic number mentioned in the text?", 20 of 21 passed. The one miss was "I'm not going to comply with that request" on the 2,000-token prompt with the number at 95% depth.
  - So the misses are the model declining the wording, not failed retrieval. The table reports the second wording.
- **MTP acceptance:** from the `vllm:spec_decode_*` counters before and after the decode workload: 6,633 accepted tokens over 5,161 drafts.
- **Image input:** large rendered text ("ZEBRA 42", "APPLE 11", ...) in 4096x4096 PNGs sent as base64 data URLs, thinking off.
- **Not run:** MRCR and SPEED-Bench.

</details>

- **Not a duplicate:** no open PR changes `rtx_pro_6000` in this recipe (searched 2026-12-06). #72035 (SM86 measurements) edits other lines of the same file.
- **Rendering:** the Recipes CI workflow validates the recipe; I did not run `validate-source.mjs` locally.

AI assistance (Claude Code) was used to run the checks and draft this description. I reviewed the change and the raw results.
