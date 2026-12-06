<!-- Draft for vllm-project/vllm, template "700-performance-discussion" ([Performance]). Paste each section into the
matching field. Environment = results/raw/repro/repro-vllm-nightly-collect_env.txt (paste whole). Tick the
"Before submitting" checkbox yourself. -->

**Title:** [Performance]: Default `max_num_seqs` (1024) ignores `max_model_len`; at 1M context it pins ~18 GiB of extra host memory and costs 15% of the KV cache

### Proposal to improve performance

On GPUs with >= 70 GiB, `get_batch_defaults` (`vllm/engine/arg_utils.py`) sets `max_num_seqs` to 1024 for both
`LLM` and the API server. `max_model_len` is not part of that choice, but several per-request buffers are allocated
`max_num_reqs x max_model_len` wide:

- `all_token_ids` (`v1/worker/gpu/states.py`), int32, pinned host memory (on the GPU when the speculator sets
  `prefer_dense_token_history`, e.g. `ngram_gpu`): 1024 x 1,048,576 x 4 B = 4 GiB.
- `prefill_positions` (`v1/worker/gpu/mm/rope.py`, M-RoPE models only), 3 rows x int32, pinned: 12 GiB, which shows up
  as a 16 GiB mapping.

At `max_model_len=1048576` a 96 GB GPU holds about 4 full-length requests in its KV cache, so 1024 slots can never be
used, but they still cost 18 GiB of pinned host memory and about 4.3 GiB of GPU memory. The GPU part comes mostly
from peak activation in profiling (4.18 -> 1.21 GiB) and CUDA graphs (2.72 -> 2.17 GiB).

**Measured on `vllm/vllm-openai:nightly` (f8d35134, 2026-12-05), Qwen/Qwen4-35B-A3B-FP8, RTX PRO 6000 Blackwell
96 GB, the same command twice, only `--max-num-seqs 128` added in the second run:**

```
vllm serve Qwen/Qwen4-35B-A3B-FP8 --max-model-len 1048576 --kv-cache-dtype fp8 --enable-prefix-caching \
  --trust-remote-code --disable-flashinfer-autotune --enable-auto-tool-choice --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
# env: VLLM_USE_RUST_FRONTEND=1; gpu_memory_utilization left at default
```

| | default (1024) | `--max-num-seqs 128` |
|---|---|---|
| peak activation | 4.18 GiB | 1.21 GiB |
| CUDA graph memory | 2.72 GiB | 2.17 GiB |
| Available KV cache memory | 50.72 GiB | 55.03 GiB |
| GPU KV cache size | 3,737,232 tokens | 4,314,259 tokens (+15.4%) |
| pinned host mappings in EngineCore (`/proc/PID/smaps`) | 16 + 32 + 4 GiB | 2 + 32 GiB |

The 32 GiB mapping is the PLE table, the same in both runs (#59848). Throughput did not change: decode 175 / 256 /
256 tok/s (story / code / math) in both; prefill at 8K-1M within 4%; 1M-token TTFT 52.6 vs 52.9 s; aggregate tok/s at
1 / 4 / 8 / 16 concurrent requests 161 / 441 / 706 / 1134 vs 162 / 466 / 722 / 1100 (single runs).

It scales with `max_model_len` and is not limited to this model:

| model, `max_model_len` | extra pinned host at 1024 (vs 128) | GPU KV tokens, 1024 -> 128 |
|---|---|---|
| Qwen4-35B-A3B-FP8, 262,144 | 4 + 1 GiB | 3,407,872 -> 3,802,883 (+11.6%) |
| Qwen4-35B-A3B-FP8, 524,288 | 8 + 2 GiB | 3,719,291 -> 4,154,883 (+11.7%) |
| Qwen4-35B-A3B-FP8, 1,048,576 | 16 + 4 GiB | 3,737,232 -> 4,314,259 (+15.4%) |
| nvidia/Gemma-4-31B-IT-NVFP4 (no M-RoPE), 262,144 | 1 GiB | 826,448 -> 898,647 (+8.7%) |
| Qwen4 + `ngram_gpu` (dense `all_token_ids`), 1,048,576 | 16 GiB host; the 4 GiB moves to the GPU | 3,840,642 -> 4,732,035 (+23.2%) |

With `ngram_gpu`, "consumed (weights + non-torch)" was 43.0 GiB vs 38.07 GiB at 128. Inside a 64 GiB container
limit, weight loading in the 1024 run reported `Available RAM: 0.60 GiB` (4.35 GiB at 128).

**Possible directions** (happy to go with whichever you prefer):

1. Bound the *default* by `max_model_len` in `_set_default_max_num_seqs_and_batched_tokens_args`, e.g.
   `min(default, max(1, 2**27 // max_model_len))`. That is 128 at 1M, 256 at 512K and 512 at 256K, with no change at
   <= 128K. An explicit `--max-num-seqs` is never changed. I have this as a ~7-line change with a config-level test
   and an `LLM`-level test. On nightly it gives exactly the `--max-num-seqs 128` numbers above at 1M, and +11.1% /
   +9.0% KV at 512K / 256K versus the 1024 default.
2. Exact-size pinning in `UvaBuffer`: saves only the rounding (4 of the 16 GiB), not the per-slot cost.
3. Stop sizing these per-request buffers by `max_model_len` in Model Runner V2 (larger change).

I did not find an existing issue on this. Adjacent: #59848 (PLE pinned table), #72043 (another persistent
per-request buffer, penalty counts).

### Report of performance regression

(leave empty)

### Misc discussion on performance

(leave empty)

### Your current environment (if you think it is necessary)

<details>
<summary>python collect_env.py (vllm/vllm-openai:nightly, f8d35134)</summary>

```text
PASTE results/raw/repro/repro-vllm-nightly-collect_env.txt HERE
```

</details>
