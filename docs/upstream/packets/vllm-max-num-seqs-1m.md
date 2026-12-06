# Facts packet: vLLM auto `max_num_seqs=1024` at `max_model_len=1048576` (2026-12-05)

Facts only, for the submitter. Not issue text. Measured on the public nightly image with none of our patches or
file mounts (`bench/repro-upstream/compose.vllm-nightly.yaml`, `compose.gaps.yaml`; scripts `run4.sh`, `gaps.sh`;
summaries `results/raw/repro/{repro-vllm-nightly,gap-vllm}-*`).

## Target and policy

- Repo vllm-project/vllm, main. The default lives in core engine args, so: issue with data first, PR only after a
  maintainer picks an approach.
- AI policy: "Pure agent PRs are not allowed"; the human submitter must understand, defend and test every line; AI
  use disclosed, `Co-authored-by:` for the tool; DCO sign-off; pytest summary in the PR body.
- Duplicate search (2026-12-05): no issue on the 1024 default x long `max_model_len`, UVA buffer size, or pinned host
  memory per sequence slot. Related open PRs (different cause, same symptom class): #59848 (PLE pinned table rounds
  to a 32 GiB block; nightly still does this, visible below), #72026 (NVFP4 KV on SM120; why these runs use fp8 KV).

## Environment

| | |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 96 GB (94.96 GiB usable), SM120, driver 580.196.11, CUDA 13.0 |
| image | `vllm/vllm-openai:nightly` pulled 2026-12-05 (created 2026-12-05T06:24Z), `v0.35.0rc1.dev290+gf8d351340` (commit f8d35134), Python 3.14, Rust frontend |
| model | Qwen/Qwen4-35B-A3B-FP8 @4d35041f; MTP from the checkpoint |
| container | memory cap 64 GiB (cgroup), host 124 GiB RAM |

Non-default args (both arms): `max_model_len=1048576`, `kv_cache_dtype='fp8'`, `enable_prefix_caching=True`,
`speculative_config={'method': 'mtp', 'num_speculative_tokens': 3, 'index_share_for_mtp_iteration': True}`,
`tool_call_parser='qwen4'` + reasoning parser, `enable_auto_tool_choice`, `trust_remote_code`, flashinfer autotune
off. `gpu_memory_utilization` left at the default (the log reports "Desired GPU memory utilization is (1.0, 94.96
GiB)", extensible KV cache). The only difference between arms: `--max-num-seqs 128`.

## Results (same boot sequence, same image, back to back)

| | auto (1024) | `--max-num-seqs 128` | delta |
|---|---|---|---|
| `max_cudagraph_capture_size` | 1024 | 512 | |
| decode CUDA graphs captured (FULL) | 64 | 29 | |
| consumed (weights + non-torch) | 40.07 GiB | 38.72 GiB | -1.35 |
| peak activation | 4.18 GiB | 1.21 GiB | -2.97 |
| CUDA graph memory | 2.72 GiB | 2.17 GiB | -0.55 |
| "Available KV cache memory" | 50.72 GiB | 55.03 GiB | +4.31 |
| KV cache after warmup (extensible) | 1807 blocks, 42.54 GiB | 2086 blocks, 49.11 GiB | +6.57 |
| GPU KV cache size | 3,737,232 tokens (3.56x of 1M) | 4,314,259 tokens (4.11x) | +15.4% |
| pinned host mappings (`/dev/zero (deleted)`, EngineCore) | 16.00 + 32.00 + 4.00 GiB | 2.00 + 32.00 GiB | -18 GiB |
| cgroup shmem | 52.02 GiB | 34.52 GiB | -17.5 |
| 1 + 4 parallel 4096x4096 images after boot | pass (wall 21.5 s) | pass | |

Log lines (stock arm):

```
[gpu_worker.py:889] Available KV cache memory: 50.72 GiB
[model_runner.py:1253] Graph capturing finished in 14 secs, took 2.72 GiB
[gpu_worker.py:1260] ... Actual usage is 40.07 GiB for consumed memory (weights + non-torch), 4.18 GiB for peak
  activation, and 2.72 GiB for CUDAGraph memory.
[extensible_kv_cache.py:690] Memory after warmup: 49.8 GiB free, 0.05 GiB committed to the KV cache, 4.18 GiB kept for
  transient activations (4.18 GiB allocated at peak, 1.85 GiB of torch reservation growth); 1807 KV cache blocks
  (42.54 GiB) fit within the requested 94.96 GiB. Torch may reserve up to 48.69 GiB.
[kv_cache_utils.py:1218] GPU KV cache size: 3,737,232 tokens, Maximum concurrency for 1,048,576 tokens per request: 3.56x
```

`--max-num-seqs 128` arm:

```
[gpu_worker.py:889] Available KV cache memory: 55.03 GiB
[model_runner.py:1253] Graph capturing finished in 13 secs, took 2.17 GiB
[gpu_worker.py:1260] ... Actual usage is 38.72 GiB for consumed memory (weights + non-torch), 1.21 GiB for peak
  activation, and 2.17 GiB for CUDAGraph memory.
[extensible_kv_cache.py:690] Memory after warmup: 51.77 GiB free, 0.05 GiB committed to the KV cache, 1.71 GiB kept for
  transient activations (1.21 GiB allocated at peak, 1.71 GiB of torch reservation growth); 2086 KV cache blocks
  (49.11 GiB) fit within the requested 94.96 GiB. Torch may reserve up to 42.17 GiB.
[kv_cache_utils.py:1218] GPU KV cache size: 4,314,259 tokens, Maximum concurrency for 1,048,576 tokens per request: 4.11x
```

Host memory, from `/proc/PID/smaps` of `VLLM::EngineCore` plus `memory.stat` of the container cgroup
(`*.hostmem`): stock `size 16.00 / 32.00 / 4.00 GiB /dev/zero (deleted)`, all resident; seqs128 `2.00 / 32.00 GiB`.
During weight load in the stock arm vLLM logged `Available RAM: 0.60 GiB` (seqs128: 4.35 GiB) inside the 64 GiB cap.

## Code (nightly f8d35134)

- `vllm/engine/arg_utils.py:3057-3103`: default `max_num_seqs` by device memory and usage context; for
  `UsageContext.OPENAI_API_SERVER` the `>= 160 GiB` branch (3057) and the `>= 70 GiB` branch (3068) both give 1024
  (lines 3065, 3079, 3099). `max_model_len` does not enter the choice.
- `vllm/v1/worker/gpu/states.py:37`: `self.all_token_ids = StagedWriteTensor(...)`, shape
  `max_num_reqs x max_model_len` int32, `uva_instead_of_gpu=not use_dense_all_token_ids` (:41), so it lives in
  pinned host memory: 1024 x 1,048,576 x 4 B = **4 GiB** (128 slots: 0.5 GiB).
- `vllm/v1/worker/gpu/mm/rope.py:46`: `self.prefill_positions = StagedWriteTensor(...)` (M-RoPE, 3 position rows):
  1024 x 3 x 1,048,576 x 4 B = 12 GiB, seen as a **16 GiB** mapping (rounded up). At 128: 1.5 GiB -> the 2 GiB mapping.
- The remaining 32 GiB mapping is the PLE pinned table (unchanged between arms; #59848).
- `vllm/v1/worker/gpu/mm/rope.py:150`: `RopeState` (and `prefill_positions`) exists only if
  `model_config.uses_mrope`.
- `vllm/v1/worker/gpu/model_runner.py:306-309`: `use_dense_all_token_ids` is true when the speculator config sets
  `prefer_dense_token_history`, which `spec_decode/ngram/config.py:16` (`ngram_gpu`) and `spec_decode/suffix/config.py:19`
  do. Then `all_token_ids` is a GPU tensor of the same size (comment at `states.py:32-36`: "can be extremely large
  (e.g., several GBs)").
- Device tiers in the same function (`arg_utils.py:3057-3092`): >= 160 GiB -> 1024; >= 70 GiB and not A100 and not
  GB10 -> 1024; else 256. So 80 GB H100, 96 GB RTX PRO 6000, 141 GB H200 and 180+ GB B200/B300 all get 1024.

Attribution method (earlier, on the `:qwen4` image, same code paths): an `LD_PRELOAD` shim that logged every
`cudaHostAlloc` / `cudaHostRegister` size with a Python stack; the 4 GiB and 16 GiB allocations traced to the two
`StagedWriteTensor` constructors above. Not repeated on nightly; the nightly mapping sizes match exactly.

## Throughput on nightly (fp8 KV, single variable)

`bench/qwen4bench.py --phases decode,depth,conc --depths 8,128,512,1000 --reps 1`, same image and args, back to back
(`gap-vllm-bench-{auto,seqs128}.{txt,jsonl}`). Boot numbers identical to the table above.

| | auto (1024) | 128 |
|---|---|---|
| decode tok/s story / code / math, thinking off | 175.1 / 256.0 / 255.7 | 175.5 / 255.8 / 256.1 |
| decode tok/s story / code / math, thinking on | 187.1 / 196.5 / 261.1 | 187.7 / 196.2 / 259.8 |
| prefill tok/s 8K / 128K / 512K / 1M | 19,495 / 26,094 / 22,753 / 19,383 | 18,804 / 25,792 / 22,462 / 19,263 |
| 1M prompt TTFT (1,019,353 tokens) | 52.6 s | 52.9 s |
| 128K cache hit TTFT | 0.1 s | 0.1 s |
| conc 1 / 4 / 8 / 16 aggregate tok/s | 161 / 441 / 706 / 1134 | 162 / 466 / 722 / 1100 |

Single reps, no repeats on nightly, so noise is not quantified. Differences run both ways (largest: conc 4 +5.7%
and conc 16 -3.0% for 128); no arm wins consistently.

## max_model_len scaling (Qwen4, fp8 KV, boot only)

| max_model_len | arm | pinned mappings >= 1 GiB (besides the 32 GiB PLE) | peak activation | KV tokens |
|---|---|---|---|---|
| 262,144 | auto | 4 + 1 GiB | 3.41 GiB | 3,407,872 |
| 262,144 | 128 | none | 1.21 GiB | 3,802,883 (+11.6%) |
| 524,288 | auto | 8 + 2 GiB | 3.41 GiB | 3,719,291 |
| 524,288 | 128 | 1 GiB | 1.21 GiB | 4,154,883 (+11.7%) |
| 1,048,576 | auto | 16 + 4 GiB | 4.18 GiB | 3,737,232 |
| 1,048,576 | 128 | 2 GiB | 1.21 GiB | 4,314,259 (+15.4%) |

cgroup shmem auto -> 128: 37.0 -> 32.7 GiB (256K), 42.0 -> 33.3 GiB (512K), 52.0 -> 34.5 GiB (1M). The host
buffers follow `slots x max_model_len` exactly (`prefill_positions` 3 x 4 B, rounded up to a power of two; `all_token_ids`
4 B). The ~2.2 GiB peak-activation difference is there at every length. `hostmem.sh` lists only mappings >= 1 GiB,
so the smaller 128-slot buffers do not show.

## Non-M-RoPE model (nvidia/Gemma-4-31B-IT-NVFP4 @4135a98a, 262,144, boot only)

Args: `--max-model-len 262144 --enable-prefix-caching --disable-flashinfer-autotune` (+ `--max-num-seqs 128`).

| | auto (1024) | 128 |
|---|---|---|
| `max_cudagraph_capture_size` | 512 | 256 |
| consumed (weights + non-torch) | 32.67 GiB | 31.73 GiB |
| peak activation | 3.68 GiB | 1.57 GiB |
| CUDA graph memory | 0.83 GiB | 0.52 GiB |
| "Available KV cache memory" | 58.61 GiB | 61.65 GiB |
| GPU KV cache size | 826,448 tokens (3.15x of 256K) | 898,647 tokens (3.43x) (+8.7%) |
| pinned mappings >= 1 GiB | 1 GiB (`all_token_ids`, 1024 x 262,144 x 4 B) | none |
| cgroup shmem | 1.02 GiB | 0.15 GiB |

No `prefill_positions` mapping (no M-RoPE) and no PLE table on this model, so the host cost is only `all_token_ids`;
the GPU-side activation and graph savings remain.

## Dense `all_token_ids` (Qwen4 + `ngram_gpu`, 1M, fp8 KV, boot only)

Args: `--max-model-len 1048576 --kv-cache-dtype fp8 --enable-prefix-caching --disable-flashinfer-autotune
--speculative-config {"method":"ngram_gpu","num_speculative_tokens":3,"prompt_lookup_max":4,"prompt_lookup_min":2}`.

| | auto (1024) | 128 |
|---|---|---|
| consumed (weights + non-torch) | 43.0 GiB | 38.07 GiB (-4.93) |
| peak activation | 4.18 GiB | 1.24 GiB |
| "Available KV cache memory" | 47.78 GiB | 55.65 GiB (+7.87) |
| GPU KV cache size | 3,840,642 tokens | 4,732,035 tokens (+23.2%) |
| pinned mappings >= 1 GiB (besides PLE) | 16 GiB (no 4 GiB block) | 2 GiB |

The 4 GiB `all_token_ids` block leaves host memory and shows up as GPU memory instead (non-torch consumed +4.93 GiB vs
the 128 arm; with MTP the gap was 1.35 GiB). With this speculator the 1024 default costs 7.87 GiB of KV budget at 1M.

## Earlier data (`:qwen4` image, NVFP4 KV, 128 arm also had our THP PLE change)

| | stock (1024 slots) | 128 slots + THP PLE |
|---|---|---|
| GPU KV pool | 50.74 GiB, 6.32M tok | 55.07 GiB, 7.33M tok (+16%) |
| decode tok/s code / math / story | 264 / 258 / 168 | 264 / 258 / 168 |
| 1M prompt (TTFT) | 55.7 s | 52.5 s |
| conc 1 / 4 / 8 / 16 aggregate tok/s | 170 / 468 / 696 / 1131 | 159 / 462 / 719 / 1115 |

At 1M per request the KV pool holds ~4-7 concurrent full-length requests, so 1024 slots are not usable at this
`max_model_len` on this GPU. With DFlash on the same image (plus our DFlash patch, context only): KV pool 4.42M ->
7.26M tokens, decode and 1M TTFT unchanged.

## Draft fix (option A; for after a maintainer picks an approach)

Not for filing with the issue: the plan stays issue first. Kept ready in case option A (default heuristic) is chosen.

Root cause: per-request state is allocated `max_model_len` wide for every sequence slot (`all_token_ids`, and
`prefill_positions` with M-RoPE), while the default slot count depends only on device memory and usage context.

`patches/vllm-max-num-seqs/vllm-max-num-seqs-main.patch` (against main `9ce1215`, 2026-12-06; one file, not on
AGENTS.md's core list): the existing clamp on the *default* in `_set_default_max_num_seqs_and_batched_tokens_args`,
`min(max_num_seqs, max_num_batched_tokens)`, also takes `max(1, 2**27 // max_model_len)`. An explicit `--max-num-seqs`
is never changed. 2**27 slot-tokens = 16 B x 2**27 = 2 GiB for `all_token_ids` (4 B) + M-RoPE positions (12 B) before
pinned rounding. Defaults by `max_model_len`: 1M -> 128, 512K -> 256, 256K -> 512, <= 128K unchanged (bound >= 1024).
Throughput mode doubles the default before the clamp, so it is capped the same way. Docs do not state the 1024 default;
no docs change.

`get_batch_defaults` and `_set_default_max_num_seqs_and_batched_tokens_args` are identical in nightly `f8d35134` and
main `9ce1215`, so the nightly image tests the main patch (`arg_utils.py` = nightly file + the same hunk).

### Boot on nightly with the fix (fp8 KV, auto `max_num_seqs`, `gap-vllm-fix-*`, 2026-12-05)

| `max_model_len` | default slots (fix) | GPU KV tokens: auto 1024 / fix / explicit 128 | pinned `/dev/zero` mappings GiB: auto / fix / 128 |
|---|---|---|---|
| 1,048,576 | 128 | 3,737,232 / **4,314,259** (+15.4%) / 4,314,259 | 4 + 16 + 32 / 2 + 32 / 2 + 32 |
| 524,288 | 256 | 3,719,291 / **4,131,231** (+11.1%) / 4,154,883 | 2 + 8 + 32 / 2 + 32 / 1 + 32 |
| 262,144 | 512 | 3,407,872 / **3,713,108** (+9.0%) / 3,802,883 | 1 + 4 + 32 / 2 + 32 / 32 |

At 1M the fix gives the explicit-128 config exactly (same KV tokens, same mappings). The 32 GiB mapping is the PLE
table (#59848). Auto and 128 columns: earlier runs on the same image and args (sections above). Throughput at 128 vs
1024 was measured above (equal at conc <= 16); not re-run with the fix.

### Unit test

`vllm-max-num-seqs-test.patch`: two tests in the existing `tests/engine/test_arg_utils.py`, next to the other
batch-defaults test. Config level (parametrized), through the real `EngineArgs(...).create_engine_config(UsageContext.OPENAI_API_SERVER)`
(`facebook/opt-125m`, config only, `hf_overrides` raises `max_position_embeddings`). CI: the Engine Core step
(`.buildkite/test_areas/engine.yaml`, `pytest tests/engine`, deps include `vllm/engine/`, H200 MIG 18 GB = small tier).

| `max_model_len`, `max_num_seqs` | expects | guards |
|---|---|---|
| 2**21, unset | 64 | the bound (below every tier default, so hardware-independent) |
| 2**21, 512 | 512 | explicit value untouched |
| 2048, unset | tier default from `get_batch_defaults` | bound does not replace short-context defaults |

Engine level, `test_llm_default_max_num_seqs_bounded_at_long_max_model_len` (tests/AGENTS.md asks for an `LLM` or
`RemoteOpenAIServer` regression test for user-visible behavior): `vllm_runner` with `Qwen/Qwen2.5-0.5B-Instruct`
(in `tests/models/registry.py`), `load_format="dummy"` (weights not involved), `max_model_len` 2**20 with
`hf_overrides` for `max_position_embeddings`, fp8 KV (about 6 GiB for one 1M request), chunked prefill on (the runner
defaults it off, which would profile a 1M-token batch), eager. Asserts the engine's
`scheduler_config.max_num_seqs == 128` and that one greedy request completes. It covers the `LLM` entry point
(`UsageContext.LLM_CLASS`, defaults 256/1024); the config-level cases use the API-server context.

Run in the nightly image (`test/run-test.sh`, `test/mutations.sh`):

- Stock: case 1 fails, `assert 1024 == 64` (this GPU is on the 1024 tier); cases 2 and 3 pass.
- Engine level (`test/run-llm-test.sh`, main `tests/` tree mounted for `conftest.py`, `tblib` pip-installed in the
  container): stock fails `assert 1024 == 128`; patched passes; about 30 s for all four tests. With
  `gpu_memory_utilization=0.19` (about 18 GB, the CI slice size; scratch copy only) it still passes.
- Break only the engine-level test catches: bound applied to `OPENAI_API_SERVER` engines only -> engine test fails
  (`assert 1024 == 128`), the 3 config-level cases pass.
- Patched: 3/3 config-level cases. Whole file (single-file mount, no `conftest.py`): stock 123 passed + case 1 failed; patched 124 passed. Both: 1 error in
  `test_ir_op_priority_deprecation_warning` (needs the `caplog_vllm` fixture from `tests/conftest.py`, not mounted);
  that single-file run predates the engine-level test, which also needs `conftest.py` (`vllm_runner`).
- Deliberate breaks, each fails one case: bound replaces the default (case 3); bound also applied to an explicit
  value (case 2); 2**26 instead of 2**27 (case 1).
- Lint at the repo's pinned versions: ruff 0.17.2 check + format, typos 1.51.1 -> clean (with `vllm/utils` present;
  a sparse checkout without it makes ruff misclassify an import, unrelated). mypy not run.
- Not run: the whole `tests/` suite or a real CI shard; the AMD mirror of the step (fp8 KV there untested).

Open questions a maintainer will likely raise: the budget value (2**27 is the measured 1M config; no data between 128
and 1024 at 1M); whether to log at info when the bound lowers the default; whether the bound belongs on
`SchedulerConfig` as a named constant; options B/C (exact-size `UvaBuffer` pinning; narrower per-request buffers).

## Not measured

- GPUs other than the 96 GB RTX PRO 6000 (tiers are from code above).
- Suffix decoding (same dense path as `ngram_gpu` per code).
- Throughput with more than 16 concurrent streams (where 1024 slots could matter at short contexts).
