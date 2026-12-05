# Facts packet: vLLM auto `max_num_seqs=1024` at `max_model_len=1048576` (2026-12-05)

Facts only, for the submitter. Not issue text. Measured on the public nightly image with none of our patches or
file mounts (`bench/repro-upstream/compose.vllm-nightly.yaml`, summaries `results/raw/repro/repro-vllm-nightly-*`).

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

Attribution method (earlier, on the `:qwen4` image, same code paths): an `LD_PRELOAD` shim that logged every
`cudaHostAlloc` / `cudaHostRegister` size with a Python stack; the 4 GiB and 16 GiB allocations traced to the two
`StagedWriteTensor` constructors above. Not repeated on nightly; the nightly mapping sizes match exactly.

## Throughput impact of 128 (earlier data, `:qwen4` image, NVFP4 KV, same model)

Caveat: the 128 arm here also had our THP PLE change (host-memory only, #59848-equivalent), so it is not a single
variable. Decode and prefill are GPU-side and unaffected by the PLE change.

| | stock (1024 slots) | 128 slots + THP PLE |
|---|---|---|
| GPU KV pool | 50.74 GiB, 6.32M tok | 55.07 GiB, 7.33M tok (+16%) |
| decode tok/s code / math / story | 264 / 258 / 168 | 264 / 258 / 168 |
| 1M prompt (TTFT) | 55.7 s | 52.5 s |
| conc 1 / 4 / 8 / 16 aggregate tok/s | 170 / 468 / 696 / 1131 | 159 / 462 / 719 / 1115 (within noise) |
| non-reclaimable host (anon + shmem) | 57.0 GiB | 26.5 GiB |

- At 1M per request the KV pool holds ~4-7 concurrent full-length requests, so 1024 slots are not usable at this
  `max_model_len` on this GPU; on that image decode CUDA graphs stopped at 128 requests (nightly captures up to 1024
  in the auto arm, 512 at 128).
- With DFlash speculative decoding on the same image (same two changes, plus our DFlash patch, so context only):
  KV pool 39.71 GiB / 4.42M -> 53.8 GiB / 7.26M tokens, decode 330/365/155 -> 330/364/155, 1M prompt 49.9 -> 50.0 s.

## Not measured

- Other GPU sizes (the 160 GiB branch), non-MRoPE models (no `prefill_positions`), `max_model_len` values between
  128K and 1M, and TTFT/throughput on nightly for the two arms (only boot, KV size and a 1 + 4 image burst).
- Whether `use_dense_all_token_ids` can be turned on without side effects (it moves `all_token_ids` to GPU).
