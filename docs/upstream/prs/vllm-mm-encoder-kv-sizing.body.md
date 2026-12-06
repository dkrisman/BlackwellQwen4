## Purpose

With the extensible KV cache, a single max-size image can OOM the engine in the vision encoder. This happens when the language model's own transient is small. On one RTX PRO 6000 Blackwell (96 GB), `Qwen/Qwen4-35B-A3B-FP8` at `--max-model-len 1048576 --max-num-seqs 128` dies on the first 4096x4096 image of a freshly started server. This happens with fp8 and nvfp4 KV alike.

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 538.00 MiB. ... 44.17 GiB allowed; ...
  vllm/v1/worker/gpu/mm/encoder_runner.py, in execute_mm_encoder
  vllm/model_executor/models/qwen3_vl.py, in forward  (vision MLP GELU: 65536 patches x 4304 x bf16 = 538 MiB)
```

**Root cause.** Two things set the extensible KV cache's torch cap (`measure_kv_cache_blocks`): the profiling run's activation peak, and the transient each sizing step measures (`run_kv_cache_sizing_warmup` / `_measure_sizing_step`). Neither one covers the encoder:

- The sizing steps are text only. They never run the encoder, so they never see its allocated peak or the reservation growth it causes.
- The profiling run does run the encoder, but `memory_profiling` reports `peak - allocated` at the *end* of `profile_run`. About 0.5 GiB of persistent buffers get allocated after the encoder pass (during the text dummy run), so they raise the baseline after the peak. I logged the encoder transient (peak minus allocated before the call) around every `execute_mm_encoder` call. It was 1.70 GiB in the profiling run and on every serving call, but the profile reports 1.21 GiB.

So the cap leaves room for 1.81 GiB of transient (the larger of the 1.21 GiB profiled peak and the 1.81 GiB reservation growth of the text steps). The encoder needs 1.70 GiB allocated plus its fragmentation. With the default `max_num_seqs` (1024 on this GPU), the 1M-wide per-request buffers raise the profiled peak to 4.18 GiB, which hides the problem. At 128 slots nothing covers the gap.

**Fix.** Add one sizing step that runs the profiling run's dummy encoder batches inside `_measure_sizing_step`, the same way the other sizing steps measure their transients. To reuse the profile's batches, `EncoderRunner.execute_dummy_mm_encoder` is split out of `profile_encoder_cache` with no change in behavior. `model_runner.py` is untouched.

**Not a duplicate.** The closest work:
- #67353 (merged) makes the profiling run encode as many items as the scheduler can co-schedule. That raises the profiled encoder work, but it still depends on the profile peak reaching the cap, which is the part that is lost here.
- #70933 (open) adds an MLA chunked-context sizing step to the same function. That's a different transient; the two would at most conflict textually.
- #70789 (open) changes how the cap relates to `gpu_memory_utilization`. It doesn't change what is measured.

Related: #72161 proposes lowering the default `max_num_seqs` at long `max_model_len`. That would expose this OOM to default configs, so this fix should land first or together with it.

## Test Plan

- Reproduce on the stock nightly, then mount the two changed files into the same image: server start, then one 4096x4096 image + four in parallel, a 1M-token prompt with a needle check, then the images again.
- Unit tests (run in the same nightly image with the changed files mounted; `tblib` installed for the conftest):
  - `pytest tests/v1/worker/test_gpu_warmup_blocks.py tests/v1/worker/test_extensible_kv_cache.py::test_sizing_warmup_measures_the_mm_encoder tests/v1/worker/test_extensible_kv_cache.py::test_sizing_step_measures_torch_reserve_growth`
  - `pytest tests/v1/worker/test_encoder_runner.py tests/models/multimodal/processing/test_minicpmv.py` (covers `profile_encoder_cache` after the split)
  - The new test against the unpatched `warmup.py`.

## Test Result

Nightly `c0e35334b`, one RTX PRO 6000 Blackwell Workstation (SM120, 96 GB), `Qwen/Qwen4-35B-A3B-FP8`, `--max-model-len 1048576 --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8`, MTP 3, default `gpu_memory_utilization`:

| | stock, `--max-num-seqs 128` | this PR, `--max-num-seqs 128` | stock, default slots | this PR, default slots |
|---|---|---|---|---|
| kept for transients (allocated peak / reservation growth) | 1.81 GiB (1.21 / 1.81) | 2.93 GiB (1.88 / 2.93) | 4.18 GiB (4.18 / 1.72) | 4.18 GiB (4.18 / 2.93) |
| torch may reserve up to | 44.17 GiB | 45.70 GiB | 50.58 GiB | 50.58 GiB |
| KV cache | 7,024,853 tokens | 6,796,550 (-3.2%) | 6,061,132 | 6,061,132 (unchanged) |
| first 4096x4096 image | **OOM, engine dead** | correct | correct | correct |
| 2 x (1 + 4 parallel 4096x4096) + 1M prompt with needle | - | 10/10 correct, needle found, engine healthy | 10/10 correct (after a 1M prompt), needle found | 10/10 correct, needle found |
| engine init (profile + KV + warmup) | 120.4 s | 124.8 s | 117.8 s | 126.2 s |

The same OOM happens with `--kv-cache-dtype fp8` at 128 slots (4.15M-token pool, same 538 MiB allocation). Before this fix, lowering `--gpu-memory-utilization` to 0.95 avoided it at 6,798,570 tokens, which matches what the fix now sizes automatically. When the existing reserve already covers the encoder (default slots here), the KV cache doesn't change.

Unit tests:

```
65 passed in 20.91s                    # warmup blocks + the two sizing tests
92 passed, 4 warnings in 131.47s       # encoder runner + MiniCPM-V profile tests
2 failed in 1.14s                      # new test against the unpatched warmup.py
```

`pre-commit run` passes on the changed files (ruff, mypy, typos, dead-code check).

No model output changes: this only affects how the KV cache and the torch cap are sized at startup. Function-calling checks (4/4) and the 1M needle pass on both patched arms.

Open points:
- With encoder CUDA graphs (`cudagraph_mm_encoder`), this step measures the eager encoder (graphs are captured later), so it may reserve more than graph-served batches need.
- Tested on one model family (Qwen3-VL vision tower) and TP=1.

---

AI assistance (Claude Code) was used for the root-cause analysis, the patch, the tests and this description. I reviewed every changed line and ran the tests and the end-to-end reproduction above myself.
