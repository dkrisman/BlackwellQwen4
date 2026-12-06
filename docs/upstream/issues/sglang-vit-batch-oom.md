<!-- Draft for sgl-project/sglang, template "1-bug-report" ([Bug]). Tick the checklist boxes yourself (all five
apply: duplicates searched 2026-12-06, reproduced on main via the dev image, env + minimal repro included).
Paste the repro script from docs/upstream/issues/sglang_vit_oom_repro.py where marked, and
results/raw/repro/gap-sgldev-check_env.txt into Environment. -->

**Title:** [Bug] Qwen3-VL family: concurrent large images are encoded in one ViT forward, which OOMs the scheduler and kills the server

### Describe the bug

`_batch_encode_per_image_misses` (`managers/mm_schedule.py`, from #24013) sends every uncached image of a prefill
step to the model in one call. For the Qwen3-VL family, `Qwen3VLForConditionalGeneration._get_visual_feature`
(`models/qwen3_vl.py`) then runs a single `self.visual(...)` over all of them, so ViT activation memory scales with
the total patch count of the step. When the memory left after the static pool and a long prefill fits one large image
but not two, a burst of concurrent image requests triggers a CUDA OOM in the scheduler. Every in-flight request gets
HTTP 500 and the server exits.

The same images sent one at a time work. The failing call held 2 images of 65,536 pre-merge patches each (4096x4096
at patch 16). I logged the item count of every `_get_visual_feature` call: before the crash there were only 1-image
calls, then a 2-image call, then the OOM. With `chunked_prefill_size=8192` / `max_prefill_tokens=16384`, a step
reaches two of these 16K-token images, so 4 concurrent requests are enough.

It needs tight headroom. With the default `--mem-fraction-static`, `available_gpu_mem` was 16.1 GB and nothing
failed; with `--mem-fraction-static 0.91` it was 5.2 GB and the burst failed every time. Qwen3.5 / Qwen3.8 models (and Qwen4
on the `qwen4` branch) subclass `Qwen3VLForConditionalGeneration` and go through this path. I first hit it on Qwen4-35B-A3B with DFlash at 1M context and
`mem_fraction_static=0.91` (4.9 GB headroom), and reduced it to the case below, which has no speculative decoding.

Reproduced on:
- main: `lmsysorg/sglang:dev`, sglang `0.0.0.dev1+gbba821131`. Main HEAD as of 2026-12-06 has no changes to
  `mm_schedule.py` or `qwen3_vl.py` since then.
- release 1.0.0: `lmsysorg/sglang:latest`, same failure, same 1.05 GiB allocation.

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.05 GiB. GPU 0 has a total capacity of 94.96 GiB of
which 1.06 GiB is free. Process 1 has 660.00 MiB memory in use. Including non-PyTorch memory, this process has
91.72 GiB memory in use. Of the allocated memory 89.51 GiB is allocated by PyTorch, with 1.50 GiB allocated in
private pools (e.g., CUDA Graphs), and 601.86 MiB is reserved by PyTorch but unallocated.
```

Traceback, sglang frames (dev image):

```
managers/scheduler.py:5971 run_batch
managers/tp_worker.py:738 forward_batch_generation
model_executor/model_runner.py:2352 _forward_raw
model_executor/runner/prefill_cuda_graph_runner.py:2761 execute
model_executor/runner/prefill_cuda_graph_runner.py:2618 _execute_body_capture
models/qwen3_vl.py:1638 forward
managers/mm_utils.py:824 general_mm_embed_routine
managers/mm_utils.py:716 prepare_mm_inputs
managers/mm_utils.py:461 embed_mm_inputs
managers/mm_schedule.py:817 get_embedding_and_mask
managers/mm_schedule.py:674 _get_chunked_prefill_embedding
managers/mm_schedule.py:461 _batch_encode_per_image_misses
models/qwen3_vl.py:1431 get_image_feature
models/qwen3_vl.py:1456 _get_visual_feature
models/qwen3_vl.py:988 forward
models/qwen3_vl.py:280 forward
models/qwen3_vl.py:173 forward
```

**Possible fix.** In `_get_visual_feature`, encode the items in groups of at most N pre-merge patches and
concatenate the outputs. ViT output rows are per item and in order, so this is exact. An item above N runs alone.
I have this as a small patch:
- `SGLANG_VIT_MAX_PATCHES = EnvInt(65536)` in `environ.py`, which is one image at 16,384 vision tokens; 0 restores
  the single call.
- 3 cases in `test_qwen3_vl_feature_materialization.py` (CPU).

With the patch, the repro below passes: all requests are answered and the server stays up. Greedy outputs with
logprobs matched the single call within boot-to-boot noise: 16/16 identical token sequences, max |Δlogprob| 0.0165
vs 0.0122 between two unpatched boots. Repeat-round latency was unchanged. Glad to open a PR if this direction works
for you. Open points:
- per-model in `qwen3_vl.py` vs generic in `_batch_encode_per_image_misses`;
- a fixed patch budget vs one derived from free memory;
- the patch skips the `use_data_parallel` path.

Unverified side note: before the crash, the same 16K-token image was encoded about every 10 s, once per 8K prefill
chunk, which looks related to #44129.

### Reproduction

Server (RTX PRO 6000 Blackwell 96 GB; also reproduced with the 1.0.0 image):

```
python3 -m sglang.launch_server --model-path Qwen/Qwen3.8-27B-FP8 --trust-remote-code \
  --context-length 262144 --mem-fraction-static 0.91
```

Client: the script below (stdlib + Pillow). It sends one ~214K-token text request, then one 4096x4096 image alone,
then four distinct 4096x4096 images at once, then repeats the image steps. Output on the dev image:

```
long text:   72.7s prompt=213983 '9000'
round 1 single:   29.3s prompt=16403 'ZEBRA 42'
round 1 parallel 0:   26.2s ERROR <HTTPError 500: 'Internal Server Error'>
round 1 parallel 1:   26.2s ERROR <HTTPError 500: 'Internal Server Error'>
round 1 parallel 2:   26.2s ERROR <HTTPError 500: 'Internal Server Error'>
round 1 parallel 3:   26.2s ERROR <HTTPError 500: 'Internal Server Error'>
round 2 single:    0.0s ERROR ConnectionResetError(104, 'Connection reset by peer')
...
server not responding: ConnectionResetError(104, 'Connection reset by peer')
```

<details>
<summary>sglang_vit_oom_repro.py</summary>

```python
PASTE docs/upstream/issues/sglang_vit_oom_repro.py HERE
```

</details>

### Environment

```
PASTE results/raw/repro/gap-sgldev-check_env.txt HERE
```
