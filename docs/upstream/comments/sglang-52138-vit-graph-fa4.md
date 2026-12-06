<!-- POSTED 2026-12-06: https://github.com/sgl-project/sglang/pull/52138#issuecomment-7460862179
Draft comment for sgl-project/sglang#52138 (open PR, "[Perf] multimodal: Token-bucketed ViT CUDA graphs for Qwen3-VL
and Qwen3.5", by ruiling-smartbear, head 5f2a0e3, 2026-11-21). Thread state read 2026-12-06: two author pings, no human
review. Adds SM120 data with fa4 (the PR gates to fa3): stock runner growth + video OOM, PR + fa4 fixes it, bit-identical.
Raw: results/raw/vgmem/, RESULTS.md "ViT CUDA graph memory on SM120". Paste below the line. -->

---

Data from an RTX PRO 6000 Blackwell (SM120) with `fa4`, in case it helps widen `SUPPORTED_ATTENTION_BACKENDS`.

**The main-branch runner fails the same way with fa4.** Qwen3-VL-4B-Instruct, `SGLANG_VIT_ENABLE_CUDA_GRAPH=1`, `--mm-attention-backend fa4`. The test sends 24 images of distinct sizes, then 4 repeats, then a 120 s 720p video. Each new size captures another graph, and the scheduler grows outside the static fraction: +6.0 GiB vs +1.0 GiB eager. That left 6.3 GiB free, and the video request then returned HTTP 500 with a CUDA OOM in the tokenizer process's GPU video resize (`qwen_vl_media_processing.py` `preprocess_video_sync`). The same video passes with the graph off.

**This PR with `SUPPORTED_ATTENTION_BACKENDS = ("fa3", "fa4")` fixes it on SM120.**
- The PR's `test_vit_bucketed_cuda_graph_runner.py`, with `VisionFlash4Attention` in place of `VisionFlash3Attention` and the skip changed to SM100/SM120: 6 passed. All 5 mixed layouts are bit-identical to eager (max abs diff 0.0).
- End to end, same image sequence in every arm:

| Qwen3-VL-4B, fa4 | scheduler GiB: boot / after 24 sizes | 120 s video | image answers identical to eager | median TTFT, images up to 1024x1024 |
|---|---|---|---|---|
| graph off (eager) | 79.6 / 80.6 | ok, 1.68 s | - | 0.070 s |
| graph on, main runner | 79.6 / 85.6 | HTTP 500 (OOM) | 22 / 29 | 0.075 s |
| graph on, this PR + fa4 | 79.7 / 80.9 | ok, 1.69 s | 29 / 29 | 0.065 s |
| graph on, main runner + #54445 | 79.6 / 85.6 | ok via CPU retry, 3.52 s | 23 / 29 | 0.075 s |

- The PR logged `Captured 12 ViT CUDA graphs for up to 4096 tokens (266 MiB)`. The scheduler stayed within 0.3 GiB of eager, and the video ran eagerly as expected (above the largest bucket).
- One cost to note: the first image took 9.3 s vs 5.4 s eager. Both pay first-use compiles, and the PR also captures all 12 buckets on that request. Later images were within 0.01 s of eager or faster.
- Requests used temperature 0.2. Eager and this PR gave identical text on all 29 images, and the main runner differed on 6-7.
- #54445 (CPU retry after a GPU video OOM) also gets the video through on the main runner, but at about twice the TTFT. The graph growth continues there: the scheduler gained another 2.8 GiB for the video's own graph and ended with 3.4 GiB free. So it complements this PR rather than replacing it.

Not tested: SM100 (fa4 uses a different kernel there), `triton_attn`, models other than Qwen3-VL-4B. I can share the scripts.

**Environment.**
- `lmsysorg/sglang:dev` at `bba82113` with this PR's files at `5f2a0e3` (plus the one-line backend change) mounted over it; default mem fraction, `--context-length 131072`
- torch 2.14.1+cu130, nvidia-cutlass-dsl 4.8.0, driver 580.196.11
- RTX PRO 6000 Blackwell Workstation (96 GB, power limit 450 W)

_AI-assisted (Claude Code). I checked the numbers against the raw logs._
