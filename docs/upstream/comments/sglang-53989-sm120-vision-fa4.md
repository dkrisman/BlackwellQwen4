<!-- POSTED 2026-12-06: https://github.com/sgl-project/sglang/pull/53989#issuecomment-7460323256
Draft comment for sgl-project/sglang#53989 (open PR, "[Perf] vision: Prefer SDPA over the fused kernel on consumer
Blackwell (SM120)", by Siziyou, 2026-11-30). Thread state read 2026-12-06: one author ping, only the claude[bot] fork
notice as review. The PR's premise is that fa4 is unavailable on SM120; on main it runs there through the fa4_sm120
bridge. This adds fa4 / triton_attn / sdpa data on SM120 across head dims and 3 models. Paste below the line. -->

---

Data from an RTX PRO 6000 Blackwell (SM120), which may help pick the SM120 default.

**fa4 does run on SM120 on current main.** `--mm-attention-backend fa4` calls `kernels/ops/attention/flash_attention_v4.py`. That goes through `flash_attn/cute/interface.py` to the `fa4_sm120` forward-host bridge (`FlashAttentionForwardSm120`). It compiles and gives correct results at every vision head dim I tried, so the #21595 note about FA4 CuTe compile failures on SM120 no longer applies. I compared all three backends on SM120.

**Kernel level.** These are the backend classes from `layers/attention/vision.py`, called the way `VisionAttention` calls them: 16 heads, bf16, non-causal varlen, `VisionSdpaAttention` with `flatten_batch=True` (the per-sequence maskless path). Median ms over 10 runs; every max abs error vs an fp32 reference is at most 0.013 (fa4 and sdpa at most 0.009).

| head dim | 1 image, 65,536 patches: fa4 / triton / sdpa | 258 segments of 64 tokens (window layers): fa4 / triton / sdpa |
|---|---|---|
| 64 | 68 / 121 / 63 | 0.10 / 0.17 / 2.81 |
| 72 | 85 / 311 / 92 | 0.14 / 0.87 / 2.85 |
| 80 | 79 / 148 / 90 | 0.16 / 0.22 / 2.85 |
| 88 | 95 / 315 / 99 | 0.17 / 0.93 / 2.88 |
| 96 | 103 / 151 / 92 | 0.15 / 0.22 / 2.95 |
| 112 | 107 / 158 / 128 | 0.19 / 0.23 / 2.95 |
| 128 | 135 / 165 / 125 | 0.21 / 0.23 / 2.94 |
| 256 | 287 / fails / 275 | 0.41 / fails / 3.28 |

- On one long sequence, sdpa and fa4 are within 20% of each other, and neither is faster at every head dim. Both beat triton, by 3.2-3.7x at head dims 72 and 88.
- With many short segments, sdpa's per-sequence loop is 8-28x slower than fa4 and 3-17x slower than triton. That input shape is what window-attention layers produce (Qwen2.5-VL, Muse Glimmer, ...), and so does video, where each temporal patch is its own sequence. End to end it was small on the models below (at most about 0.1 s), but it is a kernel-level regression against both other backends.
- The loop also reads `cu_seqlens` back to the host on every layer.
- triton_attn fails outright at head dim 256 on SM120: `OutOfResources(163840, 101376, 'shared memory')`.

**End to end** (stock `lmsysorg/sglang:dev`, default mem fraction, only `--mm-attention-backend` changed). Each timed image was new to the server, after a warmup. Median TTFT of 3 sequential images, and wall time for 4 concurrent:

| model (ViT head dim) | 4096x4096: triton / fa4 / sdpa | 4 x 4096x4096 concurrent: triton / fa4 / sdpa |
|---|---|---|
| Qwen3-VL-4B-Instruct (64) | 7.51 / 4.88 / 4.67 s | 40.0 / 24.3 / 23.1 s |
| Qwen3.8-27B-FP8 (72) | 29.29 / 10.62 / 11.19 s | 116.8 / 41.6 / 44.1 s |
| Muse-Glimmer-30B-NVFP4 (96, full + window layers) | 1.35 / 1.29 / 1.32 s | 5.33 / 5.09 / 5.24 s |

Muse downsizes a 4096x4096 image to about 4K tokens, so attention is a small share of its time. Qwen3.8-27B with a 120 s video (12K prompt tokens): 3.11 / 2.98 / 3.09 s TTFT, which is mostly decode and preprocessing.

Answers matched across all three backends: known text in the images, video frame order and scene count. `SGLANG_VIT_ENABLE_CUDA_GRAPH=1` with fa4 also works on SM120 (Qwen3-VL-4B, same answers), so fa4 would not need this PR's graph special case.

**Suggestion.** Make fa4 the SM120 default (`major in (10, 12)`) instead of sdpa:
- It is within about 5% of sdpa end to end on single images: faster at head dim 72, slower at 64.
- It avoids sdpa's many-segment slowdown above.
- It does not need the per-layer `cu_seqlens` host read.
- It works with the ViT CUDA graph without a special case.
- It is the same backend SM100 already uses.

The SDPA multi-image fallback in this PR would then not be needed for SM120. I only tested SM120 (12.0); SM121 (GB10) shares major 12 but I have no data for it. I can share the kernel A/B script, or open a separate PR if you'd rather keep this one as is.

**Environment.**
- `lmsysorg/sglang:dev` at `bba82113` (`vision.py` is identical to main HEAD)
- torch 2.14.1+cu130, nvidia-cutlass-dsl 4.8.0, driver 580.196.11
- RTX PRO 6000 Blackwell Workstation (96 GB, power limit 450 W)

_AI-assisted (Claude Code). I checked the numbers against the raw logs._
