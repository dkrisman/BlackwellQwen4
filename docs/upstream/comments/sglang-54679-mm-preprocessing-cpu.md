<!-- Draft comment for sgl-project/sglang#54679 (open PR, "Allow CPU image preprocessing to preserve serving GPU
memory", --mm-preprocessing-device). Thread state read 2026-12-06: only a mintlify bot comment, no review. This adds
video data from a Qwen3-VL-family model at a high mem fraction, supporting the PR's motivation. We did not test the
PR branch: we forced video_preprocessing_device="cpu" on the processor mixin locally. Paste below the line. -->

---

Supporting data for the video side of this, from a Qwen3-VL-family model at a high `--mem-fraction-static`. I forced `video_preprocessing_device = "cpu"` on `MultimodalProcessorMixin` locally to get the CPU numbers; I did not test this branch.

**Setup.** `lmsysorg/sglang:qwen4` (branch `qwen4` @ b69214f3), `Qwen/Qwen4-35B-A3B-FP8` with DFlash, `--mem-fraction-static 0.91`, one RTX PRO 6000 Blackwell 96 GB. About 4.9 GB is free after boot (that is our 1M-context setting; the cookbook uses 0.85). For the A/B the KV pool was capped at 4M tokens, leaving 20.2 GB free.

| clip | CPU decode: cold / repeat TTFT, CPU s | GPU decode (default): cold / repeat TTFT, CPU s | GPU path: VRAM in the tokenizer process |
|---|---|---|---|
| 120 s 720p | 3.24 / 2.26 s, 19 | 1.63 / 0.62 s, 2 | 10.4-14.0 GB |
| 30 s 1080p (Big Buck Bunny) | 2.77 / 2.28 s, 17 | 1.94 / 0.68 s, 2 | 10.7-12.0 GB |
| 5 min 1080p, high entropy | 11.7 / 7.2 s, 76-100 | OOM: asks 13.9 GiB, 11.8 free | - |
| 4 x 2 min 1080p at once | 16.2 s wall, 151 | OOM: 5.6 GiB each | - |

**What happens on the GPU path:**
- Every sampled frame is decoded at full resolution.
- The resize then casts the whole clip to float32: 600 x 1080p frames = 13.9 GiB, in the tokenizer process, outside the mem fraction.
- The PyTorch cache keeps about 13.6 GB there afterwards.

At the uncapped 0.91 budget, a single 120 s 720p clip took 4.1 GB in the tokenizer, then OOMed. The next image encode OOMed the scheduler and the server exited.

With video on CPU, every case passed, including 4 distinct 4096x4096 images plus a 600 s video sent together. The cost is about 1.6 s and 17 CPU-seconds per short clip.

So `cpu` is the only safe setting for video at this budget. Since `auto` keeps the current GPU default, users at a high mem fraction still need to know to pass `cpu`. Several models on main already pin video to CPU (`glm4v`, `kimi_k3`, `minimax_m3_vl`, ...), so a CPU default for Qwen-VL video might be worth a follow-up.

_AI-assisted (Claude Code). I checked the numbers against the raw logs._
