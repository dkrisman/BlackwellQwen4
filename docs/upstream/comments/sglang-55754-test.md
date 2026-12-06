<!-- POSTED 2026-12-06: https://github.com/sgl-project/sglang/pull/55754#issuecomment-7462509499
Draft comment for sgl-project/sglang#55754 (Kylinny, "[Fix] qwen3_vl: Bound pre-merge patches per ViT forward to
avoid scheduler OOM", head 5f265d91, fixes our #55738). Thread read 2026-12-06: no human review, claude[bot] fork notice.
run28 data: PR default passes our repro, cap 0 reproduces the stock OOM; timings equal to our own patch (run13).
Raw: results/raw/run28/. Paste below the line. -->

---

Thanks for picking this up. I ran the PR against the #55738 repro, and it fixes it.

Setup: `lmsysorg/sglang:dev` at `bba82113` with this PR's `qwen3_vl.py` (head `5f265d91`) mounted over it. The `environ.py` hunk doesn't apply on that commit because the surrounding context differs, so I added the one `SGLANG_VIT_MAX_PATCHES = EnvInt(65536)` line by hand. Qwen3.8-27B-FP8, only `--context-length 262144 --mem-fraction-static 0.91`, RTX PRO 6000 Blackwell (96 GB). The sequence is the one from the issue: a ~200K-token text prompt, then two rounds of one 4096x4096 image followed by 4 parallel 4096x4096 images (16,403 prompt tokens each).

| | round 1: single / 4 parallel | round 2: single / 4 parallel | server after |
|---|---|---|---|
| this PR, default (65536) | OK 29.2 s / 4 of 4 correct, 116 s wall | OK 9.5 s / 4 of 4 correct, 27.7 s wall | alive |
| this PR, `SGLANG_VIT_MAX_PATCHES=0` | OK 29.3 s / HTTP 500 x4 | connection reset | dead: `torch.OutOfMemoryError ... Tried to allocate 1.05 GiB` in the scheduler |

- The `=0` arm fails exactly as stock main does, so the env var's off switch restores the old behavior.
- Boot time and KV pool (481K tokens) were the same in both arms.
- Timings match a local patch I tested earlier that also splits the ViT call at 65536 patches (116.2 s and 27.8 s wall for the same rounds). The first parallel round is slow in both because it's the first time those image shapes run.

Not tested: other Qwen-VL models, `SGLANG_VIT_ENABLE_CUDA_GRAPH=1`, or values other than 0 and the default.

_AI-assisted (Claude Code). I checked the numbers against the raw logs._
