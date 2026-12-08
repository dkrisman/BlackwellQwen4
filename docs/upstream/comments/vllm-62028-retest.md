<!-- POSTED 2026-12-08: https://github.com/vllm-project/vllm/issues/62028#issuecomment-7507910358 -->
Confirmed on a newer build: the draft loads and serves, so I'm closing this. Thanks for tracking it to #61879, @waynehacking8.

- **Setup:** one RTX PRO 6000 Blackwell Workstation (96 GB, sm_120). Same command as the report, plus `--max-model-len 8192 --gpu-memory-utilization 0.85 --seed 0`.

| image | startup | 4 chat requests (temperature 0) |
|---|---|---|
| nightly `c0e35334b` (0.35.0rc1.dev342) | both models load, server up in 170 s | 4/4 return text |
| nightly `3f1bcfd82` (the report's image) | exits loading the draft: `The size of tensor a (2688) must match the size of tensor b (5376)` | not run |

Acceptance on the new build matches yours: 61 of 888 drafted tokens accepted (6.9%), mean acceptance length 1.27. So the remaining problem is the checkpoint's bf16-rounded `d2t`, not vLLM's loader.

_AI-assisted (Claude Code). I checked the numbers against the raw logs._
