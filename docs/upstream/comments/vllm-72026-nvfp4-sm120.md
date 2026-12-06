<!-- Draft comment for vllm-project/vllm#72026 (open PR, "Support Qwen4's NVFP4 KV cache on SM120"). Thread state
read 2026-12-06: WilliamLi0623 already posted the nightly refusal on an RTX PRO 6000 48 GB MIG slice; gau-nernst
says the :qwen4 image has CAKE baked in and FlashInfer #10402 is the real dependency; the PR needs a rebase (mergify
2026-12-06). So the refusal alone would be a repeat. What we add: full card, and the KV gain the PR unlocks there.
LOWEST VALUE of the four comments: consider skipping, or post only after testing the rebased branch. Paste below the
line. -->

---

What this unlocks on a full RTX PRO 6000 Blackwell 96 GB (TP1, SM120), to add to @WilliamLi0623's MIG-slice data point.

- `vllm/vllm-openai:nightly` f8d35134 (2026-12-05) still refuses the NVFP4 KV config at boot with `NotImplementedError: QSA NVFP4 is not supported on DeviceCapability(major=12, minor=0)`.
- The `:qwen4` image (f247de72b, CAKE baked in) serves the same config. `Qwen/Qwen4-35B-A3B-FP8`, `--max-model-len 1048576`, MTP K=3, `--max-num-seqs 128`:

| KV dtype | image | GPU KV cache |
|---|---|---|
| fp8 | nightly f8d35134 | 4,314,259 tokens |
| nvfp4 | `:qwen4` f247de72b | 7.33M tokens (about 7 full-length requests) |

- With NVFP4 on the `:qwen4` image: 1M-token needle found, decode 264 / 258 / 168 tok/s (code / math / story), and a 1M-token prompt in 52.5 s.

I haven't run this branch. Once it's rebased and FlashInfer #10402 is in a release, I can run it on this card.

_AI-assisted (Claude Code). I checked the numbers against the raw logs._
