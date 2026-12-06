# SGLang upstream facts sheet: Qwen4-35B-A3B on RTX PRO 6000 (2026-12-05)

Read-only research. Nothing was posted to GitHub.

## Baseline: image vs main

- `lmsysorg/sglang:qwen4`: label `ai.sglang.build.commit=6df5d32`, pip `sglang 0.5.24.dev1+gcd1dc28`. Neither hash exists on GitHub. Its `python/sglang` tree is **byte-identical** to branch `qwen4` @ `b69214f35e` (only built `.so` files and `_version.py` differ). That branch is the single squashed commit of **PR #55182 "[Feat] model: Qwen4 day-0 support"** (OPEN, Qiaolin-Yu, +6236/-259, 66 files). Merge base with main: `d7fc792a84` (2026-11-26).
- main @ `4d2b0aea4a` (2026-12-05) is **827 commits** past that merge base and does **not** contain #55182.
  - main has **no FP4 KV for QSA**: no `fp4_e4m3_block16`, `FP4E4M3Block16KVCacheMethod`, or `fp4_compressed_kv` anywhere in `python/sglang`. In main's `qsa/sparse_attn.py` (807 lines), `_compact_kv` and `qwen_sparse_kv_extraction_compact_triton` have no FP4 branch.
  - main does carry the Qwen4 cookbook (#55185, merged), which already talks about the "default FP4 KV" and the image.
- Consequence: Qwen4-specific fixes (candidates 1 and 2) target the `qwen4` branch, as others are already doing. **16 PRs have base `qwen4`**, among them yz-wqf's 9-PR SM120 stack (#55370-#55378) and decajoin's openai fixes (#55562, #55563). Generic fixes (candidates 4, 5 and 6) target main.
- Local paths used for this sheet: main clone `/tmp/work/sglang`, `qwen4` worktree `/tmp/work/sglang-qwen4`, image copy `/tmp/work/img/sglang`.
- Cookbook source (docs.sglang.io/cookbook): main `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` (prose) plus `docs/src/snippets/configs/Qwen/qwen4.jsx` (the cell catalog that generates the commands). The authoring skills are `.agents/skills/cookbook-add-model`, `cookbook-review-pr` and `cookbook-migrate-model`. Community path: issue template `.github/ISSUE_TEMPLATE/3-playground-verified-cell.yml`. A maintainer reproduces the cell, then turns it into a PR.

---

## 1. FP4 KV (`fp4_e4m3_block16`) + DFlash2 on SM120: `_compact_kv` KeyError

- **(i) Fixed on main / branch?** No.
  - Branch `qwen4`: `qwen_sparse_kv_extraction_compact_triton` (`qsa/sparse_attn.py:792-857`) launches `_compact_kv` with `k`, `v` unchanged. Only the scales are byte-viewed (`qwen_sparse_attn_backend.py:1592-1599`, `_fp4_kv` returns `k_scales.view(torch.uint8)`, not k/v).
  - On SM120 the native FP4 gather is gated off: `native_fp4 = kv_scales is not None and is_sm100_supported() and ...` (`qwen_sparse_attn_backend.py:~2088`). So SM120 always takes the compact path. The native SM100 gather asserts `uint8` for k/v (`sparse_attn.py:989`), which is the same contract our patch applies.
  - main: N/A, because FP4 QSA KV does not exist there.
- **Caveat to pin before filing.** On the branch, `FP4E4M3Block16KVCacheMethod.create_buffers` allocates **uint8** k/v (`fp4_kv_cache_quant_method.py:933-949`), and `get_raw_kv_buffer` returns them raw. A `float4_e2m1fn_x2` tensor arises from `.key()`/`.value()`: `view(self.dtype)` when `store_dtype != dtype` (`memory_pool.py:2965-2966`), with `dtype = torch.float4_e2m1fn_x2` for nvfp4/fp4_mx_block16/fp4_e4m3_block16 (`kv_cache_dtype.py:87-89`).
  - Static reading did not pin which caller hands a float4 k/v *together with* scales.
  - Our patch is a no-op on uint8 input, so it is safe either way.
  - An unpatched traceback naming the caller (`_forward_trtllm_sparse` from `_forward_paged_attention` at `:2373` vs. elsewhere) and whether `k_scales` was non-None would make the report airtight.
- **(ii) Existing issues/PRs.**
  - None for this crash. Queries: `fp4_e4m3_block16`, `float4_e2m1fn_x2`, `_compact_kv`, `qwen_sparse_kv_extraction_compact`, "QSA fp4", "SM120 fp4 kv", "qwen4 nvfp4 kv".
  - Closest precedent: **#55622 "[Fix] qsa: Read an FP8 KV pool as bytes on GPUs before SM89"** (OPEN, LDD19, base main, 2026-12-05). Same shape for FP8 below SM89: a `_fp8_pool_views()` helper passes the pool as `uint8` to `_compact_kv`, `_pack_qsa_prefill_kv` and `_sparse_gqa_chunk_prefill`.
  - Related on branch `qwen4`: #55371 (OPEN, yz-wqf; SM120 decode/verify reads the FP4 pool in place, new kernel `qsa_fp4_sparse_decode.py`) and #55377 (OPEN; SM120 sparse GQA prefill, only for fresh unpadded prefill > 512 tokens, no prefix). Neither touches `qwen_sparse_kv_extraction_compact_triton`. Chunked or prefixed prefill and the DFlash2 path still reach it.
  - Also: #55385 (OPEN; FP4 `get_v_head_dim` full-pool dequant OOM, repro on `lmsysorg/sglang:qwen4` @ #55182) and #55481 (OPEN; HiCache for FP4 KV).
- **(iii) Shape.** 1 line in `sparse_attn.py` (byte view inside the FP4 branch, or in `_fp4_kv`), plus a kernel unit test. The patch applies cleanly to `qwen4` @ b69214f3 (dry-run OK).
  - Tests belong under `test/registered/kernels/ops/attention/qsa/` (that is where `test_qsa_fp4_sparse_decode.py` sits in #55371). They must use `CustomTestCase` and CI registration (contribution guide).
  - Our `test_compact_fp4.py` is a script and would need conversion.
  - Style alignment option: mirror #55622's view-helper pattern.
- **(iv) Recommended form:** issue + small PR against base `qwen4`, or a fold into #55182 review. High value: the crash blocks FP4 + DFlash2 on SM120, and the measured KV pool is 2.1x fp8 with the draft ring.

## 2. `--kv-cache-dtype nvfp4` on Qwen4 QSA: same KeyError instead of a clear error

- **(i)** Not handled on the branch.
  - `handle_kv4_compatibility` (`arg_groups/kv_cache_hook.py:211-227`) gates `fp4_e4m3_block16` to QSA models only. `nvfp4` falls through to the generic checks (`:229-330`, SM100/SM120 only, trtllm_mha rules). Nothing says "QSA reads only `fp4_e4m3_block16`".
  - The Qwen4 override (`arg_groups/model_overrides/qwen4_exp.py:117-155`) handles only `auto` → `fp4_e4m3_block16` and the draft-match rule.
  - `_fp4_kv` returns None for any other quant method (`qwen_sparse_attn_backend.py:1592-1597`). The float4 `.key()` view then reaches Triton.
  - main: N/A.
- **(ii)** No matching issue/PR. Related: #54780 (OPEN feature, "FP8 keys with FP4 values as a KV cache recipe", mentions `fp4_e4m3_block16`).
- **(iii)** About 5 lines: a `ValueError` in the Qwen4 override or `handle_kv4_compatibility` when `is_qwen_qsa(...)` and `kv_cache_dtype in ("nvfp4", "fp4_mx_block16")`, naming `fp4_e4m3_block16`. Plus a unit test (arg-validation tests live under `test/registered/unit/`).
- **(iv)** Same issue/PR as candidate 1 (or a second tiny PR on `qwen4`). Low effort, prevents a confusing crash.
- **Update 2026-12-06 (run16/run17).** Crashes at boot without speculative decoding (decode graph capture -> `_forward_trtllm_sparse`). `fp4_mx_block16` stops earlier at a misleading attention-backend assert. The gate in `patches/sglang-qsa-kv4-gate/` (ValueError in `handle_kv4_compatibility` for `is_qwen_qsa` models) gives both a clear error on the image. Candidate 1 is moot (not a bug), so this is a standalone issue: `docs/upstream/issues/sglang-qsa-nvfp4-kv.*`.

## 3. Video decode/resize on GPU in the tokenizer process (outside mem fraction)

- **(i)** Not fixed on main or the branch, but an upstream feature that solves it is **in review**.
  - Branch: `MultimodalProcessorMixin.video_preprocessing_device = None` (`multimodal_processor_mixin.py:47` main / `:45` image). `gpu_video_decode = True`. `load_video(use_gpu=...)` (`:228-232`).
  - The branch already has `retry_on_cpu_after_gpu_oom = True` on `QwenVLImageProcessor` (`processors/qwen_vl.py:208`; retry in `base_processor.py:727-741`) and `_temporary_fast_processor_cuda_pool`. These retry the HF processor call only. They do not cover NVDEC decode or the scheduler starving.
  - Per-model precedent on main: `video_preprocessing_device = "cpu"` is set for glm4v, kimi_k3, minimax_m3_vl, hy_v4_vl, muse_spark_omni and lfm3_omni.
- **Correction to our runbook.** The token-space knob **does** apply to Qwen4.
  - `Qwen4MoeForConditionalGeneration` is normalized to `Qwen4ExpForConditionalGeneration` (`configs/qwen4_exp.py:198-201`, `normalize_qwen4_config_dict`). That name is registered in `token_space_mm_process/models/qwen_vl.py:54,94` (branch; main `:54,100`).
  - The path is opt-in: `--enable-token-space-processor` (default False, `arg_groups/fields/mm.py:83-88`). Then `--mm-process-config '{"video_preprocessing_device":"cpu"}'` is read in `serving_processor.py:84-86`.
  - Untested on Qwen4.
- **(ii)**
  - **#54679 "[Feat] multimodal: Allow CPU image preprocessing to preserve serving GPU memory"** (OPEN, nvpohanh, 2026-12-02, "[by Claude Code]" fork of #37537). It adds `--mm-preprocessing-device {auto,cpu,cuda}`. Its body states that with `cpu`, "video decode also stays on CPU … turns off torchcodec GPU decode", and that it covers the token-space path.
  - #37537 (OPEN, original by ormandj; bot-closed then reopened). #52205 (OPEN; remove `pin_memory()` in CPU video decode). #47344 / #47358 (token-space strategy declares the video device). #53177 / #53181 (Nemotron VL GPU video decode, fixed by forcing CPU).
- **(iii)** Our patch (`os.environ.get("SGLANG_VIDEO_PREPROCESSING_DEVICE")` in the mixin) applies to main with a 2-line offset. It violates `.agents/skills/env-var-conventions` in two ways:
  - Rule 1: no new `os.getenv("SGLANG_...")`; define it in `Envs`.
  - Rule 6: a user-facing per-deployment knob belongs in a server arg.
  - #54679 is exactly that server arg. **`auto` keeps GPU**, so the default OOM remains unless a user passes `cpu`.
- **(iv)** Not worth our own PR. Wait for #54679 and switch compose to `--mm-preprocessing-device cpu`. Optional: an issue arguing that Qwen VL should default video to CPU like glm4v/kimi_k3/minimax_m3 (data: 120 s 720p = 10-14 GB tokenizer VRAM; 5 min 1080p asks 13.9 GiB; scheduler OOM, server death).

## 4. One ViT forward for all uncached images in a batch (OOM with 4 x 4096²)

- **(i)** Unchanged on main.
  - `mm_schedule._batch_encode_per_image_misses` (main `managers/mm_schedule.py:394-...`). Its docstring: "encode in a single ViT call". Introduced by #24013 (MERGED 2026-04-29, "[VLM] Batch cross-request ViT encoding").
  - `qwen3_vl._get_visual_feature` (main `models/qwen3_vl.py:1438-1461`) runs `self.visual(pixel_values, grid_thw)` once.
  - `Qwen4ExpForConditionalGeneration` subclasses `Qwen3VLForConditionalGeneration` (branch `qwen4_exp.py:2569`).
- **(ii)** None found. Queries: `_batch_encode_per_image_misses`, "ViT OOM", "vision encoder OOM", "multiple images OOM", "ViT chunk". Related: #44129 (OPEN, encode an mm item once per request in chunked prefill) and #53725 (OPEN).
- **(iii)** `vitchunk.patch` applies cleanly to main `qwen3_vl.py` (dry-run OK). It reads `os.environ` directly, which must become an `EnvInt` in `environ.py` under the multimodal section. Precedent: `SGLANG_MINIMAX_VIT_TOKEN_BLOCK = EnvInt(32768)` ("Vision tokens per block in the ViT MLP and projector", main `environ.py:2702-2703`).
  - Design choice for a PR: model-local (qwen3_vl family: Qwen3-VL, 3.5, 3.8, Qwen4) or generic in `_batch_encode_per_image_misses` (all models).
  - Interaction to check: the ViT CUDA-graph path (`SGLANG_VIT_ENABLE_CUDA_GRAPH`) and `use_data_parallel` (our patch skips DP).
- **(iv)** Issue + PR on main. Medium value: a hard scheduler OOM with concurrent large images at high mem fraction. Small-to-medium effort, plus a unit test.

## 5. Vision attention default `triton_attn` on SM120 (fa4 2.5x on 4096²)

- **(i)** Unchanged. main `layers/attention/vision.py:1367-1372`: `major == 9 → fa3`, `major == 10 → fa4`, else `triton_attn`.
  - History: #21595 (MERGED 2026-04-01) made fa4 the default on SM100. Its body says SM120 keeps triton because the "FA4 CUTE kernel has compilation issues on SM120". #25570 (MERGED) put SM103 back to triton. #41344 (MERGED 2026-09-27) "Introduce FA4 into ViT for SM100/SM103".
  - main now has an SM120 FA4 runtime (`kernels/ops/attention/flash_attention_v4_sm120`, used in `flashattention_backend.py:84-90`), and the DFlash ring accepts fa4 on SM120.
- **(ii)** No issue/PR about the SM120 vision default. Queries: "mm_attention_backend", "fa4 SM120 vision", "mm attention backend SM120", "vision attention backend default".
- **(iii)** 1-line change (`major in (10, 12)`, or an SM120 branch). Validation is the real cost: #21595 excluded SM120 for compile failures, so a PR needs evidence across several vision head dims and models (Qwen-VL family plus a couple of others) on SM120, plus the CODEOWNERS for vision.py (@mickqian @yuan-luo @yhyang201).
- **(iv)** Issue first, with our A/B (512²: 0.53 vs 0.55 s; 4096²: 9.93 vs 3.89 s; 4 x 4096²: 38.5 vs 14.0 s; 5 min 1080p: 11.7 vs 9.3 s). PR if maintainers agree. Medium value, medium effort.

## 6. `input_audio` part silently dropped for a no-audio model

- **(i)** Not handled.
  - `input_audio` is converted to `audio_url` at validation (main `entrypoints/openai/protocol.py:625-650`). It then lands in `audio_data` (`parser/jinja_template_utils.py:299-302`).
  - `QwenVLImageProcessor` forwards `audio_data=request_obj.audio_data` to loading (main `processors/qwen_vl.py:1040`) with no check for a missing audio token. The exact drop point was not traced.
  - Precedent: HYV4 VL raises `ValueError(f"HYV4 VL does not support audio inputs, rid=...")` (main `processors/hy_v4_vl.py:338-341`). Muse Spark raises too (`muse_spark_omni.py:1013`).
- **(ii)** None. Queries: "input_audio", "audio silently dropped", "does not support audio inputs", "audio input vision-only model". Adjacent: #54017 (OPEN; Gemma-3 "silently drops images without --enable-multimodal"); #43864 (closed; gemma-4 audio crash, `has_audio_understanding` misreport).
- **(iii)** About 5 lines in `QwenVLImageProcessor.process_mm_data_async`: raise when `request_obj.audio_data` is set and `self.audio_token_id is None`. Qwen3-Omni has an audio token, so it is unaffected. A generic alternative is a check in the tokenizer manager against model capabilities. Unit test under `test/registered/unit/multimodal/`.
- **(iv)** Issue + small PR on main. Low-to-medium value (correctness/UX), low effort. Trace the actual drop point first.

## 7. DFlash2 draft KV sizing, FP4 rules, cookbook 1M gap

- **(i)**
  - Ring: `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING = EnvBool(False)` on main (`environ.py:1991-1993`) and the branch (`:1888`). It is off by default since **#51386** (MERGED 2026-11-19; it was briefly default-on via #50740 and broke PD).
  - Ring backends: branch `("trtllm_mha", "fa4")`, main `("trtllm_mha", "fa3", "fa4")` (`speculative/dflash_draft_ring.py:46`; fa3 added by #48842).
  - Docs: main `docs/docs/advanced_features/speculative_decoding.mdx:657-675` covers the ring only for "FA3 and NIXL" PD. There is no single-node fa4 or SM120 mention.
  - Draft arg help already says "one slot per target token … 5-layer DFLASH draft costs 10240 bytes/token in bf16" (branch `arg_groups/fields/spec.py:153-163`). CLI choices exclude fp4 for the draft.
  - FP4 rule (branch `model_overrides/qwen4_exp.py:117-155`): auto picks `fp4_e4m3_block16` only when the draft dtype is `auto`/fp4. An explicit `bf16` draft disables it, and an explicit fp4 target with a non-auto, non-matching draft raises. So **explicit `--kv-cache-dtype fp4_e4m3_block16` + draft `auto` is allowed**, which is our working config. It needs candidate 1 on SM120.
- **Cookbook (main).**
  - `qwen4.jsx:1020-1045` (rtxpro6000/fp8/dflash2): `--mem-fraction-static 0.85`, `--speculative-draft-kv-cache-dtype bf16`, no context cap. The `.mdx:116` claims 1,048,576 native context.
  - Measured: this cell gives a BF16 pool of **892,736** tokens, so a full 1M request is refused.
  - The cell's `warn` (`qwen4.jsx:241` and repeats) says the "DFlash hidden-state capture change … is not yet in the published qwen4 image". We ran DFlash2 on the published image unpatched, and the branch has the capture plumbing (`qwen4_exp.py:2496,2563`). The warning looks stale.
- **(ii)** No Qwen4/DFlash2 cookbook issue. Related PRs: #53286 (OPEN; count draft-ring reservations in the KV budget hint), #53266 (OPEN; ring rows), #55468 (OPEN, base qwen4; DMTP T1 + dual-anchor DFlash2), #55243 (OPEN; AMD Qwen4 cookbook fix), #55222 / #55206 / #55188 / #55211 (merged cookbook fixes, so maintainers are actively editing this page).
- **(iii)** Cookbook edit: jsx cell flags plus a prose note. Options:
  - (a) fp8 target + fp8 draft (works on the stock image; 1.76M at maxreq 47 / 2.57M at maxreq 16, mem 0.85-0.88).
  - (b) FP4 target + draft auto + ring (fa4): 5.5-6.7M, but needs candidate 1 on SM120.
  - Cells carry `verified: true`, so promotion goes through the maintainer-reproduced verified-cell flow.
- **(iv)** Cookbook issue via the Playground verified-cell template (or a docs PR) for option (a) now, plus the stale-warn and 1M note. Option (b) only after candidate 1 lands. Optional docs PR: a ring section for single-node fa4/SM120. Medium value, low effort.

## 8. Hybrid-cache level 3, Mamba slot sizing, prefill graph outside mem fraction

- **(i)** Level default is still 2 (main `arg_groups/fields/exec_.py:615-626`). Documented in `docs/docs/advanced_features/hybrid_cache_checkpoints.mdx` and `.agents/skills/hybrid-cache-checkpoints/SKILL.md`, which recommends level 3 for "exact re-sends of a finished prompt" and marks `--mamba-max-states-per-path` as deprecated as a pure cap.
- **(ii)** The first-repeat-miss behavior is **already reported**:
  - **#51901** (OPEN): "at level 2, an identical repeat restores 0 tokens when the previous request's decode crossed a Mamba tracking boundary".
  - **#52720** (OPEN): "the second turn of a chat prefills the whole prompt again on Qwen3.5 / Qwen3.8"; level 3 fixes it.
  - Fix PRs: **#55555** (OPEN, mickqian, 2026-12-05, "Publish the prompt-end checkpoint at checkpoint level 2"), #52724, #54989, #50877, #53020.
  - The prefill CUDA graph sitting outside the mem fraction is addressed by the **#55301-#55304** stack ("Size post-capture KV headroom from a measured worst-shape replay", OPEN, Oasis-Git).
  - `--cuda-graph-max-bs-prefill`: #41941 (OPEN, ceiling bucket). #49133 (OPEN, breakable prefill graph logprob drift on hybrid GDN).
- **(iii)** Only a cookbook note is left (level 3 + `--mamba-max-states-per-path 4 --max-mamba-cache-size 128` + `--cuda-graph-max-bs-prefill 2048` at 1M on 96 GB). The Qwen4 cookbook page mentions none of them.
- **(iv)** Not worth an issue or code PR. At most, put the flags into the candidate-7 cookbook submission, with the 1M numbers.

## 9. Fused-MoE tuner arch table / RTX PRO 6000 Workstation config

- **(i) Claim not reproduced.** `benchmark/kernels/fused_moe_triton/common_utils.py:89-110` already lists `Qwen4ExpForConditionalGeneration` on main and the branch (twice; the second branch is dead code). The tuner calls `sglang.srt.hf_transformers.get_config`, which normalizes `qwen4_moe` / `Qwen4MoeForConditionalGeneration` → `Qwen4ExpForConditionalGeneration` (branch `hf_transformers/config.py:181-187,259,342`).
  - CPU-only check in the image on the raw checkpoint config: `get_config` returns `['Qwen4ExpForConditionalGeneration'] qwen4_exp`, and `get_model_config` returns `num_experts 256, topk 8, hidden 2048, shard_intermediate_size 1024, block_shape [128,128]`.
  - Note: main lacks this normalization (no `qwen4_moe` anywhere), so the claim would hold on main, which cannot load Qwen4 at all yet.
- **Shipped configs:** none for `NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition`. There are 8 for `..._Server_Edition` (incl. `triton_3_6_0/E=256,N=512,...Server_Edition.json`) and 4 for `..._Max-Q_Workstation_Edition`.
- **(ii)** No matching issue/PR.
- **(iv)** Not worth it. The tuning gave no gain, and the tuner works on the branch.

## 10. `Qwen4VLProcessor` lacks `_get_num_multimodal_tokens`; token-space list

- **(i)**
  - The warning is per image request, not at boot: `base_processor.py:1419-1460` (branch). With `SGLANG_MM_AVOID_RETOKENIZE=True` (default), `resolve_hf_image_token_counts` calls `processor._get_num_multimodal_tokens` (`serving_preprocessing.py:123-137`). The AttributeError leads to "falling back to decode+retokenize". `Qwen4VLProcessor` is checkpoint remote code (`processing_qwen4.py`), not SGLang code.
  - Token-space list claim refuted (see candidate 3).
- **(ii) Already filed today:** **#55490** (OPEN issue, "[Bug] Qwen4: every image-bearing request logs the decode+retokenize fallback — Qwen4VLProcessor has no _get_num_multimodal_tokens") and **#55515** (OPEN PR, "[Fix] Skip retokenize-avoidance rebuild when processor lacks _get_num_multimodal_tokens").
- **(iv)** Not worth it.

---

## Contribution policy (AI/agent-written work, first-time contributors)

Main @ `4d2b0aea4a`.

- **No repo-wide AI ban or AI-disclosure rule** in `docs/docs/developer_guide/contribution_guide.mdx`, `.github/pull_request_template.md`, `.github/MAINTAINER.md` or the issue templates. There is no CLA/DCO.
- **Diffusion sub-guide** ([docs/docs/sglang-diffusion/contributing.mdx](https://github.com/sgl-project/sglang/blob/main/docs/docs/sglang-diffusion/contributing.mdx), "On AI-Assisted ("Vibe Coding") PRs"). It applies to `multimodal_gen` only and sets an equal bar:
  - "Vibe-coded PRs are welcome — we judge code quality, not how it was produced."
  - "**Test before submitting.** AI-generated code can be subtly wrong — verify correctness end-to-end."
- **Counter-signal for core modules.** Maintainer hnyls2002's mem_cache refactor tracker [#24335](https://github.com/sgl-project/sglang/issues/24335): "**Pure vibe coding PRs & Naive changes without fully discussing are not welcomed.**" This is cited as guideline G10 in `.agents/skills/code-cleanup/patterns.md:705` ("Core-module refactors are agreed with the module owners on their tracker first").
- **The repo is agent-oriented.** It ships `.agents/skills/*` (incl. `env-var-conventions`, `cookbook-*`, `write-sglang-test`, `babysit-pr-to-pass-ci`) and `.claude/rules/*`. Maintainers post agent-written PRs labeled "[by Claude Code]" (for example #54679). [README.md](https://github.com/sgl-project/sglang/blob/main/README.md): "Long-term active SGLang contributors are eligible for coding agent sponsorship, including Cursor, Claude Code, or OpenAI Codex."
- **First-time contributors** ([contribution_guide.mdx](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/contribution_guide.mdx)):
  - "New contributors do **not** have the write permission to push to the official SGLang repo. Please fork the repository…"
  - "only top and trusted contributors have permission to trigger CI tests." For CI to run, the PR needs the "run-ci" label from an approver, and every push needs `/approve-ci`. An author not in `.github/CI_PERMISSIONS.json` can only `/rerun-failed-ci` on their own PR.
  - "You are responsible for any code or content you upload. You confirm that you have the right to share any code or content you submit…"
  - Tips for newcomers: pick "good first issue" / "help wanted" issues.
- **Mechanics a PR must meet:**
  - Title `[Type] scope: title` or `[Type] [Hardware] scope: title`, with Type ∈ Feat/Fix/Refactor/Perf/Doc/Test/CI/Chore/Misc (CI-checked).
  - `pre-commit run --all-files`.
  - Regression test under `test/registered/unit/` (mirrors `srt/`) using `CustomTestCase` + CI registration.
  - Accuracy results if model outputs change; speed results if perf changes.
  - Cookbook rule (`.claude/rules/cookbook-first.md`): "when a change alters a model's recommended deployment, update that model's cookbook page in the same PR."
  - Env vars: `SGLANG_*` only, defined as `EnvField` in `environ.py`, never `os.getenv`. `SGL_*` is invalid, and the server refuses to start if an `SGL_<X>` duplicates a registered `SGLANG_<X>`. User-facing per-deployment knobs go in server args (`.agents/skills/env-var-conventions/SKILL.md`, Rules 1 and 6).
- **Idle-PR bot** (`.github/workflows/close-stale-prs.yml`): `QUOTA = 5`, `QUOTA_IDLE = 7`. It closes PRs of non-write users who have more than 5 open PRs with none updated in 7 days ("over our soft cap of 5 for idle PRs"). WIP/draft PRs close after 21 idle days; any PR after 90.
- **Related fork policy (memory note).** llama.cpp forbids AI-written PRs. SGLang has no such rule, but #24335 asks for discussion before core changes.

---

## Ranked shortlist (value / effort)

| rank | cand | form | target | value | effort | note |
|---|---|---|---|---|---|---|
| 1 | 1 + 2 | issue + small PR (1-line byte view + ~5-line nvfp4 rejection + kernel/unit tests) | base `qwen4` (#55182 branch) | high: FP4+DFlash2 crash on SM120, 2.1x KV | low | pin the float4 source with an unpatched traceback; align with #55622's byte-view helper |
| 2 | 7 (+8 flags) | cookbook verified-cell issue or docs PR | main `qwen4.jsx` / `.mdx` | medium: shipped RTX DFlash2 cell cannot serve 1M; stale warn | low | fp8+fp8 now; FP4+ring after #1 lands |
| 3 | 4 | issue + PR (`EnvInt` in environ.py; model-local or generic in mm_schedule) | main | medium: scheduler OOM on concurrent large images | low-med | patch applies cleanly; follow env conventions |
| 4 | 5 | issue (+ PR if accepted) | main `vision.py:1367-1372` | medium: 2.5x large-image ViT | med (multi-model SM120 validation) | #21595 excluded SM120 for FA4 compile issues |
| 5 | 6 | issue + small PR (raise on audio for no-audio Qwen VL) | main `qwen_vl.py` | low-med | low | HYV4 precedent; trace drop point first |
| 6 | 3 | none (use #54679 `--mm-preprocessing-device cpu` once merged); optional default-to-CPU issue | main | covered | - | our env patch conflicts with conventions |
| 7 | 8 | none (already #51901/#52720, fixes #55555/#52724; #55301 stack) | - | covered | - | |
| 8 | 10 | none (#55490 + #55515 filed today) | - | covered | - | |
| 9 | 9 | none (claim not reproduced on branch; tuning no gain) | - | none | - | |
