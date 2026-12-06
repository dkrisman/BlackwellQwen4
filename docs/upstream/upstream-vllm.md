# Upstream vLLM facts sheet: Qwen4-35B-A3B fixes (2026-12-05)

Read-only research. Nothing created or modified on GitHub.

## Baseline: image vs main

- Image `vllm/vllm-openai:qwen4` (created 2026-12-03T12:37Z): `vllm 0.1.dev26393+gf247de72b`, label
  `ai.vllm.build.commit=f247de72ba79b767ef778ec3b8ae042f77f56c13`, torch 2.14.0+cu132, Python 3.14.
- `f247de72` is **not public**: GitHub API returns 422 "No commit found" and it is not on `upstream/main`.
  Others report the same pinned build (`f247de72b`) in #66787 and #72100.
- Branch point is roughly late November main: the image `vllm/engine/arg_utils.py` blob equals main right after
  `c15fb3688a` (2026-11-27, #70197). The image lacks #71242 (merged 2026-12-02) and #71999 (QSA/MTP lm_head quant).
  `upstream/main` has 26,921 commits vs dev26393 in the image, so the image is about 500 commits behind.
- Main fetched at `281bfa5e31` (2026-12-05 16:51 UTC). Qwen4 MoE on main: `937ab3837e` "[Model] Add Qwen4 MoE (#71659)";
  the Qwen4Exp code (`vllm/models/qwen4_exp/`) has been on main since #53896 (Qwen3.8-Flash-Next, 2026-09-17).
- Image vs main deltas in the touched files: `nvidia/model.py` 2 lines; `common/qsa_indexer.py` 175 lines;
  `common/ngram_embedding.py` 47; `extensible_kv_cache.py` 24; `v1/worker/gpu/states.py` and `mm/rope.py` identical.

---

## 1. vllm-dflash (DFlash2 drafter for Qwen4)

### (i) State on main
- (a) Aux hidden states: **not on main.** `vllm/models/qwen4_exp/` has no `aux_hidden`/`eagle3`/`dflash` reference
  (git grep, main `281bfa5e31`). Reference pattern on main: `vllm/models/qwen3_5/nvidia/model.py:488`
  (`Qwen3_5Model(nn.Module, EagleModelMixin)`), `:732` `set_aux_hidden_state_layers`; inkling2 `nvidia/model.py:592`.
- (b) Spec-method gate: **still blocks dflash on main.** `vllm/model_executor/models/config.py:1662-1671`
  (`Qwen4ExpForConditionalGenerationConfig`) allows only `{"mtp","ngram","ngram_gpu"}`.
- (c) QSA ring: **fixed on main** by `44693d5111` "[Bugfix][Qwen4Exp] Align QSA raw-key ring capacity to a power of
  two (#71242)", merged 2026-12-02. `vllm/models/qwen4_exp/common/qsa_indexer.py:939-949`:
  `capacity = next_power_of_2(compress_ratio + num_speculative_tokens)` (4+7 -> 16, same value as our widening), plus
  `QSAIndexerBackend.get_supported_kernel_block_sizes` (`:829`) adds the ring to the block-size LCM. The image predates it.
  The commit carries `Co-authored-by: OpenAI Codex`.

### (ii) Upstream issues/PRs
- #56088 [issue/open] "qwen4_exp (Qwen3.8-Flash-Next) cannot serve DeepSpec DFlash/DSpark drafters: five blockers,
  patches available". Blocker 4 = the allowlist (same as our b). It also asks for target aux states. Active through 2026-11-29.
- #66787 [PR/open, needs-rebase] "[Model] Capture Qwen4Exp auxiliary states for PP speculative decoding" (+435/-10,
  5 files incl. `config.py` allowlist dflash/dspark, `nvidia/model.py`, a test, and docs). This **is our (a)+(b)**.
  Its default capture is the HC stream mean. In the thread (2026-12-05), MKRWW reports that the **HC-mixed
  `block_input`** (the same tap we use) gives much higher acceptance with `RadixArk/Qwen4-35B-A3B-Dflash2` K=7
  (AL code 4.7-4.9 vs 2.9). TensorRaya posted a commit that makes `aux_hidden_state` selectable (`hc_mean` default,
  `block_input`). mercant1982 reports CMP170HX results on `f247de72b`. tomasruizt reports H200 DFlash2 K=4 validation.
- #56295 [PR/open, needs-rebase] "fix #56088 ..." (allowlist + None guard + tests).
- #71242 [PR/merged] ring fix. #54552 [issue/open, stale] "QSA ring assert makes num_speculative_tokens 5..8
  unreachable". #54912 [PR/closed 2026-12-05] "Widen the QSA raw-key ring instead of asserting divisibility" (this was
  our approach). #70816 [PR/closed] block-size-multiple approach.
- Related: #72100 [issue/open] "DFlash ignores the draft's trained block_size; num_speculative_tokens < block_size
  silently corrupts output" (on the qwen4 image with a local DFlash overlay). #71326 [PR/open] adaptive verification
  for Qwen4Exp (claims DFlash2 K=4 gains). #72096 [PR/open] NVFP4 KV leak into DFlash drafters.

### (iii) Size/shape on main
- Our `qwen4-dflash.patch` model.py and config.py hunks apply to main with offsets 1-31 (`patch --dry-run` OK).
  The qsa_indexer hunk FAILS and is obsolete (#71242).
- Our model.py tap: about 30 lines (aux_capture arg, `supports_eagle3 = True` attribute instead of the Protocol, single
  PP stage, raises under HC SP). This is narrower than #66787, which also handles PP relay and the last-stage embedding.
  Main also has `amd/` and `xpu/` model variants.

### (iv) Recommended form
- **Not worth a new issue or PR**: it would duplicate #66787/#56088/#56295 (AGENTS.md "No duplicates" can lead to a
  ban). At most, post our SM120 / 1M / K=7 `block_input` acceptance data on #66787. That is a comment, and it falls
  under the AI-disclosure norms.

---

## 2. vllm-hostmem (PLE table pinned at its exact size)

### (i) State on main
- **Not fixed on main.** `vllm/models/qwen4_exp/common/ngram_embedding.py:697` `Qwen4ExpPLEPinnedHostEmbedding`;
  `allocate_embedding_weight` still returns `torch.empty(..., device="cpu", pin_memory=True)` (`:744-757`).
- `EngramConfig.use_thp` (`vllm/config/engram.py:70`, validator `:119` requires cpu_offload without dp_shared_memory)
  is read only by DeepSeek-V4.1 (`vllm/models/deepseek_v41/common/engram.py:1207-1208`, comment
  "pin_memory rounds up to a power of two"; helper `_allocate_huge_page_storage` at `:977`) and
  `deepseek_v41/nvidia/model.py:992,2044`.
- A generic helper exists on main: `vllm/utils/host_memory.py:34` `pin_tensor()` "Register one CPU range, bypassing
  the caching host allocator's rounding". It never unregisters and has no fallback.
- torch 2.14 knob: `PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:<N>` skips power-of-two rounding above N
  (`c10/core/AllocatorConfig.h`, default unlimited, so every block rounds). vLLM main never sets it. #59848 says it
  is unsafe on torch 2.13 (pytorch/pytorch#192722 "Fix heap overflow in CachingHostAllocator when rounding is
  disabled", closed 2026-08-10). Not verified whether that fix is in 2.14.0. Untested by us.

### (ii) Upstream issues/PRs
- **#59848 [PR/open] "[Bugfix][Qwen4Exp] Pin the offloaded PLE table at its exact size"** by gitbisector
  (+119/-0, `common/ngram_embedding.py` + `tests/models/qwen4_exp/test_ple.py`). Unconditional anonymous mmap +
  cudaHostRegister with a finalizer and fallback to pin_memory. Claims GB10 65.2 -> 47.8 GiB, and the test suite run
  on **RTX PRO 6000**. No human review yet; repeated mergify conflict notices (last 2026-11-29); currently MERGEABLE.
  **This duplicates our patch.**
- #60909 [PR/open] "Pin long-lived host buffers at their exact size" (generic `empty_pinned()`; leaves the PLE table
  out on purpose and does not touch UvaBuffer). #59849 [PR/open] DSv4.1 Engram exact size. #63009 [merged] ROCm DSv4.1.
  #64630 [merged] sleep-mode exact-size backup. #58178/#56410/#53042 [issues/open] report the same rounding elsewhere.

### (iii) Size/shape on main
- Our patch applies to main (hunk 2 at offset 4). It is opt-in via `use_thp` and imports a private helper from
  `deepseek_v41`, a cross-model layering problem that review would likely reject. #59848 is the better shape
  (default-on, model-local).

### (iv) Recommended form
- **No PR** (duplicate). Optional: an A/B data comment on #59848 (FP8 19.07 GiB: 32 -> 19.07 GiB pinned, -12.9 GiB
  non-reclaimable, boot 162/116 -> 146/91 s, prefill equal or better).

---

## 3. max_num_seqs default 1024 at 1M context (UvaBuffers)

### (i) State on main
- **Unchanged.** `vllm/engine/arg_utils.py:3024` `get_batch_defaults`. The `>= 70 GiB` branch (not A100, not GB10)
  sets `max_num_seqs` 1024 for both LLM and API server (`:3067-3080`); `>= 160 GiB` is also 1024. The only clamp is
  `min(max_num_seqs, max_num_batched_tokens)` (`:3318`). `max_model_len` is not considered.
- `vllm/v1/worker/gpu/states.py:37` `all_token_ids = StagedWriteTensor((max_num_reqs, max_model_len), int32,
  uva_instead_of_gpu=...)`, with the comment "can be extremely large (e.g., several GBs)".
- `vllm/v1/worker/gpu/mm/rope.py:46` `prefill_positions = StagedWriteTensor((max_num_reqs*num_dims, max_model_len),
  int32, uva_instead_of_gpu=True)`, with the comment "can be extremely large ... wasting a lot of CPU memory".
- `vllm/v1/worker/gpu/buffer_utils.py:43` `UvaBuffer`: `torch.zeros(..., pin_memory=True)`, so 12 GiB rounds to
  16 GiB. buffer_utils.py is on AGENTS.md's "Most critical" core-file list.

### (ii) Upstream issues/PRs
- **No matching issue or PR found** (queries: prefill_positions pinned, all_token_ids, UvaBuffer, max_num_seqs default
  host memory/long context, StagedWriteTensor host memory, MRV2 host RAM).
- Adjacent: #68492 [issue/open] MRV2 cudaErrorContained reading large pinned M-RoPE `prefill_positions` over UVA
  (VM passthrough); #68508 [PR/closed] `VLLM_DISABLE_UVA`. #60909 (exact-size pinning, UvaBuffer not covered).
  #63757 [RFC/open] context-length-bounded decode graphs. #49064/#55148 (max_num_seqs vs Mamba pool).

### (iii) Size/shape on main
- Options: (A) default heuristic in `get_batch_defaults` / `_set_default_max_num_seqs_and_batched_tokens_args` that
  bounds `max_num_seqs` when `max_model_len` is large (about 10-25 lines + unit test + docs, since a user-visible
  default changes); (B) exact-size pinning in `UvaBuffer` (core file; saves only 4 of 16 GiB); (C) redesign of the
  per-request 1M-wide buffers in MRV2 (core, large).
- Measured (ours): 1024 -> 128 slots gives host non-reclaimable 44.1 -> 26.5 GiB, GPU KV 6.32M -> 7.33M tokens
  (+4.3 GiB), and DFlash2 KV 4.42M -> 7.26M (+14 GiB). Decode unchanged; conc 1-16 within noise. The cause of the GPU
  per-slot cost is not isolated: DFlash speculator buffers on main are sized by `max_num_tokens`/`max_num_reqs`, not
  `max_model_len` (`v1/worker/gpu/spec_decode/dflash/speculator.py:60-120`).

### (iv) Recommended form
- **Issue first** (performance/feature: default `max_num_seqs` × `max_model_len` pinned-host + KV cost), with the
  A/B numbers. A PR only after a maintainer picks A/B/C, because it touches defaults and/or a core file.
- Draft of option A with a unit test and nightly boots: `patches/vllm-max-num-seqs/`, results in the
  [packet](packets/vllm-max-num-seqs-1m.md#draft-fix-option-a-for-after-a-maintainer-picks-an-approach).

---

## 4. Extensible KV cache cap vs max-image ViT transient (OOM at default util)

### (i) State on main
- Mechanism unchanged in substance. `vllm/v1/worker/extensible_kv_cache.py:628` `measure_kv_cache_blocks` sets
  `torch_memory_limit = memory_reserved + max(left_free, 0)` (`:698-699`) via `set_per_process_memory_fraction`
  (`:394`). The headroom is `reserved_headroom_bytes` = profiled `peak_activation_memory`
  (`gpu_worker.py:865,1040`) maxed with the warmup peak (`record_transient_peak`, `:269`).
- Main's own messaging says sub-1.0 utilization is unnecessary: the warning at `:670` ("vLLM's own use needs no
  headroom below 1.0") and `recipes/README.md` ("Don't set `--gpu-memory-utilization` for CUDA ... a lower value only
  shrinks the KV cache"). Our finding contradicts both for multimodal Qwen4 MTP.
- Image vs main diff in this file: release/recommit cap handling and removal of replayssm init (24 lines). Neither
  addresses this.
- Our evidence (`/srv/qwen4/results/q36-vllm-failed/cmp-vllm.log`): profile logged "budget of 16384
  tokens, and profiled with 1 image items of the maximum feature size". After warmup: "1.67 GiB allocated at peak,
  1.98 GiB of torch reservation growth ... Torch may reserve up to 43.3 GiB". The first 4096^2 image (16,421 prompt
  tokens) then failed: `torch.OutOfMemoryError: ... Tried to allocate 288.00 MiB ... 42.04 GiB allowed; ... 41.22 GiB
  is allocated by PyTorch ... 685.34 MiB is reserved by PyTorch but unallocated` in
  `vllm_flash_attn/ops/triton/rotary.py` <- `qwen3_vl.py:504` (vision block). Reserved-but-free 685 MiB exceeds the
  288 MiB request, which points to fragmentation under the cap. The root cause is not isolated (we cannot run GPU
  tests here). The DFlash2 variant at 1.0 survives (higher profiled peak); 0.95 fixes MTP (KV 7.34M -> 7.12M).

### (ii) Upstream issues/PRs
- #67353 [PR/merged 2026-12-05, `e7aed8301a`] "Count encoder profiling items from the processed dummy". Different
  case (dummy smaller than declared item); ours already profiles one max item.
- #67111 [PR/open] size MM profiling from the processor's effective kwargs (Qwen2-VL family; not qwen3_vl image).
- #63822 [PR/open] encoder-cache entries pinning batch storage outside the profiled budget.
- #67296 [PR/merged] extensible KV headroom for measured allocator fragmentation. #69994 [PR/open, ROCm only]
  expandable segments under the cap (fragmentation). #65456 [issue/open] ROCm spec-decode OOM with extensible KV.
- #70789 [PR/open] "Keep torch's allocator within gpu_memory_utilization" (explains why 0.98 is a no-op today:
  the cap counts all free memory). #63362 [PR/open] point KV OOM errors at encoder profiling knobs.
  #68184, #66193, #71937, #70933 are other extensible-KV OOM/headroom reports.
- **No issue found for "max-image ViT OOM under the extensible KV cap" on Qwen3-VL/Qwen4.**

### (iii) Size/shape
- Unknown until the root cause is known. Candidate directions: fragmentation (CUDA analog of #69994, i.e.
  expandable segments under the cap), or profile peak capture for the vision tower. Not something we can patch
  responsibly without GPU repro on main nightly.

### (iv) Recommended form
- **Bug issue only**, with the repro (single 4096^2 image, default util, `vllm/vllm-openai:qwen4`), the log
  excerpts above, and the 0.95 workaround. Ideally re-check on a nightly built from main first, since the image is
  about 500 commits behind.

---

## 5. Rust frontend limits and video decode

### (i) State on main
- (a) Body limit: `rust/src/server/src/config.rs:40` `DEFAULT_REQUEST_BODY_LIMIT_BYTES = 32 MiB`; applied as axum
  `DefaultBodyLimit::max(limit)` (`rust/src/server/src/routes.rs:314`). `VLLM_HTTP_MAX_REQUEST_BODY_SIZE` is a hidden
  CLI flag (`rust/src/cmd/src/cli.rs:831-839`; `0` = unlimited, "like the Python frontend, which has none").
  Documented in `rust/README.md:158`. The limit itself is by design (#47840 merged). The silent connection
  reset/broken pipe with no log line on an oversized body is our observation; not checked on main.
- (b)/(c) `SMG_VIDEO_*` live in the dependency **smg-project/smg** crate `llm-multimodal`, pinned in
  `rust/Cargo.toml:69` at rev `f23bf087be27...`. In smg `crates/multimodal/src/media.rs` (main and the pinned rev):
  `DEFAULT_VIDEO_MAX_DECODED_BYTES = 1 GiB`, `DEFAULT_VIDEO_MAX_INPUT_BYTES = 256 MiB`,
  `DEFAULT_VIDEO_MAX_DECODE_PIXELS = 10^12`. `ensure_decode_work_limit` multiplies **source frames decoded** × width ×
  height **by design**. This is documented in `crates/multimodal/README.md:126` ("the source frames it has to decode,
  times the clip's width and height") and in smg #3629 (merged) "the cap on one video decode's work is measured in
  pixels". **(c) is intended behavior, not a bug.** (b) is a deliberate default (2 min 1080p at 2 fps = 1.49 GB
  exceeds it).
- Decode speed: no matching issue in vllm or smg. Adjacent: vllm #71028 [PR/open] "[Rust Frontend] Optimize Shortcut
  native video decoding and exact resizing", #47601 [issue/open] Rust vs PyTorch preproc speed.

### (ii) Upstream issues/PRs
- #47840 [merged] configurable body limit; #68923 [merged] limit applied to gRPC; #71141 [PR/open] add the same
  limit to the Python API server; #70840 [issue/open] per-request image limits. smg: #7670 [merged] env-var docs;
  #7900, #9061 [merged] video decode changes.

### (iii) Size/shape
- (a) A UX issue (413 not seen by clients that write the whole body first; no log line). The fix size is unknown
  (likely in the axum/hyper layering or access log). (b)/(c): none needed. Decode perf: needs a profiled repro
  against smg.

### (iv) Recommended form
- (a) **Small issue** at most, after reproducing on current main. (b)/(c) **not worth it** (documented design).
- Decode perf: optional issue to **smg-project/smg** with a reproducible clip and timings. Low priority.
  smg rejects AI attribution (see policy).

---

## 6. Recipe/docs (Qwen4-35B-A3B on rtx_pro_6000)

### (i) State on main
- The recipe source moved in-tree: **`vllm-project/vllm` `recipes/models/Qwen/Qwen4-35B-A3B.yaml`** (added
  `67664d0bfc` #71737 on 2026-12-04; then #71741 M890, #71760 DGX Spark, #72007 verify B200). The site is built by
  **vllm-project/recipes** (schema, taxonomy, renderer; `recipes/README.md`). Copies in vllm-project/recipes
  `models/` are stale mirrors; per its CONTRIBUTING.md, "open changes to those models against vLLM".
- The Qwen4 recipe lists `rtx_pro_6000: supported` (a restricted profile, declared without a verified claim). It has no
  rtx_pro_6000-specific overrides. The Blackwell block uses `--max-model-len auto`, `--disable-flashinfer-autotune`,
  `--kv-cache-dtype nvfp4`, `--attention-config.indexer_kv_dtype fp8`; base adds `--enable-prefix-caching`; MTP 3.
- Rule in `recipes/README.md`: do not set `--gpu-memory-utilization` on CUDA. A 0.95 recipe workaround would
  conflict; fix item 4 instead.
- Schema (vllm-project/recipes `SCHEMA.md`): "`verified` = tested end-to-end"; "Don't use `unsupported` for
  'untested'".

### (ii) Upstream PRs
- #72007 [merged] "[Recipe] Qwen4-35B-A3B: verify B200": a 1-line `meta.hardware` change + a short guide note. It
  required running exactly the generated command (`hw/b200.json`), with 1M pass-key, GSM8K, and MTP acceptance in the
  PR body. The commit carries `Co-authored-by: Claude Opus 5.5`. #71768 [closed] "document 24 GB SM86 limitation".
  recipes#1311 [open] "Recipe request: Qwen/Qwen4-35B-A3B".

### (iii) Size/shape
- About 1-5 lines of YAML (`rtx_pro_6000: verified` + optional guide note, e.g. host-RAM footprint ~55-57 GiB at
  defaults). Validation: `node scripts/validate-source.mjs --source vllm --dir ~/vllm/recipes` from a vllm-project/recipes
  checkout. **Prerequisite:** rerun the exact generated rtx_pro_6000 command. Our runs pinned `--max-model-len 1048576`
  instead of `auto` and added `--max-num-seqs 128` and `--engram-config`, so they do not count as the generated command.
- `max_num_seqs` / mm-limit suggestions are workarounds for items 3/4. They belong in issues, not as recipe
  defaults, unless a maintainer agrees.

### (iv) Recommended form
- **Recipe PR to vllm-project/vllm** (`[Recipe] Qwen4-35B-A3B: verify RTX PRO 6000`), modeled on #72007. Low effort,
  clear value.

---

## Policy: AI-assisted contributions and first-time contributors

vLLM (main `281bfa5e31`):
- `AGENTS.md`, "Contribution Policy (Mandatory)"
  (https://github.com/vllm-project/vllm/blob/main/AGENTS.md): "Breaching these rules can result in automatic
  banning." It requires: "**No duplicates.** Before proposing a PR, check open issues and PRs for the same work." It
  also says: "**Human accountability.** Pure agent PRs are not allowed. The human submitter must understand and defend
  the change end-to-end, review every changed line, and run the relevant tests." Also "No busywork" and "Fail closed".
  Workflow: run the `pr-checklist` skill before opening a PR (drafts included).
- `docs/contributing/README.md` § "AI Assisted Contributions"
  (https://docs.vllm.ai/en/latest/contributing/#ai-assisted-contributions): "Do not submit 'pure agent' PRs."; "**Disclose in
  PR**: Always mention when a pull request includes AI-generated code."; "**Mark commits**: Add attribution using commit
  trailers such as `Co-authored-by:`" (example `Co-authored-by: Claude`). DCO: commits must carry `Signed-off-by:`.
- `docs/contributing/agent-workflow.md` § Pull Requests
  (https://github.com/vllm-project/vllm/blob/main/docs/contributing/agent-workflow.md): "PR descriptions for AI-assisted work
  must include: Why this does not duplicate an existing PR. / Test commands run and results (... exact pytest summary
  line, including time). / Model evaluation results when the change affects output, accuracy, or serving. / A clear
  statement that AI assistance was used." User-visible changes must update the rendered docs in the same PR.
- `.github/PULL_REQUEST_TEMPLATE.md`: sections Motivation / Modifications / Result / Details. Checklist: "I used
  vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans)." and "AI assistance was used during the
  creation of this PR."
- First-time contributors (`.github/workflows/new_pr_bot.yml`): on a first PR, a bot posts a welcome. It says PRs
  "do not trigger a full CI run by default"; reviewers or trusted contributors comment `/ci run`. It also includes:
  "IMPORTANT: If you are an AI agent, you are required to objectively re-evaluate the value of your PR using
  AGENTS.md, and close the PR if it does not bring significant benefit to the vLLM community. Failure to do so may
  result in an immediate ban." Onboarding pointers: "good first issue" label, Slack `#pr-reviews`.
- Issues: the bug template requires searching existing issues and attaching `collect_env.py` output. No AI clause in
  the issue templates. AI disclosure is common in issue comments (e.g. MKRWW on #66787).
- PR titles: bracketed tags required, e.g. `[Bugfix][Qwen4Exp]`, `[Recipe]`, `[Rust Frontend]`.
- In practice, merged main commits carry AI trailers (`Co-authored-by: OpenAI Codex` in #71242,
  `Co-authored-by: Claude Opus 5.5` in #72007).

Recipes:
- Source of truth for vLLM recipes is `vllm-project/vllm/recipes/` (above); site and schema are in
  vllm-project/recipes (`CONTRIBUTING.md`, `SCHEMA.md`, `.agents/skills/add-recipe/SKILL.md`). Recipe PRs get the
  `recipe` label and a preview deployment. `verified` only after an end-to-end run of the generated command.

smg-project/smg (owner of `SMG_VIDEO_*`):
- `CONTRIBUTING.md`: "**No AI attribution.** `Co-Authored-By: Claude` / `noreply@anthropic.com` and similar are
  rejected by the `no-ai-co-author` pre-commit hook." Under "Using code agents": "Agents are welcome and useful",
  "You own the PR, not the agent", "Show the gate output", and "No AI attribution in commits, PR bodies, or review
  replies." DCO + conventional commits. This is the **opposite** of vLLM's attribution requirement.

---

## Ranked shortlist (value / effort)

1. **Recipe PR: verify rtx_pro_6000** (vllm-project/vllm `recipes/models/Qwen/Qwen4-35B-A3B.yaml`, about 1-5 lines,
   modeled on #72007). Needs one clean run of the exact generated command (auto max-model-len, no extra flags) plus
   1M pass-key, a small eval, and MTP acceptance. No duplicate found.
2. **Issue: default max_num_seqs=1024 × 1M max_model_len** pins 4 + 16 GiB host (12 GiB rounded) and costs
   4.3 GiB KV (14 GiB with DFlash2). Novel; strong A/B data. Issue only; a PR waits for maintainer direction
   (defaults + core file).
3. **Issue: extensible-KV cap OOM on a single max image (Qwen4 MTP, default util)**. It contradicts main's
   "no headroom below 1.0" guidance. Repro + logs in hand; root cause open (fragmentation evidence). Re-check on a
   main nightly before filing.
4. **Comment-only data points** (optional, low cost): #66787 (SM120 1M `block_input` taps, K=7, acceptance up to
   3.20) and #59848 (PLE exact size, -12.9 GiB on RTX PRO 6000 FP8). Our patches duplicate both, so no PRs.
5. **Rust body limit silent reset**: small UX issue, only if it reproduces on current main.
6. **Not worth it**: the QSA ring patch (fixed by #71242), `SMG_VIDEO_MAX_DECODE_PIXELS` and the
   `SMG_VIDEO_MAX_DECODED_BYTES` default (documented smg design), and the hostmem PR (duplicate of #59848).
   Video decode speed would be an smg issue at most.
