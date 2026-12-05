# TokenSpeed upstream facts sheet: Qwen4-35B-A3B on SM120 findings

Snapshot 2026-12-05. Our build: `5284403b5` (2026-12-04, #3804). `origin/main` = `408d4a9eb` (2026-12-05), 42 commits ahead.
Base URL for links: `https://github.com/lightseekorg/tokenspeed/blob/408d4a9eb282aee7131f355b42a0c90f53e8f152/`.
Local checkout `~/src/tokenspeed` is on branch `qwen4-dflash` (HEAD `f4a655569` = our DFlash patch on `5284403b5`); I left it untouched (`git fetch` only).
Paths with `file:line` are on `origin/main`.

## Policy gate (read this before the candidates)

- AGENTS.md:192 says: "NVIDIA GPU support is currently limited to `sm90`, `sm100`, `sm103`, and `sm107`."
- The bug template (.github/ISSUE_TEMPLATE/1-bug-report.yml:13) has a required checkbox: "I am running on a supported GPU — NVIDIA: H100, H200, B200, B300, GB200, GB300; ... (Other hardware is not supported and issues will be closed.)"
- Maintainer statements on SM120:
  - #2070 ("[SM120] Fix Triton MHA shared-memory selection", RTX PRO 6000, closed 2026-10-08). `lightseek-bot`: "We don't plan to support sm120".
  - #332 (RTX 5090 MXFP4, closed). `lightseek-bot`: "our focus is on data center GPUs ... no plans to support other GPU segments in the near term."
- Earlier SM120 work died. #947 (tracking issue for end-to-end SM120 support including RTX PRO 6000) was closed NOT_PLANNED as stale. Stale-closed PRs: #948 (arch normalization), #992 (DSv4 on SM120), #551 (Blackwell family platform model, "consumer Blackwell" gating), #2614 (SM90+SM120 DSA). One SM120 PR is still open: #3734 (DSv4.1 W4A8 PD on RTX 6000D, open since 2026-11-23, no review). One merged: #646 (Triton FP8 quant on SM120, 2026-07).
- Conclusion: any candidate whose only effect is on SM120 will very likely be closed. Candidates that also affect sm90/sm100 or all hardware (parsers, SYS_NICE/seccomp, DFlash for Qwen4, QSA top-k on Hopper) are the viable ones.

---

## 1. SM120 build (Docker Hub lag; Dockerfile archs)

- **(i) Not changed on main.** `docker/Dockerfile.nvidia:9` is still `ARG CUDA_ARCH_LIST="9.0a 10.0a 10.3a"`, and `docker/` has no diff since `5284403b5`.
  - Nightly NVIDIA images are published only by `workflow_dispatch`, which is manual (`.github/workflows/publish-nightly-docker-nvidia.yml`).
  - Docker Hub `lightseekorg/tokenspeed`: newest tags are `rc-377b78` and `nightly-c47e7a` (2026-11-16). That is older than Qwen4 support (#4147/#4148, 2026-12-03/04).
- **(ii) Related issues/PRs:**
  - #2677 (merged 2026-10-25, +1/-1): added `10.3a` to the Dockerfile for GB300. This is the precedent for a one-line arch change, but GB300 is a supported GPU.
  - #948 (closed, stale): SM120 arch normalization.
  - #947 (closed NOT_PLANNED).
  - #169 (closed): auto-detect GPU arch.
- **(iii)** One line (`ARG` default), or docs only. The build arg already works: `--build-arg CUDA_ARCH_LIST=12.0a`.
- **(iv) Not worth it.** SM120 is out of scope by policy (see gate).

## 2. MoE backend: flashinfer_trtllm on SM120 / auto-selection

- **(i) Not fixed on main.** Root cause is a missing upper arch bound.
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/flashinfer.py:915-925` (`flashinfer_trtllm_fp8_moe_apply`) and `:1076-1085` (`flashinfer_trtllm_fp8_routed_moe_apply`) have `min_arch_version=ArchVersion(10, 0)` and no `max_arch_version`.
  - Sibling trtllm entries do cap: e.g. `:472-478` and `:2398-2404` use `max_arch_version=ArchVersion(10, 3)`.
  - Effect: on SM120, `--moe-backend auto` (default, `server_args.py:695`) selects trtllm and crashes at the first forward. Our log `results/tokenspeed-moe-auto.log`: "The trtllm-gen batched GEMM cubin manifest contains no kernels runnable on sm120; this backend currently ships cubins for sm100, sm103 and sm107."
  - `flashinfer_cutlass_fp8_moe_apply` (`:729-736`) is pinned to 9.0 only, which is why we got `NoKernelFoundError`, a clean error.
  - The file has no diff since `5284403b5`.
- **(ii)** No issue/PR found (searched sm120, trtllm-gen, "no kernels runnable on sm120"). Same bug class as #551 (closed): "datacenter-only kernels leaked onto consumer via a bare `min_arch_version=(10,0)` with no upper bound".
- **(iii)** About 2 lines: add `max_arch_version=ArchVersion(10, 7)` to two registrations. `auto` should then fall through to triton on SM120. That fall-through is not verified locally.
- **(iv) Low value.** It is a real capability-gating bug, and AGENTS.md:71-75 says SM restrictions "must reflect correctness requirements". But its only effect is on SM120 (sm110 Thor is also unsupported), so expect closure. If filed at all: a tiny PR framed as capability correctness, not SM120 support.

## 3. TRITON_USE_SLP_VECTORIZER=0

- **(i) Correction to our notes.** The Qwen4 recipe never sets SLP.
  - `TRITON_USE_SLP_VECTORIZER=1` appears only in the Inkling 2 section: `docs/recipes/models.md:254` ("On NVIDIA, export `TRITON_USE_SLP_VECTORIZER=1`") and `:268`.
  - tokenspeed-triton 3.9.10.post20261028 defaults it to False (`knobs.py:506` in the image). So the stock Qwen4 command does not hit the crash; our compose had copied `=1`.
  - The crash is not in MoE. It is in `_gqa_prologue_kernel` at `tokenspeed-kernel/.../ops/attention/prologue/triton.py:354`, during startup warmup (`compile_registered_variants`). Error: "LLVM ERROR: Cannot select: ... v2i16 = umul_lohi".
  - That kernel is also the ≤256-token / non-parallel path on SM10x (`prologue/triton.py:1040-1062`; the parallel FP4 variant is gated to `arch_version.major == 10` and >256 tokens). Whether SLP=1 also breaks sm_100a codegen is **unknown**: not tested, and it could be checked with an offline Triton compile for an sm100 target.
  - Prologue diff since `5284403b5` touches only MLA files (+310/-4); the GQA kernel is unchanged.
- **(ii)** None found (searched SLP, v2i16, "Cannot select"). Only the triton bump PRs #2785/#2698 mention SLP.
- **(iii)** None needed for Qwen4.
- **(iv) Not worth it**, unless an sm100 compile with SLP=1 reproduces the crash. Then it would be an in-scope bug (the Inkling 2 recipe advice is "On NVIDIA" globally) worth an issue.

## 4. cap_add SYS_NICE (get/set_mempolicy under Docker seccomp)

- **(i) Not changed on main.** The problem was introduced by #4163 (`beeef8943`, merged 2026-12-04, inside our build).
  - `python/tokenspeed/runtime/cache/host_allocation.py:97-130` (`pages_on_node`) calls libnuma `get_mempolicy` and then `set_mempolicy(MPOL_BIND)`. On failure it raises `OSError(errno, "get_mempolicy failed")`, with no hint about the cause.
  - It is called unconditionally on CUDA for Host L2 and the snapshot pool/arena: `cache/l2/executor.py:590-648`. Note that `--disable-kvstore` still allocates the snapshot pool.
  - Our failure, `results/tokenspeed-moe-triton-noslp.log:397`: "PermissionError: [Errno 1] get_mempolicy failed".
  - The #4163 description says, by design: "A node that cannot hold its GPUs' pools now fails at startup instead of spilling" and "Binding needs libnuma."
  - `docs/configuration/server.md:580-585` documents the libnuma need, but not the syscall/capability need.
  - `docs/guides/getting-started.md:18-27` uses `docker run ... --privileged`, which hides the issue. The plain `docker pull lightseekorg/tokenspeed:latest` lines in `docs/recipes/models.md:177` give no run flags.
  - **Hardware-agnostic:** any non-privileged container (Docker default seccomp, likely Kubernetes RuntimeDefault too) on H100/B200 would fail the same way.
- **(ii)** None found (searched get_mempolicy, mempolicy, SYS_NICE, seccomp). Related merged PRs: #4163 and #3656 (NUMA-aware PLE allocation).
- **(iii)** Options:
  - Docs: one or two sentences in `server.md` next to the libnuma line.
  - Code: a clearer error message, e.g. naming CAP_SYS_NICE / seccomp. That is small.
  - A fallback-to-unbound path conflicts with AGENTS.md:55: "Avoid defensive fallback ... fail explicitly by default".
- **(iv) Issue, or a small docs PR.** It is in scope, cheap, and newly introduced (one day old). Best as a docs line plus an actionable error message. Include the exact error and the `--cap-add SYS_NICE` fix.

## 5. Parsers (recipe sets none; smg has no qwen4 table)

- **(i) Not fixed on main.**
  - The Qwen4 recipe (`docs/recipes/models.md:1280-1348`) names no `--reasoning-parser` / `--tool-call-parser`.
  - Model-family auto-defaults in `python/tokenspeed/cli/serve_smg.py:582` (`_args_with_default_model_parsers`) cover Muse Spark, DeepSeek V4.1, GLM DSA, Inkling/Inkling2 and Kimi K3 (`:614-683`). There is no Qwen family. The fallback is `--reasoning-parser passthrough` (`:88`, `:188-222`).
  - Precedent in the same doc, Qwen3.8 section `models.md:1150`: "This family has no parser auto-selection, so set `--reasoning-parser` and `--tool-call-parser` explicitly". Its commands use `--reasoning-parser qwen3_thinking --tool-call-parser qwen_coder` (`:1177`, `:1193`, `:1218`, `:1236`). Those are exactly our values.
  - `serve_smg.py` has no diff since `5284403b5`.
- **Our evidence:** with no parsers, func phase gave reasoning_split FAIL, tool_nonstream FAIL, tool_stream FAIL (`results/tokenspeed-moe-triton-noslp2.bench.txt`). With `qwen3_thinking`+`qwen_coder`, all 4 OK. With `qwen3`+`qwen_coder`, also all 4 OK.
- **(ii)** None for Qwen4. Related precedents: #945 (Qwen3.8-27B recipe with these parsers), #163 (parser docs), #3974 (Inkling 2 smg-table default, merged), #4095 (HY4 default parsers, open). smg (`smg-project/smg`): no qwen4 parser-table PR found; qwen4_exp appears only for vision (#2327).
- **(iii)**
  - Docs PR: about 2 lines × 2 commands plus the one-sentence note copied from the Qwen3.8 section.
  - Code alternative: a `_is_qwen4_model` branch in `serve_smg.py` (≈15 lines + tests), following the #3974/#4095 pattern. Larger, and the core team may prefer to own it.
- **(iv) Docs/recipe PR to `docs/recipes/models.md`** (Qwen4 section). It is hardware-agnostic, follows the precedent in the same file, and AGENTS/CONTRIBUTING welcome "documentation" PRs. Source of https://lightseek.org/tokenspeed/recipes/models is `docs/recipes/models.md` (VitePress; built and deployed by `.github/workflows/docs.yml` on push to main). REVIEW.md "Skip" lists "Documentation-only PRs under `docs/**`", so the automated reviewer skips it.

## 6. Gateway answers /health and /v1/models before the engine is loaded

- **(i) By design, not a bug.**
  - The gateway is smg (`smg-project/smg`, pinned `tokenspeed-smg==1.16.0.post20261204` in `python/pyproject.toml:80`).
  - smg's `model_gateway/src/server/health.rs` separates liveness and readiness. `/liveness` and `/health` stay 200 while the process is up. `/readiness` is the probe that returns 503 until a worker is ready, with per-model `ready`/`reason`; it also returns 503 while draining.
  - `serve_smg.py:245-247`: health checks stay on; on the ZMQ lane the probe is a local liveness check.
  - **Not verified locally:** I did not probe `/readiness` against our container.
- **Side observation (fact from our logs):** in `results/tokenspeed-moe-triton.log`, the scheduler hit SIGABRT (LLVM abort) about 13:42. The gateway kept answering ("No available workers" / health-probe WARN) until about 13:47:25, before the container exited. So a hard engine abort leaves the gateway up for about 5 min.
- **(ii)** In TokenSpeed, none. In smg: readiness work such as #8196 (open, "refuse readiness after unrecovered warmup transport failures"), #10254 (open), #9315 (merged). TokenSpeed docs never mention `/readiness`.
- **(iii)** Locally, switch `run.sh` `ready()` to `/readiness` (optional; the real-completion probe also works).
- **(iv) Not worth it.** At most a one-line docs mention of `/readiness`, which is low value.

## 7. patches/tokenspeed-dflash: DFlash tap capture for Qwen4

- **(i) Not on main, and deliberately disabled.**
  - `python/tokenspeed/runtime/models/qwen4_exp.py:947-949`: "Its backbone returns its own HC-width state, not the taps `layers_to_capture` names." followed by `supports_aux_capture = False`.
  - That was added by #2840 (`e815bc88f`, 2026-10-30, "refuse EAGLE3/DFLASH on targets that return no aux taps").
  - Since `5284403b5`, main changed `dflash.py` (+19) and `dflash2.py` (+63/-…) for Kimi-K3.1 gfx950 drafts (#4203) and FP8 head re-quant (#4231). `qwen4_exp.py` is unchanged.
- **(ii)** None for Qwen4 DFlash/DFlash2 or the RadixArk drafter (searched "dflash qwen4", "Dflash2 Qwen4", RadixArk). Related: #2575 (Muse Spark DFlash2 feature request, closed), #4038/#4084 (dflash batch-invariant), #3842 (dflash2 MLA prefill graphs, open).
- **(iii)**
  - Our patch: `f4a655569`, 1 file, +33/-2. `git merge-tree origin/main f4a655569` merges cleanly. It uses the existing helpers `capture_layer_input` / `notify_target_capture`.
  - It raises `NotImplementedError` under `--decode-monokernel`.
  - It changes the backbone return contract: taps replace the MTP HC state when capturing.
  - An upstream PR would need, per AGENTS.md: tests (e.g. `test/runtime/test_aux_capture.py`, `test_draft_target_wiring.py` from #2840), docs, and probably monokernel coverage or an explicit refusal.
  - Hardware-agnostic. Our DFlash2 serving also needed #8, which is SM120-specific.
- **(iv) Feature-request issue first** (template: "core features are developed and driven by the TokenSpeed core team ... we encourage fork"), linking the public RadixArk drafter and the tap layers. Only follow with a PR if invited. Medium value (DFlash2 ~1.6x code/math decode in our bench); medium-high effort for a mergeable PR.

## 8. DFlash drafter attention (XQA page 128 vs 256) and gpu-memory-utilization 0.75

- **(i) Not fixed on main.**
  - `tokenspeed-kernel/.../ops/attention/mha/flashinfer.py:251-259` registers `flashinfer_trtllm_mha_decode_with_kvcache` with `min_arch_version=ArchVersion(10, 0)` and no max.
  - On SM120, FlashInfer's `trtllm_batch_decode_with_kv_cache` falls back to XQA. XQA rejects page 256. Our log `results/tokenspeed-dflash-moe-triton-noslp.log:263`: "ValueError: Invalid page_size: 256, only 16, 32, 64, 128 are supported".
  - Same missing-upper-bound class as #2. On sm100-107 the trtllm-gen path is used, so the bug is SM120-only.
  - Utilization: 0.95 OOMs in the post-probe arena rebuild; 0.85 OOMs in `cuGraphInstantiate` during prefill-graph capture (`results/tokenspeed-dflash-triton-dattn-u85.log:429-467`, then a PyTorch "markCaptureEnd" assert). This is specific to a 96 GB card at 1M context.
- **(ii)** None found (searched xqa, "Invalid page_size", "page size 256", drafter attention).
- **(iii)** About 1 line (`max_arch_version`) for selection. The memory part is tuning, not a code fix.
- **(iv) Not worth it** (SM120-only; out of scope).

## 9. patches/tokenspeed-qsa: QSA block top-k launch config

- **(i) Not changed on main.**
  - `tokenspeed-kernel/.../ops/attention/qsa/cute_dsl.py:603-612` registers `cute_dsl_qwen4_exp_qsa_block_topk` for op `qsa_block_topk_stream` with `ArchVersion(10,0)..(10,7)` only. Everything else gets the portable `triton_qsa_block_topk_stream` (`qsa/triton.py:1948-1963`, vendors nvidia+amd).
  - gfx950 has its own gluon kernel (`qsa/gluon.py:145-150`).
  - So by registry, **sm90 (H100/H200, supported, and named in the Qwen4 recipe "Blackwell or Hopper") also runs the triton stream kernel.** Not measured.
  - Stock launch config is at `qsa/triton.py:1747-1750` (`query_group = gcd(q,4)`, `block_n = min(512, block_topk)`, `num_warps = 4 if query_group == 1 else 8`).
  - `triton.py` has no diff since `5284403b5`. Main's QSA changes (#4167, SM107 six-query FP8 prefill; `__init__.py` +61, `cute_dsl.py` +174) do not touch top-k.
- **(ii)** None on SM120/SM90 top-k tuning. Related merged: #2283 (bound score work + length-aware top-k), #2439 (separate CUDA top-k), #3348 (report unavailable native top-k), #2479. Open: #4215 (gfx950 QSA kernels).
- **(iii)** `patch --dry-run` of `qsa-topk-launch.patch` against main's `triton.py` applies cleanly. The upstreamable core is 3 lines (8 / 256 / 4). Our env toggle `TS_QSA_TOPK_STOCK` would have to go. AGENTS.md:74-75: "Derive launch parameters from inputs and hardware properties where possible", and "Verify the intended kernel is selected". A PR would need:
  - measurements on a supported arch (sm90). Our numbers are SM120-only: 94.0 → 86.3 s at 1M, identical selections.
  - an `assert_no_triton_compile`-style guard for the new `QUERY_GROUP_SIZE=8` specialization. Warmup currently compiles only the stock shape; we saw a 1.19 s in-request JIT.
- **(iv) Conditional PR.** Worth it only after an H100/H200 A/B shows a gain (e.g. a short RunPod rental). With SM120-only data, not worth it. If the A/B is done: a perf PR with the bench script (our `bench_topk.py`) and sorted-id selection equality as the test plan.

## 10. Host memory: snapshot pool and derived L2

- **(i) Intended and documented. Unchanged since `5284403b5`.**
  - `server_args.py:744-756` (field comment) and `:2112-2240` (`resolve_retraction_snapshot_options`): `--retraction-snapshot-max-requests` 0 derives to `max_num_seqs // attn_dp + decode_extra_slots`. Help text at `:4725-4775`.
  - L2: `--kvstore-ratio 2.0`, capped by the rank's host share. Log: "Capped the compact Host L2 from 93.17 GB to 6.81 GB per rank".
  - Our 5 × 64.9 MB LCM blocks per request is Qwen4's hybrid (GDN state) geometry, so the per-request image cost is model-specific.
  - All knobs already exist: `--retraction-snapshot-max-requests`, `--retraction-snapshot-host-gb`, `--retraction-snapshot-ratio`, `--kvstore-size`.
- **(ii)** Related: #2150 (snapshot retraction, merged), #2236, #3362 (decode-extra-slots), #4163 (NUMA binding). Closed unmerged: #2456 and #2675 ("pin the Host cache at its exact size"; closed in favor of #2803 / `PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:1024`), #3172 and #3030.
- **(iii)** No code change needed. A docs addition would be 2-4 lines in the Qwen4 recipe: host RAM footprint about 54 GiB non-reclaimable, reducible to about 30 GiB with `--retraction-snapshot-max-requests 16 --kvstore-size 2`, plus the trade-off (>16 suspended requests abort; smaller host prefix cache).
- **(iv) Optional add-on to the #5 docs PR.** Low value on its own; not a default-change proposal, since the derivation is deliberate.

---

## Contribution policy (exact lines)

- **CONTRIBUTING.md** ([link](https://github.com/lightseekorg/tokenspeed/blob/408d4a9eb282aee7131f355b42a0c90f53e8f152/CONTRIBUTING.md)):
  - L8: "the project is intentionally selective about external contributions"
  - Welcome list (L18-21): "obvious bug fixes", "small and verifiable production-needed features", "performance optimizations that fit the existing codebase style...", "documentation, tooling, and benchmarking improvements"
  - L23: "For larger features or architectural changes, consider starting with an RFC or design discussion before implementation."
  - Commit attribution: the `Commit trailers` CI requires every commit author and `Co-authored-by` email to resolve to a GitHub account. Bot accounts cannot be authors or co-authors.
  - L42: "`Signed-off-by` is a DCO attestation and remains subject to the DCO check." A `DCO` status check runs on PRs (seen on #4148). **No CLA** found.
- **AGENTS.md** (also loaded via CLAUDE.md; [link](https://github.com/lightseekorg/tokenspeed/blob/408d4a9eb282aee7131f355b42a0c90f53e8f152/AGENTS.md)). There is no explicit AI-contribution ban; AGENTS.md is written for coding agents.
  - L8: "The TokenSpeed core team designs and implements core features."
  - L91-92: "When creating commits, sign off on behalf of the author. Do not list AI agents as co-authors."
  - Public PRs: "Keep PR titles, descriptions, commit messages, diffs, comments, logs, and artifacts limited to public information. Never include private repository names or links..." Our private repo names must stay out.
  - Other requirements: tests for changed code; docs updated; run exactly `pre-commit run --all-files`.
  - L192: hardware scope (see gate).
- **CI enforcement:**
  - `.github/workflows/pr-commit-trailers.yml` fails commits with `Co-authored-by:` matching `Codex|Claude Code|noreply@anthropic.com|Cursor|Copilot`.
  - `pr-description-language.yml` auto-closes PRs whose description contains Han characters ("Please use English for the PR description.").
  - `pr-source-policy.yml` auto-closes fork PRs only from users with write access. Outside contributors can use forks, but fork PRs get no repo secrets, no automated Claude review, and skip some CI (AGENTS "Public pull requests").
  - `stale.yml`: stale after 14 days of inactivity, closed 3 days later. This killed #947, #948, #992 and #551.
- **PR template** (`.github/pull_request_template.md`): `## Summary` / `## Test Plan`; headings optional, but "Include change context and validation". `lightseek-bot` checks the description against the diff.
- **Issue templates:**
  - Bug: requires the supported-GPU checkbox, `tokenspeed env` output, and server + client repro.
  - Feature: "Problem and motivation" (production need, deployment scale), "Proposed solution", "Execution plan": "core features are developed and driven by the TokenSpeed core team. If after evaluation this is not on or planned for the roadmap, we encourage fork." Slack: http://slack.lightseek.org.
- **REVIEW.md:** the automated reviewer skips "Documentation-only PRs under `docs/**`".
- **GOVERNANCE.md:** core maintainers zhyncs, borontion, antiagainst, dongjiyingdjy, syuoni, LorrinWWW. The Qwen4 recipe author is tuanzhangCS (#4148); the NUMA-binding author is nperrin-fr (#4163, #2840).

---

## Ranked shortlist (value / effort, policy-adjusted)

1. **#5 Parsers: docs PR.** Add `--reasoning-parser qwen3_thinking --tool-call-parser qwen_coder` and the "no parser auto-selection" note to the Qwen4 recipe (`docs/recipes/models.md:1289-1317`). Tiny, hardware-agnostic, precedent in the same file (Qwen3.8), and backed by our func-phase evidence. Optionally fold in #10's host-RAM knobs.
2. **#4 SYS_NICE / seccomp: issue (or a small docs PR plus an error-message tweak).** A one-day-old regression from #4163 that hits any non-privileged container on supported GPUs. Clear repro and fix.
3. **#7 DFlash2 for Qwen4: feature-request issue.** Hardware-agnostic. The code is disabled on purpose (`supports_aux_capture = False`, #2840). Our 35-line patch merges cleanly, but the core team owns features, so offer the patch as a reference, not as a PR.
4. **#9 QSA top-k launch config: conditional perf PR.** Only after an sm90 A/B. Patch applies cleanly; sm90 runs the same triton kernel by registry.
5. **#2 / #8 missing `max_arch_version` on flashinfer_trtllm fp8 MoE and MHA decode.** 1-2 line capability fixes, but their only effect is on SM120. Expect closure; skip or a single tiny PR at most.
6. **Not worth it:**
   - #1 (SM120 build, out of scope)
   - #3 (Qwen4 recipe never sets SLP; only Inkling 2 does; recheck only if sm100 repro)
   - #6 (smg `/health` is liveness by design; `/readiness` exists)
   - #10 alone (documented, deliberate; fold into the #5 docs PR if anything)
