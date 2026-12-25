# Upstreaming: what, where, how (facts as of 2026-12-06)

Full per-candidate facts (upstream state with file:line, duplicate searches, change size, policy quotes):
[vLLM](docs/upstream/upstream-vllm.md) · [SGLang](docs/upstream/upstream-sglang.md) ·
[TokenSpeed](docs/upstream/upstream-tokenspeed.md). Research was read-only on 2026-12-05; what has since been filed or posted (by the user) is marked in the tables below.

## Baselines matter

None of the three images is upstream main:

- **vLLM** `:qwen4` = commit `f247de72b`, which is not public; it branched off main around 2026-11-27 and is about
  500 commits behind main `281bfa5e31`.
- **SGLang** `:qwen4` = branch `qwen4` @ `b69214f3` (open day-0 PR sgl-project/sglang#55182). Main has no Qwen4 FP4 KV
  code at all, so FP4 fixes target the `qwen4` branch.
- **TokenSpeed** we built from `5284403b5`. Its scope is sm90/sm100/sm103/sm107: SM120-only bugs get closed
  ("We don't plan to support sm120").

So every item needs a repro on the current upstream build, unpatched, before filing.

## Status of every patch and fix

SGLang patches now ship as a fork branch instead of whole-file mounts (2026-12-06): `qwen4-stack` = `qwen4` @ `b69214f3`
+ #55754 (cherry-pick, author kept) + per-group pixel materialization + `sglang-mmcpu` env + `sglang-qsa-kv4-gate`; tag
`bq4-1`; overlay image via `docker/sglang-stack/build-overlay.sh` (FROM the `:qwen4` digest, copies only the changed
`python/` files; refuses a ref not based on `b69214f3`). Verified on the DFlash config (`results/raw/sglang-stack/`):
tool call, mm_test incl. 120 s CPU video, 1M, 2 x (1 + 4 max images), `nvfp4` -> startup ValueError. Drop a commit when
its upstream lands.
Rebased 2026-12-06 onto `qwen4` @ `1aa4540d` = tag `bq4-2` (upstream added one commit, #55370: SM120 GDN target-verify
BV=8, Python only; the `:qwen4` digest did not move, so the overlay gains that file). A/B on the DFlash config
(`stack3-perf-s{2,3}`): decode story / code / math +3 / +8 / +3% (within the +-8% sampled spread), conc equal; full
functional set passes. Next base move: main after #55182 merges.

| ours | target | upstream state | action |
|---|---|---|---|
| `sglang-vitchunk` (one ViT pass for all images, OOM) | SGLang main | **filed #55738 (2026-12-06)**; reproduced on stock, 2 models: Qwen3.8-27B-FP8 with only `--context-length 262144 --mem-fraction-static 0.91`, ~200K prompt, then 4 distinct 4096x4096 images at once -> OOM, server down; patched passes. Also Qwen4 DFlash config. Default mem fraction (13-16 GB free) passes. Same on release 1.0.0 and on main (`dev` image); failing ViT call = 2 images (logged). Patch for main (`vitchunk-main.patch`) tested on main: fixes it, output = stock within boot-to-boot noise (16/16 tokens). Patch in upstream form (`SGLANG_VIT_MAX_PATCHES` = `EnvInt` in `environ.py`) rerun on main: default passes, `=0` OOMs like stock. CPU unit test (`vitchunk-test.patch`, 3 cases in the existing Qwen3-VL test file, knob via `envs` API): stock fails 3, patched 6/6. Issue filed | **PR after a maintainer responds on #55738** (patch + test ready) Kylinny opened **PR #55754** (head 5f265d91, same approach); **run28: PR fixes our repro**, cap 0 = stock OOM, timings = ours. Test comment POSTED 2026-12-06 (issuecomment-7462509499), `docs/upstream/comments/sglang-55754-test.md`. **Gap found 2026-12-06** (stack-1 vs stack-2): on Qwen4 DFlash @0.91 after 1M the PR alone OOMs the 2nd 4-image burst (every item's pixels are materialized before the bounded loop); + per-group materialization (fork commit `64709b0e03`) passes. Follow-up comment POSTED 2026-12-06 (issuecomment-7465570317), `docs/upstream/comments/sglang-55754-materialize.md` |
| vLLM `max_num_seqs` auto 1024 x 1M | vLLM main | **filed #72161 (2026-12-06)**; reproduced on nightly f8d3513 (fp8 KV): pinned host 16 + 4 GiB -> 2 GiB at 128, KV +15%; scales with max_model_len (+11.6% at 256K); Gemma 4 (no M-RoPE) +8.7%; `ngram_gpu` puts the 4 GiB on the GPU (KV +23%); throughput unchanged at conc <= 16. Draft fix (option A, default bounded to `2**27 // max_model_len`, + config and LLM-level tests) ready: on nightly 1M default = 128 slots, KV = the explicit-128 run. No issue | **issue with data**; no PR until a maintainer picks an approach (core default); draft A kept ready |
| `nvfp4` KV on SGLang crashes with `KeyError: 'float4_e2m1fn_x2'` instead of pointing to `fp4_e4m3_block16` | SGLang `qwen4` | reproduced on stock 2026-12-06 **at boot, no spec decoding needed** (decode graph capture); `fp4_mx_block16` gets a misleading attention-backend assert; 8-line ValueError gate in `patches/sglang-qsa-kv4-gate/` verified on the image | **filed #55739 (2026-12-06)**; PR on `qwen4` if asked |
| SGLang cookbook RTX PRO 6000 DFlash2 cell (892K pool < 1M, stale warning) | sgl cookbook | not fixed | **submitted #55744 (2026-12-06)**, Playground verified-cell form (`docs/upstream/cookbook/`): FP4 target + draft ring (fa4), run18 on stock: pool 893K -> 3.72M, 1M + needle OK; template labels did not apply; past submissions all closed, often by the inactivity bot |
| ~~`sglang-fp4kv`~~ (FP4 compaction byte view) | - | **not a bug**: stock `fp4_e4m3_block16` passes to 1M + needle; the kernel gets raw uint8, so the patch was a no-op | dropped |
| TokenSpeed Qwen4 recipe names no parsers | TokenSpeed docs | not fixed | #4276 (old `models.md`) closed 2026-12-06 by the docs restructure (#4278/#4284, per-model pages + `recipes.ts` builder). **Replacement opened as lightseekorg/tokenspeed#4294 (2026-12-06)** from fork branch `docs/qwen4-parsers-v2` (qwen4.md + recipes.ts, vitepress build + pre-commit pass), body `docs/upstream/prs/tokenspeed-qwen4-parsers.body.md`. #4294 closed for inactivity 2026-12-25 (no reopen right); rebased onto `ebe7d448d` (722a2d8c0), **replaced by lightseekorg/tokenspeed#5185 (2026-12-24)**, text `docs/upstream/prs/tokenspeed-qwen4-parsers-v3.*` |
| vLLM one max image OOMs the engine (extensible KV cap) | vLLM main | **reproduced on nightly c0e35334** (run22-23): fresh engine, `--max-num-seqs 128`, auto util, ONE 4096^2 image -> OOM in `encoder_runner.execute_mm_encoder` (538 MiB, "44.17 GiB allowed"), engine dead; fp8 and nvfp4 alike. Default 1024 slots pass (4.18 vs 1.21 GiB profiled peak: the 1M-wide per-slot buffers hide the ViT transient); util 0.95 passes. Earlier "not reproduced" ran 1024 slots only | **root cause found + fix ready (2026-12-06, run24-25)**: extensible KV cache sizing never measures the encoder (profile reports peak - end-allocated = 1.21 of 1.70 GiB; sizing steps text-only). Fix = encoder sizing step (`patches/vllm-mm-encoder-sizing/`, branch `fix/mm-encoder-kv-sizing` 5a97b9d0a8, merges onto main 66fd3b409b): 128 slots images + 1M pass, KV -3.2%; default slots unchanged; unit test fails stock / passes fixed. **PR OPENED 2026-12-06 as vllm-project/vllm#72203** (fork branch dkrisman:fix/mm-encoder-kv-sizing); text `docs/upstream/prs/vllm-mm-encoder-kv-sizing.*`; cites #72161; comment on #72161 linking it POSTED (issuecomment-7456851210, `docs/upstream/comments/vllm-72161-encoder-oom.md`) |
| vLLM main refuses NVFP4 KV on SM120 (`QSA NVFP4 is not supported on DeviceCapability(major=12, minor=0)`): the recipe's rtx_pro_6000 config only boots on the `:qwen4` image (it ships extra SM12x kernels) | vLLM main | **fixed on main by #72087** (Triton NVFP4 QSA path for SM11x-12x, stock FlashInfer pin; merged 2026-12-06 03:38Z, 4f086f584). #72026 closed as superseded. **Verified here 2026-12-06** (run22, nightly c0e35334): boots `QWEN4_EXP_QSA_TRITON [kv_cache=nvfp4]`; 128 slots KV 7,024,853 tok (-4% vs `:qwen4` 7.33M), func 4/4, 1M 54.8 s, needle OK, decode 270/261-277/179-193, conc 16 = 1132; auto slots 6.06M, all pass | data comment was on #72026 (issuecomment-7452719402); optional thank-you/data note on #72087. Unblocks recipe verification (needs a run of the exact generated command) |
| vLLM recipe: mark rtx_pro_6000 verified | vllm `recipes/models/Qwen/Qwen4-35B-A3B.yaml` | listed "supported" | **verified 2026-12-06 (run26/26b)** with the exact generated command on `:qwen4` f247de72b: 1M auto, GSM8K 0.958, MTP 2.29, images 10/10, key retrieval 9/9 to 1,037,851 tok (`results/raw/recipe-rtx-pro-6000/`). **PR vllm-project/vllm#72211 opened 2026-12-06, MERGED 2026-12-06 13:16Z** (branch `recipe/qwen4-verify-rtx-pro-6000` 8ba88baac5, text `docs/upstream/prs/vllm-recipe-qwen4-rtx-pro-6000.*`); needs verified label for CI |
| SGLang fa4 vision attention on SM120 (2.5x) | SGLang main | SM120 on triton_attn (#21595); **open PR #53989 proposes sdpa for SM120 on the premise that fa4 is unavailable there** (false on main: `fa4_sm120` bridge) | **checked 2026-12-06** (`results/raw/fa4vision/`, RESULTS.md "fa4 vision attention on SM120"): fa4 correct at head dims 64-256 (triton fails at 256); 4096^2 TTFT triton / fa4 / sdpa: Qwen3-VL-4B 7.51 / 4.88 / 4.67 s, Qwen3.8-27B 29.29 / 10.62 / 11.19 s; sdpa 8-28x slower than fa4 on many short segments (kernel), ~0.1 s end to end. **Comment POSTED 2026-12-06** (https://github.com/sgl-project/sglang/pull/53989#issuecomment-7460323256; draft `docs/upstream/comments/sglang-53989-sm120-vision-fa4.md`), not a new issue |
| SGLang ViT CUDA graph: unbounded per-layout cache -> video OOM | SGLang main | open PR #52138 (token-bucketed graphs, shared pool) gated to `fa3`; #54445 (CPU retry after GPU video OOM) | **checked 2026-12-06** (`results/raw/vgmem/`, RESULTS.md "ViT CUDA graph memory on SM120"): main runner +6.0 GiB over 24 image sizes, 120 s video HTTP 500; #52138 + `fa4` in the backend tuple: unit test bit-identical, +1.2 GiB, video ok, answers = eager 29/29; #54445 rescues only. **Comment POSTED 2026-12-06** (https://github.com/sgl-project/sglang/pull/52138#issuecomment-7460862179; draft `docs/upstream/comments/sglang-52138-vit-graph-fa4.md`) |
| SGLang drops `input_audio` silently | SGLang main | reproduced on main (run19-21): Muse-Glimmer-30B 200 + audio unused; Qwen3.8 400 via template raise; Qwen4 (qwen4 branch) silent too. Generic tokenizer-manager check (`patches/sglang-audio-reject/`) verified: 400 on Muse, Gemma-4-E2B audio unaffected | **FILED 2026-12-06 as sgl-project/sglang#55761** (`docs/upstream/issues/sglang-audio-drop.*`). CAOShurong: use `has_valid_data(obj.audio_data)`; jgjoe offers the PR. Reply POSTED 2026-12-06 (issuecomment-7461618221; agree, PR handed to jgjoe): `docs/upstream/comments/sglang-55761-reply.md` |
| TokenSpeed `SYS_NICE` / "get_mempolicy failed" (new since #4163) | TokenSpeed | affects all non-privileged containers, error does not name the cause; unchanged on main 42ec3329a, no dup (2026-12-06) | **filed lightseekorg/tokenspeed#4292 (2026-12-06)** (`docs/upstream/issues/tokenspeed-sys-nice.{title.txt,body.md}`): GPU-free repro verified (EPERM without SYS_NICE, rc 0 with it / seccomp unconfined); asks for an actionable error + docs line, offers PR. Body says found on RTX PRO 6000, repro is GPU-independent; stale bot 14+3 days |
| `tokenspeed-dflash` (Qwen4 taps) | TokenSpeed | disabled on purpose (`supports_aux_capture = False`, #2840); no dup; precedent #2575 (Muse DFlash2 request, stale-closed) | **filed lightseekorg/tokenspeed#4293 (2026-12-06)** (`docs/upstream/issues/tokenspeed-qwen4-dflash.{title.txt,body.md}`): decode MTP vs DFLASH table, cleaned patch inline (applies to main 42ec3329a, not re-run there); stale bot 14+3 days |
| `tokenspeed-qsa` (top-k launch tune, 1M 94 -> 86 s) | TokenSpeed | Hopper uses the same triton kernel | PR only after an H100/H200 measurement |
| `vllm-dflash` ring fix | vLLM | **merged** (#71242, same value) | drop when we move to a newer image |
| `vllm-dflash` aux taps + `dflash` gate | vLLM | **open PR #66787** (+ issue #56088) | **data comment posted 2026-12-06** (issuecomment-7452700311); no new PR |
| `vllm-hostmem` (exact-size PLE pinning) | vLLM | **open PR #59848** (same fix, default on, tested on RTX PRO 6000); nightly f8d3513 still pins a 32 GiB block | **data comment posted 2026-12-06** (issuecomment-7452717804); no new PR |
| `sglang-mmcpu` (video on CPU) | SGLang | **open PR #54679** (`--mm-preprocessing-device cpu`) | **data comment posted 2026-12-06** (issuecomment-7452718774); drop our env patch when it lands |
| SGLang level-3 checkpoints for 1st-repeat hits | SGLang | covered (#51901/#52720, fixes #55555/#52724) | none |
| Rust frontend `SMG_*` video knobs | smg-project/smg | defaults and pixel counting are documented behavior | none (body-limit reset without an error: only if it reproduces on main) |
| SGLang MoE tuner arch / token-space list | SGLang | did not reproduce / already filed (#55490, #55515) | none |
| TokenSpeed SM120 build, MoE + drafter arch bounds, SLP, /health | TokenSpeed | out of scope (SM120) or by design | none |

## Contribution rules that shape how

| project | AI-assisted work | other gates |
|---|---|---|
| vLLM | "Pure agent PRs are not allowed"; the human submitter must understand, defend and test every line; no duplicates; breaches "can result in automatic banning". AI disclosure + `Co-authored-by:` required | DCO sign-off, pytest summary + evals in the body, full CI only after a reviewer's `/ci run` |
| SGLang | no repo-wide ban; "Pure vibe coding PRs & naive changes without fully discussing are not welcomed" for core modules | fork PRs need a maintainer to add `run-ci` per push; `[Type] scope: title`; tests under `test/registered/unit/`; envs only via `environ.py`; > 5 stale open PRs get closed |
| TokenSpeed | allowed, but sign off as the human and no AI `Co-authored-by:` (CI rejects it) | DCO; selective intake (bug fixes, small features, perf, docs; RFC for bigger); stale bot 14 + 3 days |
| smg | no AI attribution anywhere (pre-commit hook) | |

## Repro pass (2026-12-05)

Stock upstream builds, none of our patches: SGLang `:qwen4` (= branch `qwen4` @b69214f3, unchanged), vLLM nightly
f8d3513 (2026-12-05). Scripts `bench/repro-upstream/` (`gaps.sh` = the gap-closing arms); outputs `results/raw/repro/`.

| arm | result |
|---|---|
| SGLang `fp4_e4m3_block16`, 8K-1M + needle + func | all pass -> FP4 patch dropped |
| SGLang `nvfp4` | `KeyError: 'float4_e2m1fn_x2'` on the first request |
| SGLang fp8 KV, fresh boot, 1 + 4 max images | pass (13.9 s) |
| SGLang default, 1M prompt, then 2 x (1 + 4 max images) | stock: 2nd burst OOM (1.27 GiB alloc, 228 MiB free), HTTP 500 x4; patched: pass |
| vLLM nightly, recipe flags (nvfp4) | refused on f8d35134; c0e35334 (with #72087): boots, 1M + needle OK, 6.06M KV (auto slots) / 7.02M (128) |
| vLLM nightly, fp8 KV, auto max_num_seqs vs 128 | pinned 16 + 32 + 4 vs 2 + 32 GiB; KV 3.74M vs 4.31M; 1 + 4 max images pass at auto slots (128 not image-tested then; run23: 128 OOMs) |
| SGLang Qwen3.8-27B-FP8, `--mem-fraction-static 0.91` only, 200K prompt, then 1 + 4 max images | stock: 4-image step OOM (1.05 GiB alloc, 1.03 GiB free), server down; patched: pass. Default mem: pass |
| SGLang main (`dev` = bba82113), Qwen3.8 + mem 0.91 | stock: OOM in a 2-image ViT call; patched: pass; grouped vs single-call output 16/16 tokens, max logprob diff 0.0165 (noise floor 0.0122) |
| SGLang Qwen4 MTP cookbook / minimal defaults, same sequence at 1M | pass (13.6 / 14.4 GB free after boot) |
| SGLang Qwen4 minimal + mem 0.91 | single image OOM after 1M, patched too (3.3 GB free: plain over-allocation) |
| vLLM nightly bench auto vs 128 | decode, prefill, 1M TTFT, conc 1-16 equal within single-rep spread |
| vLLM nightly 256K / 512K, Gemma 4 256K, ngram_gpu 1M | KV +11.6% / +11.7% / +8.7% / +23.2% at 128 |

## Suggested order (after the repro pass)

1. Issues: SGLang ViT OOM (**filed sgl-project/sglang#55738**), vLLM `max_num_seqs` at 1M (**filed vllm-project/vllm#72161**).
   Facts packets: [sglang-vit-batch-oom](docs/upstream/packets/sglang-vit-batch-oom.md),
   [vllm-max-num-seqs-1m](docs/upstream/packets/vllm-max-num-seqs-1m.md).
   Issue drafts (paste-ready body + title): `docs/upstream/issues/`; the SGLang standalone repro
   (`sglang_vit_oom_repro.py`) reproduces on stock main (`results/raw/repro/gap-sgldev-issue-repro.txt`).
2. SGLang ViT PR once the issue is acknowledged: patch (`environ.py` `EnvInt` + `qwen3_vl.py`) and CPU unit test
   ready in `patches/sglang-vitchunk/` (`vitchunk-main.patch`, `vitchunk-test.patch`).
3. Small issue: SGLang `nvfp4` on QSA (**filed sgl-project/sglang#55739**; `docs/upstream/issues/sglang-qsa-nvfp4-kv.{title.txt,body.md}`; gate patch
   `patches/sglang-qsa-kv4-gate/qsa-kv4-gate.patch` against `qwen4` @ b69214f3; raw `results/raw/repro/gap-sglq4-*`).
4. Docs: TokenSpeed parsers PR #4276 closed by docs restructure, **replaced by #4294**; SGLang cookbook verified-cell **submitted #55744** (2026-12-06). vLLM recipe verification
   unblocked: nightly c0e35334 (with #72087, which superseded #72026) serves the NVFP4 config (run22); next = run the exact
   generated recipe command.
5. Data comments: **all four posted 2026-12-06** (vLLM #66787, #59848, #72026; SGLang #54679); drafts in `docs/upstream/comments/`.
   #72026: offered a branch test; PR closed 2026-12-06, superseded by merged #72087 (no FlashInfer change needed); nightly verified (run22).

The submitter opens and defends every issue and PR personally. We prepare the repro data, branches and tests.
No private repo names (this one included) in anything posted upstream.
