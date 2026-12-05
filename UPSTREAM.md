# Upstreaming: what, where, how (facts as of 2026-12-05)

Full per-candidate facts (upstream state with file:line, duplicate searches, change size, policy quotes):
[vLLM](docs/upstream/upstream-vllm.md) · [SGLang](docs/upstream/upstream-sglang.md) ·
[TokenSpeed](docs/upstream/upstream-tokenspeed.md). Read-only research; nothing was posted upstream.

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

| ours | target | upstream state | action |
|---|---|---|---|
| `sglang-fp4kv` (FP4 KV compaction crash on SM120) | SGLang `qwen4` | not fixed, no issue; patch applies; precedent #55622 (same byte view for FP8) | **issue + small PR** |
| `nvfp4` KV crashes instead of pointing to `fp4_e4m3_block16` | SGLang `qwen4` | no issue | fold into the PR above |
| `sglang-vitchunk` (one ViT pass for all images, OOM) | SGLang main | not fixed, no issue; applies to main | **issue + PR**, knob as `EnvInt` in `environ.py` (precedent `SGLANG_MINIMAX_VIT_TOKEN_BLOCK`) |
| SGLang cookbook RTX PRO 6000 DFlash2 cell (892K pool < 1M, stale warning) | sgl cookbook | not fixed | **cookbook PR** via the verified-cell template: fp8+fp8 now, FP4 + draft ring after the FP4 fix lands |
| vLLM `max_num_seqs` auto 1024 x 1M (4 + 16 GiB pinned host, 4.3 GiB KV, 14 GiB with DFlash) | vLLM main | unchanged on main, no issue | **issue with data**; no PR until a maintainer picks an approach (core default) |
| TokenSpeed Qwen4 recipe names no parsers | TokenSpeed docs | not fixed | **docs PR** (works on any GPU; host-pool knobs can ride along) |
| vLLM one max image OOMs the engine (extensible KV cap) | vLLM main | no issue; main says never set util < 1.0 | bug issue after a repro on a nightly (log hints at fragmentation) |
| vLLM recipe: mark rtx_pro_6000 verified | vllm `recipes/models/Qwen/Qwen4-35B-A3B.yaml` | listed "supported" | recipe PR after a run of the exact generated command (our runs added flags) |
| SGLang fa4 vision attention on SM120 (2.5x) | SGLang main | SM120 excluded from FA4 on purpose (#21595) | issue first; needs checks on other vision models |
| SGLang drops `input_audio` silently | SGLang main | no issue; another model already rejects it | issue + small PR (locate the drop point first) |
| TokenSpeed `SYS_NICE` / "get_mempolicy failed" (new since #4163) | TokenSpeed | affects all non-privileged containers, error does not name the cause | issue or docs PR + clearer error |
| `tokenspeed-dflash` (Qwen4 taps) | TokenSpeed | disabled on purpose (`supports_aux_capture = False`, #2840) | feature-request issue, patch as reference |
| `tokenspeed-qsa` (top-k launch tune, 1M 94 -> 86 s) | TokenSpeed | Hopper uses the same triton kernel | PR only after an H100/H200 measurement |
| `vllm-dflash` ring fix | vLLM | **merged** (#71242, same value) | drop when we move to a newer image |
| `vllm-dflash` aux taps + `dflash` gate | vLLM | **open PR #66787** (+ issue #56088) | optional data comment; no new PR |
| `vllm-hostmem` (exact-size PLE pinning) | vLLM | **open PR #59848** (same fix, default on, tested on RTX PRO 6000) | optional data comment; no new PR |
| `sglang-mmcpu` (video on CPU) | SGLang | **open PR #54679** (`--mm-preprocessing-device cpu`) | optional data comment; drop our env patch when it lands |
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

## Suggested order

1. Repro pass on current upstream builds, unpatched: SGLang `qwen4` branch (FP4 crash traceback, ViT OOM), vLLM
   nightly (single-image OOM, `max_num_seqs` buffers). Cheap, and it decides which items survive.
2. Issues first (vLLM `max_num_seqs`; SGLang FP4 crash; SGLang ViT OOM), each with our measured numbers.
3. Small PRs once an issue is acknowledged: SGLang FP4 byte view (+ clear `nvfp4` error), SGLang ViT patch budget.
4. Docs: TokenSpeed parsers, SGLang cookbook DFlash2 cell, vLLM recipe verification.
5. Data comments on the PRs that already cover our fixes (vLLM #66787, #59848; SGLang #54679).

The submitter opens and defends every issue and PR personally. We prepare the repro data, branches and tests.
No private repo names (this one included) in anything posted upstream.
