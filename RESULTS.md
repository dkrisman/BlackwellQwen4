# Results and findings (2026-12-04 .. 2026-12-10)

Full lab notebook behind the README: every arm, the numbers, and why each non-recipe flag or patch exists.
`queueNN` / arm tags name run batches; their raw outputs are in `results/raw/` (`<stack>-<tag>.{jsonl,bench.txt,boot,hostmem}`).

Goal: serve Qwen4-35B-A3B on the three published recipe stacks (vLLM, SGLang, TokenSpeed) with MTP and the native
1,048,576-token window on the RTX PRO 6000 (SM120, 96 GB, PL 450 W), then compare speed and ergonomics.

## Sources

- Model card: https://huggingface.co/Qwen/Qwen4-35B-A3B (35B / 3B active + 20B n-gram embedding (PLE) + 2B MTP;
  40 layers = 10 x (3 GDN + 1 QSA); KV only on the 10 QSA layers, 2 KV heads x 256; native 1M; thinking on by default,
  `reasoning_effort` xhigh/high/low/off; sampling thinking 1.0/0.95/k20, off 0.7/0.8/k20/presence 1.5).
- vLLM recipe: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B (`.md?hardware=rtx_pro_6000`): image `vllm/vllm-openai:qwen4`,
  FP8, `--kv-cache-dtype nvfp4` (QAT-native), indexer KV fp8, MTP 3 with `index_share_for_mtp_iteration`, Rust frontend.
  PLE offloaded to host RAM by default (20.5 GB for FP8).
- SGLang cookbook: https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B: image `lmsysorg/sglang:qwen4`,
  cell rtxpro6000/fp8/mtp (verified): fp8 QSA indexer, FlashInfer GDN prefill+decode, bf16 SSM state, NEXTN 3/1/4.
  Default KV is FP4. DFlash2 (RadixArk/Qwen4-35B-A3B-Dflash2): the card names `radixark/sglang-day0-qwen4` (not public);
  the published `lmsysorg/sglang:qwen4` runs it as is.
- TokenSpeed recipe: https://lightseek.org/tokenspeed/recipes/models#qwen4-35b-a3b: `ts serve` FP8, MoE
  `flashinfer_trtllm` (Blackwell), `--kv-cache-dtype nvfp4`, MTP 3 steps. Qwen4 support landed 2026-12-03 (c9730a2092);
  newest Docker Hub tag is 2026-11-16 and `Dockerfile.nvidia` builds for 9.0a/10.0a/10.3a only, so we build from
  source: lightseekorg/tokenspeed @5284403b5, `CUDA_ARCH_LIST=12.0a`, MAX_JOBS 4 ->
  `local/tokenspeed:qwen4-5284403b5`.

## Assets

| what | where |
|---|---|
| checkpoint | `$QWEN4_ROOT/Qwen4-35B-A3B-FP8` = Qwen/Qwen4-35B-A3B-FP8 @96ea0a85 since 2026-12-10, @4d35041fcd before (56.1 GiB, public) |
| drafter | `$QWEN4_ROOT/Qwen4-35B-A3B-Dflash2` = RadixArk/Qwen4-35B-A3B-Dflash2 |
| images | `vllm/vllm-openai:qwen4`, `lmsysorg/sglang:qwen4`, `local/tokenspeed:qwen4-5284403b5`, overlays `local/vllm-openai:qwen4-dflash` (`vllm-dflash/`), `local/tokenspeed:qwen4-5284403b5-dflash` (`tokenspeed-dflash/`) |
| caches | `$QWEN4_ROOT/cache-<stack>` |
| results | `results/raw/<stack>-<tag>.{jsonl,bench.txt,boot,log}` |

Download: `uvx --from huggingface_hub hf download Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e --local-dir $QWEN4_ROOT/Qwen4-35B-A3B-FP8`

TokenSpeed build: `git clone https://github.com/lightseekorg/tokenspeed && cd tokenspeed && git checkout 5284403b5 && docker buildx build -f docker/Dockerfile.nvidia --build-arg MAX_JOBS=4 --build-arg CUDA_ARCH_LIST="12.0a" -t local/tokenspeed:qwen4-5284403b5 --load .`
(We built in a memory-capped buildx builder: the CUDA compile peaks high at MAX_JOBS 4.)

DFlash overlays (Python-only, seconds): `docker build -t local/tokenspeed:qwen4-5284403b5-dflash patches/tokenspeed-dflash/` and
`docker build -t local/vllm-openai:qwen4-dflash patches/vllm-dflash/`. Each dir holds the patched files + `qwen4-dflash.patch`
(diff against the image copy; local `.orig` copies are untracked: `docker run --rm --entrypoint cat <image> <path>`).

## Run

One stack at a time (each takes the whole GPU). `bench/run.sh <stack> [tag]` = cold boot timed to a real 1-token
completion, `bench/qwen4bench.py` (all phases), logs, stop, warm boot timed, stop. Long: run it under
`systemd-run --user` or tmux. `BENCH_ARGS` passes extra flags (e.g. `--phases depth --depths 1000`). Stacks: `vllm`
:15181, `vllm-dflash` :15186, `sglang` :15182, `sglang-dflash` :15184, `tokenspeed` :15183, `tokenspeed-dflash` :15185.
Env overrides are listed in compose.yaml (`TS_MOE_BACKEND`, `TS_TRITON_SLP`, `SGL_DFLASH_KV`, `VLLM_DFLASH_SPEC`, ...).
Engines run in a 64g memory cgroup (`mem_limit`), so a host-RAM blowup stays inside the container.

SGLang (both services) runs `--hybrid-cache-checkpoints-level 3` by default (`SGL_HC_LEVEL`, 2 = upstream default).
Qwen4's GDN layers hold recurrent state, which a prefix hit needs as a snapshot at the cut point. Level 2 snapshots only
request ends + branch points, so a repeated prompt first hits on its 2nd repeat; level 3 snapshots every prefill chunk
and hits on the 1st. hc3 run 2026-12-04: 128K repeat 4.7 s -> 0.04 s, prefill/decode/1M window unchanged.

Bench phases (`qwen4bench.py`, one client for all stacks, stdlib only): func (reasoning split, thinking off, tool call
stream + non-stream), decode (story/code/math x thinking off/on, 1024 tokens, 2 reps, recommended sampling), depth (8K,
32K, 128K (+2 prefix-cache hits), 256K, 512K, ~1M; salted, thinking off, 512 out), needle (passphrase at 50% of ~1M),
conc (1/4/8/16 streams), spec (/metrics lines before/after). Filler: AA-LCR texts (~12 MB).


## Results (2026-12-04, PL 450 W, one request unless noted)

Runs: vllm-{base,1m,autotune}, vllm-dflash-block, sglang-{base,warm,hc3}, sglang-dflash-{base,draftfp8,fp8kv},
tokenspeed-{moe-triton-noslp2,parsers-qwen3_thinking-qwen_coder}, tokenspeed-dflash-triton-dattn-u75. Failed boots kept
as `.boot`/`.log`; superseded runs in `results/aborted/`.

Decode tok/s (1024 max tokens, 2 reps; thinking off unless "on"):

| | vLLM MTP | vLLM DFlash2 | SGLang MTP | SGLang DFlash2 | TokenSpeed MTP | TokenSpeed DFlash2 |
|---|---|---|---|---|---|---|
| story | 164-171 | 152-171 | 174-176 | 169-170 | 161-174 | 181-196 |
| code | 243-250 | 321-411 | 267 | 412-485 | 212-241 | 429-452 |
| math | 255-256 | 401-405 | 264-270 | 413-419 | 242-253 | 413-429 |
| story on | 166-173 | 206-212 | 181-189 | 193-209 | 170-175 | 194-197 |
| code on | 188-198 | 223-245 | 199-201 | 267-274 | 179-180 | 254 |
| math on | 236-241 | 373-398 | 243-252 | 397-406 | 234-244 | 398-421 |

Long context and load:

| | vLLM MTP | vLLM DFlash2 | SGLang MTP | SGLang DFlash2 | TokenSpeed MTP | TokenSpeed DFlash2 |
|---|---|---|---|---|---|---|
| prefill 128K (tok/s) | 25.4-25.7K | 27.0K | 22.2-22.5K | 23.0K | 14.9K | 15.8K |
| 128K repeat (cache hit) | 0.1 s, 1st | 0.1 s, 1st | 0.04 s, 1st (level 3) | 2nd (level 2 run) | 0.1 s, 2nd | 0.1 s, 2nd |
| ~1M prompt (1,019,353 tok) | 51-53 s | 59.8 s | 60.9-61.2 s | 58.5 s (fp8 KV) | 93.2 s | 93.6 s |
| decode after 1M | 191-201 | 213 | 203-213 | 196 | 206 | 250 |
| needle @1M | OK | OK | OK | OK (fp8 KV) | OK | OK |
| conc 16 aggregate | 1131-1140 | 961 | 1168 | 953-969 | 1108 | 1037 |
| cold / warm boot | 152-171 / 121-126 s | 181 / 116 s | 126-136 / 86-90 s * | 146-157 / 86 s | 160 / 111 s | 116 / 101 s |
| GPU after boot | 89.7 GB | 82.8 GB | 84.1 GB | 95.7 GB | 93.6 GB | 88.2 GB |
| host RAM (cgroup) | 57.6 GiB | 57.8 GiB | 25-33 GiB | 26-28 GiB | 54.7 GiB | 54.8 GiB |

\* SGLang first-ever boot 212 s (JIT/autotune cache fill); its first-run 8K/32K prefill also ran slow (5-13K) for the
same reason, so the table uses the warm-cache runs.

DFlash2 acceptance (mean accepted length): vLLM up to 3.20 on code/math, ~1.8 on story/long-prompt summaries; SGLang and
TokenSpeed similar by decode ratio. DFlash2 gives ~1.6x on code/math and nothing on prose, and costs 15-20% aggregate
at 16 streams (drafting is wasted work once batched).

vllm-base 1M/needle 400 = bench filler overshoot (chars/token guess too high, prompt > window); fixed at 3.02, rerun
as vllm-1m. Other arms: vLLM FlashInfer autotune on = no change (decode/prefill within noise, 1M 53 s). SGLang DFlash2 with fp8 draft
KV only (target BF16): decode a bit lower (350-424 code/math), still < 1M pool. SGLang level 3 vs 2: 128K repeat hits on
the 1st repeat (4.7 s -> 0.04 s), no prefill/decode/1M cost -> default.

Ergonomics (what each needed beyond the published recipe):

- vLLM MTP: nothing but `--max-model-len 1048576` pinned and a 64g cgroup (idles at ~55 GiB host: pinned PLE).
  Prefix hits on the 1st repeat out of the box. Least friction, fastest prefill.
- vLLM DFlash2: 3 patches in a Python overlay (`vllm-dflash/`): Qwen4 target exposes aux hidden states (mixed attention
  input at layers 20/24/28/32/36 = card 19..35 +1; `supports_eagle3` + `set_aux_hidden_state_layers`), `config.py` gate
  allows only mtp/ngram for Qwen4Exp -> add `dflash`, QSA ring capacity round_up(4 + 7, 4) = 12 does not divide the
  2240 block -> widen to the next divisor (16). BF16 draft KV fits 1M.
- SGLang MTP: cookbook as is + 1M window + metrics + `--hybrid-cache-checkpoints-level 3`. Lowest host RAM.
- SGLang DFlash2: published image works. The cookbook 0.85 mem fraction gives a BF16 KV pool of 892,736 tokens (< 1M;
  SGLang uses FP4 target KV only when draft KV is FP4 too, and FP4 draft KV fails graph capture); 0.89 OOMs at boot. 1M
  needs `SGL_DFLASH_KV=fp8_e4m3 SGL_DFLASH_DRAFT_KV=fp8_e4m3` (the default stays card BF16).
- TokenSpeed MTP: source build for SM120 + 4 fixes: MoE `triton` (no trtllm-gen cubins on SM120, cutlass fp8 MoE has
  no kernel), `TRITON_USE_SLP_VECTORIZER=0` (with it on, LLVM aborts "Cannot select v2i16" compiling the attention prologue kernel `_gqa_prologue_kernel` on SM120), `cap_add: SYS_NICE` (pinned
  L2 host pages call get/set_mempolicy, blocked by default seccomp), parsers `qwen3_thinking` + `qwen_coder` (recipe sets
  none, smg has no qwen4 table). The gateway's /health is liveness only and answers before the engine loads; `/readiness` is the ready probe (run.sh probes a real completion).
  Slowest prefill (1M in 93 s).
- TokenSpeed DFlash2: + tap-capture patch (`tokenspeed-dflash/`), `--drafter-attention-backend triton` (FlashInfer XQA
  max page 128, Qwen4 uses 256), `--gpu-memory-utilization 0.75` (0.95 OOMs in the post-probe arena rebuild, 0.85 in
  56-bucket prefill-graph capture). Best prose decode with DFlash2.

Verdict: SGLang = best all-round (fast decode, lowest host RAM, DFlash2 from the published image, level 3 fixes cache
hits). vLLM MTP = long prompts and many users (fastest prefill, best 1M, best batch). DFlash2 on any stack for
single-user code/math (~410-450 tok/s). TokenSpeed = least ergonomic (source build + 7 fixes), slowest prefill.

## Tuning (2026-12-04)

Goal: the sweet spot of code decode, prefill and footprint. Decision: PLE table stays in host RAM (VRAM costs more than
RAM); host-RAM fixes go after allocator waste instead (vLLM pins the 19.1 GiB table in a 32 GiB power-of-two block).

SGLang Triton fused-MoE tuning. Both SGLang services log "Using default MoE kernel config" (no shipped
`E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition,dtype=fp8_w8a8,block_shape=[128, 128].json`).
- image `local/sglang:qwen4-tune` = `sglang-moe-tune/` (+ ray), built via `docker build -t local/sglang:qwen4-tune patches/sglang-moe-tune/`
- `$QWEN4_ROOT/moe-tune/model/` = checkpoint JSONs with `architectures` renamed to
  `Qwen4ExpForConditionalGeneration` (the tuner's table lacks `Qwen4MoeForConditionalGeneration`)
- `bench/moe-tune.sh` (hours; run it detached)
  (4 batch-size groups, 1..16384, 24g container cap; finished groups are skipped on rerun)
- kernel cache: SGLang compiles into `/root/.cache/sglang/triton` (`SGLANG_CACHE_DIR`), lost with `--rm`, so each
  group paid a ~20 min compile pass (first batch size ~20 min, later ones ~7 min). moe-tune.sh now mounts
  `$QWEN4_ROOT/moe-tune/sglang-cache` there; seeded mid-group-1 by `docker cp` (2.0 GiB, 4824 kernels).
  group 1 was restarted once with the shared cache
- baseline (default config): 64 tokens 0.49 ms, 8192 tokens 1.61 ms per MoE layer, i.e. ~64 ms of a ~370 ms 8K
  prefill chunk (MoE ~17% of prefill)

SGLang MoE result (partial): tuned config loads ("Using MoE kernel config from /moe/..."; no `_down.json`, reuses the
up config) but prefill is flat vs sglang-hc3 (8K 22.2K, 128K 22.0K, 512K 19.6K tok/s; 1M 61.2 s vs 60.9 s), decode
within noise; a 16K chunk is flat too (1M 60.7 s). Prefill is not MoE- or chunk-bound. c32k (+ max-prefill 32768) shrinks the KV pool to 125,561 tokens, so 512K/1M are rejected: not viable at 1M. Verdict: keep SGLang defaults; the tuned config is harmless and stays mounted.

vLLM host RAM: the PLE table is `torch.empty(..., pin_memory=True)` (Qwen4ExpPLEPinnedHostEmbedding), and torch's
CachingHostAllocator rounds it up to a power of two (19.1 GiB -> 32 GiB block; vLLM's own DeepSeek code notes the same).
`EngramConfig.use_thp` exists but only DeepSeek reads it. Fix (ours): `patches/vllm-hostmem/ngram_embedding.patch`, mounted
over the image file in compose; with `VLLM_ENGRAM='{"use_thp": true}'` the table goes through DeepSeek's
`_allocate_huge_page_storage` (exact-size mmap, MADV_HUGEPAGE, prefault, cudaHostRegister); stock path otherwise.
Host THP is `madvise` (no host change needed). `hostmem.sh CONTAINER` = cgroup totals + per-process mappings >= 1 GiB
resident; run.sh now writes `<out>.hostmem` after boot and after the bench. A/B: queue13.sh (vllm hostmem-stock vs
hostmem-thp, same bench args as queue12).

vLLM host-RAM A/B result (2026-12-04, same bench args):

| | stock | use_thp (patched) |
|---|---|---|
| PLE mapping | 32.00 GiB pinned (/dev/zero) | 19.07 GiB, all THP |
| non-reclaimable (anon + shmem) | 57.0 GiB | 44.1 GiB (-12.9) |
| other pinned blocks | 16 + 4 GiB | 16 + 4 GiB (unchanged) |
| cold / warm boot | 162 / 116 s | 146 / 91 s |
| decode code / math / story | 264 / 258 / 168 | 264 / 258 / 168 |
| prefill 8K / 128K / 512K | 22.4K / 26.0K / 22.7K | 27.1K / 26.2K / 22.7K |
| 1M prompt | 55.7 s | 52.7 s |

docker stats "host" reads higher on the cold THP boot because memory.current includes reclaimable checkpoint page cache
(cgroup `file` minus `shmem`: 2.6 vs 17.1 GiB); warm boot 57.2 -> 45.2 GiB. Prefill equal or slightly better (THP
rows), decode identical.
Default flipped: compose `VLLM_ENGRAM` default is now `{"use_thp": true}`; `VLLM_ENGRAM={}` = stock.

16 + 4 GiB blocks attributed (diag boot, `diag/`): `diag/pinshim.c` is an LD_PRELOAD shim on cudaHostAlloc /
cudaMallocHost / cudaHostRegister that logs size + C + Python stacks to $QWEN4_ROOT/pintrace
(overlay `diag/compose.pintrace.yaml`; the Python-level `diag/sitecustomize.py` tracer caught nothing). Both are
`UvaBuffer` = `torch.zeros(pin_memory=True)` sized by max_num_seqs x max_model_len, and max_num_seqs auto-defaults to
1024 on a >= 70 GiB GPU:
- 4 GiB: `RequestState.all_token_ids` (v1/worker/gpu/states.py:37), 1024 x 1M x int32 = exactly 4 GiB
- 16 GiB: `RopeState.prefill_positions` (v1/worker/gpu/mm/rope.py:46), 1024 x 3 (mrope dims) x 1M x int32 = 12 GiB,
  rounded to 16
KV holds ~6 concurrent 1M requests and decode cudagraphs top out at 128 requests, so 1024 slots buy nothing here.
Knob `VLLM_MAX_SEQS`; 128 tested via queue14.sh (vllm seqs128, + conc phase) and made the DEFAULT:

| | stock (1024 slots, pin_memory PLE) | thp, 1024 slots | thp, 128 slots (default) |
|---|---|---|---|
| non-reclaimable host (anon + shmem) | 57.0 GiB | 44.1 GiB | **26.5 GiB** |
| pinned blocks | 32 + 16 + 4 | 19.07 (THP) + 16 + 4 | 19.07 (THP) + 2 |
| GPU KV pool | 50.74 GiB, 6.32M tok | same | 55.07 GiB, 7.33M tok (6.99x 1M) |
| decode code / math / story | 264 / 258 / 168 | 264 / 258 / 168 | 264 / 258 / 168 |
| 1M prompt | 55.7 s | 52.7 s | 52.5 s |
| conc 1 / 4 / 8 / 16 aggregate (vs vllm-base) | 170 / 468 / 696 / 1131 | - | 159 / 462 / 719 / 1115 |

Fewer slots also shrink per-slot GPU buffers (+4.3 GiB KV). Concurrency within noise up to 16 streams; above 128
concurrent requests the scheduler queues (decode cudagraphs stop at 128 anyway). Remaining small waste: the 1.5 GiB
mrope buffer rounds to 2 GiB (not worth a second patch).

Same two fixes on qwen4-vllm-dflash (queue15.sh, same bench args incl. conc), now its compose defaults:

| vllm-dflash | stock (1024 slots, pin_memory PLE) | fixed (THP PLE, 128 slots) |
|---|---|---|
| non-reclaimable host (anon + shmem) | 57.3 GiB | **26.9 GiB** |
| pinned blocks | 32 + 16 + 4 | 19.07 (THP) + 2 |
| GPU KV pool | 39.71 GiB, 4.42M tok (4.22x 1M) | **53.8 GiB, 7.26M tok (6.92x 1M)** |
| decode code / math / story | 330 / 365 / 155 | 330 / 364 / 155 |
| prefill 8K / 128K / 512K, 1M prompt | 27.9K / 27.3K / 24.0K, 49.9 s | 28.3K / 26.9K / 23.9K, 50.0 s |
| conc 1 / 4 / 8 / 16 aggregate | 164 / 368 / 642 / 956 | 165 / 371 / 627 / 957 |

The DFlash2 drafter keeps per-slot GPU buffers too, so 128 slots frees 14 GiB of VRAM for KV (+64% tokens).

TokenSpeed host pools (queue16.sh). Host = PLE 19.07 GB (already exact, cudaHostAlloc) + retraction snapshot pool
(`--retraction-snapshot-max-requests`, derived = max_num_seqs 80, 5 x 64.9 MB LCM blocks per request) + Host L2
(`--kvstore-size` GB, else `--kvstore-ratio 2.0` capped by the host share). Compose knobs `TS_SNAP_REQS` /
`TS_KVSTORE_GB`, defaults now 16 / 2:

| tokenspeed | stock (80 requests, L2 derived) | slim (16 requests, L2 2 GB) |
|---|---|---|
| snapshot pool / L2 | 25.95 GB / 6.88 GB | 5.19 GB / 1.95 GB |
| non-reclaimable host (anon + shmem) | 54.3 GiB | **30.4 GiB** |
| decode code / math / story | 248 / 251 / 167 | 254 / 247 / 165 |
| prefill 8K / 128K / 512K, 1M prompt | 17.0K / 16.1K / 13.3K, 93.5 s | 16.8K / 15.9K / 13.2K, 93.7 s |
| conc 1 / 4 / 8 / 16 aggregate | 162 / 479 / 744 / 1149 | 165 / 505 / 719 / 1119 |

GPU unchanged (pools are host-only). Not exercised by the bench: retraction (no KV overload at <= 16 streams) and the
L2 tier (128K repeats hit Device KV). Costs: > 16 simultaneously suspended requests abort instead of suspending; less
host prefix cache for sessions evicted from Device KV.

Same flags on tokenspeed-dflash (queue17.sh), now its compose defaults too:

| tokenspeed-dflash | stock (80 requests, L2 derived) | slim (16 requests, L2 2 GB) |
|---|---|---|
| snapshot pool / L2 | 25.76 GB / 7.34 GB | 5.15 GB / 2.00 GB |
| non-reclaimable host (anon + shmem) | 54.5 GiB | **30.3 GiB** |
| decode code / math / story | 426 / 415 (884 tok) / 177 | 419 / 358 (614 tok) / 175 |
| prefill 8K / 128K / 512K, 1M prompt | 17.2K / 16.1K / 13.3K, 93.4 s | 16.8K / 15.8K / 13.2K, 93.6 s |
| conc 1 / 4 / 8 / 16 aggregate | 182 / 437 / 691 / 1031 | 175 / 422 / 658 / 984 |

Math decode differs because the sampled answer differed (884 vs 614 tokens; DFlash acceptance is content-dependent).
Conc aggregates read 3-5% lower on slim (per-stream at 4 higher), single rep with sampled outputs; the pools are
host-only and the bench never retracts, so likely noise.
Recheck (queue18.sh, conc x3 per arm): stock 181 / 429 / 659 / 1021, slim 180 / 438 / 664 / 1020 mean aggregate tok/s: noise confirmed.

TokenSpeed 1M prefill (2026-12-04). Baseline 93.7 s (16.9K tok/s at 8K -> 10.9K at 1M; vLLM 22.4K -> 18.3K).
Sweep (queue19.sh, one knob via the `TS_EXTRA1` passthrough, depths 8K/512K/1M): `--chunked-prefill-size=16384`,
`--attention-use-fp4-indexer-cache`, `--indexer-logits-dtype=bfloat16` all no-ops (flags confirmed in server_args;
the indexer flags are DeepSeek DSA paths); `--kv-cache-dtype=fp8_e4m3` 88.7 s (-5%) but 8K -5% and half the KV.
Profile (`POST /start_profile` on the gateway, `{"output_dir":"/cache/prof/...","num_steps":2,"activities":["GPU"]}`;
traces in $QWEN4_ROOT/cache-tokenspeed/prof): a shallow 8K chunk = ~490 ms of kernels; a chunk ~800K
deep = ~940 ms, 46% in `_qwen4_exp_qsa_stream_block_topk_kernel` (44 ms per full-attention layer), absent when
shallow. That kernel = the whole depth falloff. Cause: the CuTe DSL top-k (`cute_dsl_qwen4_exp_qsa_block_topk`) is
registered for SM100-107 only, so SM120 gets the portable triton stream kernel (FP32 `input_precision="ieee"` dot +
per-tile bitonic sorts). Dispatcher (`tokenspeed_kernel/ops/attention/qsa/__init__.py`) chooses "stream" vs
"logits" (materialized scores + top-k select); envs `TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH` (auto|stream|logits) and
`TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB` (256) = compose knobs `TS_QSA_TOPK_PATH` / `TS_QSA_LOGITS_MB`.
Forced logits path (queue20.sh): 128K +2%, 512K OOM (2.56 GiB score buffer per layer call; KV pool owns the rest).
Microbench of the stream kernel alone (scripts in patches/tokenspeed-qsa/; 8192 rows, 4 heads x 128, top-k
512, causal frontier): 200K blocks (~800K tokens) 39.8 ms stock; best launch config 8-row groups / 256-wide tiles /
4 warps = 33.6 ms; 4K/25K/100K/250K blocks -17..-28%; selections identical in every case (sorted-id compare).
Scoring-only floor (same loop, running max, no sorts) 8-16 ms, so the per-tile sorts cost ~30 ms. A threshold-select
rewrite could reach ~20 ms (~-15 s at 1M, still behind SGLang/vLLM); not done. Launch config shipped as
`patches/tokenspeed-qsa/triton.py` (qsa-topk-launch.patch) mounted in both TokenSpeed services; `TS_QSA_TOPK_STOCK=1` = stock.
End-to-end A/B (queue21.sh, plain TokenSpeed MTP):

| tokenspeed | stock launch (4/512/8) | tuned (8/256/4, default) |
|---|---|---|
| 1M prompt | 94.0 s (10.8K tok/s) | **86.3 s (11.8K tok/s)** |
| 512K | 36.7 s | 35.3 s |
| 128K (repeat, no cache) | 6.6 s | 6.6 s |
| 8K | 16.8K tok/s | 16.5K tok/s |
| decode code / math / story | 246 / 252 / 161 | 240 / 244 / 162 (sampled outputs differ) |

The first 128K request on the tuned arm paid a 1.19 s in-request JIT of the QUERY_GROUP_SIZE=8 specialization (warmup
only compiles the stock shape); it persists in $QWEN4_ROOT/cache-tokenspeed/triton, so later boots skip it.
tokenspeed-dflash mounts the same file (same kernel; not separately A/B'd).

SGLang DFlash2 at hybrid-cache level 3 (queue22.sh, full bench). All earlier DFlash2 runs were level 2.
KV pools for reference: vLLM MTP 7.33M (NVFP4), vLLM DFlash2 7.26M, SGLang MTP 3.07M (fp4_e4m3_block16),
SGLang DFlash2 default `auto` = BF16 893K (< 1M: a full request is refused), fp8 target + fp8 draft 1.76M.
- nvfp4 target + bf16 draft: allocates 1.89M tokens, then dies in the first extend: DFlash2 prefill goes through
  `_forward_trtllm_sparse` -> `qwen_sparse_kv_extraction_compact_triton` (`qsa/sparse_attn.py:833`), whose `_compact_kv`
  triton kernel cannot take a float4_e2m1fn_x2 pointer (`KeyError: 'float4_e2m1fn_x2'`). FP4 KV also carries separate
  block scales, so a fix means porting the compaction, not a dtype view. Superseded 2026-12-05: see FP4 below.
- fp8 target + fp8 draft, level 3: works. 128K first repeat = cache hit (0.0 s). func 4/4 OK; decode code / math /
  story 464 / 417 / 180 (thinking on 293 / 385 / 204); prefill 8K 20.1K, 128K 22.9K, 512K 20.5K tok/s; 1M 58.2 s
  (17.5K tok/s), decode after 1M 218; needle @1M OK; conc 1 / 4 / 8 / 16 = 174 / 466 / 695 / 1000; GPU 95.8 GB after
  boot; host 25.8 GiB (anon 6.25 + shmem 19.54).

### SGLang DFlash2 sized for 16 requests, FP4 KV, draft ring, HiCache (2026-12-05)

KV pool sweep (boot only, `kvsweep.sh`, fp8 target + fp8 draft, level 3):

| arm | Mamba slots | KV tokens | free GPU after graphs | note |
|---|---|---|---|---|
| maxreq 47, mem 0.85 (old default) | 237 | 1,763,904 | 2.2 GB | intermediate SSM cache 11.25 GB scales with maxreq |
| maxreq 16, mem 0.85 | 237 | 2,385,216 | 7.0 GB | |
| maxreq 16, mem 0.88 | 254 | 2,570,688 | | full bench OK, 1M OK |
| maxreq 16, mem 0.90 | 265 | 2,694,976 | 2.3 GB | OOM on the 1M prompt (736 MiB alloc) |
| maxreq 16, mem 0.92 | 276 | 2,819,392 | | OOM on the first request |

FP4 KV. `--kv-cache-dtype nvfp4` is the generic trtllm NVFP4 pool; QSA's `_fp4_kv` only recognizes
`FP4E4M3Block16KVCacheMethod`, returns None, and the raw float4 pointer reaches `_compact_kv` (KeyError). Qwen4's own
format is `fp4_e4m3_block16` (Blackwell incl. SM120). Rules: draft KV must be `auto` (CLI refuses fp4 for the draft,
the Qwen4 override refuses any other explicit draft dtype); no HiCache / LMCache / PD with it. Corrected 2026-12-05
(upstream repro pass): stock SGLang runs `fp4_e4m3_block16` fine to 1M + needle. `get_raw_kv_buffer` hands the compact
kernel raw uint8 codes, so the byte-view patch we first wrote here was a no-op (its unit test fed float4 views, which no
real pool passes); it is gone. Only `nvfp4` crashes (generic pool, no scales -> float4 pointer -> KeyError).

Draft KV ring. The DFlash2 draft is 5 layers, all `sliding_attention`, window 2048, but SGLang gives it one KV slot
per target token: bf16 = 7.18 GB K + 7.18 GB V at 3.0M tokens, half the KV budget. `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1`
+ `--speculative-draft-attention-backend fa4` (ring backends: trtllm_mha = SM100 only, fa4 works on SM120) keeps a
per-request ring of window + verify block: 37,056 rows, 0.18 GB. Compose knob `SGL_DRAFT_RING`.

Full bench, maxreq 16, mem 0.88, level 3 (all func 4/4, needle @1M OK, 128K repeat = cache hit):

| arm | KV tokens | decode code / math / story | 128K / 1M prefill | 1M TTFT | decode after 1M | conc 1 / 4 / 8 / 16 |
|---|---|---|---|---|---|---|
| fp8 + fp8 draft | 2,570,688 | 398-415 / 408-472 / 157-166 | 22.8K / 17.5K | 58.2 s | 198 | 162 / 438 / 708 / 987 |
| fp4_e4m3_block16 + bf16 draft | 3,011,776 | 385-431 / 386-391 / 165-171 | 22.6K / 17.4K | 58.5 s | 203 | 156 / 454 / 708 / 1001 |
| fp4_e4m3_block16 + draft ring (fa4) | 5,516,480 | 410-415 / 393-407 / 180 | 22.8K / 17.4K | 58.5 s | 219 | 181 / 464 / 721 / 1021 |

FP4 + ring = 2.1x the fp8 pool at equal or better speed; vLLM DFlash2 (7.26M) is now 1.32x, not 3-4x.

HiCache (fp8 only; `--enable-hierarchical-cache --hicache-size=20`, 64g container cap, ~26 GiB engine baseline):
host pools = target KV 1.27M tokens, draft KV 1.27M, hierarchical Mamba 6.58 GB / 199 state slots (device 254). So
the GDN state is covered. Test `hicache_test.py`: 128K A cold 4.7 s, repeat 0.05 s, flood 4 x 919K, A again:
- write_through (default): 4.74 s, `#cached-token: 0`. Host pools smaller than device: write-through evicts A from host first.
- write_back: 4.80 s, cached 0. Level 3 stores a ~33 MB GDN state per 8K chunk (112 per 919K prompt); 448 states
  overflow device (254) and host (199) Mamba slots, so A's state is gone; KV without state is unusable.
- GDN reload (flood 900K + 900K + 245K, KV stays under the device pool, write_back): A again 0.05 s, cached 105,792.
  Metrics (`hicache_test.py` snapshots): the flood backed up 19 GDN states + 146,816 KV tokens to host and evicted
  7,552 device tokens; A's hit loaded back 7,490 KV tokens + its GDN state (`load_back_tokens_total`, host Mamba
  states 19 -> 20), 0 dropped. So the host tier does restore GDN state (Mamba transfer = sync torch fallback).
Takeaway: HiCache + GDN works mechanically; it pays only when the host pools are much larger than the device pools,
and the 64g cap leaves ~35 GB for them. FP4 KV refuses it, so it is fp8-only. Not a default.

### SGLang DFlash2 GDN-state slots (2026-12-05)

Level 3 keeps one GDN state (~31.5 MiB: ssm 30.1 + conv 1.4) per 8K prefill chunk with no per-path cap, so one 1M
prompt can hold ~124 of the 254 auto slots (7.8 GiB). One slot = ~5,450 FP4 KV tokens. Running requests need 5 slots
each. A KV hit is only usable up to the deepest kept GDN state. `rotation_test.py` (12 conversations x 128K, 3 rounds,
multi-turn; + a 512K document edited at 50% depth); FP4 + ring default, 16 req, mem 0.88:

| arm | slots | max running | KV tokens | rotation rounds 2-3 | 512K edit @50% | unchanged repeat |
|---|---|---|---|---|---|---|
| no cap (old) | 254 | 16 | 5,518,464 | 12/12, 0.07 s | 14.5 s (61% of 23.7 s cold) | 0.06 s |
| `--mamba-max-states-per-path 4` | 254 | 16 | 5,518,336 | 12/12, 0.07 s | 23.8 s (full recompute) | 0.06 s |
| cap 4 + `--max-mamba-cache-size 128` | 128 | 16 | 6,200,704 | 12/12, 0.07 s | 23.9 s | 0.07 s |
| cap 4 + 64 slots | 64 | 12 (capped) | 6,721,344 | 12/12, 0.07 s | 23.9 s | 0.07 s |

Cap 4 + 128 full bench = equal to the old default (func 4/4, code 432-444, 1M 58.4 s, needle OK, conc 16 994 vs
1018 t/s = run-to-run spread) -> default (`SGL_MAMBA_PATH_CAP`, `SGL_MAMBA_SLOTS`). Trade: an edit or divergence in
the middle of a long context recomputes the whole prompt (no mid-depth state left); continuing a conversation or
appending to a document still hits. Uncapped 128 slots would thrash: 12 x 128K = ~156 states > 128.

### SGLang DFlash2 prefill CUDA graph (2026-12-05, default: cap 2048 @ mem 0.91)

Breakable prefill graph: 58 shapes 4..8192 tokens, 4.0 GB, 46 s of boot; sits outside `--mem-fraction-static`, so
freed memory becomes KV only by raising the fraction. Current default (FP4 + ring + GDN cap 4/128, 16 req). Cache-hit
TTFT = rotation_test rounds 2-3 (12 x 128K, ~70 new tokens per turn); all arms: needle @1M OK, alive after 1M, 0 OOM.

| arm | mem | graph | KV tokens | free after boot | cold boot | cache-hit TTFT med / max | 8K / 128K / 1M prefill | 512K cold |
|---|---|---|---|---|---|---|---|---|
| base (old default) | 0.88 | full, 4.00 GB | 6,200,768 | 5.53 GB | 141 s | 0.07 / 0.08 s | 24.9K / 22.5K / 58.3 s | 23.72 s |
| off-90 | 0.90 | disabled | 6,529,088 | 7.07 GB | 129 s | 0.11-0.12 / 0.49 s | 24.6K / 22.5K / 58.2 s | 23.68 s |
| off-91 | 0.91 | disabled | 6,693,184 | 6.12 GB | 128 s | 0.11 / 0.12 s | 24.6K / 22.5K / 58.3 s | 23.72 s |
| cap2048-90 | 0.90 | <= 2048, 1.50 GB | 6,529,728 | 5.80 GB | 137 s | 0.07 / 0.08 s | 24.5K / 22.5K / 58.5 s | 23.79 s |
| **cap2048-91 (default)** | 0.91 | <= 2048, 1.47 GB | 6,693,696 | 4.87 GB | 138 s | 0.07 / 0.08 s | 7.7K* / 22.7K / 58.4 s | 23.83 s |

\* single 8K sample (0.8 s TTFT), likely a one-off; recheck before adopting.
Findings: the graph only speeds short prefills (no graph = +0.04-0.05 s per cache-hit turn, spikes to ~0.45 s);
8K-1M prefill is GPU-bound, identical in every arm. `--cuda-graph-max-bs-prefill 2048` keeps the short-turn speed,
frees 2.5 GB, and at mem 0.91 gives +493K tokens (6.69M, vLLM 7.26M = 1.08x) with no measured cost; its free
margin (4.87 GB) is below base's but above the 0.90 full-graph config that OOMed at 1M (~2.3 GB).
Full bench, cap2048 @ 0.91 (queue34) vs default: func 4/4; decode code 427-432 / math 412-421 / story 176 (default
432-444 / 415-431 / 178-180); thinking on equal; 8K 24.8K (the 7.7K was a one-off), 128K 22.9K, 512K 23.7 s, 1M 58.1 s;
needle OK; conc 1/4/8/16 = 180/469/713/1007 (default 179/470/710/994); 0 OOM; warm boot 75 s. Equal within noise
at 6.69M tokens -> default: `SGL_DFLASH_MEM` 0.91 + `SGL_PREFILL_GRAPH_MAX` 2048 (old: `SGL_PREFILL_GRAPH_MAX=8192
SGL_DFLASH_MEM=0.88`). Defaults-only boot: 131 s, KV 6,692,224 tokens, prefill graph 1.47 GB, 4.90 GB free.

### SGLang DFlash2 multimodal: image + video (2026-12-05)

Checkpoint = `Qwen4MoeForConditionalGeneration`, vision tower `model.visual` (27 layers, patch 16, merge 2) for image
and video; no audio encoder (SGLang drops an `input_audio` part silently, no error). SGLang loads it by default
(multimodal on, mm attention `triton_attn`). Pixel caps from the checkpoint: image 16.7M px (= 4096^2 = 16.4K tokens),
video 25.2M px total. Harmless boot warning: `Qwen4VLProcessor` lacks `_get_num_multimodal_tokens` -> decode+retokenize.

Bug at the defaults: video decode + resize run on GPU (NVDEC) in the tokenizer process, outside the mem fraction. A 120 s
720p clip took 4.1 GB there, then OOMed; the next image encode OOMed the scheduler and the container exited.
Fix (default): `patches/sglang-mmcpu/` patch = `SGLANG_VIDEO_PREPROCESSING_DEVICE` env on the processor mixin, compose sets
`cpu` (`SGL_VIDEO_DEVICE=` restores GPU). The token-space processor's `mm_process_config` device key does cover Qwen4 (its arch maps to a registered one), but
only with `--enable-token-space-processor` (not tested here). Upstream open PR sgl-project/sglang#54679 adds
`--mm-preprocessing-device cpu`, which would replace this patch.

Tests (`mm_media.py OUT` makes the media; `mm_test.py`, `mm_seq.py`, `mm_stress.py BASE_URL OUT`), cap2048 @ 0.91:

| test | result |
|---|---|
| 512^2 image | correct, TTFT 0.63 s; repeat 0.12 s (prefix cache keys on image) |
| 4096^2 image, small text | both texts read, 16.4K tokens, TTFT ~10 s (vision encoder) |
| 10 s video | numbers + colors in order, 2.3K tokens, 0.58 s |
| 120 s 720p video (CPU decode) | 12/12 scenes, 12.0K tokens, 3.7 s |
| fresh boot: video -> image -> 4x image -> video -> 1M needle | all OK; 1M 56.6 s after images |
| burst: 4 distinct 4096^2 images + 600 s video at once | all correct; images encode one at a time (34-53 s TTFT); 1M after OK |

Memory: scheduler 90.6 GB at boot -> 94.7 GB after max-image encodes (PyTorch cache, reused by later prefills);
GPU peak 97.0 of 97.9 GB with the desktop's ~1.1 GB. Fits, but no margin for more.

### SGLang DFlash2 multimodal A/B: video decode CPU vs GPU, vision attention triton vs fa4 (2026-12-05)

queue35, KV capped at 4M for headroom (`SGL_EXTRA1=--max-total-tokens=4000000`: free after boot 20.2 GB vs 4.9 GB
at the default), `mm_bench.py` on `mm_media.py --hd` media + bbb_30s. Repeat = prefix-cache hit, so its TTFT ~ decode
+ resize + hash only. CPU s = container cgroup CPU seconds for the request. All arms: 1M needle OK, answers correct.

Vision attention (`--mm-attention-backend`), CPU decode:

| test | triton_attn (default) | fa4 |
|---|---|---|
| 512^2 image TTFT | 0.53 s | 0.55 s |
| 4096^2 image TTFT | 9.93 s | 3.89 s |
| 4 distinct 4096^2 at once, wall | 38.5 s | 14.0 s |
| 5 min 1080p video cold TTFT | 11.7 s | 9.3 s |

Video decode (triton arms; GPU = stock NVDEC path, `SGL_VIDEO_DEVICE=`):

| clip | CPU: cold / repeat TTFT, CPU s | GPU: cold / repeat TTFT, CPU s | GPU: tokenizer-process VRAM |
|---|---|---|---|
| 120 s 720p synthetic | 3.24 / 2.26 s, 19 | 1.63 / 0.62 s, 2 | 10.4-14.0 GB |
| 30 s 1080p (bbb) | 2.77 / 2.28 s, 17 | 1.94 / 0.68 s, 2 | 10.7-12.0 GB |
| 5 min 1080p high-entropy | 11.7 / 7.2 s, 76-100 | OOM (asks 13.9 GiB with 11.8 free) | - |
| 4 x 2 min 1080p at once | 16.2 s wall, 151 | OOM (5.6 GiB each) | - |

GPU path: decodes every sampled frame at full res, then `torchvision resize` casts the whole clip to float32
(600 x 1080p frames = 13.9 GiB) in the tokenizer process, outside the mem fraction; the PyTorch cache keeps
~13.6 GB there afterwards. ~1.6 s faster per short clip, but unusable at 1080p/minutes and at the 0.91 default
(4.9 GB free). CPU stays default; costs ~1.6 s and ~17 CPU s per short clip, ~5-7 s per 5 min 1080p.
fa4 is 2.5x faster on large images, equal on small ones, no failures.
-> default `--mm-attention-backend ${SGL_MM_ATTN:-fa4}` (`SGL_MM_ATTN=triton_attn` = old). Defaults-only boot: 136 s,
KV 6,692,160 tokens, 4.89 GB free; mm_test all correct, 4096^2 image 3.92 s.

### fa4 vision attention on SM120, three models, vs triton_attn and sdpa (2026-12-06)

Stock `lmsysorg/sglang:dev` (bba82113, `vision.py` = main HEAD), only `--mm-attention-backend` changed. Raw:
`results/raw/fa4vision/` (`kernel_ab.py`, `img_bench.py`, `imgsum.py` + outputs). On SM120 the fa4 call runs through
the `fa4_sm120` forward-host bridge of the vendored FA4 CuTe interface.

Kernel (16 heads, bf16, non-causal varlen; ms; max abs err vs fp32 <= 0.009 fa4/sdpa, <= 0.013 triton):

| head dim | 1 image 65,536 patches: fa4 / triton / sdpa | 258 x 64-token segments: fa4 / triton / sdpa |
|---|---|---|
| 64 | 68 / 121 / 63 | 0.10 / 0.17 / 2.81 |
| 72 | 85 / 311 / 92 | 0.14 / 0.87 / 2.85 |
| 80 | 79 / 148 / 90 | 0.16 / 0.22 / 2.85 |
| 88 | 95 / 315 / 99 | 0.17 / 0.93 / 2.88 |
| 96 | 103 / 151 / 92 | 0.15 / 0.22 / 2.95 |
| 112 | 107 / 158 / 128 | 0.19 / 0.23 / 2.95 |
| 128 | 135 / 165 / 125 | 0.21 / 0.23 / 2.94 |
| 256 | 287 / fails (smem) / 275 | 0.41 / fails / 3.28 |

End to end (new image each time, after warmup; median TTFT of 3 / wall of 4 concurrent):

| model (ViT head dim) | 4096^2: triton / fa4 / sdpa | 4 x 4096^2: triton / fa4 / sdpa |
|---|---|---|
| Qwen3-VL-4B-Instruct (64) | 7.51 / 4.88 / 4.67 s | 40.0 / 24.3 / 23.1 s |
| Qwen3.8-27B-FP8 (72) | 29.29 / 10.62 / 11.19 s | 116.8 / 41.6 / 44.1 s |
| Muse-Glimmer-30B-NVFP4 (96) | 1.35 / 1.29 / 1.32 s (downsized ~4K tok) | 5.33 / 5.09 / 5.24 s |

Answers equal across backends (mm_test known-answer set + img_bench). Qwen3.8 120 s video TTFT 3.11 / 2.98 / 3.09 s.
`SGLANG_VIT_ENABLE_CUDA_GRAPH=1` + fa4 works on SM120 (Qwen3-VL-4B). With the ViT graph, the 120 s video OOMs in the
tokenizer-process torchvision resize under both backends (unrelated to attention; cause + fix in the next section). Open PR #53989 proposes sdpa as
the SM120 default; sdpa ~= fa4 end to end here, slower on many short segments, and needs a graph special case.

### vLLM compose on the public nightly (2026-12-06, run27)

`:qwen4` (f247de72b) is not public. Since vllm#72087 (NVFP4 QSA KV on SM12x), the Docker Hub tag
`vllm/vllm-openai:nightly-c0e35334b8c4c904f45bd41eea3035a6634377d4` serves the same config. The `vllm` profile now
defaults to it, with the hostmem overlay regenerated against its file (`patches/vllm-hostmem/ngram_embedding.nightly.py`;
nightly's copy changed, the patch applies unchanged, vllm#59848 still open). Every other "ours" flag is unchanged.
Rollback: `VLLM_IMAGE=vllm/vllm-openai:qwen4 VLLM_PLE_FILE=./patches/vllm-hostmem/ngram_embedding.py`. The `vllm-dflash`
profile stays on its `:qwen4`-based overlay image. Raw: `results/raw/run27/`.

| | nightly c0e35334 | `:qwen4`, 128 slots (run22 table; KV at util 0.95 from queue36/37) |
|---|---|---|
| KV pool (util 0.95, 128 slots) | 6,802,611 tok | 7.12M |
| func | 4/4 | 4/4 |
| decode story / code / math, thinking off | 179-192 / 267 / 259-275 | 168 / 264 / 258 |
| 1M prompt (1,019,353 tok) | 54.5 s, needle OK | 52.5 s, needle OK |
| conc 1 / 4 / 8 / 16 aggregate | 180 / 481 / 711 / 1128 | 159 / 462 / 719 / 1115 |
| 2 x (1 + 4 parallel 4096^2), mm_test incl. 120 s video | all correct, engine healthy | pass |
| host RAM (cgroup anon + shmem) | 26.6 GiB | ~27 GiB |

### ViT CUDA graph memory on SM120: the video OOM above, root cause and fix (2026-12-06)

Cause: `ViTCudaGraphRunner` (main) captures one graph per exact `(seq_len, cu_seqlens)` layout, each with its own private
pool and buffers, never freed. Every new image size grows the scheduler outside the static fraction until the tokenizer
process's GPU video resize has no room. Open PR sgl-project/sglang#52138 replaces it for the Qwen3-VL tower with 12
token-bucketed graphs (256-4096 tokens, one shared pool, larger batches eager) but allows only `fa3`.
Test (`results/raw/vgmem/`): Qwen3-VL-4B, fa4, `SGLANG_VIT_ENABLE_CUDA_GRAPH=1`; 24 distinct image sizes, 4 repeats,
120 s video. PR files mounted over the dev image, with `"fa4"` added to the backend tuple.

| arm | scheduler GiB boot / after 24 sizes | 120 s video | answers = eager | median TTFT, images <= 1024^2 |
|---|---|---|---|---|
| graph off (eager) | 79.6 / 80.6 | ok, 1.68 s | - | 0.070 s |
| graph on, main runner | 79.6 / 85.6 | HTTP 500 (tokenizer GPU resize OOM) | 22 / 29 | 0.075 s |
| graph on, #52138 + fa4 | 79.7 / 80.9 | ok, 1.69 s | 29 / 29 | 0.065 s |
| graph on, main runner + #54445 | 79.6 / 85.6 | ok via CPU retry, 3.52 s | 23 / 29 | 0.075 s |

The PR's unit test with `VisionFlash4Attention`: 6 passed, all layouts bit-identical to eager. 12 graphs = 266 MiB.
First image 9.3 s vs 5.4 s eager (all buckets captured on it). #54445 rescues the request but the scheduler keeps
growing (+2.8 GiB for the video's graph). Our stacks do not set the ViT graph env, so nothing to deploy; upstream
form = data comment on #52138, posted 2026-12-06 (issuecomment-7460862179).

### SGLang #55754 (ViT patch budget) on the #55738 repro (2026-12-06, run28)

Kylinny's PR (head 5f265d91) bounds pre-merge patches per ViT forward (`SGLANG_VIT_MAX_PATCHES`, default 65536), the
fix proposed in #55738. Tested on `lmsysorg/sglang:dev` bba82113 + the PR's `qwen3_vl.py` (its `environ.py` line
hand-added), Qwen3.8-27B-FP8, `--context-length 262144 --mem-fraction-static 0.91`, ~200K prompt then 2 x (1 + 4
parallel 4096^2). Script `bench/repro-upstream/run28.sh`, raw `results/raw/run28/`.

| arm | round 1 single / 4 parallel | round 2 single / 4 parallel | after |
|---|---|---|---|
| PR default (65536) | 29.2 s / 4/4 correct, 116.1 s wall | 9.5 s / 4/4 correct, 27.7 s wall | alive |
| PR, `SGLANG_VIT_MAX_PATCHES=0` | 29.3 s / HTTP 500 x4 | connection reset | dead (scheduler OOM, 1.05 GiB) |

Same timings as our own `sglang-vitchunk` patch (116.2 / 27.8 s), and cap 0 matches the stock failure. Once it merges,
`patches/sglang-vitchunk/` can go.

### SGLang vs vLLM: text, multimodal, quality (2026-12-05, queue36 + queue37)

All four stacks on current defaults, one cold boot each, PL 450 W. Scripts: `queue36.sh` (mm_bench first, then
qwen4bench full, then `quality.sh` on the DFlash2 pair), `queue37.sh` (vLLM redo after the fixes below).
Results: `results/raw/cmp-*`; quality logs `results/quality/ (paired summaries; raw inspect logs not committed, 346 MB)`.

Fixes the comparison forced (all in compose):
- SGLang (both): `sglang-vitchunk` patch. Stock runs ONE ViT forward over every uncached image in the batch;
  4 concurrent 4096^2 images OOM'd the scheduler at mem 0.91 (~4.9 GB free; queue35 at KV 4M had 20 GB and never
  saw it). Groups of <= `SGL_VIT_MAX_PATCHES` (65536 = one max image) per forward: 4 max images 14.0 s wall, same
  as unsplit at KV 4M. qwen4-sglang (MTP) also got CPU video decode + fa4 mm attention.
- vLLM MTP: `--gpu-memory-utilization 0.95` (`VLLM_GPU_UTIL`). The extensible KV cache (default on CUDA) caps torch's
  allocator at the profiled peak (`set_per_process_memory_fraction`, "42 GiB allowed"); the profile misses the
  max-image ViT transient, so one 4096^2 image OOM'd EngineCore. 0.98 = no-op (device-bound sizing still wins);
  0.95 withholds 1.44 GiB: KV 7.34M -> 7.12M. DFlash2 at auto 1.0 survives (its drafter raises the profiled peak).
- vLLM (both) Rust frontend limits: `VLLM_HTTP_MAX_REQUEST_BODY_SIZE` 256 MiB (stock dropped a 65 MB base64 5 min
  1080p upload as a broken pipe), `SMG_VIDEO_MAX_INPUT_BYTES` 256 MiB, `SMG_VIDEO_MAX_DECODED_BYTES` 4 GiB (stock 1 GiB
  rejected 2 min 1080p at 2 fps = 1.5 GB). Leave `SMG_VIDEO_MAX_DECODE_PIXELS` unset: set, it counts every source
  frame (120 s 720p30 = 2.65G px) and rejects all clips.
- Harness: a dead engine skips the text bench + quality (quality.sh hung 3.5 h retrying a dead server once).

Text (single request unless noted):

| | SGLang DFlash2 | vLLM DFlash2 | SGLang MTP | vLLM MTP |
|---|---|---|---|---|
| KV tokens | 6.69M | 7.26M | 3.07M | 7.12M |
| boot | 135 s | 157 s | 144 s | 127 s |
| decode code/math, think off | 429-485 | 390-424 | 261-271 | 240-263 |
| decode story, think off | 174-177 | 164-168 | 177-180 | 160-165 |
| decode code/math, think on | 265-429 | 261-379 | 190-258 | 189-241 |
| prefill 128K | 22.7K t/s | 26.3K | 21.7K | 25.5K |
| 1M TTFT | 58.2 s | 51.0 s | 61.6 s | 53.3 s |
| 128K cache hit TTFT | 0.0 s | 0.1 s | 0.0 s | 0.1 s |
| conc 4 / 8 / 16 aggregate | 445 / 714 / 1010 | 383 / 636 / 949 | 507 / 770 / 1251 | 460 / 705 / 1136 |

Func 4/4 and 1M needle OK on all four.

Multimodal (TTFT s / container CPU s; "w" = wall for 4 parallel; all answers correct on all four):

| | SGLang DFlash2 | vLLM DFlash2 | SGLang MTP | vLLM MTP |
|---|---|---|---|---|
| image 512 | 0.22 | 0.07 | 10.07 (first mm request, warmup) | 0.11 |
| image 4096^2 | 3.87 / 5.5 | 3.49 / 3.7 | 3.95 / 5.3 | 3.47 / 3.7 |
| 4 distinct 4096^2 | 14.0 w | 13.2 w | 14.1 w | 13.8 w |
| 120 s 720p cold / repeat | 3.11 / 1.95 (20 c) | 1.37 / 0.73 (6 c) | 3.21 / 1.97 | 1.43 / 0.76 |
| bbb 30 s cold / repeat | 2.63 / 1.85 (17 c) | 6.61 / 6.05 (31 c) | 2.65 / 1.90 | 6.65 / 6.04 |
| 5 min 1080p cold / repeat | 9.74 / 7.16 (88 c) | 8.39 / 9.76 (45 c) | 9.53 / 7.11 | 23.28 / 11.66 |
| 4 x 2 min 1080p | 16.2 w (151 c) | 17.5 w (145 c) | 16.3 w | 16.5 w |
| 1M needle after mm | 56.2 | 48.9 | 59.8 | 51.1 |

vLLM decodes video in the Rust frontend (CPU, 3-4x less CPU on synthetic clips, ~2x slower on bbb, a real 1080p
film clip); SGLang decodes in the tokenizer process on CPU (our patch). Repeat requests save little on either:
decode + resize dominate, the prefix hit only skips the ViT + prefill. vLLM MTP 5 min cold 23 s = one outlier
(DFlash2 on the same frontend 8.4 s).

Quality (DFlash2 pair; same items, sampler and seed; heretic-cloud quality-suite compare.py, paired bootstrap):

| benchmark | SGLang | vLLM | delta [95% CI] |
|---|---|---|---|
| MMLU-Pro 2002 | 79.6 | 79.4 | -0.2 [-1.6, +1.2] |
| IFEval 541 | 78.7 | 77.8 | -0.9 [-4.3, +2.4] |
| MATH 500 | 91.2 | 92.6 | +1.4 [-0.8, +3.6] |
| GPQA x4 (think off) | 70.8 | 71.6 | +0.8 [-2.7, +4.2] |
| IFBench x2 | 30.2 | 30.5 | +0.3 [-2.7, +3.3] |
| macro | | | +0.27 [-0.92, +1.52], non-inferior |
| GPQA x1 (think on, 32K) | 81.8 | 81.3 | -0.5 [-4.0, +2.5] |

No engine effect on quality (SGLang FP4 KV vs vLLM NVFP4 KV included). Thinking truncates 7-9% at 32K on both.
Quality suite ~54 min per stack at 16 connections.

Verdict: SGLang = faster decode (DFlash2 +5-15% code/math) and concurrency; vLLM = ~13% faster prefill (1M 51 vs
58 s), 0.6M more KV, faster image TTFT on small images and video on synthetic clips. Quality equal. Both need our
fixes for multimodal under load.

## New MTP weights (2026-12-10)

Qwen replaced the 3 MTP shards (31-33 of 33) of the FP8 checkpoint on 2026-12-07: @96ea0a85 vs @4d35041f. Other than
those shards only the model README differs. The compose and download command now use @96ea0a85; every MTP number elsewhere in
this file used @4d35041f. Same flags and images as compose.yaml, `bench/codeconc.py` (parallel coding tasks, 2048 max
tokens, 1 warm-up + 2 measured waves), total output tok/s by number of requests. Raw: `results/raw/mtp1207/`.

SGLang (MTP 3/1/4):

| | 1 | 4 | 8 | 12 | 16 | 32 |
|---|---|---|---|---|---|---|
| thinking: old | 200 | 557 | 846 | 1033 | 1239 | 1727 |
| thinking: new | 210 | 608 | 902 | 1128 | 1339 | 1858 |
| thinking off: old | 264 | 708 | 1105 | 1356 | 1586 | 2199 |
| thinking off: new | 314 | 846 | 1354 | 1678 | 1944 | 2672 |
| thinking, ~32K tokens of source in the prompt: old | 183 | 397 | 517 | 555 | 629 | 727 |
| thinking, ~32K tokens of source in the prompt: new | 194 | 421 | 537 | 624 | 644 | 767 |

vLLM (nightly c0e35334) and TokenSpeed (MTP 3):

| | thinking 1 | 8 | 16 | off 1 | 8 | 16 |
|---|---|---|---|---|---|---|
| vLLM: old | 222 | 760 | 1142 | 266 | 977 | 1419 |
| vLLM: new | 261 | 816 | 1245 | 322 | 1158 | 1753 |
| TokenSpeed: old | 182 | 725 | 1074 | 252 | 942 | 1329 |
| TokenSpeed: new | 255 | 790 | 1167 | 299 | 1112 | 1652 |

- SGLang: +5-9% thinking, +19-24% thinking off, +2-12% at ~32K context.
- vLLM and TokenSpeed at 8-16 requests: +7-9% thinking, +18-24% thinking off.
- 1 request = 2 samples per cell: noisy (TokenSpeed thinking 182 -> 255 is not a claim).
- New weights: func 4/4 and the 1M needle pass on all three; 0 request errors. Quality not rerun (target weights
  unchanged). Not remeasured: the decode, prefill, multimodal and KV tables above.

## History (lab log)

- 2026-12-04: compose + bench; downloads and the TokenSpeed SM120 build started.
- 2026-12-04: SGLang hybrid cache checkpoints level 3 made default after the hc3 arm.
- 2026-12-04: TokenSpeed fixes (triton MoE, SLP off, SYS_NICE, parsers; DFlash: triton drafter attention, util 0.75);
  compose defaults set to the working TokenSpeed config. SGLang DFlash2 1M via fp8 KV.
- 2026-12-04: vLLM DFlash2 overlay (aux taps, config gate, QSA ring) -> vllm-dflash service :15186. Results filled in.
- 2026-12-04: SGLang fused-MoE tune (moe-tune.sh, shared kernel cache after group 1): config loads, prefill/decode
  flat; 32K chunk breaks 1M (KV 125K). SGLang defaults kept.
- 2026-12-04: vLLM host RAM 57.0 -> 26.5 GiB: exact-size THP PLE table (vllm-hostmem patch, `use_thp` default) and
  max_num_seqs 128 (16 + 4 GiB UvaBuffers -> 2 GiB; KV +1.0M tokens). Blocks attributed with diag/pinshim.c.
- 2026-12-04: same fixes on vllm-dflash: host 57.3 -> 26.9 GiB, KV 4.42M -> 7.26M tokens, speed unchanged.
- 2026-12-04: TokenSpeed snapshot pool 16 requests + Host L2 2 GB default: host 54.3 -> 30.4 GiB, speed unchanged.
- 2026-12-04: same pool flags on tokenspeed-dflash: host 54.5 -> 30.3 GiB; conc recheck x3 = equal.

- 2026-12-04: TokenSpeed 1M prefill: QSA top-k kernel = whole depth falloff on SM120 (portable triton); tuned launch config 94.0 -> 86.3 s, exact same selections.
- 2026-12-04: SGLang DFlash2 level 3 verified (1st-repeat hits); default KV now fp8 target + fp8 draft (1.76M tokens; BF16 auto = 893K < 1M); nvfp4 target crashes in _compact_kv.
- 2026-12-05: SGLang DFlash2 at 16 requests: mem 0.88 is the 1M-safe ceiling (0.90 OOMs at 1M). FP4 KV works as
  `fp4_e4m3_block16` (+ draft auto); draft KV ring (fa4) frees 14 GB -> 5.52M tokens.
  HiCache restores GDN state from host (load-back verified by metrics) but misses under a 4 x 919K flood (host
  pools smaller than device). Defaults now maxreq 16 + mem 0.88.
- 2026-12-05: SGLang DFlash2 default = fp4_e4m3_block16 target KV + draft auto + draft KV ring (fa4 draft backend),
  16 requests, mem 0.88: 5.52M tokens. Defaults-only boot verified (ring on, fa4, func 4/4). HiCache needs the fp8
  override set in the compose comment.
- 2026-12-05: SGLang DFlash2 GDN states: per-path cap 4 + 128 Mamba slots default: KV 5.52M -> 6.20M tokens, multi-turn
  rotation hits unchanged, mid-document edits now recompute in full. 64 slots caps running requests at 12.
- 2026-12-05: SGLang prefill CUDA graph A/B (queue33): 2048-token cap at mem 0.91 = +493K tokens, short-turn TTFT
  unchanged; disabling the graph costs +0.04 s per cache-hit turn.
- 2026-12-05: full bench of cap2048 @ 0.91 (queue34) = default within noise -> new SGLang DFlash2 default
  (`SGL_PREFILL_GRAPH_MAX` 2048, mem 0.91): KV 6.20M -> 6.69M tokens (vLLM DFlash2 7.26M). Defaults-only boot verified.
- 2026-12-05: multimodal check: image + video work, no audio in the model. GPU video decode in the tokenizer process
  OOM-killed the scheduler at mem 0.91 -> `sglang-mmcpu` patch, video preprocessing on CPU by default; sequence and
  burst tests pass with 1M after.
- 2026-12-05: multimodal A/B (queue35, KV 4M): fa4 vision attention 2.5x on 4096^2 images; GPU video decode
  ~1.6 s faster on short clips but holds 10-14 GB in the tokenizer process and OOMs on 5 min 1080p even with 20 GB
  free -> CPU decode stays default.
- 2026-12-05: SGLang DFlash2 vision attention default = fa4 (`SGL_MM_ATTN`); defaults-only boot + mm_test verified.
- 2026-12-05: SGLang vs vLLM comparison (queue36/37), all four stacks on defaults: text + multimodal + paired quality.
  Fixes it forced: `sglang-vitchunk` (4 concurrent max images OOM'd SGLang at mem 0.91), vLLM MTP util 0.95
  (extensible KV cache caps torch below the max-image ViT peak), vLLM Rust frontend video/body limits. Quality equal
  (macro +0.27 [-0.92, +1.52]); SGLang faster decode/concurrency, vLLM faster prefill.
- 2026-12-10: checkpoint pin moved to @96ea0a85 (new MTP shards), measured on SGLang, vLLM and TokenSpeed MTP.
