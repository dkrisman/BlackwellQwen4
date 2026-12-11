# BlackwellQwen4

Qwen4-35B-A3B at its native 1,048,576-token context on **one RTX PRO 6000 Blackwell (SM120, 96 GB)**: vLLM vs SGLang
vs TokenSpeed, each with MTP and with DFlash2 speculative decoding. Measured text speed, long context, concurrency,
images and video, and paired quality. Includes every config change and patch we needed beyond the published recipes.

- [RESULTS.md](RESULTS.md): full lab notebook (every arm, every number, why each flag exists)
- [UPSTREAM.md](UPSTREAM.md): which patches and fixes could go upstream, and how
- [compose.yaml](compose.yaml): all six stacks, one profile each; deviations from the recipes are marked `ours`
- [patches/](patches/): files mounted over the images (full file + `.patch` vs the image copy)
- [bench/](bench/): stdlib-only bench client, multimodal bench, quality suite runner
- [results/](results/): raw outputs of every run (`raw/`) and the paired quality summaries (`quality/`)

## Setup

| | |
|---|---|
| GPU | RTX PRO 6000 Blackwell Workstation Edition, 96 GB, SM120, power limit 450 W, driver 580.196.11 (CUDA 13.0) |
| host | Ryzen 9 7950X3D, 124 GiB RAM, Ubuntu 24.04, kernel 7.0, Docker 29.10; engines capped at 64 GiB host RAM |
| model | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) @96ea0a85 since 2026-12-10; results below use @4d35041f unless marked (only the 3 MTP shards and the README differ) (35B total / 3B active, 20B n-gram embedding table in host RAM, 2B MTP head, vision tower) |
| drafter | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) @cb9d9b2 |
| vLLM | `vllm/vllm-openai:qwen4` (0.1.dev26393+gf247de72b), digest `sha256:63a160da...`; the compose now defaults to the public `vllm/vllm-openai:nightly-c0e35334b8c4...` (same config passes, KV -4.5%; RESULTS.md "vLLM compose on the public nightly") |
| SGLang | `lmsysorg/sglang:qwen4` (0.5.24.dev1+gcd1dc28), digest `sha256:a574b8c4...`; the compose runs `local/sglang:qwen4-stack-3` = that digest + fork branch `qwen4-stack` (tag `bq4-2`, on `qwen4` @ `1aa4540d`), built by [docker/sglang-stack](docker/sglang-stack) |
| TokenSpeed | source build of lightseekorg/tokenspeed @5284403b5 for `12.0a` (published images had no SM120 build) |

## Verdict

- **SGLang**: best all-round. Fastest decode and concurrency, lowest host RAM, DFlash2 from the published image.
- **vLLM**: fastest prefill (1M prompt in ~51 s vs ~58 s), most KV room, least setup friction for text.
- **DFlash2** (any stack): ~1.6x on code and math vs the old MTP weights (410-485 tok/s single stream). No gain on prose, and 5-20% less
  aggregate throughput at 16 streams.
- **TokenSpeed**: works, but needed a source build plus 7 fixes on SM120, and has the slowest prefill (1M in 86 s
  after our kernel tune).
- **Quality**: same on SGLang and vLLM (paired, same items and seed). The engine choice is about speed and fit.
- **Multimodal under load**: both SGLang and vLLM crashed on concurrent or large media at their default memory
  settings. Fixed by our patches and config changes (below).

## Results

Current defaults, one cold boot per stack (2026-12-05, `results/raw/cmp-*`). TokenSpeed from 2026-12-04 runs. All with
the old MTP weights (@4d35041f), so the MTP columns understate current speed: see [New MTP weights](#new-mtp-weights).

### Text

| | SGLang DFlash2 | vLLM DFlash2 | SGLang MTP | vLLM MTP | TokenSpeed MTP | TokenSpeed DFlash2 |
|---|---|---|---|---|---|---|
| KV pool (tokens) | 6.69M | 7.26M | 3.07M | 7.12M | not compared | not compared |
| decode code/math, thinking off (tok/s) | **429-485** | 390-424 | 261-271 | 240-263 | 212-253 | 413-452 |
| decode prose, thinking off (tok/s) | 174-177 | 164-168 | 177-180 | 160-165 | 161-174 | 181-196 |
| prefill 128K (tok/s) | 22.7K | **26.3K** | 21.7K | 25.5K | 15.9K | 15.8K |
| 1M prompt, time to first token | 58.2 s | **51.0 s** | 61.6 s | 53.3 s | 86.3 s | 93.6 s |
| 128K repeat (prefix cache) | 0.0 s | 0.1 s | 0.0 s | 0.1 s | 0.1 s (2nd repeat) | 0.1 s (2nd repeat) |
| 4 / 8 / 16 streams, total tok/s | 445 / 714 / 1010 | 383 / 636 / 949 | 507 / 770 / **1251** | 460 / 705 / 1136 | 505 / 719 / 1119 | 422 / 658 / 984 |
| host RAM, non-reclaimable | ~26 GiB | 26.9 GiB | ~26 GiB | 26.5 GiB | 30.4 GiB | 30.3 GiB |

Tool calls (streaming and not), thinking split, thinking off and a passphrase needle at 50% of a 1M prompt pass on
every stack.

### New MTP weights

Qwen replaced the MTP head on 2026-12-07 (@96ea0a85). Parallel coding requests ([bench/codeconc.py](bench/codeconc.py),
2048 max tokens, 2026-12-10), old vs new weights by number of requests:

| total tok/s, old -> new | 1 | 8 | 16 |
|---|---|---|---|
| SGLang, thinking | 200 -> 210 | 846 -> 902 | 1239 -> 1339 |
| SGLang, thinking off | 264 -> 314 | 1105 -> 1354 | 1586 -> 1944 |
| vLLM, thinking | 222 -> 261 | 760 -> 816 | 1142 -> 1245 |
| vLLM, thinking off | 266 -> 322 | 977 -> 1158 | 1419 -> 1753 |
| TokenSpeed, thinking | 182 -> 255 | 725 -> 790 | 1074 -> 1167 |
| TokenSpeed, thinking off | 252 -> 299 | 942 -> 1112 | 1329 -> 1652 |

At 8-16 requests: +7-9% with thinking, +18-24% with thinking off, on all three engines. The 1-request column is two
requests per cell, so it is noisy. Tool calls, thinking split and the 1M needle pass; quality was not rerun (the
target weights are unchanged). DFlash2 does not use the MTP head. Full numbers: RESULTS.md "New MTP weights".

### Images and video

Seconds to first token (container CPU seconds where it matters). All answers correct on all four stacks.

| | SGLang DFlash2 | vLLM DFlash2 | SGLang MTP | vLLM MTP |
|---|---|---|---|---|
| 4096x4096 image (16.4K tokens) | 3.87 | 3.49 | 3.95 | 3.47 |
| 4 different 4096x4096 images at once (wall) | 14.0 | 13.2 | 14.1 | 13.8 |
| 120 s 720p video, cold / repeat | 3.11 / 1.95 (20 CPU s) | 1.37 / 0.73 (6 CPU s) | 3.21 / 1.97 | 1.43 / 0.76 |
| 30 s 1080p30 film clip, cold / repeat | 2.63 / 1.85 (17 CPU s) | 6.61 / 6.05 (31 CPU s) | 2.65 / 1.90 | 6.65 / 6.04 |
| 5 min 1080p video, cold / repeat | 9.74 / 7.16 | 8.39 / 9.76 | 9.53 / 7.11 | 23.3 / 11.7 |
| 4 x 2 min 1080p at once (wall) | 16.2 | 17.5 | 16.3 | 16.5 |
| 1M needle after all of the above | 56.2 | 48.9 | 59.8 | 51.1 |

No audio: the checkpoint has no audio encoder.

### Quality (SGLang DFlash2 vs vLLM DFlash2)

Judge-free paired suite ([bench/quality](bench/quality)), Qwen's recommended sampling, same items and seed on both,
paired bootstrap 95% CI.

| benchmark | SGLang | vLLM | delta [95% CI] |
|---|---|---|---|
| MMLU-Pro (2002) | 79.6 | 79.4 | -0.2 [-1.6, +1.2] |
| IFEval (541) | 78.7 | 77.8 | -0.9 [-4.3, +2.4] |
| MATH (500) | 91.2 | 92.6 | +1.4 [-0.8, +3.6] |
| GPQA Diamond x4, thinking off | 70.8 | 71.6 | +0.8 [-2.7, +4.2] |
| IFBench x2 | 30.2 | 30.5 | +0.3 [-2.7, +3.3] |
| mean of deltas | | | +0.27 [-0.92, +1.52] |
| GPQA Diamond x1, thinking on (32K) | 81.8 | 81.3 | -0.5 [-4.0, +2.5] |

Includes the KV formats (SGLang `fp4_e4m3_block16`, vLLM `nvfp4`). With thinking on, 7-9% of answers hit 32K on both.

## What we changed beyond the recipes

### vLLM

| change | why |
|---|---|
| `--max-model-len 1048576` pinned | the recipe's auto fit would silently pick less |
| `--max-num-seqs 128` | auto picks 1024 on a 96 GB GPU and sizes two pinned host buffers by slots x 1M (4 + 16 GiB); 128 frees them and adds 4.3 GiB of GPU KV |
| [patches/vllm-hostmem](patches/vllm-hostmem) + `--engram-config '{"use_thp": true}'` | the 19.1 GiB n-gram table is pinned through torch's host allocator, which rounds to 32 GiB; the patch uses vLLM's existing exact-size huge-page path. Host RAM 57 -> 26.5 GiB with the line above |
| `--gpu-memory-utilization 0.95` (MTP only) | the extensible KV cache caps torch at its startup-profiled peak, which misses the max-image vision encoder peak; one 4096x4096 image crashed the engine. 0.98 does nothing |
| `VLLM_HTTP_MAX_REQUEST_BODY_SIZE` 256 MiB, `SMG_VIDEO_MAX_INPUT_BYTES` 256 MiB, `SMG_VIDEO_MAX_DECODED_BYTES` 4 GiB | Rust frontend defaults dropped a 65 MB video upload (connection reset, no error) and rejected 2 min 1080p. Do not set `SMG_VIDEO_MAX_DECODE_PIXELS`: it counts every source frame and rejects all clips |
| [patches/vllm-dflash](patches/vllm-dflash) (DFlash2 only) | Qwen4 target needs aux hidden-state taps, the config gate allows only MTP/n-gram for Qwen4, and the sparse-attention indexer ring (12) does not divide the 2240 block (-> 16) |

### SGLang

| change | why |
|---|---|
| `--hybrid-cache-checkpoints-level 3` | Qwen4's linear-attention layers need a state snapshot at the cache cut point; level 2 hits on the 2nd repeat, level 3 on the 1st (128K repeat 4.7 s -> 0.04 s), no cost |
| DFlash2: `--kv-cache-dtype fp4_e4m3_block16` | the cookbook's BF16 KV gives 893K tokens (< 1M). FP4 works on the stock image; `nvfp4` is a different pool and crashes with an unhelpful `KeyError` (`qwen4-stack` rejects it at startup with a clear error) |
| DFlash2: `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1` + fa4 draft attention | the all-sliding-window drafter otherwise gets a KV slot per target token (14 GB) |
| DFlash2: 16 requests, `--mamba-max-states-per-path 4`, `--max-mamba-cache-size 128`, `--cuda-graph-max-bs-prefill 2048`, mem 0.91 | sizes the state pool and prefill graph for 1M: KV 893K -> 6.69M tokens at equal speed |
| video on CPU (`qwen4-stack` commit; was [patches/sglang-mmcpu](patches/sglang-mmcpu)) | stock decodes and resizes video on the GPU in the tokenizer process, outside the memory fraction; a 120 s clip crashed the server |
| ViT patch budget (`qwen4-stack`: upstream PR #55754 + our per-group pixel materialization; was [patches/sglang-vitchunk](patches/sglang-vitchunk)) | the vision encoder runs one pass over every new image in the batch; 4 max-size images at once crashed it at the default memory fraction. Split per patch budget, no speed cost. #55754 alone still OOMs the 2nd burst after a 1M prompt at mem 0.91 (it puts every image's pixels on the GPU first) |
| `--mm-attention-backend fa4` | 2.5x faster vision encoder than the default on 4096x4096 images |

### TokenSpeed

Source build for `12.0a`; MoE backend `triton` (no SM120 kernels for the recipe's backend); `TRITON_USE_SLP_VECTORIZER=0`
(LLVM abort on SM120); `cap_add: SYS_NICE` (pinned host pages call set_mempolicy); parsers `qwen3_thinking` +
`qwen_coder`; smaller host pools (54 -> 30 GiB); [patches/tokenspeed-qsa](patches/tokenspeed-qsa) (sparse top-k launch
tune, 1M 94 -> 86 s, identical selections); DFlash2: [patches/tokenspeed-dflash](patches/tokenspeed-dflash) (Qwen4
taps), triton drafter attention, `--gpu-memory-utilization 0.75`. Details in RESULTS.md.

## Run it

```bash
cp .env.example .env    # set QWEN4_ROOT
```

```bash
uvx --from huggingface_hub hf download Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e --local-dir $QWEN4_ROOT/Qwen4-35B-A3B-FP8
```

```bash
uvx --from huggingface_hub hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir $QWEN4_ROOT/Qwen4-35B-A3B-Dflash2
```

```bash
docker build -t local/vllm-openai:qwen4-dflash patches/vllm-dflash/
```

```bash
docker compose --profile sglang-dflash up -d
```

Then point any OpenAI-compatible client at `http://127.0.0.1:15184/v1`, model `qwen4`. Bench:
`bench/run.sh sglang-dflash mytag` (filler corpus for long prompts: `QWEN4_FILLER`, we used the AA-LCR texts),
multimodal: `bench/mm_media.py MEDIA --hd` then `bench/mm_bench.py http://127.0.0.1:15184/v1 MEDIA qwen4-sglang-dflash out.jsonl label`.

Image tags like `:qwen4` move; the digests above are what we measured.

## License

MIT for our code. Files under `patches/` are modified copies of Apache-2.0 files from vLLM, SGLang and TokenSpeed and
keep that license.
