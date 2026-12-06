A note on option A, from testing it with images: lowering the 1M default to 128 slots exposes an engine-killing OOM on image input with the extensible KV cache. #72203 fixes it, so option A should land after that PR or together with it.

- **Setup:** one RTX PRO 6000 Blackwell (96 GB), nightly `c0e35334b`, `Qwen/Qwen4-35B-A3B-FP8`, `--max-model-len 1048576 --max-num-seqs 128`, default `gpu_memory_utilization`.
- **Failure:** the first 4096x4096 image after server start kills the engine in the vision encoder (`Tried to allocate 538.00 MiB ... 44.17 GiB allowed`). fp8 and nvfp4 KV alike.
- **Why today's default hides it:** at 1024 slots, the 1M-wide per-slot buffers raise the profiled activation peak to 4.18 GiB, which happens to cover the encoder. At 128 slots the peak is 1.21 GiB, and the sizing never measures the encoder (details in #72203).

With #72203 applied, 128 slots serve the same images and a 1M-token prompt:

| nvfp4 KV, 1M | KV cache | 4096x4096 images |
|---|---|---|
| 1024 slots (today's default) | 6,061,132 tokens | pass |
| 128 slots, stock | 7,024,853 | first image OOM |
| 128 slots + #72203 | 6,796,550 (+12% vs 1024) | 10/10 pass, plus 1M prompt and needle |

So option A still gains about 12% KV cache at 1M once the encoder is measured.

_AI-assisted (Claude Code). I checked the numbers against the raw logs._
