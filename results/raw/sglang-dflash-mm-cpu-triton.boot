membudget: need 64 + margin 12 GiB vs MemAvailable 114.5 - capped headroom 25.8 = 88.7 GiB -> OK
boot ok=1 134s video=cpu extra2=--trust-remote-code env=cpu
[2026-12-05 09:20:51 PID149] Using triton_attn as multimodal attention backend.
[2026-12-05 09:22:14 PID149] Capture target prefill CUDA graph end. elapsed=40.52 s, mem usage=1.47 GB, avail mem=21.65 GB.
[2026-12-05 09:22:32 PID149] max_total_num_tokens=4000000, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=16, context_len=1048576, available_gpu_mem=20.24 GB
gpu after boot: 77327 MiB
