membudget: need 64 + margin 12 GiB vs MemAvailable 115.6 - capped headroom 25.9 = 89.7 GiB -> OK
boot ok=1 136s video=gpu extra2=--mm-attention-backend=fa4 env=
[2026-12-05 09:35:08 PID148] Using fa4 as multimodal attention backend.
[2026-12-05 09:36:33 PID148] Capture target prefill CUDA graph end. elapsed=40.76 s, mem usage=1.47 GB, avail mem=21.65 GB.
[2026-12-05 09:36:51 PID148] max_total_num_tokens=4000000, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=16, context_len=1048576, available_gpu_mem=20.24 GB
gpu after boot: 77191 MiB
