membudget: need 64 + margin 12 GiB vs MemAvailable 115.0 - capped headroom 25.8 = 89.2 GiB -> OK
boot ok=1 137s mem=0.90 extra=--cuda-graph-max-bs-prefill=2048
[2026-12-05 07:05:48 PID148] KV Cache is allocated. dtype: torch.float4_e2m1fn_x2, #tokens: 6529728, K size: 17.51 GB, V size: 17.51 GB
[2026-12-05 07:05:48 PID148] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 37056, K size: 0.09 GB, V size: 0.09 GB
[2026-12-05 07:06:11 PID148] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144,...], avail mem=8.71 GB
[2026-12-05 07:06:53 PID148] Capture target prefill CUDA graph end. elapsed=41.84 s, mem usage=1.50 GB, avail mem=7.21 GB.
[2026-12-05 07:07:11 PID148] max_total_num_tokens=6529728, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=16, context_len=1048576, available_gpu_mem=5.80 GB
