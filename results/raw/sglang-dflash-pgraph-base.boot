membudget: need 64 + margin 12 GiB vs MemAvailable 115.0 - capped headroom 25.8 = 89.2 GiB -> OK
boot ok=1 141s mem=0.88 extra=--trust-remote-code
[2026-12-05 06:46:01 PID149] KV Cache is allocated. dtype: torch.float4_e2m1fn_x2, #tokens: 6200768, K size: 16.63 GB, V size: 16.63 GB
[2026-12-05 06:46:01 PID149] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 37056, K size: 0.09 GB, V size: 0.09 GB
[2026-12-05 06:46:24 PID149] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144,...], avail mem=10.61 GB
[2026-12-05 06:47:10 PID149] Capture target prefill CUDA graph end. elapsed=46.33 s, mem usage=4.00 GB, avail mem=6.61 GB.
[2026-12-05 06:47:29 PID149] max_total_num_tokens=6200768, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=16, context_len=1048576, available_gpu_mem=5.53 GB
