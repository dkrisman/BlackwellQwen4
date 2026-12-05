membudget: need 64 + margin 12 GiB vs MemAvailable 115.0 - capped headroom 25.8 = 89.2 GiB -> OK
boot ok=1 129s mem=0.90 extra=--disable-prefill-cuda-graph
[2026-12-05 06:52:44 PID148] KV Cache is allocated. dtype: torch.float4_e2m1fn_x2, #tokens: 6529088, K size: 17.51 GB, V size: 17.51 GB
[2026-12-05 06:52:44 PID148] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 37056, K size: 0.09 GB, V size: 0.09 GB
[2026-12-05 06:53:59 PID148] max_total_num_tokens=6529088, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=16, context_len=1048576, available_gpu_mem=7.07 GB
