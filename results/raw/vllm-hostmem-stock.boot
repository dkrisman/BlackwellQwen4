== vllm hostmem-stock 2026-12-04T18:39:50-05:00
membudget: need 64 + margin 12 GiB vs MemAvailable 112.5 - capped headroom 22.0 = 90.5 GiB -> OK
cold boot: 162s, gpu 90262 MiB, host 57.5GiB / 64GiB
after bench: gpu 91478 MiB, host 57.61GiB / 64GiB
warm boot: 116s, gpu 90262 MiB, host 57.18GiB / 64GiB
