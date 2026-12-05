== vllm seqs128 2026-12-04T19:04:40-05:00
membudget: need 64 + margin 12 GiB vs MemAvailable 112.5 - capped headroom 23.2 = 89.3 GiB -> OK
cold boot: 121s, gpu 95219 MiB, host 27.16GiB / 64GiB
after bench: gpu 96435 MiB, host 27.32GiB / 64GiB
warm boot: 86s, gpu 95219 MiB, host 26.55GiB / 64GiB
