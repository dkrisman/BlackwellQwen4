== vllm-dflash hostmem-fixed 2026-12-04T19:22:54-05:00
membudget: need 64 + margin 12 GiB vs MemAvailable 114.7 - capped headroom 25.8 = 88.9 GiB -> OK
cold boot: 151s, gpu 94432 MiB, host 31.42GiB / 64GiB
after bench: gpu 95552 MiB, host 31.59GiB / 64GiB
warm boot: 86s, gpu 94432 MiB, host 27.66GiB / 64GiB
