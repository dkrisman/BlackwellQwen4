== vllm hostmem-thp 2026-12-04T18:46:56-05:00
membudget: need 64 + margin 12 GiB vs MemAvailable 112.6 - capped headroom 23.0 = 89.6 GiB -> OK
cold boot: 146s, gpu 90266 MiB, host 60.67GiB / 64GiB
after bench: gpu 91482 MiB, host 60.82GiB / 64GiB
warm boot: 91s, gpu 90267 MiB, host 45.21GiB / 64GiB
