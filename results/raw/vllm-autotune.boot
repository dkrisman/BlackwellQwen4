== vllm autotune 2026-12-04T08:31:19-05:00
membudget: need 64 + margin 12 GiB vs MemAvailable 112.8 - capped headroom 23.9 = 88.9 GiB -> OK
cold boot: 152s, gpu 90258 MiB, host 57.34GiB / 64GiB
after bench: gpu 91478 MiB, host 57.52GiB / 64GiB
warm boot: 121s, gpu 90259 MiB, host 57.2GiB / 64GiB
