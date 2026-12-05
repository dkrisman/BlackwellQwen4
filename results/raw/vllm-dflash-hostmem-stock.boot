== vllm-dflash hostmem-stock 2026-12-04T19:15:09-05:00
membudget: need 64 + margin 12 GiB vs MemAvailable 112.6 - capped headroom 23.2 = 89.3 GiB -> OK
cold boot: 177s, gpu 82793 MiB, host 57.65GiB / 64GiB
after bench: gpu 83999 MiB, host 57.83GiB / 64GiB
warm boot: 111s, gpu 82790 MiB, host 61.9GiB / 64GiB
