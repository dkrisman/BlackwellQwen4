== vllm base 2026-12-04T07:37:59-05:00
membudget: need 64 + margin 12 GiB vs MemAvailable 112.5 - capped headroom 17.5 = 95.1 GiB -> OK
cold boot: 171s, gpu 89741 MiB, host 57.61GiB / 64GiB
after bench: gpu 91266 MiB, host 57.78GiB / 64GiB
warm boot: 126s, gpu 89751 MiB, host 57.67GiB / 64GiB
