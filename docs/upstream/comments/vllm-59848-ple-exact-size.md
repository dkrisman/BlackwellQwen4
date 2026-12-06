<!-- Draft comment for vllm-project/vllm#59848 (open PR, "Pin the offloaded PLE table at its exact size"). Thread
state read 2026-12-06: no human review, only mergify conflict notices (last 2026-11-29). This is independent
confirmation on RTX PRO 6000 TP1, with a different implementation of the same idea; say so plainly. Paste below the
line. -->

---

Independent confirmation on a single RTX PRO 6000 Blackwell 96 GB (TP1). The rounding is still there on nightly, and an exact-size table measured as follows.

**The rounding on current nightly.** `Qwen/Qwen4-35B-A3B-FP8` with the default `cpu_offload` and `--max-model-len 1048576`. The PLE table is 19.07 GiB, and EngineCore's `/proc/PID/smaps` shows it as a 32.00 GiB pinned mapping. That holds on `vllm/vllm-openai:nightly` f8d35134 (2026-12-05) and on the `:qwen4` image (f247de72b).

**A/B.** Same bench, `:qwen4` image, TP1. Note: the exact-size side was **not this PR's code**. It routed the table through DeepSeek-V4.1's `_allocate_huge_page_storage` (exact-size anonymous mmap, `MADV_HUGEPAGE`, prefault, `cudaHostRegister`), behind `EngramConfig.use_thp`. So this confirms the idea and its effect, not this implementation.

| | stock (`pin_memory=True`) | exact size |
|---|---|---|
| PLE mapping | 32.00 GiB pinned | 19.07 GiB |
| non-reclaimable host (cgroup anon + shmem) | 57.0 GiB | 44.1 GiB (-12.9) |
| cold / warm boot | 162 / 116 s | 146 / 91 s |
| decode code / math / story (tok/s) | 264 / 258 / 168 | 264 / 258 / 168 |
| prefill 8K / 128K / 512K (tok/s) | 22.4K / 26.0K / 22.7K | 27.1K / 26.2K / 22.7K |
| 1M-token prompt | 55.7 s | 52.7 s |

Decode is unchanged, prefill is equal or slightly better, and boot is faster. 12.9 GiB matters inside a container memory limit. With the default `max_num_seqs` the process also pins 16 + 4 GiB of per-slot `UvaBuffer`s (#72161), so the host sits near 57 GiB before anything else runs.

I'd be glad to see this land default-on as it is here. The opt-in `use_thp` route I tested pulls a helper from `deepseek_v41` into Qwen4Exp, which is the wrong layering.

_AI-assisted (Claude Code). I checked the numbers against the raw logs._
