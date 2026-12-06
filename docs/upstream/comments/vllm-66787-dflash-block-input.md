<!-- Draft comment for vllm-project/vllm#66787 (open PR, "Capture Qwen4Exp auxiliary states for PP speculative
decoding"). Thread state read 2026-12-06: last activity 2026-12-05; MKRWW proposed the HC-mixed block_input tap,
TensorRaya made the tap selectable. This adds one SM120 / PP1 / 1M-context data point for block_input. It is not an
hc_mean A/B; say so if asked. Paste below the line. -->

---

A data point for the `block_input` tap on SM120 at 1M context, in case it helps decide the default. PP1 only, and no `hc_mean` comparison, so this does not settle the A/B.

**Setup.** One RTX PRO 6000 Blackwell 96 GB (SM120), `vllm/vllm-openai:qwen4` (f247de72b) with a local port of the capture. For aux layer `id` it taps the HC-mixed attention input of decoder layer `id+1`, the same tap @MKRWW describes. It also adds `dflash` to the method allowlist and widens the QSA raw-key ring, which #71242 now does on main.
- Target: `Qwen/Qwen4-35B-A3B-FP8`, NVFP4 KV, `--max-model-len 1048576`.
- Draft: `RadixArk/Qwen4-35B-A3B-Dflash2`, K=7, BF16 draft KV, `"draft_sample_method":"probabilistic","rejection_sample_method":"block"`.
- Sampling: the model card's recommended settings (temperature > 0), 1024 output tokens, 2 reps.
- Baseline: MTP (`num_speculative_tokens: 3`) on the same image and card.

**Decode tok/s** (one bench session, ranges over reps)

| | MTP | DFlash2 (`block_input`) |
|---|---|---|
| code | 243-250 | 321-411 |
| math | 255-256 | 401-405 |
| story | 164-171 | 152-171 |
| code, thinking on | 188-198 | 223-245 |
| math, thinking on | 236-241 | 373-398 |
| story, thinking on | 166-173 | 206-212 |

**Long context and load** (same session)

| | MTP | DFlash2 |
|---|---|---|
| 1,019,353-token prompt | 51-53 s | 59.8 s |
| decode right after it | 191-201 | 213 |
| needle at 50% of ~1M | found | found |
| aggregate tok/s, 16 streams | 1131-1140 | 961 |

The 1M prefill difference is within the spread across sessions: a later DFlash2 run took 49.9 s.

**Acceptance.**
- Mean accepted length over a whole bench run (spec counters before vs after): 1 + 21,376 / 19,642 = 2.09, and 2.07 in a second run. Each run mixes prose and long-prompt summaries.
- Up to 3.20 on code and math, about 1.8 on story and summaries.
- That is below the 4.7-4.9 reported above for code. I sampled at the card's temperature and used probabilistic drafting, so the two numbers are not directly comparable.

The drafter keeps per-slot GPU buffers. At the default `max_num_seqs` (1024) the KV pool was 4.42M tokens; with `--max-num-seqs 128` it was 7.26M, with no speed change (that part is #72161, not this PR).

_AI-assisted (Claude Code). I checked the numbers against the raw logs._
