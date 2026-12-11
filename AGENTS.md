# AGENTS.md: repo orientation

What this is: a measured record of serving Qwen4-35B-A3B-FP8 at 1M context on one RTX PRO 6000 Blackwell (SM120,
96 GB) with vLLM, SGLang and TokenSpeed (MTP and DFlash2 each), plus the configs and patches that made it work.

- `compose.yaml`: six profiles, one GPU, run one at a time. Every non-recipe flag is marked `ours` with its reason.
  Paths come from `QWEN4_ROOT` (.env).
- `patches/<dir>/`: files mounted over image internals; each dir has the full file and a `.patch` vs the image copy
  (regenerate the `.patch` when the file changes: `docker run --rm --entrypoint cat <image> <path>` for the original).
  `vllm-dflash/` and `tokenspeed-dflash/` are Dockerfile overlays (build them first).
- `bench/`: `qwen4bench.py` (text, stdlib only), `codeconc.py` (parallel coding requests), `mm_*.py` (images/video), `quality.sh` + `quality/` (paired suite),
  `run.sh` (one stack end to end).
- `results/raw/`: raw outputs; `RESULTS.md` is the notebook that interprets them; `UPSTREAM.md` the upstream plan.

Rules:
- Numbers are measured, never estimated. A memory-relevant flag change means re-running the bench and updating
  RESULTS.md and the README tables together.
- Test multimodal at the default KV size, not a reduced one (a reduced pool hid two OOM crashes).
- No secrets in the repo; machine paths go in `.env`.
