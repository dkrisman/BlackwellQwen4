Rebased onto main `b624cae81f`. The only conflict was in `tests/v1/worker/test_extensible_kv_cache.py`, where #54209 added a test at the same spot; both tests are kept.

#54209 also changed how the transient peak is read (`PeakTracker`, excluding compile spikes). The encoder sizing step goes through the same `_measure_sizing_step` / `record_transient_peak()` path, so it picks that up unchanged.

Tests re-run on the rebased tree (Python overlaid on nightly `c0e35334b`, RTX PRO 6000):
- `test_gpu_warmup_blocks.py` + `test_extensible_kv_cache.py`: 105 passed, 1 skipped, 1 failed. The failure, `test_adaptive_verification_profiles_against_the_final_cache`, fails the same way on main without this PR (no attention backend for adaptive verification on this setup).
- `test_encoder_runner.py` + `test_minicpmv.py`: 92 passed.
- `pre-commit run --from-ref main`: all hooks pass.

_AI-assisted (Claude Code). I checked the results against the raw output._
