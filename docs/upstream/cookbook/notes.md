Why change the published cell. On this card it gets a BF16 KV pool of 893,248 tokens (`max_total_num_tokens=893248`, `available_gpu_mem=2.26 GB`), so a full-context request is refused, though the page lists 1,048,576 native context:

```
Input length (1019353 tokens) exceeds the maximum allowed length (893241 tokens). This model's maximum context length is 893241 tokens on this server.
```

The cause is `--speculative-draft-kv-cache-dtype bf16`. An explicit BF16 draft dtype turns off the Qwen4 FP4 default for the target, and the draft gets one BF16 slot per target token.

What the proposed cell changes:
- Drops the draft dtype flag, so the target uses the default `fp4_e4m3_block16` KV.
- Turns on the draft KV ring with `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1` and `--speculative-draft-attention-backend fa4`. fa4 is the ring backend that runs on SM120; `trtllm_mha` is SM100 only. The draft is 5 sliding-window layers (window 2048), so the ring holds window + verify rows per request: 2,176 per request, 0.51 GB charged to the KV budget.
- Everything else is unchanged, including `--mem-fraction-static 0.85`. The Kimi K3.1 Pro cookbook already sets the same ring env for DFlash.

Results:
- **Published cell:** BF16 pool of 893,248 tokens; 1M prompt refused.
- **Proposed cell:** FP4 pool of 3,718,848 tokens; 1M prompt plus needle OK; reasoning split, thinking off, and tool calls (streaming and non-streaming) all correct with `--reasoning-parser auto --tool-call-parser auto`. No errors in the server log.

The current `warn` also looks stale. DFlash2 runs on the published `lmsysorg/sglang:qwen4` image with no patches: code decode is 399-465 tok/s here, against 267 tok/s for the MTP cell on the same card.

Notes:
- I ran the cell's flags as written. The model and draft were local copies of `Qwen/Qwen4-35B-A3B-FP8` and `RadixArk/Qwen4-35B-A3B-Dflash2` (paths in place of the HF ids), served with `--served-model-name`, `--host` and `--port` set by my launcher.
- Not covered: the `rtxpro6000 / nvfp4 / dflash2` cell (same draft-dtype flag, and probably the same fix, but I did not run it), and the DFlash2 strategy option's own flags and `note` (`qwen4.jsx` around lines 131-145). Those still pin `--speculative-draft-kv-cache-dtype bf16` and repeat the capture-change note for every GPU.
- FP4 KV with this recipe rules out HiCache, LMCache and PD, and the draft KV must stay `auto` (the CLI has no FP4 draft choice). Hence the new `warn`.

AI-assisted (Claude Code). I reviewed the cell and checked the numbers against the run logs.
