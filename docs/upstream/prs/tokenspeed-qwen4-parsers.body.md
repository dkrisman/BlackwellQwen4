## Summary

The Qwen4-35B-A3B recipe commands set no `--reasoning-parser` or `--tool-call-parser`. `_args_with_default_model_parsers` in `serve_smg.py` has no Qwen entry, so those commands fall back to the passthrough reasoning parser and no tool-call parser. Replies then carry no `reasoning_content`, and tool calls come back unparsed (`tool_calls` empty, `finish_reason: stop`).

This adds `--reasoning-parser qwen3_thinking --tool-call-parser qwen_coder` to the three Qwen4 commands, along with the same "no parser auto-selection" note the Qwen3.8 section already has. Docs only.

## Test Plan

`Qwen/Qwen4-35B-A3B-FP8`, TokenSpeed built from source at `5284403b5` (`serve_smg.py` is unchanged on main since then), FP8 recipe command plus the flags below, single GPU. Four OpenAI-API checks:

| check | recipe as is | + `qwen3_thinking` / `qwen_coder` |
|---|---|---|
| thinking on, `reasoning_content` non-empty | FAIL (0 reasoning chars) | OK |
| thinking off (`enable_thinking: false`), plain answer | OK | OK |
| tool call, non-streaming | FAIL (`tool_calls` empty) | OK |
| tool call, streaming | FAIL (`tool_calls` empty) | OK |

`--reasoning-parser qwen3` with `qwen_coder` also passed all four. I picked `qwen3_thinking` to match the Qwen3.8 commands.

Caveats:
- The GPU was an RTX PRO 6000 (SM120), which is outside the supported list. Parser selection happens in the gateway and does not depend on the GPU.
- I did not run the AMD command. The flags are the same gateway options there.

`pre-commit run --all-files` passes.
