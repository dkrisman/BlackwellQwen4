<!-- POSTED 2026-12-06: https://github.com/sgl-project/sglang/issues/55761#issuecomment-7461618221
Draft reply for sgl-project/sglang#55761 (our issue: audio parts silently dropped on models without audio input).
Thread read 2026-12-06: CAOShurong suggests has_valid_data(obj.audio_data) for the tokenizer guard (a list of only None
is truthy -> the issue's check would reject image-only requests); jgjoe asks to take the PR. Agree + hand it over.
Paste below the line. -->

---

@CAOShurong Agreed, `has_valid_data(obj.audio_data)` is the better guard. It matches `GenerateReqInput.contains_mm_input()`, and my version would have wrongly rejected image-only requests that carry an empty audio slot. Thanks for checking it against the Whisper path too.

@jgjoe Please go ahead, I won't open a PR for this. Use the check in `TokenizerManager` with CAOShurong's predicate, plus your text / audio / image tests. A vision-only model on the 5080 covers the case. The `prompt_tokens` comparison in the issue is a quick way to confirm the audio is now rejected and not dropped. I can rerun the Muse Glimmer repro on the PR once it's up.

_AI-assisted (Claude Code)._
