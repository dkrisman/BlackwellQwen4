"""Insert the unused-audio check into a tokenizer_manager.py (main or the dev image copy)."""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
helper_anchor = "def _reject_local_mm_without_encoder(*, mm_needs_remote_encoder: bool):"
helper = '''def _reject_unused_audio(request_obj, mm_inputs):
    """Reject audio that the model's processor did not turn into an audio item."""
    if not request_obj.audio_data or mm_inputs is None:
        return
    if not any(item.is_audio() for item in (mm_inputs.mm_items or [])):
        raise ValueError("This model does not accept audio input.")


'''
assert s.count(helper_anchor) == 1
s = s.replace(helper_anchor, helper + helper_anchor)
call_anchor = "                if mm_inputs and mm_inputs.input_ids is not None:\n                    input_ids = mm_inputs.input_ids\n"
assert s.count(call_anchor) == 1, s.count(call_anchor)
s = s.replace(call_anchor, "                _reject_unused_audio(obj, mm_inputs)\n" + call_anchor)
open(dst, "w").write(s)
