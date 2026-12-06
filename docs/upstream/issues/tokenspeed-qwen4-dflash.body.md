### Checklist

- [x] I searched existing issues and open PRs before filing this request ("dflash qwen4", "DFlash2 Qwen4", "supports_aux_capture", RadixArk, "Qwen4-35B-A3B-Dflash2").

### Problem and motivation

`RadixArk/Qwen4-35B-A3B-Dflash2` is public (`DFlash2DraftModel`, 5 layers, block size 8, `target_layer_ids` `[19, 23, 27, 31, 35]`). TokenSpeed cannot serve it: `Qwen4ExpForConditionalGeneration` sets `supports_aux_capture = False` (#2840), because the backbone returns its own HC-width state for the MTP head, not the taps that `layers_to_capture` names. So `--speculative-algorithm DFLASH` is refused for Qwen4, and MTP is the only speculative option.

DFlash2 gives 1.6-2x single-stream decode on code and math compared with MTP. Measured with the patch below on one RTX PRO 6000 Blackwell (not a supported GPU, so treat these as indicative; the ratio, not the absolute numbers, is the point). Qwen4-35B-A3B-FP8, 1M context, 1024 output tokens, 2 reps, thinking off unless noted:

| decode tok/s | MTP (3 drafts) | DFLASH (this draft, 8-token verify) |
|---|---|---|
| code | 212-241 | 429-452 |
| math | 242-253 | 413-429 |
| story | 161-174 | 181-196 |
| code, thinking on | 179-180 | 254 |
| math, thinking on | 234-244 | 398-421 |
| decode after a 1,019,353-token prompt | 206 | 250 |
| 16 concurrent streams, aggregate | 1108 | 1037 |

The needle check at 1M passed with both. The same draft on SGLang and vLLM (vLLM with a similar tap patch) gave the same pattern: 1.3-1.8x on code/math, nothing on prose, and lower aggregate throughput at 16 streams (6% here, 15-18% there).

### Proposed solution

Capture the taps in the Qwen4-Exp decoder layers and return them instead of the MTP HC state when capture is on:
- In both Qwen4-Exp decoder layer types, call the existing `capture_layer_input` on the layer's mixed attention input (the output of `_prepare_attention`, after the hyper-connection mix). This is the point SGLang's Qwen4 DFlash capture reads. With the inherited `set_dflash_layers_to_capture` (+1 shift), the layers are 20/24/28/32/36.
- In `Qwen4ExpModel.forward`, collect them for `layers_to_capture`, call `notify_target_capture` when `ctx.target_capture_sink` is set, and return the taps in place of `[residuals[0]]` when capturing.
- Set `supports_aux_capture = True`, and refuse DFLASH under `--decode-monokernel` (those layers capture nothing).

The working patch is below: one file, +33/-2, against `5284403b5`. It also applies cleanly to main at `42ec3329a`, but I have not re-run it there (#4244 changed this file since).

A mergeable version would still need what AGENTS.md asks for: tests (e.g. extending `test/runtime/test_aux_capture.py` / `test_draft_target_wiring.py` from #2840), docs, and a decision on monokernel (capture there, or keep the explicit refusal).

Separately, on our SM120 card we also needed `--drafter-attention-backend triton` and `--gpu-memory-utilization 0.75`. Those are SM120-specific and not part of this request.

### Execution plan

The core team owns features, so I'm filing this as a request. If you'd take a PR built from the patch, with tests and docs, I can prepare one. Otherwise the patch is here for whoever picks it up.

<details><summary>Patch (against 5284403b5)</summary>

```diff
diff --git a/python/tokenspeed/runtime/models/qwen4_exp.py b/python/tokenspeed/runtime/models/qwen4_exp.py
index c3de41a16..e5183858b 100644
--- a/python/tokenspeed/runtime/models/qwen4_exp.py
+++ b/python/tokenspeed/runtime/models/qwen4_exp.py
@@ -66,6 +66,8 @@ from tokenspeed.runtime.model_loader.weight_utils import (
     default_weight_loader,
 )
 from tokenspeed.runtime.models.base import BaseCausalLM
+from tokenspeed.runtime.models.base.decoder_layer import capture_layer_input
+from tokenspeed.runtime.models.base.transformer_model import notify_target_capture
 from tokenspeed.runtime.models.monokernel import MonokernelState
 from tokenspeed.runtime.models.qwen3_5 import (
     Qwen3_5AttentionDecoderLayer,
@@ -330,10 +332,15 @@ class Qwen4ExpLinearDecoderLayer(_Qwen4ExpDecoderMixin, Qwen3_5LinearDecoderLaye
         input_ids: torch.Tensor,
         **kwargs,
     ):
+        aux_hidden_states = kwargs.pop("aux_hidden_states", None)
         del kwargs
         mixed, residuals = self._prepare_attention(
             hidden_states, residual, input_ids, ctx
         )
+        # DFLASH tap: the layer's mixed attention input, the point SGLang's
+        # Qwen4 capture reads (attn_boundary.prepare output); skipped on idle forwards.
+        if not ctx.forward_mode.is_idle():
+            capture_layer_input(self.comm_manager, mixed, ctx, aux_hidden_states)
         attention_output = (
             mixed if ctx.forward_mode.is_idle() else self.linear_attn(mixed, None, ctx)
         )
@@ -474,10 +481,13 @@ class Qwen4ExpAttentionDecoderLayer(
         input_ids: torch.Tensor,
         **kwargs,
     ):
+        aux_hidden_states = kwargs.pop("aux_hidden_states", None)
         del kwargs
         mixed, residuals = self._prepare_attention(
             hidden_states, residual, input_ids, ctx
         )
+        if not ctx.forward_mode.is_idle():
+            capture_layer_input(self.comm_manager, mixed, ctx, aux_hidden_states)
         attention_output = (
             mixed
             if ctx.forward_mode.is_idle()
@@ -585,18 +595,29 @@ class Qwen4ExpModel(Qwen3_5ForCausalLM):
         if self.layers and self.layers[0].prefetches_ple(rows, ctx):
             self._start_ple_prefetch(self.layers[0].ple, input_ids, ctx)
         residual = None
+        # DFLASH taps: None unless set_dflash_layers_to_capture() named capture layers.
+        aux_hidden_states = [] if self.layers_to_capture else None
         for layer_id, layer in enumerate(self.layers):
             if layer_id + 1 < len(self.layers):
                 next_layer = self.layers[layer_id + 1]
                 if next_layer.prefetches_ple(rows, ctx):
                     self._start_ple_prefetch(next_layer.ple, input_ids, ctx)
+            capture = layer_id in self.layers_to_capture
             hidden_states, residual = layer(
                 positions=positions,
                 hidden_states=hidden_states,
                 residual=residual,
                 ctx=ctx,
                 input_ids=input_ids,
+                **({"aux_hidden_states": aux_hidden_states} if capture else {}),
             )
+            if capture and ctx.target_capture_sink is not None:
+                notify_target_capture(
+                    ctx.target_capture_sink,
+                    self._dflash_capture_idx_map,
+                    layer_id,
+                    aux_hidden_states,
+                )
             if (
                 input_deepstack_embeds is not None
                 and input_deepstack_embeds.numel()
@@ -635,6 +656,9 @@ class Qwen4ExpModel(Qwen3_5ForCausalLM):
         hidden_states, residuals = self.hyper_connection_mixer.mix(
             hidden_states, normalized=normalized
         )
+        if aux_hidden_states is not None:
+            # DFLASH target: hand the drafter its taps instead of the MTP head's HC-width state.
+            return hidden_states, aux_hidden_states
         return hidden_states, [residuals[0]]
 
 
@@ -945,8 +969,15 @@ class Qwen4ExpForConditionalGeneration(Qwen3_5ForConditionalGeneration):
 
     bind_checkpoint_dir = bind_checkpoint_dir
     model_cls = Qwen4ExpModel
-    # Its backbone returns its own HC-width state, not the taps ``layers_to_capture`` names.
-    supports_aux_capture = False
+    # The backbone returns the DFLASH taps once set_dflash_layers_to_capture()
+    # names layers (inherited from Qwen3_5ForConditionalGeneration); otherwise its HC-width state
+    # for the MTP head. Not with --decode-monokernel (those layers capture nothing).
+    supports_aux_capture = True
+
+    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
+        if self.model.monokernel_state is not None or self.model._decode_monokernel():
+            raise NotImplementedError("Qwen4 DFLASH taps are not captured with --decode-monokernel")
+        super().set_dflash_layers_to_capture(layer_ids)
 
     def __init__(
         self,
```

</details>

_AI-assisted (Claude Code). The numbers come from our bench logs; I checked them._
