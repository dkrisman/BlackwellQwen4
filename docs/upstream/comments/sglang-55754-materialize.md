<!-- POSTED 2026-12-06: https://github.com/sgl-project/sglang/pull/55754#issuecomment-7465570317 Follow-up on sgl-project/sglang#55754 (head 5f265d91; our earlier test comment
issuecomment-7462509499). Finding: on the Qwen4 DFlash config the PR's row bound is not enough, because
_get_visual_feature materializes every item's pixel values first; per-group materialization fixes it.
Raw: results/raw/sglang-stack/stack1-default.txt (PR only, round 2 OOM) and stack2-default.txt (+ per-group, pass).
Fork commit 64709b0e03 on branch qwen4-stack (pushed 2026-12-06, linked below). SGLang allows AI-written text. Paste below the line. -->

---

One more data point, on a tighter config than the one in my last comment. The PR helps, but there it isn't enough on its own.

Setup: branch `qwen4` at `b69214f3` (the `lmsysorg/sglang:qwen4` image) with this PR cherry-picked. Qwen4-35B-A3B-FP8 with DFlash2, `--context-length 1048576 --mem-fraction-static 0.91 --kv-cache-dtype fp4_e4m3_block16`, RTX PRO 6000 Blackwell (96 GB). Same sequence as before, after a 1M-token prompt (1,011,661 tokens): one 4096x4096 image, then 4 in parallel, two rounds.

| | 1M prompt | round 1: single + 4 parallel | round 2: single + 4 parallel | server after |
|---|---|---|---|---|
| this PR | OK, 56.1 s | OK, 4 of 4 correct | single OK, then HTTP 500 x4 | dead |
| this PR + per-group materialization (below) | OK, 56.2 s | OK, 4 of 4 correct | OK, 4 of 4 correct, 11.8 s wall | alive |

The failing call is inside `_run_visual_patch_bounded`: `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 538.00 MiB ... of which 520.62 MiB is free`.

What I think happens: `_get_visual_feature` still calls `_materialize_visual_items(items, range(len(items)), ...)` before the bounded loop, so every image in the step is on the GPU as `pixel_values` before the first ViT chunk runs. A 4096x4096 image is 65,536 patches x 1,536 values, about 192 MiB in bf16, so four images hold roughly 0.6 GiB more than one. The ViT activations are bounded now, but that extra pixel memory is not, and after a 1M prompt at 0.91 there is only about 0.5 GiB free.

The change I tested groups items by the same `SGLANG_VIT_MAX_PATCHES` budget and materializes each group only when it runs. Inside a group, `_run_visual_patch_bounded` still splits an item that is over the cap. `get_image_feature` and `get_video_feature` pass the number of grid rows per item. When that's missing or doesn't match, or the cap is 0, it falls back to one group, which is the PR's current behavior. Your unit test file still passes (6 of 6 on CPU). Here's the diff against this PR (also as a commit: https://github.com/dkrisman/sglang/commit/64709b0e03):

<details><summary>diff (qwen3_vl.py, +67 / -5)</summary>

```diff
diff --git a/python/sglang/srt/models/qwen3_vl.py b/python/sglang/srt/models/qwen3_vl.py
index d176bf399a..cc8d11bfbc 100644
--- a/python/sglang/srt/models/qwen3_vl.py
+++ b/python/sglang/srt/models/qwen3_vl.py
@@ -1428,15 +1428,22 @@ class Qwen3VLForConditionalGeneration(nn.Module):
     def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
         _require_vision(self)
         image_grid_thw = torch.concat([item.image_grid_thw for item in items], dim=0)
-        return self._get_visual_feature(items, image_grid_thw)
+        return self._get_visual_feature(
+            items, image_grid_thw, [item.image_grid_thw.shape[0] for item in items]
+        )
 
     def get_video_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
         _require_vision(self)
         video_grid_thw = torch.concat([item.video_grid_thw for item in items], dim=0)
-        return self._get_visual_feature(items, video_grid_thw)
+        return self._get_visual_feature(
+            items, video_grid_thw, [item.video_grid_thw.shape[0] for item in items]
+        )
 
     def _get_visual_feature(
-        self, items: List[MultimodalDataItem], grid_thw: torch.Tensor
+        self,
+        items: List[MultimodalDataItem],
+        grid_thw: torch.Tensor,
+        rows_per_item: Optional[List[int]] = None,
     ) -> torch.Tensor:
         assert grid_thw.dim() == 2, grid_thw.dim()
         if self.use_data_parallel:
@@ -1449,17 +1456,72 @@ class Qwen3VLForConditionalGeneration(nn.Module):
                 pixel_values_device=self.visual.device,
                 pixel_values_dtype=self.visual.dtype,
             )
+        groups = self._patch_bounded_item_groups(grid_thw, rows_per_item, len(items))
+        return torch.cat(
+            [
+                self._get_visual_feature_group(items, grid_thw, *group)
+                for group in groups
+            ],
+            dim=0,
+        )
+
+    def _get_visual_feature_group(
+        self,
+        items: List[MultimodalDataItem],
+        grid_thw: torch.Tensor,
+        item_start: int,
+        item_end: int,
+        row_start: int,
+        row_end: int,
+    ) -> torch.Tensor:
         pixel_values, borrowed_items, packed_ready = self._materialize_visual_items(
-            items, range(len(items)), preserve_for_reprefill=True
+            items, range(item_start, item_end), preserve_for_reprefill=True
         )
         assert pixel_values.dim() == 2, pixel_values.dim()
-        visual_features = self._run_visual_patch_bounded(pixel_values, grid_thw)
+        visual_features = self._run_visual_patch_bounded(
+            pixel_values, grid_thw[row_start:row_end]
+        )
         if borrowed_items:
             self._offload_packed_visual_inputs(
                 pixel_values, borrowed_items, packed_ready
             )
         return visual_features
 
+    @staticmethod
+    def _patch_bounded_item_groups(
+        grid_thw: torch.Tensor, rows_per_item: Optional[List[int]], num_items: int
+    ) -> List[Tuple[int, int, int, int]]:
+        """Split items into (item_start, item_end, row_start, row_end) groups of at
+        most ``SGLANG_VIT_MAX_PATCHES`` pre-merge patches, so only one group's pixel
+        values are materialized on the GPU at a time (the row bound alone still
+        materializes the whole step's pixels first). An item above the cap is its
+        own group; the row bound then splits it further."""
+        whole = [(0, num_items, 0, grid_thw.shape[0])]
+        max_patches = envs.SGLANG_VIT_MAX_PATCHES.get()
+        if (
+            not max_patches
+            or max_patches <= 0
+            or rows_per_item is None
+            or len(rows_per_item) != num_items
+            or sum(rows_per_item) != grid_thw.shape[0]
+        ):
+            return whole
+        patches_per_row = grid_thw.prod(dim=1).tolist()
+        if sum(patches_per_row) <= max_patches:
+            return whole
+        groups = []
+        item_start = row_start = row = 0
+        budget = 0
+        for index, rows in enumerate(rows_per_item):
+            item_patches = int(sum(patches_per_row[row : row + rows]))
+            if budget > 0 and budget + item_patches > max_patches:
+                groups.append((item_start, index, row_start, row))
+                item_start, row_start, budget = index, row, 0
+            budget += item_patches
+            row += rows
+        groups.append((item_start, num_items, row_start, row))
+        return groups
+
     def _run_visual_patch_bounded(
         self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
     ) -> torch.Tensor:
```

</details>

Happy to open this as a PR against your branch if that's easier. Or feel free to fold it in.

Not tested: the data-parallel path (unchanged), `SGLANG_VIT_ENABLE_CUDA_GRAPH=1`, or main (only `qwen4` at `b69214f3`).

_AI-assisted (Claude Code). I checked the numbers against the raw logs._
