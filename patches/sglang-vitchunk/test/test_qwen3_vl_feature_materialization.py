"""Regression tests for Qwen3-VL multimodal feature materialization."""

import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.transport.cuda_ipc import (
    BORROW_CUDA_IPC_FEATURE_KEY,
    CUDA_IPC_FEATURE_COPY_EVENT_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _RecordingVisual:
    device = torch.device("meta")
    dtype = torch.bfloat16

    def __init__(self):
        self.pixel_values = None
        self.grid_thw = None

    def __call__(self, pixel_values, *, grid_thw):
        self.pixel_values = pixel_values
        self.grid_thw = grid_thw
        return pixel_values


class _BlockDiagonalVisual:
    """Stands in for the vision tower: rows of one image mix only with each other
    (as under per-image cu_seqlens attention), then every 4 rows merge into one
    (2x2 spatial merge). Records the patch count of every image in each call."""

    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self):
        self.calls = []

    def __call__(self, pixel_values, *, grid_thw):
        sizes = grid_thw.prod(dim=1).tolist()
        self.calls.append(sizes)
        out = []
        for seg in pixel_values.split(sizes):
            mixed = seg + seg.mean(dim=0, keepdim=True)
            out.append(mixed.view(-1, 4, seg.shape[1]).mean(dim=1))
        return torch.cat(out)


def _image_items(grids, dim=8, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [
        SimpleNamespace(
            feature=torch.randn(t * h * w, dim, generator=gen),
            image_grid_thw=torch.tensor([[t, h, w]]),
        )
        for t, h, w in grids
    ]


def _single_call_reference(items):
    return _BlockDiagonalVisual()(
        torch.cat([item.feature for item in items]),
        grid_thw=torch.cat([item.image_grid_thw for item in items]),
    )


class TestQwen3VLFeatureMaterialization(CustomTestCase):
    def setUp(self):
        # The transport decision is read from the `mm` bag.
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="test")

    @staticmethod
    def _model(visual, *, use_data_parallel):
        model = Qwen3VLForConditionalGeneration.__new__(Qwen3VLForConditionalGeneration)
        torch.nn.Module.__init__(model)
        model.visual = visual
        model.use_data_parallel = use_data_parallel
        return model

    def test_retract_reprefill_waits_for_preserved_visual_input(self):
        visual = Mock()
        visual.device = torch.device("cuda:0")
        visual.dtype = torch.bfloat16
        visual.side_effect = lambda pixel_values, *, grid_thw: pixel_values
        model = self._model(visual, use_data_parallel=False)

        proxy = CudaIpcTensorTransportProxy.__new__(CudaIpcTensorTransportProxy)
        proxy.total_consumer_count = 1
        borrowed_feature = torch.ones(2, 3)
        packed_ready = Mock()
        host_ready = Mock()
        current_stream = Mock()
        copy_stream = Mock()
        proxy.reconstruct_on_target_device = Mock()
        proxy.borrow_on_target_device = Mock(return_value=borrowed_feature)
        proxy.release_borrowed_on_current_stream = Mock()
        proxy.release_without_reconstruction = Mock()
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=proxy,
            model_specific_data={BORROW_CUDA_IPC_FEATURE_KEY: True},
        )
        item.image_grid_thw = torch.tensor([[1, 1, 2]])

        with (
            patch(
                "sglang.srt.models.qwen3_vl.get_parallel",
                return_value=SimpleNamespace(tp_size=1),
            ),
            patch(
                "sglang.srt.models.qwen3_vl.materialize_multimodal_features",
                side_effect=lambda features, **_kwargs: torch.cat(features),
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.current_stream",
                return_value=current_stream,
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.Event",
                side_effect=(packed_ready, host_ready),
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.Stream",
                return_value=copy_stream,
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.stream",
                return_value=nullcontext(),
            ),
        ):
            first = model.get_image_feature([item])
            second = model.get_image_feature([item])

        self.assertIsNot(item.feature, borrowed_feature)
        self.assertTrue(torch.equal(item.feature, borrowed_feature))
        self.assertTrue(torch.equal(first, second))
        proxy.reconstruct_on_target_device.assert_not_called()
        proxy.borrow_on_target_device.assert_called_once_with(0)
        proxy.release_borrowed_on_current_stream.assert_called_once_with()
        proxy.release_without_reconstruction.assert_not_called()
        packed_ready.record.assert_called_once_with(current_stream)
        copy_stream.wait_event.assert_called_once_with(packed_ready)
        host_ready.record.assert_called_once_with(copy_stream)
        current_stream.wait_event.assert_called_once_with(host_ready)
        self.assertEqual(visual.call_count, 2)

        MultimodalInputs(mm_items=[item]).release_features()

        proxy.release_without_reconstruction.assert_not_called()
        self.assertIsNone(item.feature)
        self.assertNotIn(CUDA_IPC_FEATURE_COPY_EVENT_KEY, item.model_specific_data)

    def test_image_features_are_packed_on_the_visual_device(self):
        visual = _RecordingVisual()
        model = self._model(visual, use_data_parallel=False)
        items = [
            SimpleNamespace(
                feature=torch.ones(2, 3),
                image_grid_thw=torch.tensor([[1, 1, 2]]),
            ),
            SimpleNamespace(
                feature=torch.ones(1, 3),
                image_grid_thw=torch.tensor([[1, 1, 1]]),
            ),
        ]
        output = model.get_image_feature(items)

        self.assertIs(visual.pixel_values, output)
        self.assertEqual(output.shape, (3, 3))
        self.assertEqual(output.device, visual.device)
        self.assertEqual(output.dtype, visual.dtype)

    def test_video_features_are_packed_on_the_visual_device(self):
        visual = _RecordingVisual()
        model = self._model(visual, use_data_parallel=False)
        items = [
            SimpleNamespace(
                feature=torch.ones(3, 4),
                video_grid_thw=torch.tensor([[1, 1, 3]]),
            ),
            SimpleNamespace(
                feature=torch.ones(2, 4),
                video_grid_thw=torch.tensor([[1, 1, 2]]),
            ),
        ]
        output = model.get_video_feature(items)

        self.assertIs(visual.pixel_values, output)
        self.assertEqual(output.shape, (5, 4))
        self.assertEqual(output.device, visual.device)
        self.assertEqual(output.dtype, visual.dtype)
        self.assertTrue(
            torch.equal(visual.grid_thw, torch.tensor([[1, 1, 3], [1, 1, 2]]))
        )

    def _image_feature_under_budget(self, items, budget):
        env = {k: v for k, v in os.environ.items() if k != "SGLANG_VIT_MAX_PATCHES"}
        if budget is not None:
            env["SGLANG_VIT_MAX_PATCHES"] = str(budget)
        visual = _BlockDiagonalVisual()
        model = self._model(visual, use_data_parallel=False)
        with patch.dict(os.environ, env, clear=True):
            output = model.get_image_feature(items)
        return output, visual.calls

    def test_max_size_images_get_one_vit_forward_each_by_default(self):
        """Regression: every uncached image of a prefill batch went through one
        vision-tower forward, whose activations scale with the summed patch count.
        Two concurrent 4096x4096 images (65536 patches each) in one forward ran the
        scheduler out of GPU memory where one image at a time fit. By default a
        forward holds at most 65536 patches, and the features are unchanged."""
        items = _image_items([(1, 256, 256), (1, 256, 256)], dim=4)

        output, calls = self._image_feature_under_budget(items, budget=None)

        self.assertEqual(calls, [[65536], [65536]])
        self.assertTrue(torch.equal(output, _single_call_reference(items)))

    def test_vit_groups_respect_patch_budget_and_keep_item_order(self):
        """Grouping must keep features identical to one forward over all items:
        groups run in item order, each forward gets its own items' grid rows, and
        no forward exceeds the budget unless it holds a single oversized item
        (which cannot be split further)."""
        grids = [(1, 4, 4), (1, 4, 8), (1, 8, 12), (1, 4, 4), (1, 4, 4), (1, 2, 4)]
        items = _image_items(grids)
        budget = 64

        output, calls = self._image_feature_under_budget(items, budget=budget)

        self.assertEqual(
            [size for call in calls for size in call], [t * h * w for t, h, w in grids]
        )
        for call in calls:
            self.assertTrue(len(call) == 1 or sum(call) <= budget, calls)
        self.assertLess(len(calls), len(items), "items within budget were not packed")
        self.assertTrue(torch.equal(output, _single_call_reference(items)))

    def test_vit_patch_budget_zero_keeps_single_forward(self):
        """SGLANG_VIT_MAX_PATCHES=0 restores the previous single-forward behavior."""
        items = _image_items([(1, 256, 256), (1, 256, 256)], dim=4)

        output, calls = self._image_feature_under_budget(items, budget=0)

        self.assertEqual(calls, [[65536, 65536]])
        self.assertTrue(torch.equal(output, _single_call_reference(items)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
