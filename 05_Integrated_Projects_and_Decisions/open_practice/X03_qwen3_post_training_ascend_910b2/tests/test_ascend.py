"""Single-card setup, HBM guards and SFT accumulation without Ascend hardware."""

import sys
import tempfile
import time
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from utils import ascend, course_run
from utils.course import CONFIG, read
from utils.course_06b_sft import backward_batch


class AscendTests(unittest.TestCase):
    def setUp(self):
        self.npu = Mock()
        self.npu.is_available.return_value = True
        self.npu.device_count.return_value = 1
        self.npu.get_device_name.return_value = "Ascend910B2"
        self.npu.is_bf16_supported.return_value = True
        self.npu.mem_get_info.return_value = (63 * 2**30, 64 * 2**30)
        self.cfg = read(CONFIG)

    def setup_worker(self):
        with (
            patch.object(ascend.sys, "platform", "linux"),
            patch.dict(sys.modules, {"torch_npu": SimpleNamespace(__version__="2.10.0")}),
            patch.object(torch, "npu", self.npu, create=True),
        ):
            return ascend.setup(worker=True, config=self.cfg)

    def test_single_device_and_allocator(self):
        info = self.setup_worker()
        self.assertEqual(info["used_bytes"], 2**30)
        self.npu.set_device.assert_called_once_with(0)
        self.npu.set_per_process_memory_fraction.assert_called_once_with(56 * 0.95 / 64, 0)

    def test_reject_multiple_cards(self):
        self.npu.device_count.return_value = 2
        with self.assertRaisesRegex(RuntimeError, "ASCEND_RT_VISIBLE_DEVICES"):
            self.setup_worker()
        self.npu.set_device.assert_not_called()

    def test_reject_wrong_chip_and_dtype(self):
        for name, supported in [("Ascend310P", True), ("Ascend910B2", False)]:
            self.npu.get_device_name.return_value = name
            self.npu.is_bf16_supported.return_value = supported
            with self.assertRaisesRegex(RuntimeError, "BF16"):
                self.setup_worker()

    def test_full_run_keeps_memory_guard(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(course_run, "memory", side_effect=[
                {"used_bytes": 0}, {"used_bytes": self.cfg["device_limit_bytes"]}
            ]) as monitor, patch.object(course_run, "owned_worker") as launch:
            launch.return_value.__enter__.return_value.returncode = -15
            guard = course_run.guard_job(["unused"], Path(folder), self.cfg, None)
            self.assertEqual(guard["status"], "memory_limit_exceeded")
            self.assertEqual(monitor.call_count, 2)

    def test_finite_window_still_ends(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
            course_run, "memory", return_value={"used_bytes": 0}
        ), patch.object(course_run, "owned_worker") as launch:
            launch.return_value.__enter__.return_value.returncode = -15
            guard = course_run.guard_job(["unused"], Path(folder), self.cfg, time.time() - 1)
            self.assertEqual(guard["status"], "budget_exhausted")

    def test_high_baseline(self):
        with patch.object(course_run, "memory", return_value={"used_bytes": 8 * 2**30}):
            with self.assertRaisesRegex(RuntimeError, "HBM"):
                course_run.idle_device(self.cfg)

    def test_microbatch_gradient(self):
        # Real response-only loss with a small decoder. The last microbatch has one row.
        torch.manual_seed(42)
        embeddings = torch.nn.Embedding(7, 3)
        head = torch.nn.Linear(3, 7)
        policy = SimpleNamespace(
            model=lambda input_ids, **kw: SimpleNamespace(last_hidden_state=embeddings(input_ids)),
            get_output_embeddings=lambda: head,
        )
        examples = [
            dict(input_ids=[1, 2, 3], labels=[-100, -100, 3]),
            dict(input_ids=[3, 4, 5], labels=[-100, 4, 5]),
            dict(input_ids=[5, 6], labels=[-100, 6]),
        ]
        def evaluate(width):
            embeddings.zero_grad()
            head.zero_grad()
            loss, count = backward_batch(policy, examples, 0, "cpu", width, 2)
            self.assertEqual(count, 4)
            return loss, embeddings.weight.grad.clone(), head.weight.grad.clone()

        torch.testing.assert_close(evaluate(2), evaluate(3), rtol=1e-5, atol=1e-6)

    def test_bf16_arithmetic_reference(self):
        # Independently verify the analytic gradient used by check-npu.
        x = torch.ones(16, 16, requires_grad=True)
        (x @ x.T).mean().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 0.125))
