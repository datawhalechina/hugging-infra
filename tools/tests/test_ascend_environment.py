"""CPU-only checks for the registered Ascend environment preflight."""

import unittest

from tools.project_runtime import environment_preflight, runtime_snapshot


class FakeNpu:
    @staticmethod
    def is_available():
        return True

    @staticmethod
    def is_bf16_supported():
        return True

    @staticmethod
    def device_count():
        return 1

    @staticmethod
    def get_device_name(index):
        assert index == 0
        return "Ascend910B2"


class FakeCuda:
    @staticmethod
    def is_available():
        return False


class FakeTorch:
    __version__ = "2.10.0+cpu"
    version = type("Version", (), {"cuda": None})
    cuda = FakeCuda()
    npu = FakeNpu()


class AscendEnvironmentTests(unittest.TestCase):
    def test_runtime_snapshot_records_npu(self):
        snapshot = runtime_snapshot(FakeTorch)
        self.assertTrue(snapshot["npu_available"])
        self.assertEqual(snapshot["npu_device_count"], 1)
        self.assertEqual(snapshot["npu_device"], "Ascend910B2")

    def test_profile_preflight_accepts_expected_npu(self):
        report = environment_preflight(
            FakeTorch,
            accelerator="ascend",
            accelerator_devices=1,
            expected_accelerator_model="910B2",
            environment_profile="PT-RL-ASCEND-910B2",
        )
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["accelerator_device_name"], "Ascend910B2")

    def test_single_card_and_bf16_are_required(self):
        from unittest.mock import patch
        for method, value in (("device_count", 2), ("is_bf16_supported", False), ("get_device_name", None)):
            with self.subTest(method=method), patch.object(FakeNpu, method, return_value=value):
                report = environment_preflight(FakeTorch, accelerator="ascend", require_native_bf16=True,
                                               expected_accelerator_model="910B2")
                self.assertEqual(report["status"], "blocked")

    def test_profile_preflight_rejects_wrong_npu_model(self):
        class WrongNpu(FakeNpu):
            @staticmethod
            def get_device_name(index):
                return "Ascend310P"

        class WrongTorch(FakeTorch):
            npu = WrongNpu()

        report = environment_preflight(
            WrongTorch,
            accelerator="ascend",
            accelerator_devices=1,
            expected_accelerator_model="910B2",
            environment_profile="PT-RL-ASCEND-910B2",
        )
        self.assertEqual(report["status"], "blocked")
        self.assertTrue(any("NPU 型号" in item for item in report["reasons"]))


if __name__ == "__main__":
    unittest.main()
