"""CPU contracts. No base model, network or previous run required."""

import tempfile
from pathlib import Path
import unittest
from collections import Counter

import torch
from utils import scoring, solvers
from utils.course import CONFIG, DEFAULT_MODEL, prepare, check_protocol, read, read_rows, TASKSET
from utils.course_protocol import check_model, digest, relative_path
from utils.course_06b_data import equation_teacher
from utils.course_06b_v3 import gravity_steps, gravity_check
from utils.course_06b_v4 import score_online
from utils.course_format_dpo import offsets, pair_loss
from utils.dpo import dpo_loss
from utils.gravity_consistency import first_consistent
from utils.grpo import group_advantage
from utils.ppo import compute_gae
from utils.sft import collate_causal_examples
from utils.course_worker import algorithm_api
from utils.teaching_evaluation import tune_key
from utils.tests.delivery import DeliveryTests  # shared unittest cases for both backends


class CourseTests(unittest.TestCase):
    def test_relative_paths(self):
        from utils.settings import RUN, SETTINGS
        self.assertEqual(DEFAULT_MODEL, Path(SETTINGS["paths"]["model"]))
        for path in (CONFIG, TASKSET, DEFAULT_MODEL, RUN):
            self.assertFalse(path.is_absolute())
            self.assertEqual(relative_path(Path.cwd() / path), path)

    def test_model_check(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            config = folder / "config.json"
            config.write_bytes(b"{}")
            checksums = {config.name: digest(config)}
            check_model(folder, checksums)
            config.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "config.json"):
                check_model(folder, checksums)
            with self.assertRaisesRegex(FileNotFoundError, "tokenizer.json"):
                check_model(folder, {"tokenizer.json": "missing"})

    def test_scoring(self):
        self.assertFalse(scoring.verify_answer("numeral_system", "IIII", "IV")[0])
        self.assertTrue(scoring.verify_answer("gravity", "10.04", "10")[0])
        self.assertFalse(
            scoring.verify_visible_output("gravity", "", r"\boxed{10}", "10", "length")[
                "correct"
            ]
        )

    def test_gravity(self):
        q = read_rows(TASKSET / "dpo.jsonl")[0]["prompt"]
        ref = solvers.gravity_c2_solver_reference(q)
        for flag in (False, True):
            steps = gravity_steps(ref, flag)
            self.assertEqual(
                gravity_check(steps, solvers.gravity_nl_public_reference(q))[0],
                "verified",
            )

    def test_zero_infeasible(self):
        r = read_rows(TASKSET / "online.jsonl")[0]
        teacher = equation_teacher(r, vars(solvers), True)
        row = dict(
            teacher,
            original_prompt=r["prompt"],
            sample_id=r["id"],
            finish_reason="stop",
            truncated=False,
            predicted=r["answer"],
            expected_answer=r["answer"],
            correct=True,
        )
        bad = dict(
            row, completion=row["completion"].replace("Rule: ", "Rule: invalid_")
        )
        score_online([row, bad], vars(solvers))
        self.assertEqual(
            [x["reward_components"]["combined"] for x in (row, bad)], [1, 0]
        )

    def test_mask(self):
        data = [
            {"input_ids": [1, 3, 4], "labels": [-100, 3, 4]},
            {"input_ids": [1, 4], "labels": [-100, 4]},
        ]
        b = collate_causal_examples(data, 0)
        self.assertEqual(b["labels"][1].tolist(), [-100, 4, -100])

    def test_format_head_full_sequence_gradient(self):
        h = torch.tensor([[1.0, 2.0, 3.0]])
        w = torch.tensor([[0.2, 0.4, 0.1], [0.4, 0.1, 0.1]], requires_grad=True)
        ref = torch.tensor([[0.4, 0.8, 0.1]])
        delta = torch.nn.functional.pad(offsets(h, w), (0, 1))
        p = (ref + delta).log_softmax(-1)
        r = ref.log_softmax(-1)
        loss = dpo_loss(p[:, 0] - 9, p[:, 1] - 27, r[:, 0] - 9, r[:, 1] - 27, beta=0.3)[
            "loss"
        ]
        direct = pair_loss(h, w, 0.3)
        torch.testing.assert_close(loss, direct)
        torch.testing.assert_close(
            torch.autograd.grad(loss, w)[0], torch.autograd.grad(direct, w)[0]
        )

    def test_filter(self):
        prompt = "For t = 1s, distance = 5 m\nFor t = 2s, distance = 20 m\nNow, determine the falling distance for t = 3s"
        bad, good = r"\boxed{50}", r"\boxed{45}"
        self.assertEqual(
            first_consistent(
                prompt, [(good, "length"), (bad, "stop"), (good, "stop")], 0.008
            )[0],
            2,
        )
        self.assertIsNone(first_consistent(prompt, [(bad, "stop")], 0.008)[0])

    def test_grpo(self):
        adv, _, _ = group_advantage(torch.tensor([[1.0, 1.0], [0.0, 1.0]]))
        self.assertEqual(adv[0].abs().sum().item(), 0)
        self.assertLess(adv[1, 0], 0)

    def test_gae(self):
        r = torch.tensor([[0.0, 0.0, 1.0]])
        a, ret = compute_gae(r, r * 0.5, r, torch.tensor([[0, 1, 1]]).bool())
        torch.testing.assert_close(a, torch.tensor([[0.0, 1.0, 0.5]]))
        torch.testing.assert_close(ret, torch.tensor([[0.0, 1.0, 1.0]]))

    def test_selection(self):
        ref = {
            "gravity": dict(
                correct=1,
                correct_ids=["a"],
                mean_correct_output_tokens=30,
                mean_output_tokens=45,
            )
        }
        now = {
            "gravity": dict(
                correct=1,
                correct_ids=["b"],
                lengths={"a": 15, "b": 20},
                mean_output_tokens=17.5,
            )
        }
        self.assertIsNone(tune_key("dpo", now, ref, read(CONFIG)))
        now["gravity"]["correct_ids"] = ["a"]
        self.assertIsNotNone(tune_key("dpo", now, ref, read(CONFIG)))

    def test_algorithm_registry(self):
        for method, fn in [
            ("sft", "course_sft_response_mean"),
            ("ppo", "ppo_update"),
            ("grpo", "grpo_clip_loss"),
            ("dpo", "dpo_loss"),
        ]:
            self.assertTrue(callable(algorithm_api(method)[fn]))

    def test_prepare(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "test"
            stats = prepare(run)
            p = check_protocol(run, CONFIG)
            self.assertEqual(stats["pairs"], 128)
            self.assertEqual(stats["synthetic"], 20501)
            self.assertEqual(len(p["rollout_batches"]), 8)
            self.assertEqual(len(p["final_batches"]), 9)
            self.assertEqual(
                sum(
                    len(read_rows(run / "panels" / f"{key}.jsonl"))
                    for key in p["final_batches"]
                ),
                181,
            )
            self.assertEqual(len(read_rows(run / "panels/tune_pool.jsonl")), 24)
            for i in range(1, 13):
                records = read_rows(run / f"panels/sft_17011_part{i}.jsonl")
                self.assertEqual(
                    Counter(x["task_type"] for x in records),
                    dict(numeral_system=64, gravity=512, equation_numeric=1280),
                )
            (run / "public_priors.json").write_text("{}")
            with self.assertRaises(ValueError):
                check_protocol(run, CONFIG)
