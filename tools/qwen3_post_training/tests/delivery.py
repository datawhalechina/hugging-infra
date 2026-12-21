"""Exercise the delivery gate with tiny local records, not hardware evidence."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils import decision, practice
from utils.course_protocol import digest, read, write, write_rows
from utils.course_worker import artifact_fingerprint


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)
        self.run = self.output / "experiment"
        self.start(patch.multiple(decision, RUN=self.run, RESULTS=self.output))
        self.start(patch.object(practice, "RUN", self.run))
        cfg = read(decision.CONFIG)
        cfg["panels"]["final"] = {"numeral_system": 1}
        cfg["sft"]["max_rounds"] = 1
        self.protocol = dict(config=cfg, final_batches=["final_01"])
        self.start(patch.object(decision, "checked", return_value=self.protocol))
        write(self.run / "protocol.json", self.protocol)
        self.sha = digest(self.run / "protocol.json")
        write(self.run / "probe.json", dict(protocol_sha256=self.sha, runtime=dict(profile=decision.PROFILE),
                                           update=dict(max_delta=0.1)))
        self.branch = dict(selected="sft:v1")
        self.state = dict(jobs={}, execution=dict(protocol_sha256=self.sha),
                          methods={f"sft_{cfg['training_seeds'][0]}": self.branch})

    def start(self, mock):
        mock.start()
        self.addCleanup(mock.stop)

    def test_pending_and_paused(self):
        self.assertEqual(decision.close()["decision"], "pending")
        self.assertFalse((self.output / "decision.json").exists())
        write(self.run / "pause.json", {"status": "paused"})
        self.assertEqual(practice.progress()["phase"], "paused")

    def test_reject_is_saved_without_final_scores(self):
        self.branch.update(selected=None, history=[dict(selection_key=None)], status="no_eligible_tune")
        write(self.run / "state.json", self.state)
        write(self.run / "report.json", dict(status="gravity_floor_failed"))
        self.assertEqual(decision.close()["decision"], "reject")
        self.assertEqual(read(self.output / "decision.json"), decision.close())
        self.branch["selected"] = "sft:v1"
        write(self.run / "state.json", self.state)
        with self.assertRaisesRegex(ValueError, "rejection disagree"):
            decision.close()

    def paired_records(self, wrong_seed=False):
        cfg = self.protocol["config"]
        write(self.run / "adapter_test.json", {"fixture": True})
        trainer = self.run / "trainer.json"
        write(trainer, {})
        cp = dict(policy_version="sft:v1", adapter_path=str(self.run), weights=artifact_fingerprint(self.run),
                  trainer_state=str(trainer), trainer_state_sha256=digest(trainer), value_head=None)
        write(self.run / "selection.json", dict(models=dict(sft=cp), protocol=self.sha))
        prompt = "1 -> I\nNow, write the number 4 in the Wonderland numeral system."
        write_rows(self.run / "panels/final_01.jsonl",
                   [dict(id="01", task_type="numeral_system", prompt=prompt, answer="IV")])
        for method in ("base", "sft"):
            key = "final_01_" + method
            folder = self.run / "jobs" / key
            base = method == "base"
            row = dict(sample_id="01", original_prompt=prompt, prompt=prompt, expected_answer="IV",
                       task_type="numeral_system", policy_version="base" if base else "sft:v1",
                       seed=cfg["seed"] + int(wrong_seed and not base), variant="original",
                       source_split="validation", thinking_enabled=False, completion=r"\boxed{IV}",
                       truncated=base, finish_reason="length" if base else "stop")
            for k in ("temperature", "top_p", "top_k"):
                row[k] = cfg["evaluation"][k]
            write_rows(folder / "rows.jsonl", [row])
            write(folder / "result.json", dict(rows_sha256=digest(folder / "rows.jsonl")))
            guard = dict(status="completed", samples=1, memory_check="sampled_pass", wall_seconds=1,
                         memory_limit_bytes=cfg["device_limit_bytes"], device_peak_sampled_bytes=8)
            write(folder / "guard.json", guard)
            self.state["jobs"][key] = dict(output=str(folder), guard=guard,
                                           result_sha256=digest(folder / "result.json"))
        write(self.run / "state.json", self.state)
        write(self.run / "report.json", dict(status="completed",
                                             correct_ids=dict(numeral_system=dict(base=[], sft=["01"]))))

    def test_close_rescores_truncation_and_detects_changes(self):
        self.paired_records()
        self.assertEqual(decision.close()["decision"], "accept")
        self.assertEqual(read(self.output / "decision.json"), decision.close())
        write_rows(self.run / "jobs/final_01_sft/rows.jsonl", [])
        with self.assertRaisesRegex(ValueError, "responses changed"):
            decision.close()

    def test_reject_mismatched_generation_conditions(self):
        self.paired_records(wrong_seed=True)
        with self.assertRaisesRegex(ValueError, "Mismatched paired evidence"):
            decision.close()

    def test_net_gain_must_not_hide_a_regression(self):
        scores = dict(a=dict(base=set(), sft={1, 2}), b=dict(base={3}, sft=set()))
        self.assertEqual(decision.compare(scores, dict(minimum_total_gain=1, maximum_loss_per_task=0))[1],
                         "tune")
