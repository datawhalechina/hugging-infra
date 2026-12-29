"""Exercise the shared Qwen3 answer verifier without model dependencies."""

import unittest

from tools.qwen3_post_training import scoring


class AnswerLabelTests(unittest.TestCase):
    def test_presentation_does_not_change_the_answer(self):
        for line in (
            "Answer: **15**", "**Answer:** 15", "**Answer**: **15**",
            "**Final Answer: 15**", "***Answer: 15***", "* Answer: 15", "最终答案：**15**",
        ):
            with self.subTest(line=line):
                self.assertEqual(scoring.extract_final_answer(line, "equation_numeric"), ("15", "final_label"))

    def test_literal_operators_remain_part_of_the_answer(self):
        for output, expected in (
            ("Answer: 15*", "15*"), ("**Answer: 15***", "15*"),
            ("Answer: ***15**", "*15"), ("**Answer:** **15***", "15*"),
        ):
            with self.subTest(output=output):
                verify = scoring.verify_visible_output
                self.assertTrue(verify("equation_numeric", "", output, expected, "stop")["correct"])
                self.assertFalse(verify("equation_numeric", "", output, "15", "stop")["correct"])

    def test_labeled_answer_still_requires_a_complete_response(self):
        for thinking in (False, True):
            prefix = "<think>Answer: 0</think>\n" if thinking else ""
            row = dict(task_type="gravity", prompt="", expected_answer="1.25", thinking_enabled=thinking,
                       completion=prefix + "**最终输出：** **1.25**", finish_reason="stop")
            with self.subTest(thinking=thinking):
                self.assertTrue(scoring.score_completion(row, vars(scoring))["correct"])
                row["finish_reason"] = "length"
                self.assertFalse(scoring.score_completion(row, vars(scoring))["correct"])
