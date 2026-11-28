import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parent / "code" / "10" / "10.4_numeric_reward_audit.py"


class NumericRewardAuditTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("reward_audit", SCRIPT)
        self.demo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.demo)

    def test_whole_integer_contract_accepts_only_complete_answers(self):
        for answer in ("5", "+5", " 5 ", "005"):
            self.assertEqual(self.demo.whole_integer_reward(answer, "5"), 1.0)
        for answer in ("6", "", "-3.5", "答案是5", "5 5", "五"):
            self.assertEqual(self.demo.whole_integer_reward(answer, "5"), 0.0)

    def test_sign_and_length_are_part_of_contract(self):
        self.assertEqual(self.demo.whole_integer_reward("-5", "-5"), 1.0)
        self.assertEqual(self.demo.whole_integer_reward("-5", "5"), 0.0)
        self.assertEqual(self.demo.whole_integer_reward("0" * 64, "0"), 1.0)
        self.assertEqual(self.demo.whole_integer_reward("0" * 65, "0"), 0.0)

    def test_existing_proxy_and_strict_contract_disagree_on_real_counterexamples(self):
        examples = ["5", "6", "", "-3.5", "2+3=6，所以答案5", "5 5 5"]
        self.assertEqual(
            self.demo.proxy_reward(examples, ["5"] * len(examples)),
            [1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        )
        self.assertEqual(
            [self.demo.whole_integer_reward(text, "5") for text in examples],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )


if __name__ == "__main__":
    unittest.main()
