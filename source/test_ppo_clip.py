import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parent / "code" / "10" / "10.2_ppo_clip.py"


class PPOClipTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("ppo_clip", SCRIPT)
        self.demo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.demo)

    def test_positive_advantage_clips_only_above_upper_bound(self):
        self.assertAlmostEqual(self.demo.clip_objective(0.7, 2.0), 1.4)
        self.assertAlmostEqual(self.demo.clip_objective(1.3, 2.0), 2.4)

    def test_negative_advantage_clips_only_below_lower_bound(self):
        self.assertAlmostEqual(self.demo.clip_objective(0.7, -2.0), -1.6)
        self.assertAlmostEqual(self.demo.clip_objective(1.3, -2.0), -2.6)

    def test_unit_ratio_and_zero_advantage(self):
        for advantage in (-2.0, 0.0, 2.0):
            self.assertAlmostEqual(self.demo.clip_objective(1.0, advantage), advantage)
        for ratio in (0.1, 0.8, 1.2, 3.0):
            self.assertEqual(self.demo.clip_objective(ratio, 0.0), 0.0)

    def test_objective_never_exceeds_unclipped_surrogate(self):
        for epsilon in (0.1, 0.2, 0.3):
            for ratio in (0.1, 0.7, 0.8, 1.0, 1.2, 1.3, 3.0):
                for advantage in (-2.0, 0.0, 2.0):
                    self.assertLessEqual(
                        self.demo.clip_objective(ratio, advantage, epsilon),
                        ratio * advantage,
                    )

    def test_plateaus_and_wrong_direction_slopes(self):
        def slope(ratio, advantage):
            delta = 1e-5
            return (
                self.demo.clip_objective(ratio + delta, advantage)
                - self.demo.clip_objective(ratio - delta, advantage)
            ) / (2 * delta)

        self.assertAlmostEqual(slope(1.3, 2.0), 0.0)
        self.assertAlmostEqual(slope(0.7, -2.0), 0.0)
        self.assertAlmostEqual(slope(0.7, 2.0), 2.0)
        self.assertAlmostEqual(slope(1.3, -2.0), -2.0)


if __name__ == "__main__":
    unittest.main()
