import unittest

import numpy as np
import torch

from policy_gradient_cartpole import CartPoleEnv, discounted_returns


class CartPoleTests(unittest.TestCase):
    def test_terminates_on_the_transition_crossing_a_boundary(self):
        env = CartPoleEnv()
        states = (
            [2.39, 1., 0., 0.],
            [-2.39, -1., 0., 0.],
            [0., 0., env.theta_threshold - .01, 1.],
            [0., 0., -env.theta_threshold + .01, -1.],
        )
        for state in states:
            with self.subTest(state=state):
                env.state = np.array(state, dtype=np.float64)
                _, reward, terminated, truncated, _ = env.step(1)
                self.assertTrue(terminated)
                self.assertEqual(reward, 1.)
                self.assertFalse(truncated)

    def test_in_bounds_transition_continues(self):
        env = CartPoleEnv()
        observation, reward, terminated, truncated, _ = env.step(1)
        self.assertEqual(observation.shape, (4,))
        self.assertTrue(np.isfinite(observation).all())
        self.assertEqual(reward, 1.)
        self.assertFalse(terminated)
        self.assertFalse(truncated)

    def test_discounted_returns_match_a_short_trajectory(self):
        self.assertTrue(torch.allclose(
            discounted_returns([1., 2., 3.], .5),
            torch.tensor([2.75, 3.5, 3.]),
        ))


if __name__ == '__main__':
    unittest.main()
