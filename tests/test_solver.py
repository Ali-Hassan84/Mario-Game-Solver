import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.custom_level import CustomLevelEnv
from src.env import SIMPLE_MOVEMENT, create_train_env
from src.level import level_fingerprint, model_matches_level, new_grid, save_level, save_metadata
from src.model import PPO
from src.training import calculate_returns


class SolverTests(unittest.TestCase):
    def test_rewards_stay_in_their_own_episode_and_game(self):
        rewards = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
        dones = torch.tensor([[0., 0.], [1., 0.], [0., 1.]])
        values = torch.zeros_like(rewards)
        next_value = torch.tensor([10., 20.])
        returns = calculate_returns(rewards, dones, values, next_value, gamma=1, tau=1)
        expected = torch.tensor([[4., 12.], [3., 10.], [15., 6.]])
        torch.testing.assert_close(returns, expected)

    def test_level_edits_invalidate_the_model_pairing(self):
        with TemporaryDirectory() as folder:
            level = Path(folder) / "level.json"
            model = Path(folder) / "model"
            tiles = new_grid()
            save_level(level, tiles)
            save_metadata(model, level, level_fingerprint(level))
            self.assertTrue(model_matches_level(model, level))

            tiles[10][4] = "brick"
            save_level(level, tiles)
            self.assertFalse(model_matches_level(model, level))

    def test_custom_movement_and_frame_history(self):
        with TemporaryDirectory() as folder:
            level = Path(folder) / "level.json"
            tiles = new_grid()
            tiles[-2][3] = "brick"
            save_level(level, tiles)
            env = CustomLevelEnv(level)
            self.addCleanup(env.close)
            first = env.reset()
            state, reward, done, _ = env.step(1)
            self.assertEqual(state.shape, (1, 4, 84, 84))
            self.assertEqual(reward, 0.2)
            self.assertFalse(done)
            np.testing.assert_array_equal(state[:, :3], first[:, 1:])
            for _ in range(12):
                env.step(1)
            self.assertEqual(env.x, 32)
            env.step(5)
            self.assertLess(env.y, 208)

    def test_first_level_reaches_the_flag(self):
        env = create_train_env(1, 1, SIMPLE_MOVEMENT)
        self.addCleanup(env.close)
        model = PPO(4, len(SIMPLE_MOVEMENT)).eval()
        model.load("trained_models/ppo_super_mario_bros_1_1")
        state = env.reset()
        for _ in range(600):
            state, _, done, info = env.step(model.choose_action(state))
            if done:
                break
        self.assertTrue(info["flag_get"])


if __name__ == "__main__":
    unittest.main()
