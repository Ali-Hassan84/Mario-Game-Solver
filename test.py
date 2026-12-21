#Play an original level with a saved model. Based on Viet Nguyen's runner

import argparse
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import cv2
import torch

from src.env import ACTIONS, create_train_env, window_close_requested
from src.model import PPO


def get_args():
    parser = argparse.ArgumentParser(description="Play an original level with PPO")
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--action_type", choices=ACTIONS, default="simple")
    parser.add_argument("--saved_path", default="trained_models")
    parser.add_argument("--output_path", default="output")
    return parser.parse_args()


def test(opt):
    actions = ACTIONS[opt.action_type]
    level = f"{opt.world}_{opt.stage}"
    model = PPO(4, len(actions))
    model.load(Path(opt.saved_path) / f"ppo_super_mario_bros_{level}")
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    video = Path(opt.output_path) / f"video_{level}.mp4"
    env = create_train_env(opt.world, opt.stage, actions, video)
    try:
        state = env.reset()
        while True:
            start = time.monotonic()
            action = model.choose_action(state)
            state, _, _, info = env.step(action)
            env.render()
            if window_close_requested():
                print("Simulation closed")
                break
            if info["flag_get"]:
                print(f"World {opt.world} stage {opt.stage} completed")
                break
            elapsed = time.monotonic() - start
            time.sleep(max(0, env.skip / 60 - elapsed))
    finally:
        env.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    test(get_args())
