import argparse
from pathlib import Path

import torch

from src.custom_level import CustomLevelEnv
from src.env import SIMPLE_MOVEMENT
from src.level import level_fingerprint, model_matches_level, save_metadata
from src.model import PPO
from src.training import Trainer, add_ppo_options, positive_int


def get_args():
    parser = argparse.ArgumentParser(description="Train PPO on a custom level")
    parser.add_argument("--level", required=True)
    parser.add_argument("--model", default="custom_models/ppo_custom")
    parser.add_argument("--base-model", default="trained_models/ppo_super_mario_bros_1_1")
    parser.add_argument("--num-steps", type=positive_int, default=100_000)
    parser.add_argument("--batch-size", type=positive_int, default=16, help="Samples per batch")
    parser.add_argument("--save-every", type=positive_int, default=10_000)
    add_ppo_options(parser)
    return parser.parse_args()


def starting_model(opt):
    model = PPO(4, len(SIMPLE_MOVEMENT))
    if Path(opt.model).is_file() and model_matches_level(opt.model, opt.level):
        model.load(opt.model)
        print(f"Resuming {opt.model}")
    elif opt.base_model and Path(opt.base_model).is_file():
        model.load(opt.base_model)
        print(f"Initialized from {opt.base_model}")
    else:
        print("Starting with a fresh PPO model")
    return model


def train(opt):
    fingerprint = level_fingerprint(opt.level)
    env = CustomLevelEnv(opt.level)
    model = starting_model(opt)
    Path(opt.model).parent.mkdir(parents=True, exist_ok=True)

    def step(actions):
        state, reward, done, _ = env.step(actions[0])
        if done:
            state = env.reset()
        return state, [reward], [done]

    trainer = Trainer(model, opt, env.reset(), step)
    total = 0
    next_save = opt.save_every
    try:
        while total < opt.num_steps:
            steps = min(opt.num_local_steps, opt.num_steps - total)
            loss = trainer.train_rollout(steps)
            total += steps
            print(f"Steps: {total}. Loss: {loss:.4f}")
            print(f"PROGRESS: {total}/{opt.num_steps}", flush=True)

            if total >= next_save or total == opt.num_steps:
                torch.save(model.state_dict(), opt.model)
                save_metadata(opt.model, opt.level, fingerprint)
                print(f"Saved {opt.model}", flush=True)
                next_save += opt.save_every
        print(f"Training complete. Saved {opt.model}")
    finally:
        env.close()


if __name__ == "__main__":
    train(get_args())
