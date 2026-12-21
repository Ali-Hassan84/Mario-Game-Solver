#Train on one original level. Based on Viet Nguyen's PPO trainer

import argparse
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import torch
import torch.multiprocessing as mp

from src.env import ACTIONS, MultipleEnvironments
from src.model import PPO
from src.process import preview
from src.training import Trainer, add_ppo_options, positive_int


def get_args():
    parser = argparse.ArgumentParser(description="Train PPO on an original level")
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--action_type", choices=ACTIONS, default="simple")
    parser.add_argument("--num_processes", type=positive_int, default=8)
    parser.add_argument("--batch_size", type=positive_int, default=16, help="Batches per epoch")
    parser.add_argument("--num_global_steps", type=int, default=5_000_000, help="Preview step limit")
    parser.add_argument("--max_actions", type=int, default=200, help="Preview repetition limit")
    parser.add_argument("--save_interval", type=int, default=0, help="Save every N rollouts if set")
    parser.add_argument("--log_path", default="tensorboard/ppo_super_mario_bros")
    parser.add_argument("--saved_path", default="trained_models")
    add_ppo_options(parser)
    return parser.parse_args()


def train(opt):
    torch.manual_seed(123)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Path(opt.log_path).mkdir(parents=True, exist_ok=True)
    Path(opt.saved_path).mkdir(parents=True, exist_ok=True)
    path = Path(opt.saved_path) / f"ppo_super_mario_bros_{opt.world}_{opt.stage}"

    games = MultipleEnvironments(opt.world, opt.stage, opt.action_type, opt.num_processes)
    model = PPO(games.num_states, games.num_actions).to(device)
    model.share_memory()
    viewer = mp.get_context("spawn").Process(target=preview, args=(opt, model), daemon=True)
    viewer.start()
    try:
        trainer = Trainer(model, opt, games.reset(), games.step)
        rollout = 0
        while True:
            loss = trainer.train_rollout(opt.num_local_steps, batch_count=opt.batch_size)
            rollout += 1
            print(f"Rollout {rollout}. Loss {loss:.4f}", flush=True)
            if opt.save_interval and rollout % opt.save_interval == 0:
                torch.save(model.state_dict(), path)
                print(f"Saved {path}", flush=True)
    except KeyboardInterrupt:
        print("Training stopped")
    finally:
        games.close()
        viewer.terminate()
        viewer.join()


if __name__ == "__main__":
    train(get_args())
