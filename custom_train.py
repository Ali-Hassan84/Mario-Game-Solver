import argparse
import json
import os

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from src.custom_level import CustomLevelEnv
from src.custom_level import level_fingerprint, model_level_metadata_path
from src.model import PPO


def get_args():
    parser = argparse.ArgumentParser("Train PPO on a custom Mario level")
    parser.add_argument("--level", required=True)
    parser.add_argument("--model", default="custom_models/ppo_custom")
    parser.add_argument("--base-model", default="trained_models/ppo_super_mario_bros_1_1")
    parser.add_argument("--num-steps", type=int, default=100000)
    parser.add_argument("--num-local-steps", type=int, default=512)
    parser.add_argument("--num-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--save-every", type=int, default=10000)
    return parser.parse_args()


def save_model(model, path, level_path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(model.state_dict(), path)
    metadata = {
        "level_fingerprint": level_fingerprint(level_path),
        "level_path": os.path.abspath(level_path),
    }
    metadata_path = model_level_metadata_path(path)
    temporary_path = "{}.tmp".format(metadata_path)
    with open(temporary_path, "w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)
    os.replace(temporary_path, metadata_path)


def train(opt):
    env = CustomLevelEnv(opt.level)
    model = PPO(4, 7)

    metadata_path = model_level_metadata_path(opt.model)
    existing_matches_level = False
    if os.path.isfile(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as metadata_file:
                existing_matches_level = (
                    json.load(metadata_file).get("level_fingerprint")
                    == level_fingerprint(opt.level)
                )
        except (OSError, ValueError, json.JSONDecodeError):
            existing_matches_level = False

    if os.path.isfile(opt.model) and existing_matches_level:
        model.load_state_dict(torch.load(opt.model, map_location="cpu"))
        print("Resuming {}".format(opt.model))
    elif opt.base_model and os.path.isfile(opt.base_model):
        model.load_state_dict(torch.load(opt.base_model, map_location="cpu"))
        print("Initialized from {}".format(opt.base_model))
    else:
        print("Starting with a fresh PPO model")

    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
    state = torch.from_numpy(env.reset())
    total_steps = 0
    next_save = opt.save_every

    while total_steps < opt.num_steps:
        states = []
        actions = []
        old_log_policies = []
        values = []
        rewards = []
        dones = []

        rollout_steps = min(opt.num_local_steps, opt.num_steps - total_steps)
        for _ in range(rollout_steps):
            states.append(state)
            logits, value = model(state)
            policy = F.softmax(logits, dim=1)
            distribution = Categorical(policy)
            action = distribution.sample()
            actions.append(action)
            old_log_policies.append(distribution.log_prob(action))
            values.append(value.reshape(-1))

            state_np, reward, done, _ = env.step(action.item())
            rewards.append(torch.tensor(reward))
            dones.append(torch.tensor(float(done)))
            state = torch.from_numpy(state_np)
            total_steps += 1
            if done:
                state = torch.from_numpy(env.reset())

        with torch.no_grad():
            _, next_value = model(state)
        next_value = next_value.squeeze()

        old_log_policies = torch.cat(old_log_policies).detach()
        actions = torch.cat(actions)
        values = torch.cat(values).detach()
        states = torch.cat(states)
        rewards = torch.stack(rewards)
        dones = torch.stack(dones)

        gae = torch.tensor(0.0)
        returns = []
        for value, reward, done in reversed(list(zip(values, rewards, dones))):
            gae = gae * opt.gamma * opt.tau
            gae = gae + reward + opt.gamma * next_value * (1 - done) - value
            next_value = value
            returns.append(gae + value)
        returns = torch.stack(list(reversed(returns))).detach()
        advantages = returns - values

        permutation = torch.randperm(rollout_steps)
        for _ in range(opt.num_epochs):
            for start in range(0, rollout_steps, opt.batch_size):
                batch_indices = permutation[start:start + opt.batch_size]
                logits, value = model(states[batch_indices])
                policy = F.softmax(logits, dim=1)
                distribution = Categorical(policy)
                new_log_policy = distribution.log_prob(actions[batch_indices])
                ratio = torch.exp(new_log_policy - old_log_policies[batch_indices])
                actor_loss = -torch.mean(torch.min(
                    ratio * advantages[batch_indices],
                    torch.clamp(ratio, 1 - opt.epsilon, 1 + opt.epsilon) * advantages[batch_indices],
                ))
                critic_loss = F.smooth_l1_loss(
                    returns[batch_indices],
                    value.reshape(-1),
                )
                entropy_loss = torch.mean(distribution.entropy())
                loss = actor_loss + critic_loss - opt.beta * entropy_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        print(
            "Steps: {}. Loss: {:.4f}".format(
                total_steps,
                float(loss.detach()),
            ),
            flush=True,
        )
        print(
            "PROGRESS: {}/{}".format(total_steps, opt.num_steps),
            flush=True,
        )
        if total_steps >= next_save:
            save_model(model, opt.model, opt.level)
            print("Saved {}".format(opt.model))
            next_save += opt.save_every

    save_model(model, opt.model, opt.level)
    print("Training complete. Saved {}".format(opt.model))
    env.close()


if __name__ == "__main__":
    train(get_args())
