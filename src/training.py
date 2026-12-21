#PPO training shared by the original and custom levels

import argparse

import torch
from torch.distributions import Categorical
from torch.nn import functional as F


def positive_int(text):
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("Enter a positive integer")
    return number


def add_ppo_options(parser):
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.9, help="Reward discount")
    parser.add_argument("--tau", type=float, default=1.0, help="Advantage smoothing")
    parser.add_argument("--beta", type=float, default=0.01, help="Entropy weight")
    parser.add_argument("--epsilon", type=float, default=0.2, help="PPO clip range")
    parser.add_argument("--num-epochs", "--num_epochs", type=positive_int, default=10)
    parser.add_argument("--num-local-steps", "--num_local_steps", type=positive_int, default=512)


def calculate_returns(rewards, dones, values, next_value, gamma, tau):
    #Work backwards in time, keeping each game's rewards separate
    returns = torch.empty_like(values)
    advantage = 0
    for t in reversed(range(len(rewards))):
        continuing = 1 - dones[t]
        future = advantage * gamma * tau * continuing
        target = future + rewards[t] + gamma * next_value * continuing
        advantage = target - values[t]
        returns[t] = advantage + values[t]
        next_value = values[t]
    return returns


class Trainer:
    def __init__(self, model, options, initial_state, step):
        self.model = model
        self.options = options
        self.optimizer = torch.optim.Adam(model.parameters(), lr=options.lr)
        self.device = next(model.parameters()).device
        self.state = torch.as_tensor(initial_state, device=self.device)
        self.step = step

    @torch.no_grad()
    def collect(self, steps):
        states, actions, log_probs = [], [], []
        values, rewards, dones = [], [], []

        for _ in range(steps):
            scores, value = self.model(self.state)
            policy = Categorical(scores.softmax(dim=1))
            action = policy.sample()

            states.append(self.state)
            actions.append(action)
            log_probs.append(policy.log_prob(action))
            values.append(value.squeeze(1))

            state, reward, done = self.step(action.tolist())
            rewards.append(reward)
            dones.append(done)
            self.state = torch.as_tensor(state, device=self.device)

        _, next_value = self.model(self.state)
        values = torch.stack(values)
        rewards = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        dones = torch.tensor(dones, device=self.device, dtype=torch.float32)
        returns = calculate_returns(
            rewards, dones, values, next_value.squeeze(1), self.options.gamma, self.options.tau
        )
        advantages = returns - values
        return (
            torch.cat(states), torch.cat(actions), torch.cat(log_probs),
            returns.flatten(), advantages.flatten(),
        )

    def update(self, states, actions, old_log_probs, returns, advantages):
        scores, values = self.model(states)
        policy = Categorical(scores.softmax(dim=1))
        ratio = (policy.log_prob(actions) - old_log_probs).exp()

        epsilon = self.options.epsilon
        clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
        actor_loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
        critic_loss = F.smooth_l1_loss(values.squeeze(1), returns)
        entropy = policy.entropy().mean()
        loss = actor_loss + critic_loss - self.options.beta * entropy

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        self.optimizer.step()
        return loss.item()

    def train_rollout(self, steps, batch_count=None):
        states, actions, log_probs, returns, advantages = self.collect(steps)
        size = len(states)
        order = torch.randperm(size)
        for epoch in range(self.options.num_epochs):
            if batch_count is None:
                batches = order.split(self.options.batch_size)
            else:
                if epoch:
                    order = torch.randperm(size)
                batches = order.tensor_split(min(batch_count, size))

            for batch in batches:
                loss = self.update(
                    states[batch], actions[batch], log_probs[batch],
                    returns[batch], advantages[batch],
                )
        return loss
