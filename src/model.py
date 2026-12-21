import torch
from torch import nn
import torch.nn.functional as func


class PPO(nn.Module):
    def __init__(self, num_inputs, num_actions):
        super().__init__()
        self.conv1 = nn.Conv2d(num_inputs, 32, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.linear = nn.Linear(32 * 6 * 6, 512)
        self.critic_linear = nn.Linear(512, 1)
        self.actor_linear = nn.Linear(512, num_actions)

        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(layer.weight, nn.init.calculate_gain("relu"))
                nn.init.zeros_(layer.bias)

    def forward(self, frames):
        x = func.relu(self.conv1(frames))
        x = func.relu(self.conv2(x))
        x = func.relu(self.conv3(x))
        x = func.relu(self.conv4(x))
        features = self.linear(x.flatten(1))
        return self.actor_linear(features), self.critic_linear(features)

    def load(self, path):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if len(weights["actor_linear.bias"]) != self.actor_linear.out_features:
            raise ValueError("Choose the action type this model was trained with. Bundled models use simple.")
        self.load_state_dict(weights)

    @torch.no_grad()
    def choose_action(self, state):
        frames = torch.as_tensor(state, device=self.conv1.weight.device)
        scores, _ = self(frames)
        return scores.argmax().item()
