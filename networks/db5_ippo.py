"""Shared four-player IPPO: basic_5 features, masked actor and PopArt critic."""
import numpy as np
import torch
from torch import nn


def mlp(output, gain, inputs=114):
    layers = [nn.LayerNorm(inputs)]
    previous = inputs
    for width in (256, 128, 64):
        linear = nn.Linear(previous, width)
        nn.init.orthogonal_(linear.weight, np.sqrt(2))
        nn.init.zeros_(linear.bias)
        layers.extend((linear, nn.ReLU()))
        previous = width
    linear = nn.Linear(previous, output)
    nn.init.orthogonal_(linear.weight, gain)
    nn.init.zeros_(linear.bias)
    layers.append(linear)
    return nn.Sequential(*layers)


def masked_logits(actor, observations):
    # Upstream's first 19 entries are availability, not physical features.
    logits = actor(observations[..., 19:])
    return logits.masked_fill(observations[..., :19] < 0.5, -1e9)


class DB5Policy(nn.Module):
    def __init__(self, critic_inputs=114):
        super().__init__()
        self.actor = mlp(19, 0.01)
        self.critic = mlp(1, 1.0, critic_inputs)
        self.register_buffer('value_mean', torch.zeros(()))
        self.register_buffer('value_second', torch.ones(()))
        self.register_buffer('value_std', torch.ones(()))

    def forward(self, observations):
        return masked_logits(self.actor, observations)

    def critic_input(self, features):
        """Local critic: each player's own row. ``features`` is [..., rows, 133]."""
        return features[..., :4, :]

    def export_module(self):
        """E8 exports the full module; only forward (the actor) is traced/used."""
        return self

    def normalized_value(self, observations):
        return self.critic(observations[..., 19:]).squeeze(-1)

    def value(self, observations):
        return self.normalized_value(observations) * self.value_std + self.value_mean

    @torch.no_grad()
    def update_popart(self, returns, optimizer=None, beta=0.99999):
        old_mean, old_std = self.value_mean.clone(), self.value_std.clone()
        # beta is per sample; update once per rollout, never once per PPO epoch.
        decay = beta ** returns.numel()
        self.value_mean.mul_(decay).add_(returns.mean() * (1 - decay))
        self.value_second.mul_(decay).add_(returns.square().mean() * (1 - decay))
        self.value_std.copy_((self.value_second - self.value_mean.square()).clamp(min=0.01).sqrt())
        ratio = old_std / self.value_std
        head = self.critic[-1]
        head.weight.mul_(ratio)
        head.bias.copy_((old_std * head.bias + old_mean - self.value_mean) / self.value_std)
        # Express Adam's head moments in the new normalized target coordinates.
        if optimizer is not None:
            for parameter in head.parameters():
                state = optimizer.state.get(parameter, {})
                if 'exp_avg' in state:
                    state['exp_avg'].mul_(ratio)
                    state['exp_avg_sq'].mul_(ratio.square())


def gae(rewards, values, next_value, dones, gamma=0.9995, lam=0.95):
    """[time, env, player]; tournament clock is a terminal match boundary."""
    advantages = torch.zeros_like(values)
    carry = torch.zeros_like(next_value)
    for t in reversed(range(len(rewards))):
        keep = 1.0 - dones[t].unsqueeze(-1)
        after = next_value if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t].unsqueeze(-1) + gamma * keep * after - values[t]
        carry = delta + gamma * lam * keep * carry
        advantages[t] = carry
    return advantages, advantages + values
