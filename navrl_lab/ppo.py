"""NavRL's PPO (training/scripts/ppo.py + utils.py) in plain PyTorch, without torchrl/tensordict.

Same networks, initialisation, Beta policy, GAE(0.99, 0.95), value normalisation, Huber critic loss,
clipping, entropy coefficient, three Adam optimisers and gradient clipping (actor and critic only).
The observation is one flat tensor (N, 205): state 8 | lidar 1x36x4 | direction 3 | dynamic obstacles 1x5x10.

Differences
  - The Beta sample is clamped to [1e-6, 1 - 1e-6]. With alpha or beta equal to 1, a sample of exactly
    0 or 1 gives log_prob = 0 * log(0) = NaN (one cause of "NaN occurred during training", NavRL #141).
  - The value of the next state is computed during collection with the same parameters, instead of
    after collection on the stored next observations (same numbers, less memory).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .frames import to_world_frame

STATE_DIM, LIDAR_SHAPE, DIR_DIM, DYN_SHAPE = 8, (1, 36, 4), 3, (1, 5, 10)
LIDAR_DIM = 1 * 36 * 4
DYN_DIM = 1 * 5 * 10


def split_obs(obs):
    n = obs.shape[0]
    s = obs[:, :STATE_DIM]
    lidar = obs[:, STATE_DIM : STATE_DIM + LIDAR_DIM].reshape(n, *LIDAR_SHAPE)
    direction = obs[:, STATE_DIM + LIDAR_DIM : STATE_DIM + LIDAR_DIM + DIR_DIM].reshape(n, 1, 3)
    dyn = obs[:, STATE_DIM + LIDAR_DIM + DIR_DIM :].reshape(n, *DYN_SHAPE)
    return s, lidar, direction, dyn


class ValueNorm(nn.Module):
    def __init__(self, beta=0.995, epsilon=1e-5):
        super().__init__()
        self.beta, self.epsilon = beta, epsilon
        self.register_buffer("running_mean", torch.zeros(1))
        self.register_buffer("running_mean_sq", torch.zeros(1))
        self.register_buffer("debiasing_term", torch.tensor(0.0))

    def running_mean_var(self):
        m = self.running_mean / self.debiasing_term.clamp(min=self.epsilon)
        m2 = self.running_mean_sq / self.debiasing_term.clamp(min=self.epsilon)
        return m, (m2 - m**2).clamp(min=1e-2)

    @torch.no_grad()
    def update(self, x):
        dim = tuple(range(x.dim() - 1))
        w = self.beta
        self.running_mean.mul_(w).add_(x.mean(dim=dim) * (1 - w))
        self.running_mean_sq.mul_(w).add_((x**2).mean(dim=dim) * (1 - w))
        self.debiasing_term.mul_(w).add_(1.0 * (1 - w))

    def normalize(self, x):
        m, v = self.running_mean_var()
        return (x - m) / torch.sqrt(v)

    def denormalize(self, x):
        m, v = self.running_mean_var()
        return x * torch.sqrt(v) + m


def make_mlp(units):
    layers = []
    for n in units:
        layers += [nn.LazyLinear(n), nn.LeakyReLU(), nn.LayerNorm(n)]
    return nn.Sequential(*layers)


class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.LazyConv2d(4, kernel_size=[5, 3], padding=[2, 1]), nn.ELU(),
            nn.LazyConv2d(16, kernel_size=[5, 3], stride=[2, 1], padding=[2, 1]), nn.ELU(),
            nn.LazyConv2d(16, kernel_size=[5, 3], stride=[2, 2], padding=[2, 1]), nn.ELU(),
            nn.Flatten(),
            nn.LazyLinear(128), nn.LayerNorm(128),
        )
        self.dyn = nn.Sequential(nn.Flatten(), make_mlp([128, 64]))
        self.mlp = make_mlp([256, 256])

    def forward(self, obs):
        s, lidar, _, dyn = split_obs(obs)
        return self.mlp(torch.cat([self.cnn(lidar), s, self.dyn(dyn)], -1))


class BetaActor(nn.Module):
    def __init__(self, action_dim):
        super().__init__()
        self.alpha_layer = nn.LazyLinear(action_dim)
        self.beta_layer = nn.LazyLinear(action_dim)

    def forward(self, f):
        alpha = 1.0 + F.softplus(self.alpha_layer(f)) + 1e-6
        beta = 1.0 + F.softplus(self.beta_layer(f)) + 1e-6
        return alpha, beta


def beta_dist(alpha, beta):
    return torch.distributions.Independent(torch.distributions.Beta(alpha, beta), 1)


class PPO(nn.Module):
    def __init__(self, device, action_dim=3, action_limit=2.0, lr=5e-4, clip_ratio=0.1, entropy_coef=1e-3,
                 epochs=4, num_minibatches=16):
        super().__init__()
        self.device = device
        self.action_dim, self.action_limit = action_dim, action_limit
        self.clip_ratio, self.entropy_coef = clip_ratio, entropy_coef
        self.epochs, self.num_minibatches = epochs, num_minibatches
        self.feature_extractor = FeatureExtractor().to(device)
        self.actor = BetaActor(action_dim).to(device)
        self.critic = nn.LazyLinear(1).to(device)
        self.value_norm = ValueNorm().to(device)
        self.gamma, self.lmbda = 0.99, 0.95
        self.critic_loss_fn = nn.HuberLoss(delta=10)
        # materialise the lazy modules, then initialise as NavRL does
        with torch.no_grad():
            f = self.feature_extractor(torch.zeros(2, STATE_DIM + LIDAR_DIM + DIR_DIM + DYN_DIM, device=device))
            self.actor(f)
            self.critic(f)

        def init_(m):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 0.01)
                nn.init.constant_(m.bias, 0.0)

        self.actor.apply(init_)
        self.critic.apply(init_)
        self.fe_optim = torch.optim.Adam(self.feature_extractor.parameters(), lr=lr)
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.optimizers = (self.fe_optim, self.actor_optim, self.critic_optim)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        """Returns (world action [N, 3], normalised action [N, 3], log_prob [N], value [N, 1])."""
        f = self.feature_extractor(obs)
        alpha, beta = self.actor(f)
        dist = beta_dist(alpha, beta)
        a_n = dist.mean if deterministic else dist.sample()
        a_n = a_n.clamp(1e-6, 1.0 - 1e-6)
        logp = dist.log_prob(a_n)
        value = self.critic(f)
        actions = 2 * a_n * self.action_limit - self.action_limit
        _, _, direction, _ = split_obs(obs)
        actions_world = to_world_frame(actions.unsqueeze(1), direction).squeeze(1)
        return actions_world, a_n, logp, value

    @torch.no_grad()
    def value(self, obs):
        return self.critic(self.feature_extractor(obs))

    def gae(self, reward, terminated, value, next_value):
        # (N, T, 1), same loop as NavRL's GAE
        T = terminated.shape[1]
        adv = torch.zeros_like(reward)
        not_done = 1 - terminated.float()
        gae = 0
        for t in reversed(range(T)):
            delta = reward[:, t] + self.gamma * next_value[:, t] * not_done[:, t] - value[:, t]
            adv[:, t] = gae = delta + self.gamma * self.lmbda * not_done[:, t] * gae
        return adv, adv + value

    def train_step(self, buf):
        """buf: dict of (N, T, ...) tensors: obs, a_n, logp, value, reward, terminated, next_value."""
        values = self.value_norm.denormalize(buf["value"])
        next_values = self.value_norm.denormalize(buf["next_value"])
        adv, ret = self.gae(buf["reward"], buf["terminated"], values, next_values)
        adv = (adv - adv.mean()) / adv.std().clip(1e-7)
        self.value_norm.update(ret)
        ret = self.value_norm.normalize(ret)

        flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in buf.items()}
        flat["adv"], flat["ret"] = adv.reshape(-1, 1), ret.reshape(-1, 1)
        total = flat["obs"].shape[0]
        infos = []
        for _ in range(self.epochs):
            perm = torch.randperm((total // self.num_minibatches) * self.num_minibatches, device=self.device)
            for idx in perm.reshape(self.num_minibatches, -1):
                infos.append(self._update({k: v[idx] for k, v in flat.items()}))
        return {k: torch.stack([i[k] for i in infos]).mean().item() for k in infos[0]}

    def _update(self, mb):
        f = self.feature_extractor(mb["obs"])
        alpha, beta = self.actor(f)
        dist = beta_dist(alpha, beta)
        log_probs = dist.log_prob(mb["a_n"])
        entropy_loss = -self.entropy_coef * dist.entropy().mean()
        ratio = torch.exp(log_probs - mb["logp"]).unsqueeze(-1)
        surr1 = mb["adv"] * ratio
        surr2 = mb["adv"] * ratio.clamp(1 - self.clip_ratio, 1 + self.clip_ratio)
        actor_loss = -torch.mean(torch.min(surr1, surr2)) * self.action_dim
        b_value = mb["value"]
        value = self.critic(f)
        value_clipped = b_value + (value - b_value).clamp(-self.clip_ratio, self.clip_ratio)
        critic_loss = torch.max(self.critic_loss_fn(mb["ret"], value_clipped), self.critic_loss_fn(mb["ret"], value))
        loss = entropy_loss + actor_loss + critic_loss
        self.fe_optim.zero_grad()
        self.actor_optim.zero_grad()
        self.critic_optim.zero_grad()
        loss.backward()
        actor_grad_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=5.0)
        critic_grad_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=5.0)
        self.fe_optim.step()
        self.actor_optim.step()
        self.critic_optim.step()
        explained_var = 1 - F.mse_loss(value, mb["ret"]) / mb["ret"].var()
        return {
            "actor_loss": actor_loss.detach(),
            "critic_loss": critic_loss.detach(),
            "entropy": entropy_loss.detach(),
            "actor_grad_norm": actor_grad_norm.detach(),
            "critic_grad_norm": critic_grad_norm.detach(),
            "explained_var": explained_var.detach(),
        }
