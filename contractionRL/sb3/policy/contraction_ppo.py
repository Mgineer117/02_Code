"""PPO with an on-policy metric and a contraction penalty on training rewards."""

from collections import deque

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnvWrapper

from contractionRL.ncm.models import NeuralContractionMetric
from contractionRL.ncm.sdp import EPS


class ContractionRegularizedReward(VecEnvWrapper):
    def __init__(self, env, metric, lbd, contraction_coef, n_steps):
        super().__init__(env)
        plant = env.get_attr("unwrapped", indices=0)[0]
        self.encode_x = plant.encode_x
        self.angles = list(plant.angle_indices)
        self.dt = plant.dt
        self.metric = metric
        self.device = next(metric.parameters()).device
        self.lbd = lbd
        self.contraction_coef = contraction_coef
        self.transitions = deque(maxlen=n_steps)

    def reset(self):
        obs = self.venv.reset()
        self.previous = np.stack((obs["x"], obs["xref"]))
        self.transitions.clear()
        return obs

    def violation(self, embed_x, error):
        M = self.metric(embed_x)
        before, after = (error * (M @ error.unsqueeze(-1)).squeeze(-1)).sum(dim=-1)
        return ((after - before) / self.dt + 2 * (self.lbd + EPS) * before).relu()

    @torch.no_grad()
    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        current = np.stack((obs["x"], obs["xref"]))
        successor = current.copy()
        # SB3 returns the next episode's reset observation in done slots.
        for i in np.flatnonzero(dones):
            terminal = infos[i]["terminal_observation"]
            successor[:, i] = (terminal["x"], terminal["xref"])

        x, xref = torch.as_tensor(np.stack((self.previous, successor), axis=1),
                                  dtype=torch.float32, device=self.device)
        self.previous = current
        error = x - xref
        error[..., self.angles] = (error[..., self.angles] + torch.pi) % (2 * torch.pi) - torch.pi
        embed_x = self.encode_x(x)
        self.transitions.append((embed_x, error))
        rewards = rewards - self.contraction_coef * self.violation(embed_x, error).cpu().numpy()
        return obs, rewards, dones, infos


class ContractionPPO(PPO):
    def __init__(self, policy, env, *, lbd=0.5, contraction_coef=0.03,
                 metric_learning_rate=1e-3, **kwargs):
        self.lbd = lbd
        self.contraction_coef = contraction_coef
        self.metric_learning_rate = metric_learning_rate
        super().__init__(policy, env, **kwargs)

    def _setup_model(self):
        super()._setup_model()
        x_dim = self.observation_space["x"].shape[0]
        if not hasattr(self, "embed_x_dim"):
            plant = self.env.get_attr("unwrapped", indices=0)[0]
            self.embed_x_dim = plant.encode_x(torch.zeros(x_dim)).shape[-1]
        self.metric = NeuralContractionMetric(x_dim, self.embed_x_dim).to(self.device)
        self.metric_optimizer = torch.optim.Adam(self.metric.parameters(), lr=self.metric_learning_rate)
        if self.env is None:
            return
        env = self.env.venv if isinstance(self.env, ContractionRegularizedReward) else self.env
        self.env = ContractionRegularizedReward(
            env, self.metric, self.lbd, self.contraction_coef, self.n_steps,
        )
        if self._last_obs is not None:
            self.env.previous = np.stack((self._last_obs["x"], self._last_obs["xref"]))

    def train(self):
        super().train()
        embed_x, errors = zip(*self.env.transitions, strict=True)
        violations = self.env.violation(torch.cat(embed_x, dim=1), torch.cat(errors, dim=1))
        loss = violations.mean()
        self.metric_optimizer.zero_grad()
        loss.backward()
        self.metric_optimizer.step()
        self.env.transitions.clear()
        self.logger.record("train/metric_loss", loss.item())
        self.logger.record("train/contraction_violation_fraction", (violations > 0).float().mean().item())

    def _get_torch_save_params(self):
        state_dicts, variables = super()._get_torch_save_params()
        return [*state_dicts, "metric", "metric_optimizer"], variables
