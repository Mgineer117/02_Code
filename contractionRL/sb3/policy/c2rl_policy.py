"""Fit a CV-STEM metric at initialization and use it for PPO rewards."""

from copy import deepcopy

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from tqdm import tqdm

from contractionRL.ncm.models import NeuralContractionMetric


class MetricTrackingReward(gym.Wrapper):
    def __init__(self, env, metric=None):
        super().__init__(env)
        self.angles = list(env.unwrapped.angle_indices)
        if metric is not None:
            self.set_metric(metric)

    def set_metric(self, metric):
        self.metric = metric
        self.median_condition_number = (self.metric.m_upper - self.metric.m_lower) / 2.0

    @torch.no_grad()
    def _energy(self, obs):
        x = obs["x"]
        error = x - obs["xref"]
        error[self.angles] = (error[self.angles] + np.pi) % (2.0 * np.pi) - np.pi
        embed_x = self.unwrapped.encode_x(torch.as_tensor(x, dtype=torch.float32))
        return float(error @ self.metric(embed_x).numpy() @ error)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.energy = self._energy(obs)
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        energy = self._energy(obs)
        reward = self.energy - energy - self.median_condition_number * self.unwrapped.failure_penalty * terminated
        self.energy = energy
        return obs, reward, terminated, truncated, info


class C2RL(PPO):
    def __init__(self, policy, env, *, metrics_path=None, ncm_epochs=3000, **kwargs):
        if metrics_path is not None:
            seed = kwargs.get("seed")
            if seed is not None:
                set_random_seed(seed)
            plant = env.get_attr("unwrapped", indices=0)[0]
            self._fit_metric(metrics_path, plant, ncm_epochs)
        elif kwargs.get("_init_setup_model", True):
            raise ValueError("Starting C2RL requires synthesized CV-STEM metrics")

        super().__init__(policy, env, **kwargs)

    def _fit_metric(self, metrics_path, plant, n_epochs):
        with np.load(metrics_path) as archive:
            x = archive["x"]
            M_hat = archive["M"]
            train_size = int(archive["train_size"])

        train_x = torch.as_tensor(x[:train_size], dtype=torch.float32)
        val_x = torch.as_tensor(x[train_size:], dtype=torch.float32)
        train_embed_x = plant.encode_x(train_x)
        val_embed_x = plant.encode_x(val_x)

        eigenvalues = np.linalg.eigvalsh(M_hat)
        self.metric_bounds = (0.95 * float(eigenvalues.min()), 1.05 * float(eigenvalues.max()))
        M_hat = torch.as_tensor(M_hat, dtype=train_x.dtype)
        train_M_hat, val_M_hat = M_hat[:train_size], M_hat[train_size:]

        self.embed_x_dim = train_embed_x.shape[-1]
        metric = NeuralContractionMetric(plant.x_dim, self.embed_x_dim, *self.metric_bounds)
        optimizer = torch.optim.Adam(metric.parameters(), lr=1e-3)
        patience = 50
        patience_counter = 0
        best_val_loss = float("inf")
        best_metric_weights = deepcopy(metric.state_dict())
        progress = tqdm(range(n_epochs), desc="NCM training", unit="epoch")
        for _ in progress:
            metric.train()
            optimizer.zero_grad()
            loss = torch.linalg.matrix_norm(metric(train_embed_x) - train_M_hat, ord="fro").mean()
            loss.backward()
            optimizer.step()

            metric.eval()
            with torch.no_grad():
                val_loss = torch.linalg.matrix_norm(metric(val_embed_x) - val_M_hat, ord="fro").mean().item()
            progress.set_postfix(train_loss=loss.item(), val_loss=val_loss)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_metric_weights = deepcopy(metric.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter == patience:
                tqdm.write("Early stopping triggered.")
                break

        metric.load_state_dict(best_metric_weights)
        self.metric = metric.requires_grad_(False).eval()

    def _setup_model(self):
        super()._setup_model()
        if not hasattr(self, "metric"):
            x_dim = self.observation_space["x"].shape[0]
            self.metric = NeuralContractionMetric(x_dim, self.embed_x_dim, *self.metric_bounds).requires_grad_(False).eval()
        if self.env is None:
            return
        if self.env.has_attr("set_metric"):
            self.env.env_method("set_metric", self.metric)
            return

        # Keep Monitor outside the reward wrapper so it records the shaped return.
        for index, env in enumerate(self.env.envs):
            if isinstance(env, Monitor):
                env.env = MetricTrackingReward(env.env, self.metric)
            else:
                self.env.envs[index] = MetricTrackingReward(env, self.metric)

    def _get_torch_save_params(self):
        state_dicts, variables = super()._get_torch_save_params()
        return [*state_dicts, "metric"], variables
