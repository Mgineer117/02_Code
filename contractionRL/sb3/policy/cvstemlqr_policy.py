"""Fit a CV-STEM metric model and apply its tracking feedback."""

import numpy as np
import torch
from gymnasium.spaces import Box
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.policies import BasePolicy

from contractionRL.dynamics.models import DynamicsModelEnsemble
from contractionRL.ncm.models import NeuralContractionMetric
from contractionRL.ncm.sdp import synthesize_metrics


class CVSTEMLQRPolicy(BasePolicy):
    def __init__(self, observation_space, action_space, env_class, dynamics_model, metric_bounds):
        super().__init__(observation_space, action_space)
        self.metric = NeuralContractionMetric(observation_space["x"].shape[0], *metric_bounds)
        self.dynamics_model = dynamics_model.requires_grad_(False).eval()
        self.plant = env_class(model=self.dynamics_model)

    def _predict(self, observation, deterministic=False):
        x = observation["x"].float()
        uref = observation["uref"].to(x)
        error = x - observation["xref"].to(x)
        angles = list(self.plant.angle_indices)
        error[..., angles] = (error[..., angles] + torch.pi) % (2 * torch.pi) - torch.pi
        _, B = self.plant.get_learned_f_and_B(x, uref)
        return uref - (B.mT @ self.metric(x) @ error.unsqueeze(-1)).squeeze(-1)


class CVSTEMLQR(BaseAlgorithm):
    def __init__(
        self, policy=CVSTEMLQRPolicy, env=None, learning_rate=1e-3, rate=0.5, n_epochs=100,
        seed=None, device="cpu", verbose=0, _init_setup_model=True, *, dynamics_model=None,
    ):
        super().__init__(
            policy, env, learning_rate, seed=seed, device=device, verbose=verbose,
            support_multi_env=True, supported_action_spaces=(Box,),
        )
        self.rate = rate
        self.n_epochs = n_epochs
        self.metric_bounds = (0.1, 1.0)
        if _init_setup_model:
            plant = self.env.get_attr("unwrapped", indices=0)[0]
            if dynamics_model is None:
                dynamics_model = plant.model
            member = dynamics_model.models[0]
            self.env_class = type(plant)
            self.model_kwargs = dict(
                x_dim=member.x_dim, x_embed_dim=member.x_embed_dim, u_dim=member.u_dim,
                hidden_dim=member.f_fc1.out_features, num_models=len(dynamics_model.models),
            )
            self._setup_model(dynamics_model)

    def _setup_model(self, dynamics_model=None):
        self.set_random_seed(self.seed)
        if dynamics_model is None:
            dynamics_model = DynamicsModelEnsemble(**self.model_kwargs)
        self.policy = self.policy_class(
            self.observation_space, self.action_space, self.env_class, dynamics_model, self.metric_bounds,
        ).to(self.device)

    def learn(self, total_timesteps=None, callback=None, reset_num_timesteps=True, *, x):
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != self.policy.metric.x_dim:
            raise ValueError("x must contain a batch of physical coordinates")
        count = len(x) if total_timesteps is None else total_timesteps
        if not 1 <= count <= len(x) or self.n_epochs < 1:
            raise ValueError("The sample count must fit the dataset and the number of epochs must be positive")
        x = x[:count]

        targets = synthesize_metrics(self.policy.plant, x, rate=self.rate)
        eigenvalues = np.linalg.eigvalsh(targets)
        self.metric_bounds = (0.9 * float(eigenvalues.min()), 1.1 * float(eigenvalues.max()))
        metric = self.policy.metric
        metric.m_lower, metric.m_upper = self.metric_bounds
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        targets = torch.as_tensor(targets, dtype=x.dtype, device=self.device)

        total_timesteps, callback = self._setup_learn(count, callback, reset_num_timesteps, "CVSTEMLQR")
        callback.on_training_start(locals(), globals())
        optimizer = torch.optim.Adam(metric.parameters(), lr=self.learning_rate)
        metric.train()
        for _ in range(self.n_epochs):
            optimizer.zero_grad()
            loss = (metric(x) - targets).square().mean()
            loss.backward()
            optimizer.step()
        self.num_timesteps = total_timesteps
        self.logger.record("train/metric_loss", loss.item())
        self.logger.dump(step=self.num_timesteps)
        callback.update_locals(locals())
        callback.on_step()
        callback.on_training_end()
        return self
