"""Fit a CV-STEM metric model and apply its tracking feedback."""

from copy import deepcopy

import numpy as np
import torch
from gymnasium.spaces import Box
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.policies import BasePolicy
from tqdm import tqdm

from contractionRL.dynamics.models import DynamicsModelEnsemble
from contractionRL.ncm.models import NeuralContractionMetric
from contractionRL.ncm.sdp import synthesize_metrics


class CVSTEMLQRPolicy(BasePolicy):
    def __init__(self, observation_space, action_space, env_class, dynamics_model, metric_bounds):
        super().__init__(observation_space, action_space)
        x_dim = observation_space["x"].shape[0]
        embed_x_dim = dynamics_model.models[0].x_embed_dim
        self.metric = NeuralContractionMetric(x_dim, embed_x_dim, *metric_bounds)
        self.dynamics_model = dynamics_model.requires_grad_(False).eval()
        self.plant = env_class(model=self.dynamics_model)

    def _predict(self, observation, deterministic=False):
        x = observation["x"].float()
        uref = observation["uref"].to(x)
        error = x - observation["xref"].to(x)
        angles = list(self.plant.angle_indices)
        error[..., angles] = (error[..., angles] + torch.pi) % (2 * torch.pi) - torch.pi
        _, B = self.plant.get_learned_f_and_B(x, uref)
        embed_x = self.plant.encode_x(x)
        return uref - (B.mT @ self.metric(embed_x) @ error.unsqueeze(-1)).squeeze(-1)


class CVSTEMLQR(BaseAlgorithm):
    def __init__(
        self, env, seed=None, learning_rate=1e-3, rate=0.5, device="cpu", verbose=0,
        *, policy=CVSTEMLQRPolicy, _init_setup_model=True,
    ):
        super().__init__(
            policy, env, learning_rate, seed=seed, device=device, verbose=verbose,
            support_multi_env=True, supported_action_spaces=(Box,),
        )
        if not _init_setup_model:
            return

        # extract dynamics model from env
        plant = self.env.get_attr("unwrapped", indices=0)[0]

        # SDP domain (same as we used for dynamics training)
        self.train_x, self.val_x = self.env.train_x, self.env.val_x
        self.train_size, self.val_size = len(self.train_x), len(self.val_x)
        self.x = np.concatenate((self.train_x, self.val_x))

        # SDP and define M lower and upper bounds for training ncm
        self.M_hat = synthesize_metrics(plant, self.x, rate=rate)
        eigenvalues = np.linalg.eigvalsh(self.M_hat)
        self.metric_bounds = (0.95 * float(eigenvalues.min()), 1.05 * float(eigenvalues.max()))

        self.env_class = type(plant)
        dynamics_model = plant.model
        member = dynamics_model.models[0]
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

    def learn(self, n_epochs, callback=None):
        train_x = torch.as_tensor(self.train_x, dtype=torch.float32, device=self.device)
        val_x = torch.as_tensor(self.val_x, dtype=torch.float32, device=self.device)
        train_embed_x = self.policy.plant.encode_x(train_x)
        val_embed_x = self.policy.plant.encode_x(val_x)

        M_hat = torch.as_tensor(self.M_hat, dtype=train_x.dtype, device=self.device)
        train_M_hat, val_M_hat = M_hat[:self.train_size], M_hat[self.train_size:]

        # what is this
        n_epochs, callback = self._setup_learn(n_epochs, callback, "CVSTEMLQR")
        callback.on_training_start(locals(), globals())

        metric = self.policy.metric
        optimizer = torch.optim.Adam(metric.parameters(), lr=self.learning_rate)
        patience = 50
        patience_counter = 0
        best_val_loss = float("inf")
        best_metric_weights = deepcopy(metric.state_dict())
        for epoch in tqdm(range(n_epochs), desc="NCM training", unit="epoch"):
            metric.train()
            optimizer.zero_grad()
            loss = torch.linalg.matrix_norm(metric(train_embed_x) - train_M_hat, ord="fro").mean()
            loss.backward()
            optimizer.step()

            metric.eval()
            with torch.no_grad():
                val_loss = (metric(val_embed_x) - val_M_hat).square().mean().item()
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_metric_weights = deepcopy(metric.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if epoch % 10 == 0 or epoch == n_epochs - 1 or patience_counter == patience:
                self.logger.record("train/metric_loss", loss.item())
                self.logger.record("train/val_metric_loss", val_loss)
                with tqdm.external_write_mode():
                    self.logger.dump(step=epoch)
            if patience_counter == patience:
                tqdm.write("Early stopping triggered.")
                break

        metric.load_state_dict(best_metric_weights)
        callback.update_locals(locals())
        callback.on_step()
        callback.on_training_end()
        return self
