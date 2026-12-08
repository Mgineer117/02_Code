"""Learn a tracking controller and metric from the sampled C3M conditions."""

from copy import deepcopy

import torch
from gymnasium.spaces import Box, Dict
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.policies import BasePolicy
from torch.func import jacrev, vmap
from tqdm import trange

from contractionRL.dynamics.models import _left_null_space
from contractionRL.ncm.models import NeuralContractionMetric
from .contraction_policy import ActorNetwork, ContractionExtractor


class C3MPolicy(BasePolicy):
    actor_keys = ("x", "xref", "uref", "pos_indices", "angle_indices")

    def __init__(self, observation_space, action_space, embed_x_dim, m_lower, m_upper):
        super().__init__(observation_space, action_space)
        actor_space = Dict({key: observation_space[key] for key in self.actor_keys if key in observation_space.spaces})
        self.features_extractor = ContractionExtractor(actor_space)
        self.actor = ActorNetwork(self.features_extractor, action_space)
        self.metric = NeuralContractionMetric(observation_space["x"].shape[0], embed_x_dim, m_lower, m_upper)
        self.register_buffer("u_low", torch.as_tensor(action_space.low))
        self.register_buffer("u_high", torch.as_tensor(action_space.high))

    def _predict(self, observation, deterministic=False):
        observation = {key: observation[key] for key in self.actor_keys if key in observation}
        observation["x"] = observation["x"].float()
        observation["xref"] = observation["xref"].float()
        features = self.features_extractor(observation)
        return self.actor(features).clamp(self.u_low, self.u_high)


def _sampled_violation(matrix, num_directions, generator):
    """Mean positive quadratic form over violating unit directions (upstream C3M loss)."""
    directions = torch.randn(num_directions, matrix.size(-1), device=matrix.device,
                             dtype=matrix.dtype, generator=generator)
    directions = torch.nn.functional.normalize(directions, dim=-1)
    values = ((directions @ matrix) * directions).sum(dim=-1)
    return values.relu().sum() / (values > 0).sum().clamp_min(1)


def _field_derivatives(dynamics, encode_x, x, batch_size):
    """Cache f, the columns of B, and their physical-state Jacobians for fixed data."""
    def fields(state):
        f, B = dynamics.predict_members(encode_x(state))
        result = torch.cat((f.mean(0).unsqueeze(-1), B.mean(0)), dim=-1)
        return result, result

    with torch.no_grad():
        batches = [vmap(jacrev(fields, has_aux=True))(batch) for batch in x.split(batch_size)]
        jacobians, values = (torch.cat(parts) for parts in zip(*batches))
        return values, jacobians.movedim(-2, 1), _left_null_space(values[:, :, 1:])


class C3M(BaseAlgorithm):
    def __init__(self, env, seed=None, *, learning_rate=1e-3, rate=0.5, epsilon=None,
                 m_lower=0.1, m_upper=10.0, batch_size=64, num_directions=1024,
                 tensorboard_log=None, device="cpu", verbose=0, policy=C3MPolicy, _init_setup_model=True):
        super().__init__(policy, env, learning_rate, seed=seed, device=device,
                         tensorboard_log=tensorboard_log, verbose=verbose,
                         support_multi_env=True, supported_action_spaces=(Box,))
        self.rate = rate
        self.epsilon = 0.1 * rate if epsilon is None else epsilon
        self.batch_size = batch_size
        self.num_directions = num_directions
        if min(rate, learning_rate, batch_size, num_directions) <= 0 or self.epsilon < 0:
            raise ValueError("C3M requires positive rate, learning rate and batch sizes, and nonnegative epsilon")
        if _init_setup_model:
            plant = self.env.get_attr("unwrapped", indices=0)[0]
            self.policy_kwargs = dict(embed_x_dim=plant.encode_x(torch.zeros(plant.x_dim)).numel(),
                                      m_lower=m_lower, m_upper=m_upper)
            self._setup_model()

    def _setup_model(self):
        self.set_random_seed(self.seed)
        self.policy = self.policy_class(self.observation_space, self.action_space, **self.policy_kwargs).to(self.device)

    def _residuals(self, obs, fields, jacobians, perpendicular, encode_x, training):
        # Keep reference quantities fixed when differentiating the deployed controller.
        x = obs["x"].requires_grad_()
        u = self.policy._predict(obs)
        K = torch.stack([torch.autograd.grad(column.sum(), x, create_graph=training, retain_graph=True)[0]
                         for column in u.unbind(-1)], dim=1)

        def metric(state):
            M = self.policy.metric(encode_x(state))
            return M, M

        # Reverse mode supports the mixed parameter/state derivatives through eigh.
        dM_dx, M = vmap(jacrev(metric, has_aux=True))(x.detach())
        W = torch.linalg.inv(M)
        # Directional derivatives along f and each input vector field b_j.
        dM = torch.einsum("bijk,bks->bsij", dM_dx, fields)
        dW = -W[:, None] @ dM @ W[:, None]
        dot_M = dM[:, 0] + torch.einsum("bs,bsij->bij", u, dM[:, 1:])
        A = jacobians[:, 0] + torch.einsum("bs,bsij->bij", u, jacobians[:, 1:])
        closed_loop = A + fields[:, :, 1:] @ K
        contraction = dot_M + closed_loop.mT @ M + M @ closed_loop + 2 * self.rate * M

        JW = jacobians @ W[:, None]
        c1 = perpendicular.mT @ (-dW[:, 0] + JW[:, 0] + JW[:, 0].mT + 2 * self.rate * W) @ perpendicular
        c2 = perpendicular.mT[:, None] @ (dW[:, 1:] - JW[:, 1:] - JW[:, 1:].mT) @ perpendicular[:, None]
        return contraction, c1, c2

    def learn(self, observations, train_size, dynamics, n_epochs, callback=None):
        _, callback = self._setup_learn(n_epochs * train_size, callback, tb_log_name="C3M")
        callback.on_training_start(locals(), globals())
        plant = self.env.get_attr("unwrapped", indices=0)[0]
        data = {key: observations[key].to(self.device, torch.float32) for key in ("x", "xref", "uref")}
        fields, jacobians, perpendicular = _field_derivatives(
            dynamics.to(self.device).requires_grad_(False).eval(), plant.encode_x, data["x"], self.batch_size,
        )
        indices = {key: torch.as_tensor(values, device=self.device) for key, values in plant._obs_indices.items()}
        optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.learning_rate)

        def run_epoch(rows, training, generator=None):
            self.policy.set_training_mode(training)
            total_loss = 0.0
            component_means = torch.zeros(3, device=self.device)
            passed = 0
            for batch in rows.split(self.batch_size):
                obs = {key: values[batch] for key, values in data.items()}
                obs.update({key: values.expand(len(batch), -1) for key, values in indices.items()})
                contraction, c1, c2 = self._residuals(
                    obs, fields[batch], jacobians[batch], perpendicular[batch], plant.encode_x, training,
                )
                c2_loss = c2.square().sum(dim=(1, 2, 3)).mean()
                contraction_loss, c1_loss = (
                    _sampled_violation(
                        matrix + self.epsilon * torch.eye(matrix.size(-1), device=self.device),
                        self.num_directions, generator,
                    )
                    for matrix in (contraction, c1)
                )
                loss = c2_loss + contraction_loss + c1_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite C3M loss")
                if training:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    components = torch.stack((contraction_loss, c1_loss, c2_loss)).detach()
                    component_means += components * (len(batch) / len(rows))
                else:
                    eig = torch.linalg.eigvalsh(contraction.detach())
                    passed += (eig[:, -1] <= -self.epsilon).sum().item()
                total_loss += loss.item() * len(batch)
            if training:
                for name, value in zip(("C", "c1", "c2"), component_means.tolist(), strict=True):
                    self.logger.record(f"train/loss_{name}", value)
            return total_loss / len(rows), passed / len(rows)

        best_loss = float("inf")
        progress = trange(n_epochs, desc="C3M training", unit="epoch")
        for _ in progress:
            train_loss, _ = run_epoch(torch.randperm(train_size, device=self.device), True)
            # Fixed validation directions make losses comparable across epochs.
            generator = torch.Generator(device=self.device).manual_seed(self.seed or 0)
            val_rows = torch.arange(train_size, len(data["x"]), device=self.device)
            val_loss, fraction = run_epoch(val_rows, False, generator)
            self.num_timesteps += train_size
            if val_loss < best_loss:
                best_loss = val_loss
                best_weights = deepcopy(self.policy.state_dict())
                best_step = self.num_timesteps
            progress.set_postfix(train_loss=train_loss, val_loss=val_loss, contraction_fraction=fraction)
            self.logger.record("train/loss", train_loss)
            self.logger.record("val/loss", val_loss)
            self.logger.record("val/contraction_fraction", fraction)
            self.logger.dump(self.num_timesteps)
            callback.update_locals(locals())
            if not callback.on_step():
                break

        self.policy.load_state_dict(best_weights)
        self.num_timesteps = best_step
        callback.on_training_end()
        return self
