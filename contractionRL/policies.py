from functools import partial

import torch
from gymnasium.spaces import Dict, flatdim
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, CombinedExtractor, create_mlp
from torch import nn


class ContractionExtractor(BaseFeaturesExtractor):
    """Embed angles, use relative positions, and append the reference action."""

    def __init__(self, observation_space: Dict) -> None:
        x_dim = flatdim(observation_space["x"])
        u_dim = flatdim(observation_space["uref"])
        xi_dim = flatdim(observation_space["xi"]) if "xi" in observation_space.spaces else 0

        # gym env just has pos state and angle state as just auxiliary
        pos_dim = flatdim(observation_space["pos_indices"]) if "pos_indices" in observation_space.spaces else 0
        angle_dim = flatdim(observation_space["angle_indices"]) if "angle_indices" in observation_space.spaces else 0
        self.remainder_dim = x_dim - pos_dim + angle_dim
        self.state_sizes = (pos_dim, self.remainder_dim, self.remainder_dim, xi_dim)

        features_dim = pos_dim + 2 * self.remainder_dim + u_dim + xi_dim

        # run base extractor
        super().__init__(observation_space, features_dim)

    def _embed_angles(self, x: torch.Tensor, angle_indices: torch.Tensor, non_pos: torch.Tensor) -> torch.Tensor:
        """Embed angles in the non-position coordinates."""
        is_angle = torch.zeros_like(x, dtype=torch.bool).scatter_(-1, angle_indices, True)
        values = torch.stack((torch.where(is_angle, x.cos(), x), x.sin()), dim=-1)
        keep = torch.stack((non_pos, is_angle), dim=-1)
        return values[keep].reshape(*x.shape[:-1], self.remainder_dim)

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        # given obs dict, we replace pos to rel_pos and embed angles to sin/cos
        x = observations["x"]
        xref = observations["xref"]
        uref = observations["uref"]
        xi = observations.get("xi", None)

        pos_indices = observations.get("pos_indices", x[..., :0]).long()
        non_pos = torch.ones_like(x, dtype=torch.bool).scatter_(-1, pos_indices, False)
        angle_indices = observations.get("angle_indices", x[..., :0]).long()

        rel_pos = (x - xref).gather(-1, pos_indices)
        x_remainder = self._embed_angles(x, angle_indices, non_pos)
        xref_remainder = self._embed_angles(xref, angle_indices, non_pos)

        features = (rel_pos, x_remainder, xref_remainder)
        if xi is not None:
            features = (*features, xi)
        return torch.cat((*features, uref), dim=-1)


class ActorNetwork(nn.Module):
    def __init__(self, extractor, action_space):
        """Residual Gaussian policy.

        error = concat(rel_pos, x_remainder - xref_remainder)
        The MLP predicts theta1 (m x n) and theta2 (n x n) from the state features,
        where n is the error size and m is the number of controls.

        residual_mean = theta1 @ tanh(theta2 @ error)
        alpha = 0.25 * (action_high - action_low)
        control_mean = uref + alpha * residual_mean

        The actor returns control_mean. SB3 samples
        u = control_mean + alpha * exp(log_std) * noise,
        where noise is standard Gaussian and * is elementwise.
        """
        super().__init__()
        self.sizes = extractor.state_sizes
        self.error_dim = sum(self.sizes[:2])
        self.action_dim = flatdim(action_space)
        self.state_dim = sum(self.sizes)

        alpha = 0.25 * (action_space.high - action_space.low)
        self.register_buffer("alpha", torch.as_tensor(alpha, dtype=torch.float32).flatten())

        output_dim = (self.action_dim + self.error_dim) * self.error_dim
        self.matrices = nn.Sequential(*create_mlp(self.state_dim, output_dim, [128, 128], nn.Tanh))

    def forward(self, features):
        state, uref = features.split((self.state_dim, self.action_dim), dim=-1)
        rel_pos, x, xref, _ = state.split(self.sizes, dim=-1)
        error = torch.cat((rel_pos, x - xref), dim=-1)

        n, m = self.error_dim, self.action_dim
        theta1, theta2 = self.matrices(state).split((m * n, n * n), dim=-1)
        hidden = torch.tanh(theta2.unflatten(-1, (n, n)) @ error.unsqueeze(-1))
        residual_mean = (theta1.unflatten(-1, (m, n)) @ hidden).squeeze(-1)
        return uref + self.alpha * residual_mean


class CriticGruNetwork(nn.Module):
    def __init__(self, state_dim, reference_shape):
        super().__init__()
        self.state_dim = state_dim
        self.reference_shape = reference_shape
        x_dim = reference_shape[-1]
        self.gru = nn.GRU(x_dim, 3 * x_dim, num_layers=3, batch_first=True)
        self.value = nn.Sequential(*create_mlp(state_dim + 3 * x_dim, 1, [128, 128], nn.Tanh))

    def forward(self, features):
        state = features[:, :self.state_dim]
        xrefs = features[:, self.state_dim:].unflatten(-1, self.reference_shape)
        # Process the nearest reference last.
        _, hidden = self.gru(xrefs.flip(1))
        return self.value(torch.cat((state, hidden[-1]), dim=-1))


class CriticMlpNetwork(nn.Module):
    def __init__(self, state_dim, reference_shape):
        super().__init__()
        self.state_dim = state_dim
        embedding_dim = state_dim
        steps, x_dim = reference_shape

        self.xref_encoder = nn.Sequential(*create_mlp(
            steps * x_dim, embedding_dim, [256, 256, 256, 256], nn.Tanh,
        ))
        self.value = nn.Sequential(*create_mlp(state_dim + embedding_dim, 1, [128, 128], nn.Tanh))

    def forward(self, features):
        state = features[:, :self.state_dim]
        summary = self.xref_encoder(features[:, self.state_dim:])
        return self.value(torch.cat((state, summary), dim=-1))


class CriticNetwork(nn.Sequential):
    def __init__(self, state_dim):
        super().__init__(*create_mlp(state_dim, 1, [128, 128], nn.Tanh))


class ContractionActorCritic(MultiInputActorCriticPolicy):
    def __init__(self, *args, critic="state", **kwargs):
        critics = {"gru": CriticGruNetwork, "mlp": CriticMlpNetwork, "state": CriticNetwork}
        self.critic_class = critics[critic]
        kwargs["share_features_extractor"] = False
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        """
        Create the networks and the optimizer.

        :param lr_schedule: Learning rate schedule
            lr_schedule(1) is the initial learning rate
        """
        uses_future = self.critic_class is not CriticNetwork
        spaces = self.observation_space.spaces
        critic_keys = ("x", "xref", "xi", "future_xrefs") if uses_future else ("x", "xref", "xi")
        critic_space = Dict([(key, spaces[key]) for key in critic_keys if key in spaces])
        self.features_extractor = self.pi_features_extractor = ContractionExtractor(self.observation_space)
        self.vf_features_extractor = CombinedExtractor(critic_space)
        self.features_dim = self.pi_features_extractor.features_dim
        self.net_arch = []
        super()._build(lr_schedule)

        # self.log_std for stochasticity is implemented within sb3
        self.action_net = ActorNetwork(self.pi_features_extractor, self.action_space)
        state_dim = self.vf_features_extractor.features_dim
        if uses_future:
            state_dim -= flatdim(critic_space["future_xrefs"])
            self.value_net = self.critic_class(state_dim, critic_space["future_xrefs"].shape)
        else:
            self.value_net = self.critic_class(state_dim)
        if self.ortho_init:
            self.action_net.apply(partial(self.init_weights, gain=0.01))
            self.value_net.apply(partial(self.init_weights, gain=1))
        # Include the replacement networks in the optimizer.
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_action_dist_from_latent(self, latent_pi):
        mean_actions = self.action_net(latent_pi)
        # we do this because of alpha scales the action distribution
        return self.action_dist.proba_distribution(mean_actions, self.log_std + self.action_net.alpha.log())
