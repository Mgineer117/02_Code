from functools import partial

import torch
from gymnasium.spaces import Dict, flatdim
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import CombinedExtractor, create_mlp
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class ActorNetwork(nn.Module):
    def __init__(self, observation_space, action_space):
        """Residual Gaussian policy.

        error = concat(rel_pos, x_remainder - xref_remainder)
        The MLP predicts theta1 (m x n) and theta2 (n x n) from the observation,
        where n is the error size and m is the number of controls.

        residual_mean = theta1 @ tanh(theta2 @ error)
        alpha = 0.25 * (action_high - action_low)
        control_mean = uref + alpha * residual_mean

        The actor returns control_mean. SB3 samples
        u = control_mean + alpha * exp(log_std) * noise,
        where noise is standard Gaussian and * is elementwise.
        """
        super().__init__()
        self.slices = {}
        input_dim = 0
        for key, space in observation_space.spaces.items():
            size = flatdim(space)
            self.slices[key] = slice(input_dim, input_dim + size)
            input_dim += size

        self.error_dim = flatdim(observation_space["rel_pos"]) + flatdim(observation_space["x_remainder"])
        self.action_dim = flatdim(action_space)

        alpha = 0.25 * (action_space.high - action_space.low)
        alpha = torch.as_tensor(alpha, dtype=torch.float32).expand(self.action_dim).clone()
        self.register_buffer("alpha", alpha)

        output_dim = (self.action_dim + self.error_dim) * self.error_dim
        self.matrices = nn.Sequential(*create_mlp(input_dim, output_dim, [128, 128], nn.Tanh))

    def forward(self, features):
        x = features[..., self.slices["x_remainder"]]
        xref = features[..., self.slices["xref_remainder"]]
        error = torch.cat((features[..., self.slices["rel_pos"]], x - xref), dim=-1)
        
        n, m = self.error_dim, self.action_dim
        theta1, theta2 = self.matrices(features).split((m * n, n * n), dim=-1)
        hidden = torch.tanh(theta2.unflatten(-1, (n, n)) @ error.unsqueeze(-1))
        residual_mean = (theta1.unflatten(-1, (m, n)) @ hidden).squeeze(-1)
        return features[..., self.slices["uref"]] + self.alpha * residual_mean


class CriticNetwork(nn.Module):
    def __init__(self, state_dim, reference_shape):
        super().__init__()
        self.state_dim = state_dim
        self.reference_shape = reference_shape
        x_dim = reference_shape[-1]
        self.gru = nn.GRU(x_dim, 3 * x_dim, num_layers=3, batch_first=True)
        self.value = nn.Sequential(*create_mlp(state_dim + 3 * x_dim, 1, [128, 128], nn.Tanh))

    def forward(self, features):
        state = features[:, :self.state_dim]
        xrefs = features[:, self.state_dim:-1].unflatten(-1, self.reference_shape)
        lengths = features[:, -1].long()
        valid = lengths > 0
        summary = xrefs.new_zeros((len(xrefs), self.gru.hidden_size))
        if valid.any():
            lengths = lengths[valid]
            steps = torch.arange(xrefs.shape[1], device=xrefs.device)
            # Reverse only the valid prefix so the nearest reference reaches the GRU last.
            reverse_indices = (lengths[:, None] - 1 - steps).clamp_min(0)
            xrefs = xrefs[valid].gather(1, reverse_indices.unsqueeze(-1).expand(-1, -1, xrefs.shape[-1]))
            packed_xrefs = pack_padded_sequence(
                xrefs, lengths.cpu(), batch_first=True, enforce_sorted=False,
            )
            _, hidden = self.gru(packed_xrefs)
            summary[valid] = hidden[-1]
        return self.value(torch.cat((state, summary), dim=-1))


class OurPolicy(MultiInputActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs["share_features_extractor"] = False
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        """
        Create the networks and the optimizer.

        :param lr_schedule: Learning rate schedule
            lr_schedule(1) is the initial learning rate
        """
        obs_items = list(self.observation_space.spaces.items())
        if [key for key, _ in obs_items[-2:]] != ["future_xrefs", "future_xref_length"]:
            raise ValueError("OurPolicy requires future_xrefs and future_xref_length as the last observation fields")
        actor_space = Dict(obs_items[:-2])
        self.features_extractor = self.pi_features_extractor = CombinedExtractor(actor_space)
        self.features_dim = self.pi_features_extractor.features_dim
        self.net_arch = []
        super()._build(lr_schedule)

        # self.log_std for stochasticity is implemented within sb3
        self.action_net = ActorNetwork(actor_space, self.action_space)
        self.value_net = CriticNetwork(self.features_dim, self.observation_space["future_xrefs"].shape)
        if self.ortho_init:
            self.action_net.apply(partial(self.init_weights, gain=0.01))
            self.value_net.apply(partial(self.init_weights, gain=1))
        # Include the replacement networks in the optimizer.
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_action_dist_from_latent(self, latent_pi):
        mean_actions = self.action_net(latent_pi)
        # we do this because of alpha scales the action distribution
        return self.action_dist.proba_distribution(mean_actions, self.log_std + self.action_net.alpha.log())
