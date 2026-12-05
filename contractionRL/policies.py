from functools import partial

import torch
from gymnasium.spaces import flatdim
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import CombinedExtractor, create_mlp
from torch import nn


class ActorNetwork(nn.Module):
    def __init__(self, observation_space, action_space):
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


class CriticNetwork(nn.Linear):
    def __init__(self, input_dim):
        super().__init__(input_dim, 1)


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
        self.net_arch = []
        super()._build(lr_schedule)

        # self.log_std for stochasticity is implemented within sb3
        self.action_net = ActorNetwork(self.observation_space, self.action_space)
        self.value_net = CriticNetwork(self.mlp_extractor.latent_dim_vf)
        if self.ortho_init:
            self.action_net.apply(partial(self.init_weights, gain=0.01))
            self.value_net.apply(partial(self.init_weights, gain=1))
        # Include the replacement networks in the optimizer.
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_action_dist_from_latent(self, latent_pi):
        mean_actions = self.action_net(latent_pi)
        # we do this because of alpha scales the action distribution
        return self.action_dist.proba_distribution(mean_actions, self.log_std + self.action_net.alpha.log())
