"""Register the project policy for use in SB3 PPO configs."""

import sys

from stable_baselines3 import PPO

from .sb3.policy import contraction_policy as policies

ContractionActorCritic = policies.ContractionActorCritic
# Older PPO checkpoints import this module path.
sys.modules[f"{__name__}.policies"] = policies
PPO.policy_aliases["ContractionActorCritic"] = ContractionActorCritic
