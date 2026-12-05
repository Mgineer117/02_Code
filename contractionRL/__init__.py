"""Register the project policy for use in SB3 PPO configs."""

from stable_baselines3 import PPO

from .policies import ContractionActorCritic

PPO.policy_aliases["ContractionActorCritic"] = ContractionActorCritic
