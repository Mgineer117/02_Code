"""Run SB3 PPO on an analytical tracking environment."""

import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from envs import ENVS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=ENVS, default="car")
    parser.add_argument("--num_envs", type=int, default=4, help="Number of environments per PPO rollout")
    parser.add_argument("--num_timesteps", type=int, default=100_000, help="Total transitions across environments")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.num_timesteps < 1:
        parser.error("--num_timesteps must be positive")
    if args.num_envs < 1:
        parser.error("--num_envs must be positive")

    config_path = Path(__file__).resolve().parent / "configs" / args.task / "ppo.json"
    try:
        with config_path.open(encoding="utf-8") as config_file:
            ppo_config = json.load(config_file)
    except (OSError, json.JSONDecodeError) as error:
        parser.error(f"Could not load PPO config at {config_path} ({error})")

    # torch.set_num_threads(1)
    env = make_vec_env(ENVS[args.task], n_envs=args.num_envs, seed=args.seed)
    model = PPO(env=env, seed=args.seed, device="cpu", verbose=1, **ppo_config)
    model.learn(total_timesteps=args.num_timesteps)
    env.close()


if __name__ == "__main__":
    main()
