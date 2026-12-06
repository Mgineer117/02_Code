"""Run SB3 PPO on an analytical tracking environment."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch
from contractionRL.dynamics.models import DynamicsModelEnsemble
from contractionRL.evaluator import evaluate_policy

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env

from envs import ENVS, LEARNED_ENVS

def config_check(parser, args):
    if args.num_timesteps < 1:
        parser.error("--num_timesteps must be positive")
    if args.num_envs < 2:
        parser.error("--num_envs must be at least 2")

def call_train_env(eval_env, args):
    # call dynamics model for each seed (will be pretrained ok?)
    dynamics_model_path = Path(__file__).resolve().parent / "envs" / "assets" / args.task / f"{args.seed}.pth"
    weights = torch.load(dynamics_model_path, map_location="cpu", weights_only=True)
    dynamics_model = DynamicsModelEnsemble(
        x_dim=eval_env.get_attr("x_dim")[0],
        x_embed_dim=weights["models.0.f_fc1.weight"].shape[1],
        u_dim=eval_env.get_attr("u_dim")[0],
    )
    dynamics_model.load_state_dict(weights)
    dynamics_model.eval()

    train_env = make_vec_env(LEARNED_ENVS[args.task], n_envs=args.num_envs, seed=args.seed, env_kwargs={"model": dynamics_model, "terminate_on_failure": True})
    return train_env

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=ENVS, default="car")
    parser.add_argument("--num_envs", type=int, default=64, help="We always assume vectorized environments, so this must be at least 2.")
    parser.add_argument("--num_timesteps", type=int, default=1_000_000, help="Total transitions across environments")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config_check(parser, args)

    config_path = Path(__file__).resolve().parent / "configs" / args.task / "ppo.json"
    try:
        with config_path.open(encoding="utf-8") as config_file:
            ppo_config = json.load(config_file)
    except (OSError, json.JSONDecodeError) as error:
        parser.error(f"Could not load PPO config at {config_path} ({error})")

    # define eval and train environments
    eval_env = make_vec_env(ENVS[args.task], n_envs=args.num_envs, seed=args.seed, env_kwargs={"terminate_on_failure": False})
    train_env = call_train_env(eval_env, args)

    # set up policy and start policy optimization
    date_time = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d_%H-%M-%S_%f")
    log_dir = Path(__file__).resolve().parent / "logs" / args.task / "ppo" / str(args.seed) / date_time
    freq = max(args.num_timesteps // (10 * train_env.num_envs), 1)
    callbacks = [
        CheckpointCallback(save_freq=freq, save_path=str(log_dir / "checkpoints"), name_prefix="ppo"),
        EvalCallback(eval_env, eval_freq=freq, deterministic=False, log_path=str(log_dir), best_model_save_path=str(log_dir)),
    ]
    model = PPO(
        env=train_env, seed=args.seed, device="cpu", verbose=1,
        tensorboard_log=str(log_dir), **ppo_config,
    )
    model.learn(total_timesteps=args.num_timesteps, callback=callbacks)
    model.save(log_dir / "final_model")
    train_env.close()

    # evaluate each checkpoint using eval_env (analytical env) and save the results
    evaluate_policy(eval_env, PPO, log_dir)
    eval_env.close()


if __name__ == "__main__":
    main()
