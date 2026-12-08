"""Run SB3 PPO on an analytical tracking environment."""

import argparse
import json
from pathlib import Path

from contractionRL.sb3.evaluator import TrackingEvalCallback, evaluate_policy

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from scripts.common import call_eval_env, call_train_env, config_check, get_config_path, get_log_path

from envs import ENVS

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=ENVS, default="car")
    parser.add_argument("--num_envs", type=int, default=64, help="We always assume vectorized environments, so this must be at least 2.")
    parser.add_argument("--num_timesteps", type=int, default=3_000_000, help="Total transitions across environments")
    parser.add_argument("--seed", type=int, default=0)
    parser.set_defaults(algo="ppo")
    args = parser.parse_args(argv)

    config_check(parser, args)

    config_path = get_config_path(args)
    try:
        with config_path.open(encoding="utf-8") as config_file:
            ppo_config = json.load(config_file)
    except (OSError, json.JSONDecodeError) as error:
        parser.error(f"Could not load PPO config at {config_path} ({error})")

    # define eval and train environments
    eval_env = call_eval_env(args)
    train_env = call_train_env(eval_env, args)

    # set up policy and start policy optimization
    log_dir = get_log_path(args)
    freq = max(args.num_timesteps // (10 * train_env.num_envs), 1)
    callbacks = [
        CheckpointCallback(save_freq=freq, save_path=str(log_dir / "checkpoints"), name_prefix="ppo"),
        TrackingEvalCallback(
            eval_env, eval_freq=freq, n_eval_episodes=100, deterministic=False, log_path=str(log_dir),
            best_model_save_path=str(log_dir),
        ),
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
