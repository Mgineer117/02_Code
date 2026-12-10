"""Train ContractionPPO on a tracking environment."""

import argparse
import json

from stable_baselines3.common.callbacks import CheckpointCallback

from contractionRL.sb3.evaluator import TrackingEvalCallback, evaluate_policy
from contractionRL.sb3.policy.contraction_ppo import ContractionPPO
from envs import ENVS
from scripts.common import call_eval_env, call_train_env, config_check, get_config_path, get_log_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=ENVS, default="car")
    parser.add_argument("--num_envs", type=int, default=64, help="We always assume vectorized environments, so this must be at least 2.")
    parser.add_argument("--num_timesteps", type=int, default=3_000_000, help="Total transitions across environments")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy", default="ContractionActorCritic")
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--n_steps", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--n_epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_range", type=float, default=0.2)
    parser.add_argument("--normalize_advantage", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ent_coef", type=float, default=0.0)
    parser.add_argument("--vf_coef", type=float, default=1.0)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--target_kl", type=float, default=0.1)
    parser.set_defaults(algo="contraction_ppo")
    args = parser.parse_args(argv)

    with get_config_path(args).open() as file:
        config = json.load(file)
    config_check(parser, args)

    # define eval and train environments
    eval_env = call_eval_env(args)
    train_env = call_train_env(eval_env, args)

    # set up policy and start policy optimization
    log_dir = get_log_path(args)
    freq = max(args.num_timesteps // (20 * train_env.num_envs), 1)
    callbacks = [
        CheckpointCallback(save_freq=freq, save_path=str(log_dir / "checkpoints"), name_prefix="contraction_ppo"),
        TrackingEvalCallback(
            eval_env, eval_freq=freq, n_eval_episodes=100, deterministic=False, log_path=str(log_dir),
            best_model_save_path=str(log_dir),
        ),
    ]
    model = ContractionPPO(
        env=train_env, seed=args.seed, device="cpu", verbose=1,
        policy=args.policy, tensorboard_log=str(log_dir),
        learning_rate=args.learning_rate, n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
        gamma=args.gamma, gae_lambda=args.gae_lambda, clip_range=args.clip_range,
        normalize_advantage=args.normalize_advantage, ent_coef=args.ent_coef, vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm, target_kl=args.target_kl, **config,
    )
    model.learn(total_timesteps=args.num_timesteps, callback=callbacks)
    model.save(log_dir / "final_model")
    train_env.close()

    # evaluate each checkpoint using eval_env (analytical env) and save the results
    evaluate_policy(eval_env, ContractionPPO, log_dir)
    eval_env.close()


if __name__ == "__main__":
    main()
