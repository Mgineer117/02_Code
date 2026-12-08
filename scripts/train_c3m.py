"""Train C3M on the samples used to fit the seed-specific dynamics model."""

import argparse
import json

import numpy as np
import torch
from stable_baselines3.common.callbacks import CheckpointCallback

from contractionRL.dynamics.trainer import collect_reference_trajectories
from contractionRL.sb3 import C3M
from contractionRL.sb3.evaluator import TrackingEvalCallback, evaluate_policy
from envs import ENVS
from scripts.common import (
    call_dynamics_checkpoint, call_dynamics_model, call_eval_env, config_check, get_config_path, get_log_path,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=ENVS, default="car")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--n_epochs", type=int, default=1000)
    parser.add_argument("--num_directions", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--m_lower", type=float, default=0.1)
    parser.add_argument("--m_upper", type=float, default=10.0)
    parser.set_defaults(algo="c3m")
    args = parser.parse_args(argv)
    config_check(parser, args)
    with get_config_path(args).open() as file:
        rate = json.load(file)["rate"]

    checkpoint = call_dynamics_checkpoint(args)
    train_x, val_x = checkpoint["train_x"], checkpoint["val_x"]
    x = torch.cat((train_x, val_x))
    eval_env = call_eval_env(args)
    try:
        eval_env.seed(int(np.random.SeedSequence(args.seed).generate_state(1)[0]))
        references = collect_reference_trajectories(eval_env, len(x))
        observations = {"x": x, "xref": torch.from_numpy(references["x"]), "uref": torch.from_numpy(references["u"])}
        dynamics = call_dynamics_model(eval_env, args, checkpoint=checkpoint)
        log_dir = get_log_path(args)
        freq = max(args.n_epochs // 20, 1)
        callbacks = [
            CheckpointCallback(save_freq=freq, save_path=str(log_dir / "checkpoints"), name_prefix="c3m"),
            TrackingEvalCallback(
                eval_env, eval_freq=freq, n_eval_episodes=100, deterministic=False, log_path=str(log_dir),
                best_model_save_path=str(log_dir),
            ),
        ]
        model = C3M(
            eval_env, seed=args.seed, tensorboard_log=str(log_dir), verbose=1, rate=rate,
            num_directions=args.num_directions, batch_size=args.batch_size, learning_rate=args.learning_rate,
            m_lower=args.m_lower, m_upper=args.m_upper,
        )

        model.learn(observations, len(train_x), dynamics, args.n_epochs, callback=callbacks)
        model.save(log_dir / "final_model")
        evaluate_policy(eval_env, C3M, log_dir, step_unit="epochs")
    finally:
        eval_env.close()


if __name__ == "__main__":
    main()
