"""Train C3M on the samples used to fit the seed-specific dynamics model."""

import argparse
import json

import numpy as np
import torch

from contractionRL.dynamics.trainer import collect_reference_trajectories
from contractionRL.sb3 import C3M
from contractionRL.sb3.evaluator import evaluate_policy
from envs import ENVS
from scripts.common import (
    call_dynamics_checkpoint, call_dynamics_model, call_eval_env, config_check, get_config_path, get_log_path,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=ENVS, default="car")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.set_defaults(algo="c3m")
    args = parser.parse_args(argv)
    config_check(parser, args)
    with get_config_path(args).open() as file:
        params = json.load(file)
    n_epochs = params.pop("n_epochs")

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
        model = C3M(eval_env, seed=args.seed, tensorboard_log=str(log_dir), **params)
        model.learn(observations, len(train_x), dynamics, n_epochs)
        model.save(log_dir / "best_model")
        eval_env.seed(args.seed)
        evaluate_policy(eval_env, C3M, log_dir)
    finally:
        eval_env.close()


if __name__ == "__main__":
    main()
