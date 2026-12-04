"""Train a dynamics model from analytical reference trajectories."""

import argparse

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import set_random_seed

from contractionRL.dynamics.trainer import train_dynamics_model
from envs import ENVS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=ENVS, default="car")
    parser.add_argument("--seeds", type=list, default=[0,1,2,3,4])
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--num_samples", type=int, default=100_000)
    parser.add_argument("--num_epochs", type=int, default=1000)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=256)
    args = parser.parse_args()
    if args.num_envs < 1:
        parser.error("--num_envs must be positive")

    for seed in args.seeds:
        set_random_seed(seed)
        eval_env = make_vec_env(ENVS[args.task], n_envs=args.num_envs, seed=seed)
        try:
            train_dynamics_model(
                eval_env,
                args.num_samples,
                args.num_epochs,
                args.learning_rate,
                env_name=args.task,
                batch_size=args.batch_size,
            )
        finally:
            eval_env.close()


if __name__ == "__main__":
    main()
