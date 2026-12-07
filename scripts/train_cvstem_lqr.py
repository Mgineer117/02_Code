"""Fit CV-STEM-LQR using the saved dynamics training x."""

import argparse
from datetime import datetime
from zoneinfo import ZoneInfo

from contractionRL.evaluator import evaluate_policy
from contractionRL.sb3 import CVSTEMLQR
from envs import ENVS
from scripts.common import ROOT, call_eval_env, call_train_env, config_check


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=ENVS, default="car")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--num_timesteps", type=int, help="Number of saved training x rows to use (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    config_check(parser, args)

    eval_env = call_eval_env(args)
    train_env = call_train_env(eval_env, args)
    date_time = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d_%H-%M-%S_%f")
    log_dir = ROOT / "logs" / args.task / "cvstem_lqr" / str(args.seed) / date_time
    try:
        x = train_env.train_x
        if x is None:
            parser.error("The selected dynamics checkpoint does not contain the raw training x (train_x).")
        if args.num_timesteps is not None and args.num_timesteps > len(x):
            parser.error(f"The checkpoint contains {len(x)} training x rows")

        model = CVSTEMLQR(env=train_env, seed=args.seed, verbose=1)
        model.learn(total_timesteps=args.num_timesteps, x=x)
        model.save(log_dir / "best_model")
        evaluate_policy(eval_env, CVSTEMLQR, log_dir)
    finally:
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
