"""Fit CV-STEM-LQR using precomputed contraction metrics."""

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
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    config_check(parser, args)
    metrics_path = ROOT / "envs" / "assets" / "cvstem_M" / args.task / f"{args.seed}.npz"
    if not metrics_path.is_file():
        parser.error(f"Missing {metrics_path}. Run python -m scripts.synthesize_M --task {args.task} --seed {args.seed}")

    eval_env = call_eval_env(args)
    train_env = None
    try:
        train_env = call_train_env(eval_env, args)

        date_time = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d_%H-%M-%S_%f")
        log_dir = ROOT / "logs" / args.task / "cvstem_lqr" / str(args.seed) / date_time
        model = CVSTEMLQR(env=train_env, seed=args.seed, metrics_path=metrics_path)
        model.learn(n_epochs=1000)
        model.save(log_dir / "best_model")
        evaluate_policy(eval_env, CVSTEMLQR, log_dir)
    finally:
        if train_env is not None:
            train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
