"""Fit CV-STEM-LQR using precomputed contraction metrics."""

import argparse
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from contractionRL.sb3 import CVSTEMLQR
from contractionRL.sb3.evaluator import evaluate_policy
from envs import ENVS
from scripts.common import ROOT, call_eval_env, call_train_env, config_check, cvstem_metrics_path, get_config_path, get_log_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=ENVS, default="car")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.set_defaults(algo="cvstem_lqr")
    args = parser.parse_args(argv)

    with get_config_path(args).open() as file:
        config = json.load(file)
        lbd, iota = float(config["lbd"]), float(config["iota"])
    config_check(parser, args, lbd=lbd, iota=iota)

    metrics_path = cvstem_metrics_path(argparse.Namespace(task=args.task, seed=args.seed, lbd=lbd, iota=iota))

    eval_env = call_eval_env(args)
    train_env = None
    try:
        train_env = call_train_env(eval_env, args)

        log_dir = get_log_path(args)
        model = CVSTEMLQR(env=train_env, seed=args.seed, metrics_path=metrics_path)
        model.learn(n_epochs=3000)
        model.save(log_dir / "best_model")
        evaluate_policy(eval_env, CVSTEMLQR, log_dir)
    finally:
        if train_env is not None:
            train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
