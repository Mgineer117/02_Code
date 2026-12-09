"""Fit an NCM from precomputed metrics and evaluate its CLF-QP controller."""

import argparse
import json

from stable_baselines3.common.logger import configure

from contractionRL.sb3 import NCMCLFQP
from contractionRL.sb3.evaluator import evaluate_policy
from envs import ENVS
from scripts.common import call_eval_env, call_train_env, config_check, cvstem_metrics_path, get_config_path, get_log_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=ENVS, default="car")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_epochs", type=int, default=3000)
    parser.set_defaults(algo="ncm-clf-qp")
    args = parser.parse_args(argv)

    with get_config_path(args).with_name("cvstem_lqr.json").open() as file:
        config = json.load(file)
        lbd, iota = float(config["lbd"]), float(config["iota"])
    config_check(parser, args, lbd=lbd, iota=iota)

    eval_env = call_eval_env(args)
    train_env = None
    try:
        train_env = call_train_env(eval_env, args)
        log_dir = get_log_path(args)
        metrics_path = cvstem_metrics_path(argparse.Namespace(task=args.task, seed=args.seed, lbd=lbd, iota=iota))
        model = NCMCLFQP(env=train_env, seed=args.seed, lbd=lbd, metrics_path=metrics_path)
        model.set_logger(configure(str(log_dir), ["stdout", "csv", "tensorboard"]))

        model.learn(n_epochs=args.n_epochs)
        model.save(log_dir / "best_model")
        evaluate_policy(eval_env, NCMCLFQP, log_dir, step_unit="epochs")
    finally:
        if train_env is not None:
            train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
