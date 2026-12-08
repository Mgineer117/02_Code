"""Synthesize CV-STEM metrics for the states in a saved dynamics checkpoint."""

import argparse
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from contractionRL.ncm.sdp import InfeasibleMetricError, synthesize_cvstem_metrics
from envs import ENVS
from scripts.common import call_eval_env, call_train_env, cvstem_metrics_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=ENVS, default="car")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lbd", type=float, default=0.5)
    parser.add_argument("--iota", type=float, default=1.0)
    parser.set_defaults(num_envs=1)
    args = parser.parse_args(argv)
    path = cvstem_metrics_path(args, lbd=args.lbd, iota=args.iota)
    path.parent.mkdir(parents=True, exist_ok=True)
    infeasible_path = path.with_suffix(".infeasible")

    with closing(call_eval_env(args)) as eval_env, closing(call_train_env(eval_env, args)) as env:
        if env.train_x is None or env.val_x is None:
            parser.error(f"The {args.task} seed {args.seed} checkpoint needs both train_x and val_x.")
        train_size = len(env.train_x)
        x = np.concatenate((env.train_x, env.val_x))
        try:
            M = synthesize_cvstem_metrics(env.get_attr("unwrapped")[0], x, lbd=args.lbd, iota=args.iota)
        except InfeasibleMetricError:
            infeasible_path.write_text("infeasible\n", encoding="utf-8")
            print(f"Infeasible: {infeasible_path}")
            return

    with TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        np.savez_compressed(tmp, x=x, M=M, train_size=train_size, lbd=args.lbd, iota=args.iota)
        tmp.replace(path)
    infeasible_path.unlink(missing_ok=True)
    print(f"Saved {len(M)} contraction metrics to {path}")


if __name__ == "__main__":
    main()
