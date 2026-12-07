"""Synthesize CV-STEM metrics for the states in a saved dynamics checkpoint."""

import argparse
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from contractionRL.ncm.sdp import synthesize_metrics
from envs import ENVS
from scripts.common import ROOT, call_eval_env, call_train_env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=ENVS, default="car")
    parser.add_argument("--seed", type=int, default=0)
    parser.set_defaults(num_envs=1)
    args = parser.parse_args(argv)

    rate = 0.5
    with closing(call_eval_env(args)) as eval_env, closing(call_train_env(eval_env, args)) as env:
        if env.train_x is None or env.val_x is None:
            parser.error(f"The {args.task} seed {args.seed} checkpoint needs both train_x and val_x.")
        train_size = len(env.train_x)
        x = np.concatenate((env.train_x, env.val_x))
        M = synthesize_metrics(env.get_attr("unwrapped")[0], x, rate=rate)

    path = ROOT / "envs" / "assets" / "cvstem_M" / args.task / f"{args.seed}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        np.savez_compressed(tmp, x=x, M=M, train_size=train_size, rate=rate)
        tmp.replace(path)
    print(f"Saved {len(M)} contraction metrics to {path}")


if __name__ == "__main__":
    main()
