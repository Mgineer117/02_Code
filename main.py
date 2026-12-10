"""Run the selected training script."""

import argparse
from importlib import import_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=("ppo", "cvstem_lqr", "c3m", "c2rl", "ncm-clf-qp", "contraction_ppo"), required=True)
    args, script_args = parser.parse_known_args()

    module = import_module(f"scripts.train_{args.algo.replace('-', '_')}")
    run = getattr(module, "main", None)
    if run is None:
        parser.error(f"The {args.algo} launcher has no main() yet")
    run(script_args)


if __name__ == "__main__":
    main()
