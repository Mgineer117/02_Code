from argparse import Namespace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from sympy import root
import torch
from stable_baselines3.common.env_util import make_vec_env

from contractionRL.dynamics.models import DynamicsModelEnsemble
from envs import ENVS, LEARNED_ENVS


ROOT = Path(__file__).resolve().parents[1]


def cvstem_metrics_path(args):
    filename = f"{args.seed}_{args.lbd}_{args.iota}.npz"
    return ROOT / "envs" / "assets" / "cvstem_M" / args.task / filename

def freeY_metrics_path(args):
    filename = f"{args.seed}_{args.lbd}_{args.iota}.npz"
    return ROOT / "envs" / "assets" / "freeY_M" / args.task / filename

def get_log_path(args):
    date_time = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d_%H-%M-%S_%f")
    return ROOT / "logs" / args.task / args.algo / str(args.seed) / date_time

def get_config_path(args):
    return ROOT / "configs" / args.task / f"{args.algo}.json"

def config_check(parser, args, *, lbd=None, iota=None):
    # list params to check
    num_timesteps = getattr(args, "num_timesteps", None)
    num_envs = getattr(args, "num_envs", None)

    if num_timesteps is not None and num_timesteps < 1:
        parser.error("--num_timesteps must be positive")
    if num_envs is not None and num_envs < 2:
        parser.error("--num_envs must be at least 2")
    if getattr(args, "algo", None) == "c2rl":
        if args.ncm_epochs < 1:
            parser.error("--ncm_epochs must be positive")
    if lbd is not None and iota is not None:
        metrics_path = cvstem_metrics_path(Namespace(task=args.task, seed=args.seed, lbd=lbd, iota=iota))
        if not metrics_path.is_file():
            parser.error(f"Missing {metrics_path}. Run python -m scripts.synthesize_cvstem_M --task {args.task} "
                         f"--seed {args.seed} --lbd {lbd} --iota {iota}")

def call_eval_env(args):
    eval_env = make_vec_env(ENVS[args.task], n_envs=args.num_envs, seed=args.seed, env_kwargs={"terminate_on_failure": False})
    return eval_env

def call_dynamics_checkpoint(args):
    path = ROOT / "envs" / "assets" / "dynamics" / args.task / f"{args.seed}.pth"
    return torch.load(path, map_location="cpu", weights_only=True)

def call_dynamics_model(eval_env, args, *, checkpoint=None):
    if checkpoint is None:
        checkpoint = call_dynamics_checkpoint(args)
    weights = checkpoint.get("weights", checkpoint)
    dynamics_model = DynamicsModelEnsemble(
        x_dim=eval_env.get_attr("x_dim")[0],
        x_embed_dim=weights["models.0.f_fc1.weight"].shape[1],
        u_dim=eval_env.get_attr("u_dim")[0],
    )
    dynamics_model.load_state_dict(weights)
    return dynamics_model.eval()

def call_train_env(eval_env, args):
    checkpoint = call_dynamics_checkpoint(args)
    dynamics_model = call_dynamics_model(eval_env, args, checkpoint=checkpoint)
    train_env = make_vec_env(LEARNED_ENVS[args.task], n_envs=args.num_envs, seed=args.seed, env_kwargs={"model": dynamics_model, "terminate_on_failure": True})
    train_env.train_x = checkpoint.get("train_x")
    train_env.val_x = checkpoint.get("val_x")
    return train_env
