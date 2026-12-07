from pathlib import Path

import torch
from stable_baselines3.common.env_util import make_vec_env

from contractionRL.dynamics.models import DynamicsModelEnsemble
from envs import ENVS, LEARNED_ENVS


def config_check(parser, args):
    # list params to check
    num_timesteps = getattr(args, "num_timesteps", None)
    num_envs = getattr(args, "num_envs", None)

    if num_timesteps is not None and num_timesteps < 1:
        parser.error("--num_timesteps must be positive")
    if num_envs is not None and num_envs < 2:
        parser.error("--num_envs must be at least 2")

def call_eval_env(args):
    eval_env = make_vec_env(ENVS[args.task], n_envs=args.num_envs, seed=args.seed, env_kwargs={"terminate_on_failure": False})
    return eval_env

def call_train_env(eval_env, args):
    # call dynamics model for each seed (will be pretrained ok?)
    dynamics_model_path = Path(__file__).resolve().parents[1] / "envs" / "assets" / args.task / f"{args.seed}.pth"
    weights = torch.load(dynamics_model_path, map_location="cpu", weights_only=True)
    dynamics_model = DynamicsModelEnsemble(
        x_dim=eval_env.get_attr("x_dim")[0],
        x_embed_dim=weights["models.0.f_fc1.weight"].shape[1],
        u_dim=eval_env.get_attr("u_dim")[0],
    )
    dynamics_model.load_state_dict(weights)
    dynamics_model.eval()

    train_env = make_vec_env(LEARNED_ENVS[args.task], n_envs=args.num_envs, seed=args.seed, env_kwargs={"model": dynamics_model, "terminate_on_failure": True})
    return train_env
