from pathlib import Path

import torch
from stable_baselines3.common.env_util import make_vec_env

from contractionRL.dynamics.models import DynamicsModelEnsemble
from envs import LEARNED_ENVS


ROOT = Path(__file__).resolve().parents[1]


def call_dynamics_checkpoint(args):
    path = ROOT / "envs" / "assets" / args.task / f"{args.seed}.pth"
    return torch.load(path, map_location="cpu", weights_only=True)



def call_train_env(eval_env, args, *, checkpoint=None):
    if checkpoint is None:
        checkpoint = call_dynamics_checkpoint(args)
    weights = checkpoint.get("weights", checkpoint)
    dynamics_model = DynamicsModelEnsemble(
        x_dim=eval_env.get_attr("x_dim")[0],
        x_embed_dim=weights["models.0.f_fc1.weight"].shape[1],
        u_dim=eval_env.get_attr("u_dim")[0],
    )
    dynamics_model.load_state_dict(weights)
    dynamics_model.eval()

    return make_vec_env(
        LEARNED_ENVS[args.task], n_envs=args.num_envs, seed=args.seed,
        env_kwargs={"model": dynamics_model, "terminate_on_failure": True},
    )
