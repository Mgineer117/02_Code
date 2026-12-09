"""Plot the Car NCM-CLF-QP rollout rate over sampled initial errors."""

import argparse
from contextlib import closing
from copy import deepcopy

import matplotlib.pyplot as plt
import matplotlib.tri as tri
import numpy as np
import torch

from contractionRL.sb3.policy.ncm_clf_qp_policy import NCMCLFQPPolicy, solve_clf_qp
from envs.car import LearnedCarEnv
from scripts.common import ROOT, call_dynamics_model, call_eval_env, cvstem_metrics_path, freeY_metrics_path


@torch.no_grad()
def rollout_rates(env, policy, position, errors, *, identity=False):
    # Clone one reset so every trajectory shares its reference and gusts.
    rollouts = [deepcopy(env) for _ in errors]
    for rollout, error in zip(rollouts, errors, strict=True):
        rollout.x = env.xref[0] + np.r_[position, error]
        rollout._tracking_error = rollout._init_tracking_error = rollout._squared_tracking_error()
        rollout._normalized_tracking_error = rollout._tracking_error / (rollout._init_tracking_error + 1e-8)

    steps = env.episode_steps
    references = torch.as_tensor(env.xref[:steps], dtype=torch.float32)
    controls = torch.as_tensor(env.uref[:steps], dtype=torch.float32)
    ref_dot, _ = policy.plant.dynamics(references, controls, as_tensor=True)
    lower = torch.as_tensor(policy.action_space.low)
    upper = torch.as_tensor(policy.action_space.high)
    rates = np.empty((steps, len(rollouts)))
    for step in range(steps):
        x = torch.as_tensor(np.stack([rollout.x for rollout in rollouts]), dtype=torch.float32)
        xref = references[step].expand_as(x)
        uref = controls[step].expand(len(rollouts), -1)
        if identity:
            error = x - xref
            error[:, 2] = (error[:, 2] + torch.pi) % (2 * torch.pi) - torch.pi
            energy, grad_x, grad_xref = error.square().sum(dim=-1), 2 * error, -2 * error
        else:
            energy, grad_x, grad_xref = policy.energy_and_gradients(x, xref)
        x_dot, terms = policy.plant.dynamics(x, uref, as_tensor=True)
        coeff = (grad_x.unsqueeze(-2) @ terms["B"]).squeeze(-2)
        residual = (grad_x * x_dot + grad_xref * ref_dot[step]).sum(dim=-1) + 2 * policy.lbd * energy
        du, slack = solve_clf_qp(coeff.double(), residual.double(),
                                 (lower - uref).double(), (upper - uref).double())
        rates[step] = (policy.lbd - slack / (2 * energy.double())).numpy()
        for rollout, action in zip(rollouts, (uref + du.to(uref)).numpy(), strict=True):
            _, _, terminated, _, _ = rollout.step(action)
            if terminated:
                raise RuntimeError(f"Car rollout terminated at step {step + 1}")

    return np.minimum(rates.mean(axis=0), policy.lbd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("cvstem", "freeY"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lbd", type=float, default=0.5)
    parser.add_argument("--iota", type=float, default=1.0)
    parser.set_defaults(task="car", num_envs=1)
    args = parser.parse_args(argv)
    if not 0 < args.lbd < np.inf:
        parser.error("--lbd must be finite and positive")

    if args.method == "cvstem":
        metrics_path = cvstem_metrics_path(args)
    else:
        metrics_path = freeY_metrics_path(args)
    checkpoint = ROOT / "envs" / "assets" / "ncm" / metrics_path.parent.parent.name / args.task / metrics_path.with_suffix(".pth").name
    if not checkpoint.is_file():
        parser.error(f"Missing trained NCM: {checkpoint}")

    torch.set_num_threads(1)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    bounds = saved["model_kwargs"]["m_lower"], saved["model_kwargs"]["m_upper"]
    num_refs = 10
    with closing(call_eval_env(args)) as eval_env:
        env = eval_env.get_attr("unwrapped")[0]
        policy = NCMCLFQPPolicy(env.observation_space, env.action_space, LearnedCarEnv,
                               call_dynamics_model(eval_env, args), bounds)
        policy.metric.load_state_dict(saved["weights"])
        policy.set_training_mode(False)
        policy.lbd = args.lbd
        rng = np.random.default_rng(args.seed + 1)
        low, high = np.asarray(env.error_bounds)
        position = rng.uniform(low[:2], high[:2])
        errors = rng.uniform(low[2:], high[2:], size=(100, 2))
        rates_by_reference = []
        for reference in range(num_refs):
            env.reset(seed=args.seed + 2 + reference)
            ncm_rates = rollout_rates(env, policy, position, errors)
            identity_rates = rollout_rates(env, policy, position, errors, identity=True)
            rates_by_reference.append((ncm_rates, identity_rates))
            print(f"Completed reference {reference + 1}/{num_refs}", flush=True)
        ncm_rates, identity_rates = np.mean(rates_by_reference, axis=0)
        duration = env.episode_steps * env.dt

    yaw, speed = np.rad2deg(errors[:, 0]), errors[:, 1]
    triangles = tri.Triangulation(*(errors / np.ptp(errors, axis=0)).T).triangles
    mesh = tri.Triangulation(yaw, speed, triangles)
    levels = np.linspace(0, args.lbd, 14)
    levels[0] = np.nextafter(0.0, -np.inf)
    levels[-1] = np.nextafter(args.lbd, np.inf)
    cmap = plt.get_cmap("viridis").with_extremes(under="#b7bec5")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True, layout="constrained")
    for ax, rates, label in zip(axes, (ncm_rates, identity_rates), ("Learned NCM", r"Identity metric $M=I$"), strict=True):
        filled = ax.tricontourf(mesh, rates, levels=levels, cmap=cmap, vmin=0, vmax=args.lbd, extend="min")
        ax.scatter(yaw, speed, s=6, color="black", alpha=0.25, linewidths=0)
        ax.set_title(f"{label} · mean {rates.mean():.3f} s⁻¹")
    fig.suptitle(f"Car · CLF-QP ({args.method}, λ={args.lbd:g}, ι={args.iota:g})\n"
                 f"100 starts · {num_refs} references · {duration:g} s each · position error ({position[0]:+.2f}, {position[1]:+.2f}) m")
    fig.supxlabel("Initial yaw error (deg)")
    fig.supylabel("Initial speed error (m/s)")
    fig.colorbar(filled, ax=axes, ticks=np.linspace(0, args.lbd, 6),
                 label=r"Mean $\lambda-\delta$ (s⁻¹) · grey below zero")
    for extension in ("png", "pdf"):
        output = checkpoint.with_name(f"{checkpoint.stem}_contraction_rates_{num_refs}_refs.{extension}")
        fig.savefig(output, dpi=180)
        print(f"Saved {output}")
    plt.close(fig)


if __name__ == "__main__":
    main()
