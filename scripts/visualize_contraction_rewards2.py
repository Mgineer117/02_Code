"""Show a full Car PPO rollout on its mean contraction cardinality terrain."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.patheffects import withStroke
import numpy as np
from stable_baselines3 import PPO
import torch

from contractionRL.ncm.models import NeuralContractionMetric
from envs.car import CarEnv


def tracking_error(x, xref):
    error = x - xref
    error[..., 2] = (error[..., 2] + np.pi) % (2 * np.pi) - np.pi
    return error


def contracting_control_count(env, x, xref, uref, yaw_controls, accel_controls, metric=None):
    error = tracking_error(x, xref)
    grad_x, grad_ref = error, -error
    if metric is not None:
        state = torch.as_tensor(x, dtype=torch.float64).requires_grad_()
        e = torch.as_tensor(error)
        metric_error = (metric(env.encode_x(state)) @ e.unsqueeze(-1)).squeeze(-1)
        # Hold e fixed for the derivative through M(x), then add the derivative of e.
        metric_grad, = torch.autograd.grad((e * metric_error).sum(), state)
        if not torch.isfinite(metric_grad).all():
            raise RuntimeError("The NCM energy gradient is nonfinite")
        grad_ref = -metric_error.detach().numpy()
        grad_x = -grad_ref + 0.5 * metric_grad.numpy()

    f, B = env.get_f_and_B(x, uref)
    ref_dot, _ = env.dynamics(xref, uref)
    drift = (grad_x * f + grad_ref * ref_dot).sum(axis=-1)
    yaw_coeff, accel_coeff = np.moveaxis(grad_x @ B, -1, 0)

    # For each yaw control, count accelerations with dE/dt < 0.
    rhs = -(drift[..., None] + yaw_coeff[..., None] * yaw_controls)
    coeff = accel_coeff[..., None]
    threshold = np.divide(rhs, coeff, out=np.zeros_like(rhs), where=coeff != 0)
    below = np.searchsorted(accel_controls, threshold, side="left")
    above = len(accel_controls) - np.searchsorted(accel_controls, threshold, side="right")
    feasible = np.where(coeff > 0, below, np.where(coeff < 0, above, len(accel_controls) * (rhs > 0)))
    return feasible.sum(axis=-1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to the trained Car PPO ZIP")
    parser.add_argument("--ncm-checkpoint", type=Path, help="Path to the trained Car NCM")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the reference and rollout")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    env = CarEnv(terminate_on_failure=False)
    policy = PPO.load(args.checkpoint, device="cpu")
    obs, _ = env.reset(seed=args.seed)
    states = [obs["x"]]
    for _ in range(env.episode_steps):
        action, _ = policy.predict(obs, deterministic=False)
        obs, _, terminated, _, _ = env.step(action)
        if terminated:
            raise RuntimeError("The PPO rollout terminated before the reference ended")
        states.append(obs["x"])
    states = np.stack(states)
    references, controls = env.xref[:len(states)], env.uref[:len(states)]
    errors = tracking_error(states, references)

    metric = None
    metric_label, suffix = "$M=I$", ""
    if args.ncm_checkpoint is not None:
        saved = torch.load(args.ncm_checkpoint, map_location="cpu", weights_only=True)
        metric = NeuralContractionMetric(**saved["model_kwargs"]).double()
        metric.load_state_dict(saved["weights"])
        metric.requires_grad_(False).eval()
        metric_label, suffix = "learned NCM", "_ncm"

    # Keep the PPO position and reference fixed at each step, and vary yaw and speed.
    yaw_limit = min(np.pi, max(env.error_bounds[1][2], 1.05 * np.abs(errors[:, 2]).max()))
    yaw_error = np.linspace(-yaw_limit, yaw_limit, 81)
    speed_error = np.linspace(env.x_bounds[0][3] - references[:, 3].min(),
                              env.x_bounds[1][3] - references[:, 3].max(), 71)
    yaw_controls, accel_controls = np.linspace(env.action_space.low, env.action_space.high, 101, dtype=np.float64).T
    samples = np.empty((len(speed_error), len(yaw_error), env.x_dim))
    terrain = np.zeros(samples.shape[:2])
    path_cost = []
    for x, xref, uref in zip(states, references, controls, strict=True):
        samples[..., :2] = x[:2]
        samples[..., 2] = xref[2] + yaw_error
        samples[..., 3] = xref[3] + speed_error[:, None]
        terrain += 1.0 / (1 + contracting_control_count(env, samples, xref, uref, yaw_controls, accel_controls, metric))
        path_cost.append(1.0 / (1 + contracting_control_count(env, x, xref, uref, yaw_controls, accel_controls, metric)))
    env.close()

    levels = np.geomspace(1.0 / (1 + len(yaw_controls) * len(accel_controls)), 1, 25)
    norm = LogNorm(levels[0], levels[-1])
    path = np.column_stack((np.rad2deg(errors[:, 2]), errors[:, 3]))
    segments = np.stack((path[:-1], path[1:]), axis=1)
    fig, ax = plt.subplots(figsize=(7.5, 5.0), layout="constrained")
    contour = ax.contourf(np.rad2deg(yaw_error), speed_error, terrain / len(states),
                          levels=levels, cmap="viridis", norm=norm)
    line = LineCollection(segments, cmap="viridis", norm=norm, linewidths=2.2, zorder=3,
                          path_effects=[withStroke(linewidth=4.0, foreground="white")])
    line.set_array(np.asarray(path_cost[:-1]))
    ax.add_collection(line)
    ax.scatter(*path[0], marker="o", color="white", edgecolor="#182433", zorder=4, label="Start")
    ax.scatter(*path[-1], marker="s", color="white", edgecolor="#182433", zorder=4, label="End")
    ax.legend(loc="upper left")
    ax.set(xlabel="Relative yaw error (deg)", ylabel="Relative speed error (m/s)")
    ax.set_title(f"Car PPO over the full {(len(states) - 1) * env.dt:g} s rollout · {metric_label}\n"
                 "Contour averaged over time · path colored by instantaneous cost")
    fig.colorbar(contour, ax=ax, ticks=[1e-4, 1e-3, 1e-2, 1e-1, 1],
                 label=r"$1/(1+N)$ · $N$ controls with $\dot E<0$")
    output = args.checkpoint.with_name(f"{args.checkpoint.stem}{suffix}_contraction_cardinality.png")
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {len(states)} PPO states over their mean terrain to {output}")


if __name__ == "__main__":
    main()
