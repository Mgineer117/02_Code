import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from stable_baselines3.common.callbacks import EvalCallback


METRICS = (
    ("reward", "Cumulative reward"),
    ("normalized_tracking_error", "Normalized tracking error AUC"),
)


def _bootstrap_ci(values, weights):
    return np.percentile(weights @ values, [2.5, 97.5], axis=0)


def _rollout_policy(model, eval_env):
    dt, episode_steps = eval_env.get_attr("dt")[0], eval_env.get_attr("episode_steps")[0]
    step_rewards = np.empty((eval_env.num_envs, episode_steps))
    step_errors = np.empty((eval_env.num_envs, episode_steps + 1))

    obs = eval_env.reset()
    step_errors[:, 0] = [info["normalized_tracking_error"] for info in eval_env.reset_infos]
    for step in range(episode_steps):
        actions, _ = model.predict(obs, deterministic=False)
        obs, rewards, _, infos = eval_env.step(actions)
        step_rewards[:, step] = rewards
        step_errors[:, step + 1] = [info["normalized_tracking_error"] for info in infos]

    # Resample complete environment trajectories with the same weights at every time.
    n = eval_env.num_envs
    weights = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=2_000) / n
    error_lower, error_upper = _bootstrap_ci(step_errors, weights)
    horizon = {"time_seconds": (dt * np.arange(1, episode_steps + 1)).tolist()}
    horizon["normalized_tracking_error"] = {
        "time_seconds": [0.0, *horizon["time_seconds"]],
        "mean": step_errors.mean(axis=0).tolist(),
        "std": step_errors.std(axis=0).tolist(),
        "ci95_lower": error_lower.tolist(),
        "ci95_upper": error_upper.tolist(),
    }
    summary = {}
    error_areas = 0.5 * dt * (step_errors[:, :-1] + step_errors[:, 1:])
    for (metric, _), steps in zip(METRICS, (step_rewards, error_areas), strict=True):
        cumulative = np.cumsum(steps, axis=1)
        lower, upper = _bootstrap_ci(cumulative, weights)
        for stat, values in (
            ("mean", cumulative.mean(axis=0)),
            ("std", cumulative.std(axis=0)),
            ("ci95_lower", lower),
            ("ci95_upper", upper),
        ):
            key = f"{stat}_{metric}"
            horizon[key] = values.tolist()
            summary[key] = float(values[-1])
    return {**summary, "horizon": horizon}


class TrackingEvalCallback(EvalCallback):
    """Accumulate tracking-error AUC on the episodes used for mean reward."""

    def _init_callback(self) -> None:
        super()._init_callback()
        self.dt = self.eval_env.get_attr("dt")[0]
        self.episode_auc = np.zeros(self.eval_env.num_envs)

    def _log_success_callback(self, locals_, globals_) -> None:
        super()._log_success_callback(locals_, globals_)
        i = locals_["i"]
        info = locals_["info"]
        self.episode_auc[i] += 0.5 * self.dt * (
            info["previous_normalized_tracking_error"] + info["normalized_tracking_error"]
        )
        if locals_["done"]:
            self.logger.record_mean("eval/normalized_tracking_error_auc", self.episode_auc[i])
            self.episode_auc[i] = 0.0


def _plot_learning_curve(learning_curve, best_model, log_dir, step_unit):
    figure = Figure(figsize=(10, 4), layout="constrained")
    figure.suptitle("Policy learning curve (mean and 95% bootstrap CI)")
    timesteps = [evaluation["timesteps"] for evaluation in learning_curve]
    for ax, (metric, label) in zip(figure.subplots(1, 2), METRICS, strict=True):
        mean_key = f"mean_{metric}"
        lower_key, upper_key = f"ci95_lower_{metric}", f"ci95_upper_{metric}"
        if learning_curve:
            ax.plot(
                timesteps, [evaluation[mean_key] for evaluation in learning_curve], "o-",
                markersize=3, color="C0", label="Intermediate checkpoints",
            )
            ax.vlines(
                timesteps, [evaluation[lower_key] for evaluation in learning_curve],
                [evaluation[upper_key] for evaluation in learning_curve], color="C0",
            )
        ax.plot(
            best_model["timesteps"], best_model[mean_key], "D",
            markersize=4, color="C1", label="Best model",
        )
        ax.vlines(best_model["timesteps"], best_model[lower_key], best_model[upper_key], color="C1")
        if not learning_curve:
            ax.set_xticks([best_model["timesteps"]])
        ax.set(xlabel=f"Training {step_unit}", ylabel=label)
        ax.grid(alpha=0.25)
    figure.axes[0].legend()
    figure.savefig(log_dir / "learning_curve.pdf")


def _plot_horizon_curves(evaluations, log_dir, step_unit):
    with PdfPages(log_dir / "horizon_curves.pdf") as pdf:
        for evaluation in evaluations:
            figure = Figure(figsize=(10, 4), layout="constrained")
            checkpoint = evaluation["checkpoint"]
            step = evaluation["timesteps"]
            unit = step_unit.removesuffix("s") if step == 1 else step_unit
            title = "Best model" if checkpoint == "best_model.zip" else f"Checkpoint at {step:,} {unit}"
            figure.suptitle(f"{title} (mean and 95% bootstrap CI)")
            horizon = evaluation["horizon"]
            error = horizon["normalized_tracking_error"]
            curves = (
                (
                    horizon["time_seconds"], horizon["mean_reward"],
                    horizon["ci95_lower_reward"], horizon["ci95_upper_reward"], "Cumulative reward",
                ),
                (
                    error["time_seconds"], error["mean"],
                    error["ci95_lower"], error["ci95_upper"], "Normalized tracking error",
                ),
            )
            for ax, (time, mean, lower, upper, label) in zip(figure.subplots(1, 2), curves, strict=True):
                ax.plot(time, mean)
                ax.fill_between(time, lower, upper, alpha=0.2)
                ax.set(xlabel="Horizon (s)", ylabel=label, xlim=(0, time[-1]))
                ax.grid(alpha=0.25)
            figure.axes[1].set_title(f"Error at reset: {error['mean'][0]:.3g}")
            pdf.savefig(figure)


def evaluate_policy(eval_env, algo_class, log_dir, info_keys=(), *, step_unit="timesteps"):
    """Evaluate each checkpoint over the episode horizon and save the results and plots."""

    log_dir = Path(log_dir)
    best_policy_path = log_dir / "best_model.zip"
    if not best_policy_path.is_file():
        raise FileNotFoundError(f"Best policy checkpoint not found at {best_policy_path}")

    checkpoint_paths = sorted(
        (log_dir / "checkpoints").glob("*_steps.zip"),
        key=lambda path: int(path.stem.rsplit("_", 2)[1]),
    )
    evaluations = []
    for checkpoint_path in [*checkpoint_paths, best_policy_path]:
        model = algo_class.load(checkpoint_path)
        evaluations.append({
            "checkpoint": str(checkpoint_path.relative_to(log_dir)),
            "timesteps": int(model.num_timesteps),
            **_rollout_policy(model, eval_env),
        })

    *learning_curve, best_model = evaluations
    results = {
        "mean_reward": best_model["mean_reward"],
        "std_reward": best_model["std_reward"],
        "learning_curve": learning_curve,
        "best_model": best_model,
    }
    results_path = log_dir / "evaluation_results.json"
    with results_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    _plot_learning_curve(learning_curve, best_model, log_dir, step_unit)
    _plot_horizon_curves(evaluations, log_dir, "steps" if step_unit == "timesteps" else step_unit)
    print(f"Evaluation results saved to {results_path}")
    return results
