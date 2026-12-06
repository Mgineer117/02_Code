import json
from pathlib import Path

import numpy as np

def _rollout_policy(model, eval_env):
    dt, episode_steps = eval_env.get_attr("dt")[0], eval_env.get_attr("episode_steps")[0]
    
    returns = np.zeros(eval_env.num_envs)
    normalized_tracking_errors = np.full((eval_env.num_envs, episode_steps), np.nan)

    obs = eval_env.reset()
    for step in range(episode_steps):
        actions, _ = model.predict(obs, deterministic=False)
        obs, rewards, _, infos = eval_env.step(actions)
        returns += rewards
        normalized_tracking_errors[:, step] = dt * np.asarray([info["normalized_tracking_error"] for info in infos])
    
    return {
        "mean_reward": float(returns.mean()),
        "std_reward": float(returns.std()),
        "mean_normalized_tracking_error": float(normalized_tracking_errors.sum(axis=1).mean()),
        "std_normalized_tracking_error": float(normalized_tracking_errors.sum(axis=1).std()),
    }


def evaluate_policy(eval_env, algo_class, log_dir, info_keys=()):
    """Evaluate one episode per vectorized environment for each checkpoint."""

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

    print(f"Evaluation results saved to {results_path}")
    return results

# TODO: relevant plotting code.
