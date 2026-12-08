from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .models import DynamicsModelEnsemble


def collect_reference_trajectories(eval_env, num_samples: int) -> dict[str, np.ndarray]:
    """Collect physical (x, u, x_dot) samples from disturbance-free analytical references."""

    dt = eval_env.get_attr("dt")[0]
    angle_indice = eval_env.get_attr("angle_indices")[0]

    samples = {"x": [], "u": [], "x_dot": []}
    remaining = num_samples
    while remaining:
        eval_env.reset()
        for xref, uref in zip(eval_env.get_attr("xref"), eval_env.get_attr("uref")):

            # for the first and last few samples, we use forward backward fourth-order differences
            angles = list(angle_indice) 
            x_unwrapped = xref.astype(float, copy=True)
            x_unwrapped[:, angles] = np.unwrap(x_unwrapped[:, angles], axis=0) # need to unwrap angles for continuous differentiation
            denominator = 12.0 * dt

            x_dot = np.empty_like(x_unwrapped)
            fd_coeffs = np.array([[-25, 48, -36, 16, -3], [-3, -10, 18, -6, 1]])
            x_dot[:2] = (fd_coeffs @ x_unwrapped[:5]) / denominator
            x_dot[-2:] = (-fd_coeffs[::-1, ::-1] @ x_unwrapped[-5:]) / denominator

            # for the middle samples, we use centered fourth-order differences
            fd_coeff = np.array([1, -8, 0, 8, -1])
            windows = np.lib.stride_tricks.sliding_window_view(x_unwrapped, 5, axis=0)
            x_dot[2:-2] = (windows @ fd_coeff) / denominator

            count = min(remaining, len(xref), len(uref))

            samples["x"].append(xref[:count])
            samples["u"].append(uref[:count])
            samples["x_dot"].append(x_dot[:count])

            remaining -= count
            if remaining == 0:
                break

    return {key: np.concatenate(chunks, axis=0) for key, chunks in samples.items()}


def collect_noisy_trajectories(eval_env, num_samples):
    u_low, u_high = np.asarray(eval_env.get_attr("u_bounds", indices=0)[0])
    episode_steps = eval_env.get_attr("episode_steps", indices=0)[0]
    samples = []
    while len(samples) < num_samples:
        eval_env.reset()
        for index, (xref, uref) in enumerate(zip(eval_env.get_attr("xref"), eval_env.get_attr("uref"))):
            x = xref[0]
            rollout = []
            for step, uref_t in enumerate(uref[:episode_steps], start=1):
                u = uref_t
                if step % 5 == 0:
                    tau = np.minimum(uref_t - u_low, u_high - uref_t) / 3
                    u = np.clip(uref_t + np.random.normal(scale=tau), u_low, u_high)

                x_dot, _ = eval_env.env_method("true_dynamics", x, u, indices=index)[0]
                next_x = eval_env.env_method("integrate", x, x_dot, indices=index)[0]
                if not np.isfinite(x_dot).all() or not np.isfinite(next_x).all():
                    break
                rollout.append((x, u, x_dot))
                if eval_env.env_method("failed", next_x, indices=index)[0]:
                    break
                x = next_x

            if not rollout:
                raise RuntimeError("No finite samples in noisy reference rollout")
            # Keep the final transition when trimming to the sample budget.
            samples.extend(rollout[-(num_samples - len(samples)):])
            if len(samples) == num_samples:
                break

    x, u, x_dot = zip(*samples)
    return {"x": np.stack(x), "u": np.stack(u), "x_dot": np.stack(x_dot)}


def train_dynamics_model(
    eval_env,
    num_samples: int,
    num_epochs: int,
    learning_rate: float,
    *,
    env_name: str,
    batch_size: int = 256
) -> DynamicsModelEnsemble:
    """Fit each ensemble member and save the best validation checkpoint."""

    # prepare training and validation data
    data = collect_noisy_trajectories(eval_env, num_samples)
    x = data["x"]
    embed_x = torch.as_tensor(eval_env.env_method("encode_x", x, indices=0)[0], dtype=torch.float32)
    u, x_dot = (torch.as_tensor(data[key], dtype=torch.float32) for key in ("u", "x_dot"))

    split_ratio = 0.8
    train_embed_x, train_u, train_x_dot = (tensor[: int(split_ratio * len(tensor))] for tensor in (embed_x, u, x_dot))
    val_embed_x, val_u, val_x_dot = (tensor[int(split_ratio * len(tensor)) :] for tensor in (embed_x, u, x_dot))

    # prepare a test set for evaluation
    x_bounds = eval_env.get_attr("x_bounds", indices=0)[0]
    u_bounds = eval_env.get_attr("u_bounds", indices=0)[0]
    test_x = np.random.uniform(*x_bounds, size=(num_samples, x_dot.shape[1]))
    test_u = np.random.uniform(*u_bounds, size=(num_samples, u.shape[1]))
    test_x_dot, _ = eval_env.env_method("true_dynamics", test_x, test_u, indices=0)[0]
    test_embed_x = eval_env.env_method("encode_x", test_x, indices=0)[0]
    test_embed_x, test_u, test_x_dot = (
        torch.as_tensor(values, dtype=torch.float32) for values in (test_embed_x, test_u, test_x_dot)
    )

    # prepare a model
    dynamics_model = DynamicsModelEnsemble(x_dim=x_dot.shape[1], x_embed_dim=embed_x.shape[1], u_dim=u.shape[1])
    optimizer = torch.optim.Adam(dynamics_model.parameters(), lr=learning_rate)
    train_batches = DataLoader(TensorDataset(train_embed_x, train_u, train_x_dot), batch_size=batch_size, shuffle=True)
    val_batches = DataLoader(TensorDataset(val_embed_x, val_u, val_x_dot), batch_size=batch_size, shuffle=False)
    
    # start training loop
    patience = 500
    patience_counter = 0
    best_val_loss = float("inf")
    for epoch in tqdm(range(num_epochs), desc=f"{env_name} dynamics training", unit="epoch"):
        val_loss_history = []
        for embed_x_batch, u_batch, x_dot_batch in train_batches:
            f, B = dynamics_model.predict_members(embed_x_batch)
            prediction = f + (B @ u_batch.unsqueeze(-1)).squeeze(-1)
            # Square each member's error before averaging across members and samples.
            loss = (prediction - x_dot_batch).square().sum(dim=-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # validation loss
        with torch.no_grad():
            val_losses = []
            for embed_x_batch, u_batch, x_dot_batch in val_batches:
                f_val, B_val = dynamics_model.predict_members(embed_x_batch)
                prediction_val = f_val + (B_val @ u_batch.unsqueeze(-1)).squeeze(-1)
                val_loss = (prediction_val - x_dot_batch).square().sum(dim=-1).mean()
                val_losses.append(val_loss.item())
            val_loss = np.mean(val_losses)
            val_loss_history.append(val_loss)

        # test loss
        with torch.no_grad():
            f_test, B_test = dynamics_model.predict_members(test_embed_x)
            prediction_test = f_test.mean(dim=0) + (B_test.mean(dim=0) @ test_u.unsqueeze(-1)).squeeze(-1)
            test_loss = (prediction_test - test_x_dot).square().sum(dim=-1).mean()

        if epoch % 10 == 0 or epoch == num_epochs - 1:
            tqdm.write(f"Epochs: {epoch}, Train Loss: {loss.item():.6f}, Validation Loss: {val_loss.item():.6f}, Test Loss: {test_loss.item():.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state_dict = deepcopy(dynamics_model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                tqdm.write("Early stopping triggered.")
                break

    seed = eval_env.get_attr("np_random_seed", indices=0)[0]
    save_path = Path(__file__).resolve().parents[2] / "envs" / "assets" / "dynamics" / env_name / f"{seed}.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    # safe save to avoid partial writes
    with TemporaryDirectory(dir=save_path.parent) as directory:
        checkpoint = Path(directory) / save_path.name
        train_x = torch.from_numpy(x[:len(train_embed_x)].copy())
        val_x = torch.from_numpy(x[len(train_embed_x):].copy())
        torch.save({"weights": best_model_state_dict, "train_x": train_x, "val_x": val_x}, checkpoint)
        checkpoint.replace(save_path)
    print(f"Saved dynamics weights to {save_path}")

    dynamics_model.load_state_dict(best_model_state_dict)
    return dynamics_model.eval()
