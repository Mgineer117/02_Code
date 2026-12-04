from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .models import DynamicsModelEnsemble


def collect_reference_trajectories(eval_env, num_samples: int) -> dict[str, np.ndarray]:
    """Collect (x, u, x_dot) samples from disturbance-free analytical references."""

    dt = eval_env.get_attr("dt")[0]
    angle_indice = eval_env.get_attr("angle_indices")[0]

    samples = {"x": [], "u": [], "x_dot": []}
    remaining = num_samples
    while remaining:
        eval_env.reset()
        infos = eval_env.reset_infos

        for info in infos:
            xref, uref = info["remaining_xrefs"], info["remaining_urefs"]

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

            # we embed x to use continuous angle representation for training.
            x_embedded = eval_env.env_method("_embed", xref[:count], indices=0)[0]
            samples["x"].append(x_embedded.astype(np.float32))
            samples["u"].append(uref[:count])
            samples["x_dot"].append(x_dot[:count])

            remaining -= count
            if remaining == 0:
                break

    return {key: np.concatenate(chunks, axis=0) for key, chunks in samples.items()}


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
    data = collect_reference_trajectories(eval_env, num_samples)
    x, u, x_dot = (torch.as_tensor(data[key], dtype=torch.float32) for key in ("x", "u", "x_dot"))

    split_ratio = 0.8
    train_x, train_u, train_x_dot = (tensor[: int(split_ratio * len(tensor))] for tensor in (x, u, x_dot))
    val_x, val_u, val_x_dot = (tensor[int(split_ratio * len(tensor)) :] for tensor in (x, u, x_dot))

    # prepare a test set for evaluation
    x_bounds = eval_env.get_attr("x_bounds", indices=0)[0]
    u_bounds = eval_env.get_attr("u_bounds", indices=0)[0]
    test_x = np.random.uniform(*x_bounds, size=(num_samples, eval_env.get_attr("x_dim", indices=0)[0]))
    test_x = eval_env.env_method("_embed", test_x, indices=0)[0]
    test_u = np.random.uniform(*u_bounds, size=(num_samples, u.shape[1]))
    test_x_dot = eval_env.env_method("dynamics", test_x, test_u, indices=0)[0]
    test_x, test_u, test_x_dot = (torch.as_tensor(values, dtype=torch.float32) for values in (test_x, test_u, test_x_dot))

    # prepare a model
    dynamics_model = DynamicsModelEnsemble(x_dim=eval_env.get_attr("x_dim")[0], x_embed_dim=eval_env.get_attr("x_embed_dim")[0], u_dim=eval_env.get_attr("u_dim")[0])
    optimizer = torch.optim.Adam(dynamics_model.parameters(), lr=learning_rate)
    train_batches = DataLoader(TensorDataset(train_x, train_u, train_x_dot), batch_size=batch_size, shuffle=True)
    val_batches = DataLoader(TensorDataset(val_x, val_u, val_x_dot), batch_size=batch_size, shuffle=False)
    
    # start training loop
    patience = 50
    patience_counter = 0
    best_val_loss = float("inf")
    for epoch in range(num_epochs):
        val_loss_history = []
        for x_batch, u_batch, x_dot_batch in train_batches:
            f, B = dynamics_model.predict_members(x_batch)
            prediction = f + (B @ u_batch.unsqueeze(-1)).squeeze(-1)
            # Square each member's error before averaging across members and samples.
            loss = (prediction - x_dot_batch).square().sum(dim=-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # validation loss
        with torch.no_grad():
            val_losses = []
            for x_batch, u_batch, x_dot_batch in val_batches:
                f_val, B_val = dynamics_model.predict_members(x_batch)
                prediction_val = f_val + (B_val @ u_batch.unsqueeze(-1)).squeeze(-1)
                val_loss = (prediction_val - x_dot_batch).square().sum(dim=-1).mean()
                val_losses.append(val_loss.item())
            val_loss = np.mean(val_losses)
            val_loss_history.append(val_loss)

        # test loss
        with torch.no_grad():
            f_test, B_test = dynamics_model.predict_members(test_x)
            prediction_test = f_test.mean(dim=0) + (B_test.mean(dim=0) @ test_u.unsqueeze(-1)).squeeze(-1)
            test_loss = (prediction_test - test_x_dot).square().sum(dim=-1).mean()

        if epoch % 10 == 0 or epoch == num_epochs - 1:
            print(f"Epochs: {epoch}, Train Loss: {loss.item():.6f}, Validation Loss: {val_loss.item():.6f}, Test Loss: {test_loss.item():.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state_dict = deepcopy(dynamics_model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break

    seed = eval_env.get_attr("np_random_seed", indices=0)[0]
    save_path = Path(__file__).resolve().parents[2] / "envs" / "assets" / env_name / f"{seed}.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    # safe save to avoid partial writes
    with TemporaryDirectory(dir=save_path.parent) as directory:
        checkpoint = Path(directory) / save_path.name
        torch.save(best_model_state_dict, checkpoint)
        checkpoint.replace(save_path)
    print(f"Saved dynamics weights to {save_path}")

    dynamics_model.load_state_dict(best_model_state_dict)
    return dynamics_model.eval()
