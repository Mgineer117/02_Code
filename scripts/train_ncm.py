"""Fit a neural contraction metric to a saved SDP metric dataset."""

import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tqdm import tqdm

from contractionRL.ncm.models import NeuralContractionMetric
from envs import ENVS
from scripts.common import ROOT, cvstem_metrics_path, freeY_metrics_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("cvstem", "freeY"), required=True)
    parser.add_argument("--task", choices=ENVS, default="car")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lbd", type=float, default=0.5)
    parser.add_argument("--iota", type=float, default=1.0)
    parser.add_argument("--n_epochs", type=int, default=3000)
    args = parser.parse_args(argv)

    if args.method == "cvstem":
        path = cvstem_metrics_path(args)
    else:
        path = freeY_metrics_path(args)

    with np.load(path) as archive:
        x, M_hat = archive["x"], archive["M"]
        train_size = int(archive["train_size"])

    env = ENVS[args.task]()
    embed_x = env.encode_x(torch.as_tensor(x, dtype=torch.float32))
    eigenvalues = np.linalg.eigvalsh(M_hat)
    model_kwargs = dict(x_dim=env.x_dim, embed_x_dim=embed_x.shape[-1],
                        m_lower=0.95 * float(eigenvalues.min()), m_upper=1.05 * float(eigenvalues.max()))
    train_x, val_x = embed_x[:train_size], embed_x[train_size:]
    train_M, val_M = torch.as_tensor(M_hat, dtype=embed_x.dtype).split((train_size, len(x) - train_size))

    torch.manual_seed(args.seed)

    metric = NeuralContractionMetric(**model_kwargs)
    optimizer = torch.optim.Adam(metric.parameters(), lr=1e-3)
    best_loss, best_epoch, weights = float("inf"), 0, None
    progress = tqdm(range(args.n_epochs), desc="NCM training", unit="epoch")
    for epoch in progress:
        optimizer.zero_grad()
        loss = torch.linalg.matrix_norm(metric(train_x) - train_M, ord="fro").mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            val_loss = torch.linalg.matrix_norm(metric(val_x) - val_M, ord="fro").mean().item()
        progress.set_postfix(train_loss=loss.item(), val_loss=val_loss)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            weights = deepcopy(metric.state_dict())
        if epoch - best_epoch >= 50:
            break

    output = ROOT / "envs" / "assets" / "ncm" / path.parent.parent.name / args.task / path.with_suffix(".pth").name
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        tmp = Path(directory) / output.name
        torch.save({"weights": weights, "model_kwargs": model_kwargs}, tmp)
        tmp.replace(output)
    print(f"Saved NCM to {output}")


if __name__ == "__main__":
    main()
