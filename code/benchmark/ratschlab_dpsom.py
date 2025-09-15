from argparse import ArgumentParser
from pathlib import Path

import torch
import h5py
import numpy as np
import matplotlib.pyplot as plt

from ..const import PLOT_DIR, DATA_DIR
from ..models import DPSOM
from ..plot import (
    som_usage,
    labeled_som,
    reconstruction_error,
    reconstruction_sequence,
    savefig,
)

BATCH_SIZE = 2000
"""Batch size for centroid calculation to reduce memory footprint"""


def display_som(
    save_dir: Path,
    model: DPSOM,
    input: torch.Tensor,
    labels: torch.Tensor,
):
    """Display different SOM metrics"""

    input_flat = input.reshape(input.shape[0] * input.shape[1], -1)
    labels_flat = labels.reshape(input.shape[0] * input.shape[1], -1)

    centroids = np.array([])
    for i in range(0, input_flat.shape[0], BATCH_SIZE):
        batch = input_flat[i : i + BATCH_SIZE]
        batch_rows, batch_cols = model.centroid(batch)
        batch_centroids = np.stack([batch_rows, batch_cols], axis=1)
        centroids = (
            batch_centroids
            if i == 0
            else np.concatenate([centroids, batch_centroids], axis=0)
        )

    som_usage(centroids, dim=model.som_dim)
    savefig(save_dir / "som_usage.pdf")
    plt.clf()

    full_score_1 = labels_flat.numpy()[:, 0]
    print(f"Average 'full_score_1': {full_score_1.mean()}")
    labeled_som(centroids, full_score_1, dim=model.som_dim)
    savefig(save_dir / "som_full_score_1.pdf")
    plt.clf()


def display_vae(save_dir: Path, model: DPSOM, input: torch.Tensor):
    """Display different VAE metrics"""

    input_flat = input.reshape(input.shape[0] * input.shape[1], -1)
    z, _ = model.encode(input_flat)
    x_hat_flat, _ = model.decode(z)

    reconstruction_error(input_flat.numpy(), x_hat_flat.numpy())
    savefig(save_dir / "reconstruction_error.pdf")
    plt.clf()

    feature_mean = input_flat.mean(dim=1).numpy()
    x_hat = x_hat_flat.reshape(input.shape)

    for i in range(3):
        # Choose a random row from input and x_hat for reconstruction plot
        idx = np.random.randint(0, input.shape[0])

        reconstruction_sequence(input.numpy()[idx], x_hat.numpy()[idx], feature_mean)
        savefig(save_dir / f"reconstructions_{i}.pdf")
        plt.clf()


def main():
    """Display Quality/Performance of DPSOM using different metrics"""

    parser = ArgumentParser()

    parser.add_argument(
        "name", help="Name of the Model (will be used as base to save plots)"
    )
    parser.add_argument("model", help="Path to the model checkpoint.")
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default=torch.accelerator.current_accelerator(),
        help="Device to use for model (usually cpu or cuda)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=DATA_DIR / "eicu" / "ratschlab" / "eICU_data.h5",
        help="Path to the test data.",
    )
    parser.add_argument(
        "--plots",
        type=str,
        default=PLOT_DIR / "benchmarks",
        help="Path to the plots directory (Plots will be added to a subdirectory called <name>",
    )

    args = parser.parse_args()

    save_dir = Path(args.plots) / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Model...")
    model = DPSOM.load(Path(args.model), args.device).eval()

    print("Loading Data...")
    data = h5py.File(Path(args.data), mode="r")

    input = torch.Tensor(np.array(data["x"]))
    labels = torch.Tensor(np.array(data["y"]))

    with torch.no_grad():
        display_som(save_dir, model, input, labels)
        display_vae(save_dir, model, input)  # Reduce data to improve performance


if __name__ == "__main__":
    main()
