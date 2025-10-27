from argparse import ArgumentParser
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import random_split


from ..training import torch_deterministic, SomTrainingConfig
from ..data import eICUDataset
from ..const import PLOT_DIR, DATA_DIR
from ..models import SOM, ProbVAE
from ..plot import (
    som_usage,
    labeled_som,
    savefig,
)
from .util import savemetrics

BATCH_SIZE = 100
"""Batch size for centroid calculation to reduce memory footprint"""


def display_som(
    save_dir: Path,
    vae: ProbVAE,
    som: SOM,
    train_input: torch.Tensor,
    train_labels: torch.Tensor,
    val_input: torch.Tensor,
    val_labels: torch.Tensor,
):
    """Display different SOM metrics"""

    train_centroids = np.array([])
    for i in range(0, train_input.shape[0], BATCH_SIZE):
        batch = train_input[i : i + BATCH_SIZE]
        z, _ = vae.encode(batch)
        batch_rows, batch_cols = som(z)
        batch_centroids = np.stack(
            [batch_rows.flatten().cpu(), batch_cols.flatten().cpu()], axis=1
        )
        train_centroids = (
            batch_centroids
            if i == 0
            else np.concatenate([train_centroids, batch_centroids], axis=0)
        )

    som_usage(train_centroids, dim=som.dim)
    savefig(save_dir / "som_usage.pdf")
    plt.clf()

    mortality_rate = train_labels.flatten(0, 1).cpu().numpy()[:, 0]
    print(f"Average mortality_rate: {mortality_rate.mean()}")
    labeled_som(train_centroids, mortality_rate, dim=som.dim, title="Mortality")
    savefig(save_dir / "mortality_rate.pdf")
    plt.clf()

    mortality_rate = train_labels.flatten(0, 1).cpu().numpy()[:, 1]
    print(f"Average mortality_rate_6: {mortality_rate.mean()}")
    labeled_som(
        train_centroids,
        mortality_rate,
        dim=som.dim,
        title="Mortality (6h look ahead)",
    )
    savefig(save_dir / "mortality_rate_6.pdf")
    plt.clf()

    mortality_rate = train_labels.flatten(0, 1).cpu().numpy()[:, 2]
    print(f"Average mortality_rate_12: {mortality_rate.mean()}")
    labeled_som(
        train_centroids,
        mortality_rate,
        dim=som.dim,
        title="Mortality (12h look ahead)",
    )
    savefig(save_dir / "mortality_rate_12.pdf")
    plt.clf()

    mortality_rate = train_labels.flatten(0, 1).cpu().numpy()[:, 3]
    print(f"Average mortality_rate_24: {mortality_rate.mean()}")
    labeled_som(
        train_centroids,
        mortality_rate,
        dim=som.dim,
        title="Mortality (24h look ahead)",
    )
    savefig(save_dir / "mortality_rate_24.pdf")
    plt.clf()


def main():
    """Display Quality/Performance of SOM using different metrics"""

    parser = ArgumentParser()

    parser.add_argument(
        "name", help="Name of the Model (will be used as base to save plots)"
    )
    parser.add_argument("model", type=Path, help="Path to the model checkpoint.")
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to the training_config.json (Will search in the same directory as the model checkpoint if not provided)",
    )
    parser.add_argument(
        "--vae",
        type=Path,
        help="Path to VAE checkpoint which will be used to encode the input data into the feature space (Will search in the same directory as the model checkpoint if not provided)",
    )
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default=torch.accelerator.current_accelerator(),
        help="Device to use for model (usually cpu or cuda)",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_DIR / "eicu" / "processed" / "data.h5",
        help="Path to the test data.",
    )
    parser.add_argument(
        "--plots",
        type=Path,
        default=PLOT_DIR / "benchmarks" / "som",
        help="Path to the plots directory (Plots will be added to a subdirectory called <name>",
    )

    args = parser.parse_args()

    save_dir: Path = args.plots / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    model_chkp: Path = args.model
    model_dir = model_chkp.parent

    config_path = args.config or model_dir / "training_config.json"
    conf = SomTrainingConfig.load(config_path)
    conf.save(save_dir / "training_config.json", overwrite=True)

    # Torch configuration
    torch_deterministic(conf.random_seed)

    print("Loading Data...")
    # Workaround to get the same train/val data as in training
    data = eICUDataset(args.data)
    train_subset, val_subset = random_split(
        data, lengths=[conf.train_split, 1 - conf.train_split]
    )
    train_subset = train_subset.indices
    val_subset = val_subset.indices

    train_input = data._timeseries[train_subset].to(args.device)
    train_labels = data._labels[train_subset].to(args.device)

    val_input = data._timeseries[val_subset].to(args.device)
    val_labels = data._labels[val_subset].to(args.device)

    print("Loading Model...")
    vae_path = args.vae or model_dir / "vae.pth"
    vae = ProbVAE.load(vae_path, args.device)[0].eval().to(args.device)

    model = (
        SOM.load(
            args.model,
            args.device,
        )[0]
        .eval()
        .to(args.device)
    )

    with torch.no_grad():
        display_som(
            save_dir, vae, model, train_input, train_labels, val_input, val_labels
        )


if __name__ == "__main__":
    main()
