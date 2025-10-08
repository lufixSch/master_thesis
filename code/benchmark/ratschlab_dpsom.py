from argparse import ArgumentParser
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import random_split

from ..training import torch_deterministic, RatschlabDPSOMTrainingConfig
from ..data import eICURatschlabDataset
from ..const import PLOT_DIR, DATA_DIR
from ..models import RatschlabDPSOM
from ..plot import (
    som_usage,
    labeled_som,
    reconstruction_error,
    reconstruction_sequence,
    latent_space_pca,
    latent_space_tsne,
    savefig,
)
from .util import savemetrics

BATCH_SIZE = 100
"""Batch size for centroid calculation to reduce memory footprint"""


def display_som(
    save_dir: Path,
    model: RatschlabDPSOM,
    train_input: torch.Tensor,
    train_labels: torch.Tensor,
    val_input: torch.Tensor,
    val_labels: torch.Tensor,
):
    """Display different SOM metrics"""

    # val_centroids = np.array([])
    # for i in range(0, val_input.shape[0], BATCH_SIZE):
    #     batch = val_input[i : i + BATCH_SIZE]
    #     batch_rows, batch_cols = model.centroid(batch)
    #     batch_centroids = np.stack(
    #         [batch_rows.flatten().cpu(), batch_cols.flatten().cpu()], axis=1
    #     )
    #     val_centroids = (
    #         batch_centroids
    #         if i == 0
    #         else np.concatenate([val_centroids, batch_centroids], axis=0)
    #     )

    train_centroids = np.array([])
    for i in range(0, train_input.shape[0], BATCH_SIZE):
        batch = train_input[i : i + BATCH_SIZE]
        batch_rows, batch_cols = model.centroid(batch)
        batch_centroids = np.stack(
            [batch_rows.flatten().cpu(), batch_cols.flatten().cpu()], axis=1
        )
        train_centroids = (
            batch_centroids
            if i == 0
            else np.concatenate([train_centroids, batch_centroids], axis=0)
        )

    som_usage(train_centroids, dim=model.som_dim)
    savefig(save_dir / "som_usage.pdf")
    plt.clf()

    full_score_1 = train_labels.flatten(0, 1).cpu().numpy()[:, 0]
    print(f"Average 'full_score_1': {full_score_1.mean()}")
    labeled_som(train_centroids, full_score_1, dim=model.som_dim)
    savefig(save_dir / "som_full_score_1.pdf")
    plt.clf()

    unit_discharge_expired_24 = train_labels.flatten(0, 1).cpu().numpy()[:, 11]
    print(f"Average 'unit_discharge_expired_24': {unit_discharge_expired_24.mean()}")
    labeled_som(train_centroids, unit_discharge_expired_24, dim=model.som_dim)
    savefig(save_dir / "som_unit_discharge_expired_24.pdf")
    plt.clf()


def display_vae(
    save_dir: Path,
    model: RatschlabDPSOM,
    train_input: torch.Tensor,
    train_labels: torch.Tensor,
    val_input: torch.Tensor,
    val_labels: torch.Tensor,
    time_sequence_len: int = 72,
):
    """Display different VAE metrics"""

    ## Reconstruction Error

    z, _ = model.encode(val_input)
    x_hat, _ = model.decode(z)

    train_mean = train_input.mean(dim=0).mean(dim=0).cpu().numpy()
    reconstruction_error(
        val_input.flatten(0, 1).cpu().numpy(),
        x_hat.flatten(0, 1).cpu().numpy(),
        train_mean,
    )
    savefig(save_dir / "reconstruction_error.pdf")
    plt.clf()

    feature_mean = val_input.mean(dim=0).mean(dim=0).cpu().numpy()
    for i in range(3):
        # Choose a random row from input and x_hat for reconstruction plot
        idx = np.random.randint(0, val_input.shape[0])

        reconstruction_sequence(
            val_input.cpu().numpy()[idx], x_hat.cpu().numpy()[idx], feature_mean
        )
        savefig(save_dir / f"reconstructions_{i}.pdf")
        plt.clf()

    ## Latent Space
    full_score_1 = val_labels.flatten(0, 1).cpu().numpy()[:, 0]
    z_flat = z.flatten(0, 1)

    latent_space_pca(z_flat.cpu().numpy(), full_score_1)
    savefig(save_dir / "latent_space_pca.pdf")
    plt.clf()

    latent_space_tsne(z_flat.cpu().numpy(), full_score_1)
    savefig(save_dir / "latent_space_tsne.pdf")
    plt.clf()

    z_metrics = {
        "z_mean": z.mean().item(),
        "z_std": z.std().item(),
        "z_mean_per_dim": z_flat.mean(dim=0).tolist(),
        "z_std_per_dim": z_flat.std(dim=0).tolist(),
    }
    savemetrics(save_dir / "latent_space.json", z_metrics)


def main():
    """Display Quality/Performance of DPSOM using different metrics"""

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
        "-d",
        "--device",
        type=str,
        default=torch.accelerator.current_accelerator(),
        help="Device to use for model (usually cpu or cuda)",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_DIR / "eicu" / "ratschlab" / "eICU_data.h5",
        help="Path to the test data.",
    )
    parser.add_argument(
        "--plots",
        type=Path,
        default=PLOT_DIR / "benchmarks" / "ratschlab_dpsom",
        help="Path to the plots directory (Plots will be added to a subdirectory called <name>",
    )

    args = parser.parse_args()

    save_dir: Path = args.plots / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    model_chkp: Path = args.model
    model_dir = model_chkp.parent

    config_path = args.config or model_dir / "training_config.json"
    conf = RatschlabDPSOMTrainingConfig.load(config_path)
    conf.save(save_dir / "training_config.json", overwrite=True)

    # Torch configuration
    torch_deterministic(conf.random_seed)

    print("Loading Data...")
    # Workaround to get the same train/val data as in training
    data = eICURatschlabDataset(Path(args.data))
    train_subset, val_subset = random_split(
        data, lengths=[conf.train_split, 1 - conf.train_split]
    )
    train_subset = train_subset.indices
    val_subset = val_subset.indices

    train_input = data._data[train_subset].to(args.device)
    train_labels = data._labels[train_subset].to(args.device)

    val_input = data._data[val_subset].to(args.device)
    val_labels = data._labels[val_subset].to(args.device)

    print("Loading Model...")
    model = (
        RatschlabDPSOM.load(
            args.model,
            args.device,
        )[0]
        .eval()
        .to(args.device)
    )

    with torch.no_grad():
        display_som(save_dir, model, train_input, train_labels, val_input, val_labels)
        display_vae(
            save_dir,
            model,
            train_input,
            train_labels,
            val_input,
            val_labels,
        )


if __name__ == "__main__":
    main()
