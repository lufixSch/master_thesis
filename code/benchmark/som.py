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
    som_trajectory,
    labeled_som,
    savefig,
)
from .util import savemetrics
from .clustering import (
    morans_i,
    som_ari,
    som_morans_i_weights,
    som_nmi,
    som_ami,
    som_purity,
)

BATCH_SIZE = 100
"""Batch size for centroid calculation to reduce memory footprint"""


def som_labels(
    centroids: np.ndarray,
    labels: np.ndarray,
    dim: tuple[int, int],
    mean: bool = True,
    normalize: bool = False,
    scale: bool = True,
):
    """Calculates SOM cluster labels"""

    # Create a grid with the given dimensions
    grid = np.zeros(dim)
    cnt = np.zeros(dim)

    for i, (x, y) in enumerate(centroids):
        grid[x, y] += labels[i]
        cnt[x, y] += 1

    # Entries to which no vector is assigned are labeled as 0
    cnt[cnt == 0] = 1
    grid[cnt == 0] = 0

    if mean:
        grid = np.divide(grid, cnt)

    if normalize:
        min = np.nanmin(grid)
        max = np.nanmax(grid)
        grid = (grid - min) / (max - min)

    if scale:
        grid = grid * np.nanmax(labels)

    return grid


def som_centroid_labels(centroids: np.ndarray, som_labels: np.ndarray):
    return som_labels[centroids[:, 0], centroids[:, 1]]


def som_morans_i(
    centroids: np.ndarray,
    labels: np.ndarray,
    som: np.ndarray,
    dim: tuple[int, int],
):
    """Calculate morans I for a SOM"""

    node_labels = som_labels(centroids, labels, dim)
    weights = som_morans_i_weights(dim)

    return morans_i(node_labels.flatten(), weights)


def display_som_clustering(
    name: str,
    title: str,
    centroids: np.ndarray,
    labels: np.ndarray,
    val_centroids: np.ndarray,
    val_labels: np.ndarray,
    som_dim: tuple[int, int],
    som_embeddings: np.ndarray,
    save_dir: Path,
):
    val_labels = val_labels.astype(np.int64)  # Ensures integer labels

    som_label = som_labels(centroids, labels, som_dim, normalize=False, scale=False)
    morans_weights = som_morans_i_weights(som_dim)
    midx = morans_i(som_label.flatten(), morans_weights)
    ari = som_ari(val_centroids, val_labels, som_dim)
    nmi = som_nmi(val_centroids, val_labels, som_dim)
    ami = som_ami(val_centroids, val_labels, som_dim)
    purity = som_purity(val_centroids, val_labels, som_dim)
    print(
        f"{title:28}| Average: {labels.mean():.4}, Morans I: {midx:.4}, ARI: {ari:.4}, NMI: {nmi:.4}, AMI: {ami:.4}, Purity: {purity:.4}"
    )

    labeled_som(
        centroids, labels, dim=som_dim, title=title, normalize=False, scale=False
    )
    savefig(save_dir / f"{name}.pdf")
    plt.clf()

    return {"morans_i": midx, "ari": ari, "nmi": nmi, "purity": purity}


def display_som(
    save_dir: Path,
    vae: ProbVAE,
    som: SOM,
    train_input: torch.Tensor,
    train_input_static: torch.Tensor,
    train_labels: torch.Tensor,
    val_input: torch.Tensor,
    val_input_static: torch.Tensor,
    val_labels: torch.Tensor,
):
    """Display different SOM metrics"""

    # Pass Training data through SOM
    train_centroids = np.array([])
    for i in range(0, train_input.shape[0], BATCH_SIZE):
        x_batch = train_input[i : i + BATCH_SIZE]
        s_batch = train_input_static[i : i + BATCH_SIZE]
        z = vae.encode(x_batch, s_batch).mean
        batch_rows, batch_cols = som(z)

        batch_centroids = np.stack(
            [batch_rows.flatten().cpu(), batch_cols.flatten().cpu()], axis=1
        )
        train_centroids = (
            batch_centroids
            if i == 0
            else np.concatenate([train_centroids, batch_centroids], axis=0)
        )

    # Pass Validation data through SOM
    z = vae.encode(val_input, val_input_static).mean
    val_rows, val_cols = som(z)
    val_centroids = torch.stack([val_rows, val_cols], dim=2).cpu().numpy()

    som_usage(train_centroids, dim=som.dim)
    savefig(save_dir / "som_usage.pdf")
    plt.clf()

    som_embeddings = som.embeddings.cpu().numpy()

    # SOM Clustering
    patients = [np.random.randint(0, val_input.shape[0]) for _ in range(5)]

    clustering_stats = {}

    for i, look_ahead in enumerate([0, 6, 12, 24]):
        name_postfix = f"_{look_ahead}" if look_ahead > 0 else ""
        title_postfix = f" ({look_ahead}h look ahead)" if look_ahead > 0 else ""

        mortality_name = "mortality_rate" + name_postfix
        mortality_rate = train_labels.flatten(0, 1).cpu().numpy()[:, i]
        val_mortality_rate = val_labels.flatten(0, 1).cpu().numpy()[:, i]
        clustering_stats[mortality_name] = display_som_clustering(
            mortality_name,
            "Mortality" + title_postfix,
            train_centroids,
            mortality_rate,
            val_centroids.reshape(-1, val_centroids.shape[-1]),
            val_mortality_rate,
            som.dim,
            som_embeddings,
            save_dir,
        )

        risk_name = "risk" + name_postfix
        risk = train_labels.flatten(0, 1).cpu().numpy()[:, i + 4]
        val_risk = val_labels.flatten(0, 1).cpu().numpy()[:, i + 4]
        clustering_stats[risk_name] = display_som_clustering(
            risk_name,
            "Risk" + title_postfix,
            train_centroids,
            risk,
            val_centroids.reshape(-1, val_centroids.shape[-1]),
            val_risk,
            som.dim,
            som_embeddings,
            save_dir,
        )

        apache_name = "apache" + name_postfix
        apache = train_labels.flatten(0, 1).cpu().numpy()[:, i + 8]
        val_apache = val_labels.flatten(0, 1).cpu().numpy()[:, i + 8]
        clustering_stats[apache_name] = display_som_clustering(
            apache_name,
            "Apache" + title_postfix,
            train_centroids,
            apache,
            val_centroids.reshape(-1, val_centroids.shape[-1]),
            val_apache,
            som.dim,
            som_embeddings,
            save_dir,
        )

        # Plot Patient trajectories
        labeled_som(
            train_centroids,
            mortality_rate,
            dim=som.dim,
            title="Patient Trajectory for Mortality" + title_postfix,
        )
        som_trajectory(val_centroids[patients])
        savefig(save_dir / f"{mortality_name}_trajectory.pdf")
        plt.clf()

    savemetrics(save_dir / "som_clustering.json", clustering_stats)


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
    train_input_static = data._static[train_subset].to(args.device)
    train_labels = data._labels[train_subset].to(args.device)

    val_input = data._timeseries[val_subset].to(args.device)
    val_input_static = data._static[val_subset].to(args.device)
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
            save_dir,
            vae,
            model,
            train_input,
            train_input_static,
            train_labels,
            val_input,
            val_input_static,
            val_labels,
        )


if __name__ == "__main__":
    main()
