from argparse import ArgumentParser
from pathlib import Path

import torch
from torch.utils.data import random_split
import numpy as np
from numpy.random import RandomState
import matplotlib.pyplot as plt

from ..training import torch_deterministic, SomTrainingConfig, VaeTrainingConfig
from ..data import eICUDataset
from ..const import PLOT_DIR, DATA_DIR
from ..models import SOM, ProbVAE
from ..plot import som_usage, som_trajectory, labeled_som, savefig, set_font_sizes
from .util import (
    savemetrics,
    pick_patient_groups,
    downsample_trajectory,
    title_from_column,
)
from .clustering import (
    morans_i,
    som_ari,
    som_morans_i_weights,
    som_nmi,
    som_ami,
    som_purity,
)
from .trajectory import trajectory_jerk_score, trajectory_smoothness

BATCH_SIZE = 100
"""Batch size for centroid calculation to reduce memory footprint"""


def _flatten(arr: np.ndarray):
    """Flatten all dimensions but the last into one dimension"""

    return arr.reshape(-1, arr.shape[-1])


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
        grid[y, x] += labels[i]
        cnt[y, x] += 1

    if mean:
        cnt[cnt == 0] = 1  # Ensures no divide by 0. grid[cnt == 0] are 0 anyways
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


def display_som_clustering(
    name: str,
    title: str,
    centroids: np.ndarray,
    labels: np.ndarray,
    som_dim: tuple[int, int],
    save_dir: Path,
):
    som_label = som_labels(centroids, labels, som_dim, scale=False)
    morans_weights = som_morans_i_weights(som_dim)
    midx = morans_i(som_label.flatten(), morans_weights)

    ari = som_ari(centroids, labels, som_dim)
    nmi = som_nmi(centroids, labels, som_dim)
    ami = som_ami(centroids, labels, som_dim)
    purity = som_purity(centroids, labels, som_dim)

    print(
        f"{title:28}| Average: {labels.mean():.4}, Morans I: {midx:.4}, ARI: {ari:.4}, NMI: {nmi:.4}, AMI: {ami:.4}, Purity: {purity:.4}"
    )

    labeled_som(
        centroids,
        labels,
        dim=som_dim,
        title=None,
    )
    savefig(save_dir / f"{name}.pdf")

    return {"morans_i": midx, "ari": ari, "nmi": nmi, "ami": ami, "purity": purity}


def display_som(
    save_dir: Path,
    vae: ProbVAE,
    som: SOM,
    train_input: torch.Tensor,
    train_input_static: torch.Tensor,
    train_labels: torch.Tensor,
    input: torch.Tensor,
    input_static: torch.Tensor,
    labels: torch.Tensor,
    label_names: dict[str, int],
    rng: RandomState = RandomState(),
    trajectory_step: int | None = None,
):
    """Display different SOM metrics"""

    set_font_sizes(14, 24, 22)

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

    # Pass data through SOM
    z = vae.encode(input, input_static).mean
    rows, cols = som(z)
    centroids = torch.stack([rows, cols], dim=2).cpu().numpy()
    flat_centroids = _flatten(centroids)

    som_usage(train_centroids, dim=som.dim)
    savefig(save_dir / "som_usage.pdf")
    plt.clf()

    # Trajectory
    tr_smoothness = trajectory_smoothness(centroids)
    tr_jerk = trajectory_jerk_score(centroids)
    print(f"Trajectory | Smoothness: {tr_smoothness:.4}, Jerk: {tr_jerk:.4}")
    savemetrics(
        save_dir / "trajectory.json", {"smoothness": tr_smoothness, "jerk": tr_jerk}
    )

    # SOM Clustering
    mortality_rate = labels[:, -1, 0].cpu().numpy()
    patients, patients_expired = pick_patient_groups(3, list(mortality_rate), rng)
    print(f"Picked Patients:           {patients}")
    print(f"Picked Patients (Expired): {patients_expired}")

    clustering_stats = {}

    for name, idx in label_names.items():
        label = labels.cpu().flatten(0, 1).numpy()[:, idx]

        clustering_stats[name] = display_som_clustering(
            name,
            title_from_column(name),
            flat_centroids,
            label,
            som.dim,
            save_dir,
        )

        # Plot Patient trajectories
        labeled_som(
            flat_centroids,
            label,
            dim=som.dim,
            title=None,  # "Patient Trajectory for " + title_from_column(name),
        )
        som_trajectory(downsample_trajectory(centroids[patients], trajectory_step))
        savefig(save_dir / f"{name}_trajectory.pdf")

        labeled_som(
            flat_centroids,
            label,
            dim=som.dim,
            title=None,  # "Expired Patient Trajectory " + title_from_column(name),
        )
        som_trajectory(
            downsample_trajectory(centroids[patients_expired], trajectory_step)
        )
        savefig(save_dir / f"{name}_trajectory_expired.pdf")

        labeled_som(flat_centroids, label, dim=som.dim, title=None, mean=False)
        savefig(save_dir / f"{name}_count.pdf")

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
        default=DATA_DIR / "eicu" / "processed" / "test_data.h5",
        help="Path to the test data.",
    )
    parser.add_argument(
        "--train-data",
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
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed for pseudo random processes excluding torch. (Default: Based on the random seed in the training config)",
    )
    parser.add_argument(
        "--trajectory-step",
        type=int,
        help="Step size for patient trajectory downsampling",
    )

    args = parser.parse_args()

    save_dir: Path = args.plots / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    model_chkp: Path = args.model
    model_dir = model_chkp.parent

    config_path = args.config or model_dir / "training_config.json"
    conf = SomTrainingConfig.load(config_path)
    conf.save(save_dir / "training_config.json", overwrite=True)

    vae_config_path = (
        args.vae.parent / "training_config.json"
        if args.vae
        else model_dir / "vae_training_config.json"
    )
    if vae_config_path.exists():
        vae_conf = VaeTrainingConfig.load(vae_config_path)
        vae_conf.save(save_dir / "vae_training_config.json", overwrite=True)

    # Torch configuration
    data_generator = torch_deterministic(conf.random_seed)
    rng = np.random.RandomState(
        args.seed or conf.random_seed % (2**32)
    )  # limit seed to np maximum

    print("Loading Data...")

    # Workaround to get the same train/val data as in training
    data = eICUDataset(args.train_data)
    train_subset, val_subset = random_split(
        data, lengths=[conf.train_split, 1 - conf.train_split], generator=data_generator
    )
    train_subset = train_subset.indices
    val_subset = val_subset.indices

    train_input = data._timeseries[train_subset].to(args.device)
    train_input_static = data._static[train_subset].to(args.device)
    train_labels = data._labels[train_subset].to(args.device)

    test_data = eICUDataset(args.data)
    input = test_data._timeseries.to(args.device)
    input_static = test_data._static.to(args.device)
    labels = test_data._labels.to(args.device)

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
            input,
            input_static,
            labels,
            {col: idx for idx, col in enumerate(test_data.label_columns)},
            rng,
            args.trajectory_step,
        )


if __name__ == "__main__":
    main()
