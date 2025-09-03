from argparse import ArgumentParser
from pathlib import Path

import torch
import h5py
import numpy as np
import matplotlib.pyplot as plt

from ..const import PLOT_DIR, DATA_DIR
from ..models import DPSOM
from .som import plot_som_usage


def display_som(
    save_dir: Path, model: DPSOM, input: torch.Tensor, labels: torch.Tensor
):
    """Display different SOM metrics"""

    input_flat = input.reshape(input.shape[0] * input.shape[1], -1)
    labels_flat = input.reshape(input.shape[0] * input.shape[1], -1)

    rows, cols = model.centroid(input_flat)
    centroids = np.stack([rows, cols], axis=1)

    plot_som_usage(centroids, dim=model.som_dim)
    plt.savefig(save_dir / "som_usage.pdf")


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
        default=PLOT_DIR,
        help="Path to the plots directory (Plots will be added to a subdirectory called <name>",
    )

    args = parser.parse_args()

    save_dir = Path(args.plots) / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    model = DPSOM.load(Path(args.model), args.device).eval()

    data = h5py.File(Path(args.data), mode="r")

    input = torch.Tensor(np.array(data["x"]))
    labels = torch.Tensor(np.array(data["y"]))

    with torch.no_grad():
        display_som(save_dir, model, input, labels)
