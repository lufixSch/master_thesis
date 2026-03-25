from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from numpy.random import RandomState
import torch
from torch.utils.data import random_split

from ..training import torch_deterministic, DPSOMTrainingConfig
from ..data import eICUDataset
from ..const import PLOT_DIR, DATA_DIR
from ..models import DPSOM
from ..plot import som_grid, savefig

from .som import display_som
from .vae import display_vae
from .util import pick_patient_groups


def display_dpsom(
    save_dir: Path,
    model: DPSOM,
    train_input: torch.Tensor,
    train_input_static: torch.Tensor,
    train_labels: torch.Tensor,
    input: torch.Tensor,
    input_static: torch.Tensor,
    labels: torch.Tensor,
    rng: RandomState = RandomState(),
):
    """Display different DPSOM specific metrics"""

    _, z_dist, _ = model(input, input_static)
    q_all = model.soft_assignment(z_dist.mean)
    target_p = model.target_distribution(q_all)

    mortality_rate = labels[:, -1, 0].cpu().numpy()
    patients, patients_expired = pick_patient_groups(3, list(mortality_rate), rng)
    print(f"Picked Patients:           {patients}")
    print(f"Picked Patients (Expired): {patients_expired}")

    patients = patients + patients_expired
    target_p = target_p[patients, -1, :].cpu().numpy()

    som_grid(target_p, dim=model.psom.som.dim)
    savefig(save_dir / "target_p.pdf", close=True)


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
        default=PLOT_DIR / "benchmarks" / "dpsom",
        help="Path to the plots directory (Plots will be added to a subdirectory called <name>",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed for pseudo random processes excluding torch. (Default: Based on the random seed in the training config)",
    )

    args = parser.parse_args()

    save_dir: Path = args.plots / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    model_chkp: Path = args.model
    model_dir = model_chkp.parent

    config_path = args.config or model_dir / "training_config.json"
    conf = DPSOMTrainingConfig.load(config_path)
    conf.save(save_dir / "training_config.json", overwrite=True)

    # Torch configuration
    data_generator = torch_deterministic(conf.random_seed)
    rng_1 = np.random.RandomState(
        args.seed or conf.random_seed % (2**32)
    )  # limit seed to np maximum
    rng_2 = np.random.RandomState(args.seed or conf.random_seed % (2**32))
    rng_3 = np.random.RandomState(args.seed or conf.random_seed % (2**32))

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
    model = DPSOM.load(args.model, args.device)[0].eval().to(args.device)

    with torch.no_grad():
        display_som(
            save_dir,
            model.vae,
            model.psom.som,
            train_input,
            train_input_static,
            train_labels,
            input,
            input_static,
            labels,
            {col: idx for idx, col in enumerate(test_data.label_columns)},
            rng_1,
        )
        display_vae(
            save_dir,
            model.vae,
            train_input,
            train_input_static,
            train_labels,
            input,
            input_static,
            labels,
            rng_2,
        )
        display_dpsom(
            save_dir,
            model,
            train_input,
            train_input_static,
            train_labels,
            input,
            input_static,
            labels,
            rng_3,
        )


if __name__ == "__main__":
    main()
