from argparse import ArgumentParser
from pathlib import Path

import torch
from torch.utils.data import random_split

from ..training import torch_deterministic, DPSOMTrainingConfig
from ..data import eICUDataset
from ..const import PLOT_DIR, DATA_DIR
from ..models import DPSOM

from .som import display_som
from .vae import display_vae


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
        default=DATA_DIR / "eicu" / "processed" / "data.h5",
        help="Path to the test data.",
    )
    parser.add_argument(
        "--plots",
        type=Path,
        default=PLOT_DIR / "benchmarks" / "dpsom",
        help="Path to the plots directory (Plots will be added to a subdirectory called <name>",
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

    print("Loading Data...")
    # Workaround to get the same train/val data as in training
    data = eICUDataset(args.data)
    train_subset, val_subset = random_split(
        data, lengths=[conf.train_split, 1 - conf.train_split], generator=data_generator
    )
    train_subset = train_subset.indices
    val_subset = val_subset.indices

    train_input = data._timeseries[train_subset].to(args.device)
    train_labels = data._labels[train_subset].to(args.device)

    val_input = data._timeseries[val_subset].to(args.device)
    val_labels = data._labels[val_subset].to(args.device)

    print("Loading Model...")
    model = DPSOM.load(args.model, args.device)[0].eval().to(args.device)

    with torch.no_grad():
        display_som(
            save_dir,
            model.vae,
            model.psom.som,
            train_input,
            train_labels,
            val_input,
            val_labels,
        )
        display_vae(
            save_dir,
            model.vae,
            train_input,
            train_labels,
            val_input,
            val_labels,
        )


if __name__ == "__main__":
    main()
