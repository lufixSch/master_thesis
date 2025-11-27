from argparse import ArgumentParser
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt

from ..training import torch_deterministic, PredictionTrainingConfig
from ..data import eICUDataset
from ..const import PLOT_DIR, DATA_DIR
from ..models import MultiVariablePredictor, ProbVAE
from ..plot import savefig

from .util import savemetrics
from .clustering import (
    som_ari,
    som_nmi,
    som_ami,
    som_purity,
)


def display_prediction_performance(
    name: str,
    title: str,
    predictions: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    save_dir: Path,
):
    """Display prediction performance metrics for each variable"""

    # Convert to numpy arrays
    pred_np = {k: v.cpu().numpy() for k, v in predictions.items()}
    target_np = {k: v.cpu().numpy() for k, v in targets.items()}

    # Calculate metrics for each variable
    metrics = {}

    for var_name in predictions.keys():
        pred = pred_np[var_name]
        target = target_np[var_name]

        # Handle different variable types
        if (
            var_name.endswith("_6")
            or var_name.endswith("_12")
            or var_name.endswith("_24")
        ):
            # For time-lagged variables, we need to handle the time dimension
            # Flatten across time dimension
            pred_flat = pred.flatten()
            target_flat = target.flatten()
        else:
            # For regular variables, use the full tensor
            pred_flat = pred
            target_flat = target

        # For classification variables
        if var_name in [
            "mortality",
            "mortality_6",
            "mortality_12",
            "mortality_24",
            "discharge",
            "discharge_6",
            "discharge_12",
            "discharge_24",
        ]:
            # Calculate accuracy
            accuracy = (pred_flat == target_flat).mean()

            # Calculate ARI, NMI, AMI, Purity
            ari = som_ari(pred_flat, target_flat, (1, 1))
            nmi = som_nmi(pred_flat, target_flat, (1, 1))
            ami = som_ami(pred_flat, target_flat, (1, 1))
            purity = som_purity(pred_flat, target_flat, (1, 1))

            metrics[var_name] = {
                "accuracy": accuracy,
                "ari": ari,
                "nmi": nmi,
                "ami": ami,
                "purity": purity,
            }

            print(
                f"{var_name:15}| Accuracy: {accuracy:.4f}, ARI: {ari:.4f}, NMI: {nmi:.4f}, AMI: {ami:.4f}, Purity: {purity:.4f}"
            )

        # For regression variables
        elif var_name in ["apache", "apache_6", "apache_12", "apache_24"]:
            # Calculate MSE
            mse = np.mean((pred_flat - target_flat) ** 2)

            # Calculate R-squared
            ss_res = np.sum((target_flat - pred_flat) ** 2)
            ss_tot = np.sum((target_flat - np.mean(target_flat)) ** 2)
            r2 = 1 - (ss_res / ss_tot)

            metrics[var_name] = {"mse": mse, "r2": r2}

            print(f"{var_name:15}| MSE: {mse:.4f}, R²: {r2:.4f}")

    # Save metrics
    savemetrics(save_dir / "prediction_performance.json", metrics)

    return metrics


def main():
    """Display Quality/Performance of prediction models using different metrics"""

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
        "--label-config",
        type=Path,
        help="Path to the label configuration file (Will search in the model directory or create new by default)",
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
        default=PLOT_DIR / "benchmarks" / "prediction",
        help="Path to the plots directory (Plots will be added to a subdirectory called <name>",
    )

    args = parser.parse_args()

    save_dir: Path = args.plots / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    model_chkp: Path = args.model
    model_dir = model_chkp.parent

    config_path = args.config or model_dir / "training_config.json"
    conf = PredictionTrainingConfig.load(config_path)
    conf.save(save_dir / "training_config.json", overwrite=True)

    label_config_path: Path = args.label_config or model_dir / "label_config.json"
    with open(label_config_path, "r") as f:
        label_config = json.load(f)

    with open(save_dir / "label_config.json", "w") as f:
        json.dump(label_config, f, indent=2)

    # Build slices from label config
    label_slices = {
        name: slice(*slices) for name, (_, _, slices) in label_config.items()
    }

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

    val_input = data._timeseries[val_subset].to(args.device)
    val_input_static = data._static[val_subset].to(args.device)
    val_labels = data._labels[val_subset].to(args.device)

    print("Loading Model...")
    model = (
        MultiVariablePredictor.load(
            args.model,
            args.device,
        )[0]
        .eval()
        .to(args.device)
    )

    # Get predictions
    with torch.no_grad():
        predictions = model.predict(val_input, val_input_static)

        # Split target Tensor into dictionary
        targets = {
            k: val_labels[:, :, slice].to(args.device)
            for k, slice in label_slices.items()
        }

        # Display performance metrics
        metrics = display_prediction_performance(
            name=args.name,
            title="Prediction Performance",
            predictions=predictions,
            targets=targets,
            save_dir=save_dir,
        )

        # Save metrics
        savemetrics(save_dir / "prediction_performance.json", metrics)


if __name__ == "__main__":
    main()
