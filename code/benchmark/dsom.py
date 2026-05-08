from argparse import ArgumentParser
import json
from multiprocessing import Pool
from pathlib import Path

from numpy.random import RandomState
import torch
from torch.utils.data import random_split

from ..training import torch_deterministic, DSOMTrainingConfig
from ..data import eICUDataset
from ..const import PLOT_DIR, DATA_DIR
from ..models import DSOM, Classifier, Regressor

from .som import display_som
from .vae import display_vae
from .prediction import display_classifier_performance, display_regressor_performance


def main():
    """Display Quality/Performance of DSOM using different metrics"""

    parser = ArgumentParser()

    parser.add_argument(
        "name", help="Name of the Model (will be used as base to save plots)"
    )
    parser.add_argument(
        "model", type=Path, help="Path to a model checkpoint or the training directory."
    )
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
        default=PLOT_DIR / "benchmarks" / "dsom",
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
    parser.add_argument(
        "--random-static",
        action="store_true",
        help="Whether to use random values as static data",
    )

    args = parser.parse_args()

    save_dir: Path = args.plots / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    model_path: Path = args.model
    model_chkp = None
    if model_path.is_file():
        model_chkp = [model_path]
        model_dir = model_path.parent
        save_dirs = [save_dir]
    else:
        model_chkp = [model_path / "final.pth", model_path / "ft" / "final.pth"]
        model_dir = model_path
        save_dirs = [save_dir, save_dir / "ft"]

    config_path = args.config or model_dir / "training_config.json"
    conf = DSOMTrainingConfig.load(config_path)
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
    data_generator = torch_deterministic(conf.random_seed)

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

    targets = {
        k: labels[:, :, slice].flatten(0, 1).cpu().numpy()
        for k, slice in label_slices.items()
    }

    # Overwrite Static data with random values
    if args.random_static:
        train_input_static = torch.randn_like(train_input_static).to(args.device)
        input_static = torch.randn_like(input_static).to(args.device)

    for i, (chkp, save_dir) in enumerate(zip(model_chkp, save_dirs)):
        save_dir.mkdir(parents=True, exist_ok=True)

        print(f"Loading Checkpoint {i + 1}...")
        model = DSOM.load(chkp, args.device)[0].eval().to(args.device)

        rng_1 = RandomState(
            args.seed or conf.random_seed % (2**32)
        )  # limit seed to np maximum
        rng_2 = RandomState(args.seed or conf.random_seed % (2**32))
        rng_3 = RandomState(args.seed or conf.random_seed % (2**32))
        rng_4 = RandomState(args.seed or conf.random_seed % (2**32))

        with torch.no_grad():
            display_som(
                save_dir,
                model.vae,
                model.som,
                train_input,
                train_input_static,
                train_labels,
                input,
                input_static,
                labels,
                {col: slice[0] for col, (_, _, slice) in label_config.items()},
                rng_1,
                args.trajectory_step,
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
                input_columns=test_data.timeseries_columns,
            )

            if model.predictor is not None:
                display_classifier_performance(
                    save_dir,
                    model.vae,
                    {
                        k: m
                        for k, m in model.predictor.predictor_items
                        if isinstance(m, Classifier)
                    },
                    input,
                    input_static,
                    targets,
                    rng_3,
                )
                display_regressor_performance(
                    save_dir,
                    model.vae,
                    {
                        k: m
                        for k, m in model.predictor.predictor_items
                        if isinstance(m, Regressor)
                    },
                    input,
                    input_static,
                    labels,
                    targets,
                    rng_4,
                )


def _run_single_batch_job(
    name: str,
    model_dir: Path,
    plots_dir: Path,
    data_dir: Path,
    train_data_dir: Path,
    seed: int | None,
    trajectory_step: int | None,
    random_static: bool,
    device: str,
):
    """Execute a banchmarks on a single DSOM model as part of a batch"""

    print(f"\n{'=' * 50}")
    print(f"Benchmarking model: {name}")
    print(f"{'=' * 50}\n")

    save_dir: Path = plots_dir / name
    save_dir.mkdir(parents=True, exist_ok=True)

    model_chkp = [model_dir / "final.pth", model_dir / "ft" / "final.pth"]
    save_dirs = [save_dir, save_dir / "ft"]

    config_path = model_dir / "training_config.json"
    conf = DSOMTrainingConfig.load(config_path)
    conf.save(save_dir / "training_config.json", overwrite=True)

    label_config_path: Path = model_dir / "label_config.json"
    with open(label_config_path, "r") as f:
        label_config = json.load(f)

    with open(save_dir / "label_config.json", "w") as f:
        json.dump(label_config, f, indent=2)

    # Build slices from label config
    label_slices = {
        name: slice(*slices) for name, (_, _, slices) in label_config.items()
    }

    # Torch configuration
    data_generator = torch_deterministic(conf.random_seed)

    print("Loading Data...")
    # Workaround to get the same train/val data as in training
    data = eICUDataset(train_data_dir)
    train_subset, val_subset = random_split(
        data, lengths=[conf.train_split, 1 - conf.train_split], generator=data_generator
    )
    train_subset = train_subset.indices
    val_subset = val_subset.indices

    train_input = data._timeseries[train_subset].to(device)
    train_input_static = data._static[train_subset].to(device)
    train_labels = data._labels[train_subset].to(device)

    test_data = eICUDataset(data_dir)
    input = test_data._timeseries.to(device)
    input_static = test_data._static.to(device)
    labels = test_data._labels.to(device)

    targets = {
        k: labels[:, :, slice].flatten(0, 1).cpu().numpy()
        for k, slice in label_slices.items()
    }

    # Overwrite Static data with random values
    if random_static:
        train_input_static = torch.randn_like(train_input_static).to(device)
        input_static = torch.randn_like(input_static).to(device)

    for i, (chkp, save_dir) in enumerate(zip(model_chkp, save_dirs)):
        save_dir.mkdir(parents=True, exist_ok=True)

        print(f"Loading Checkpoint {i + 1}...")
        model = DSOM.load(chkp, device)[0].eval().to(device)

        rng_1 = RandomState(
            seed or conf.random_seed % (2**32)
        )  # limit seed to np maximum
        rng_2 = RandomState(seed or conf.random_seed % (2**32))
        rng_3 = RandomState(seed or conf.random_seed % (2**32))
        rng_4 = RandomState(seed or conf.random_seed % (2**32))

        with torch.no_grad():
            display_som(
                save_dir,
                model.vae,
                model.som,
                train_input,
                train_input_static,
                train_labels,
                input,
                input_static,
                labels,
                {col: slice[0] for col, (_, __, slice) in label_config.items()},
                rng_1,
                trajectory_step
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
                input_columns=test_data.timeseries_columns,
            )

            if model.predictor is not None:
                display_classifier_performance(
                    save_dir,
                    model.vae,
                    {
                        k: m
                        for k, m in model.predictor.predictor_items
                        if isinstance(m, Classifier)
                    },
                    input,
                    input_static,
                    targets,
                    rng_3,
                )
                display_regressor_performance(
                    save_dir,
                    model.vae,
                    {
                        k: m
                        for k, m in model.predictor.predictor_items
                        if isinstance(m, Regressor)
                    },
                    input,
                    input_static,
                    labels,
                    targets,
                    rng_4,
                )


def batch():
    """Benchmark multiple DSOM models"""

    parser = ArgumentParser()

    parser.add_argument(
        "name", help="Name of the Batch (will be used as base to save plots)"
    )
    parser.add_argument(
        "models",
        type=Path,
        help="Path to a directory containing the training directory of multiple DSOM training runs",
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
        default=PLOT_DIR / "benchmarks" / "dsom",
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
    parser.add_argument(
        "--random-static",
        action="store_true",
        help="Whether to use random values as static data",
    )

    parser.add_argument("--jobs", type=int, default=1, help="Number of parallel jobs")

    args = parser.parse_args()

    base_dir: Path = args.models
    models = [p.name for p in base_dir.iterdir() if p.is_dir()]

    print(f"Starting batch benchmarks with {len(models)} runs")
    print(f"Parallel jobs: {args.jobs}\n")

    torch.multiprocessing.set_start_method("spawn")
    with Pool(processes=args.jobs) as pool:
        pool.starmap(
            _run_single_batch_job,
            [
                (
                    f"{args.name}/{name}",
                    base_dir / name,
                    args.plots,
                    args.data,
                    args.train_data,
                    args.seed,
                    args.trajectory_step,
                    args.random_static,
                    args.device,
                )
                for name in models
            ],
        )


if __name__ == "__main__":
    main()
