import sys
import json
import math
from argparse import ArgumentParser
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from random import randint
from typing import Literal

import torch
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import optuna
from optuna import Trial

from ..data import eICURatschlabDataset
from .util import (
    TrainingConfig,
    grad_norm,
    has_invalid_values,
    print_invalid_values,
    torch_deterministic,
    print_losses,
)
from ..models import ProbVAE, FCNNEncoderDecoder
from ..const import MODEL_DIR, LOG_DIR, DATA_DIR


@dataclass
class VaeTrainingConfig(TrainingConfig):
    latent_dim: int
    layer_dims: list[int]

    learning_rate: float
    decay_factor: float
    decay_steps: int

    kl_weight: float
    kl_weight_max: float
    kl_anneal_time: int
    kl_anneal_warmup: int
    dropout: float

    max_gradient: float | None = None
    norm: Literal["batch", "layer"] | None = None


class LinearKLScheduler:
    """Linear Scheduler for kl_weight with warmup time and saturation"""

    _epochs = 0

    def __init__(self, m: float, warmup: int = 0, max: float = 1.0):
        """
        Args:
            m (float): Slope of the function
            warmup (int): Warmup time in steps
            max (int): Maximum kl_weight
        """

        self.warmup = warmup
        self.max = max
        self.m = m

    def step(self, kl_weight: float) -> float:
        """Perform one step"""

        self._epochs += 1

        if self._epochs < self.warmup:
            return kl_weight

        return min(kl_weight + self.m, self.max)


def train_vae(
    conf: VaeTrainingConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    writer: SummaryWriter,
    model_dir: Path,
    device: str = "cpu",
    debug: bool = False,
    tuner: Trial | None = None,
) -> tuple[tuple[int, float], tuple[int, float]]:
    data_shape = train_loader.dataset[0][0].shape

    model = ProbVAE(
        FCNNEncoderDecoder(
            input_length=data_shape[0],
            input_channels=data_shape[1],
            latent_dim=conf.latent_dim,
            layer_dims=conf.layer_dims,
            dropout=conf.dropout,
            norm=conf.norm,
        ),
        kl_weight=conf.kl_weight,
        device=device,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=conf.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=conf.decay_steps,
        gamma=conf.decay_factor,
    )
    kl_scheduler = LinearKLScheduler(
        m=1 / conf.kl_anneal_time, warmup=conf.kl_anneal_warmup, max=conf.kl_weight_max
    )

    best_train_loss: tuple[int, float] = (0, math.inf)
    best_val_loss: tuple[int, float] = (0, math.inf)

    loss_titles = ["Total Loss", "Reconstruction Loss", "KL Loss"]
    for epoch in range(1, conf.epochs + 1):
        ## Training phase
        model.train()
        loss_sums = [0.0 for _ in loss_titles]
        grad_norm_sum = 0.0

        pbar = tqdm(train_loader, desc=f"Training Epoch {epoch}/{conf.epochs}")

        for i, (batch, _) in enumerate(pbar):
            x = batch.to(device)

            x_hat_mean, x_hat_log_var, z_mean, z_log_var, z = model(x)

            writer.add_scalar(
                "Values/X Std",
                torch.exp(0.5 * x_hat_log_var).mean(),
                ((epoch - 1) * len(train_loader)) + i,
            )
            writer.add_scalar(
                "Values/Z Std",
                torch.exp(0.5 * z_log_var).mean(),
                (epoch - 1) * len(train_loader) + i,
            )

            if (
                has_invalid_values(x, x_hat_mean, x_hat_log_var, z, z_mean, z_log_var)
                or debug
            ):
                print_invalid_values(
                    x=x, x_hat_mean=x_hat_mean, x_hat_log_var=x_hat_log_var
                )
                print_invalid_values(z=z, z_mean=z_mean, z_log_var=z_log_var)

            losses = model.loss(x, x_hat_mean, x_hat_log_var, z_mean, z_log_var)
            loss = losses[0]  # Total Loss

            if debug:
                print_losses(loss_titles, losses)

            if loss.isinf().any() or loss.isnan().any():
                print("WARNING: skipping batch because of Inf/NaN loss")
                continue

            optimizer.zero_grad()
            loss.backward()

            if conf.max_gradient:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=conf.max_gradient
                )

            if debug:
                print(f"Gradient: {grad_norm(model)}")

            optimizer.step()

            loss_sums = [
                sum + new_loss.item() for sum, new_loss in zip(loss_sums, losses)
            ]
            grad_norm_sum += grad_norm(model)

        scheduler.step()
        model.kl_weight = kl_scheduler.step(model.kl_weight)

        batch_cnt = len(train_loader)
        for name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(f"Train/{name}", loss_sum / batch_cnt, epoch)

        writer.add_scalar("Train/KL Weight", model.kl_weight, epoch)
        writer.add_scalar("Train/Grad", grad_norm_sum / batch_cnt, epoch)

        avg_train_loss = loss_sums[0] / batch_cnt

        if avg_train_loss <= best_train_loss[1]:
            best_train_loss = (epoch, avg_train_loss)

        print(f"Train Loss: {avg_train_loss:.4f}")

        ## Validation phase
        model.eval()
        loss_sums = [0.0 for _ in loss_titles]

        with torch.no_grad():
            for i, (batch, _) in enumerate(val_loader):
                x = batch.to(device)
                x_hat_mean, x_hat_log_var, z_mean, z_log_var, z = model(x)

                if debug:
                    print_invalid_values(
                        x=x, x_hat_mean=x_hat_mean, x_hat_log_var=x_hat_log_var
                    )
                    print_invalid_values(z=z, z_mean=z_mean, z_log_var=z_log_var)

                losses = model.loss(x, x_hat_mean, x_hat_log_var, z_mean, z_log_var)
                loss = losses[0]  # Total Loss

                if debug:
                    print_losses(loss_titles, losses)

                loss_sums = [
                    sum + new_loss.item() for sum, new_loss in zip(loss_sums, losses)
                ]

        batch_cnt = len(train_loader)
        for name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(f"Val/{name}", loss_sum / batch_cnt, epoch)

        avg_val_loss = loss_sums[0] / batch_cnt

        if avg_val_loss <= best_val_loss[1]:
            best_val_loss = (epoch, avg_val_loss)

        print(f"Val Loss: {avg_val_loss:.4f}")

        # Save model checkpoint
        if epoch % 10 == 0:
            model.save(
                model_dir / f"epoch_{epoch}.pth",
                training_state={
                    "epoch": epoch,
                    "kl_weight": model.kl_weight,
                    "lr": scheduler.get_last_lr()[0],
                },
            )

        if tuner:
            tuner.report(avg_val_loss, epoch)

            if tuner.should_prune():
                raise optuna.exceptions.TrialPruned()

    model.save(
        model_dir / "final.pth",
    )

    print(f"Best Train Loss: {best_train_loss[1]:.4f} (Epoch: {best_train_loss[0]})")
    print(f"Best Val Loss: {best_val_loss[1]:.4f} (Epoch: {best_val_loss[0]})")

    return best_train_loss, best_val_loss


def main():
    parser = ArgumentParser(description="Train VAE on eICU data")

    parser.add_argument("name", help="Name of the Model (for checkpoint saving)")

    parser.add_argument(
        "--data",
        type=str,
        default=DATA_DIR / "eicu" / "ratschlab" / "eICU_data.h5",
        help="Path to the preprocessed eICU data",
    )
    parser.add_argument("--model-dir", type=str, default=MODEL_DIR / "vae")
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default=torch.accelerator.current_accelerator(),
        help="Device to use for model training (usually cpu or cuda)",
    )
    parser.add_argument(
        "--from-config",
        type=Path,
        default=None,
        help="Load training configuration from JSON file. All training options provided to as command line argument will be ignored",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=randint(0, sys.maxsize * 2 + 1),
        help="Seed for pseudo random processes. (Default: Random)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debugging (Verbose logging, Autograd anomaly detection)",
    )

    parser.add_argument(
        "--train-split",
        type=float,
        default=0.85,
        help="Percent (0 to 1) of data to use for Training (The remainder is used for validation, Default: 0.85)",
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of epochs for joint training"
    )
    parser.add_argument(
        "--batch-size", type=int, default=300, help="Batch size for training"
    )
    parser.add_argument(
        "--max-gradient", type=float, help="Max gradient value for gradient clipping"
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.5,
        help="Dropout factor for the feed-forward layers of the VAE",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="The learning rate for the optimization",
    )
    parser.add_argument(
        "--decay-factor",
        type=float,
        default=0.99,
        help="The decay factor of the learning rate",
    )
    parser.add_argument(
        "--decay-steps",
        type=int,
        default=4,
        help="The number of steps (epochs) after which the decay factor is applied",
    )

    parser.add_argument(
        "--kl-weight",
        type=float,
        default=1e-7,
        help="Initial weight of the regularization part in the ELBO loss",
    )
    parser.add_argument(
        "--kl-weight-max",
        type=float,
        default=1.0,
        help="Maximum weight of the regularization part in the ELBO loss",
    )
    parser.add_argument(
        "--kl-anneal-time",
        type=int,
        default=200,
        help="How many epochs it should take for the KL weight to increase by one",
    )
    parser.add_argument(
        "--kl-anneal-warmup",
        type=int,
        default=10,
        help="Number of epochs before the KL weight is increased the first time",
    )

    parser.add_argument(
        "--latent-dim", type=int, default=100, help="Dimensions of the latent space"
    )
    parser.add_argument(
        "--layer-dims",
        type=int,
        nargs="+",
        default=[2000, 500, 500],
        help="Dimensions of the hidden layers in the VAE",
    )
    parser.add_argument(
        "--norm",
        type=str,
        choices=["batch", "layer"],
        help="Adds layer- or batchnorm to encoder",
    )

    args = parser.parse_args()

    model_dir: Path = Path(args.model_dir) / args.name
    log_dir: Path = LOG_DIR / "vae" / args.name

    # Create directories if they don't exist
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if args.train_split > 1 or args.train_split < 0:
        raise ValueError("--train-split needs to be between 0 and 1")

    if args.from_config:
        conf = VaeTrainingConfig.load(args.from_config)
    else:
        conf = VaeTrainingConfig(
            max_gradient=args.max_gradient,
            norm=args.norm,
            random_seed=args.seed,
            train_split=args.train_split,
            epochs=args.epochs,
            batch_size=args.batch_size,
            latent_dim=args.latent_dim,
            layer_dims=args.layer_dims,
            learning_rate=args.learning_rate,
            decay_factor=args.decay_factor,
            decay_steps=args.decay_steps,
            kl_weight=args.kl_weight,
            kl_weight_max=args.kl_weight_max,
            kl_anneal_time=args.kl_anneal_time,
            kl_anneal_warmup=args.kl_anneal_warmup,
            dropout=args.dropout,
        )

    conf.save(model_dir / "training_config.json", overwrite=True)

    print("Training Configuration:")
    print("-" * 30)
    print(conf.display())
    print("-" * 30 + "\n")

    ## Torch Config
    data_generator = torch_deterministic(conf.random_seed)

    if args.debug:
        torch.autograd.set_detect_anomaly(True)

    ## Load and preprocess data
    print("Loading Data...")

    data = eICURatschlabDataset(args.data)
    train_subset, val_subset = random_split(
        data, lengths=[conf.train_split, 1 - conf.train_split], generator=data_generator
    )

    train_loader = DataLoader(train_subset, shuffle=True, batch_size=conf.batch_size)
    val_loader = DataLoader(val_subset, shuffle=True, batch_size=conf.batch_size)

    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir)

    print(f"Starting Training on device: {args.device}")
    train_vae(
        conf,
        train_loader,
        val_loader,
        writer,
        model_dir=model_dir,
        device=args.device,
        debug=args.debug,
    )


def tune():
    parser = ArgumentParser(description="Tune Hyperparameters with RayTune")

    parser.add_argument("name", help="Name of the Model (for checkpoint saving)")

    parser.add_argument(
        "--data",
        type=str,
        default=DATA_DIR / "eicu" / "ratschlab" / "eICU_data.h5",
        help="Path to the preprocessed eICU data",
    )
    parser.add_argument("--model-dir", type=str, default=MODEL_DIR / "tune" / "vae")
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default=torch.accelerator.current_accelerator(),
        help="Device to use for model training (usually cpu or cuda)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=randint(0, sys.maxsize * 2 + 1),
        help="Seed for pseudo random processes. (Default: Random)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debugging (Verbose logging, Autograd anomaly detection)",
    )
    parser.add_argument("--trials", type=int, default=10, help="Number of trials")
    parser.add_argument("--jobs", type=int, default=1, help="Number of parallel runs")

    parser.add_argument(
        "--train-split",
        type=float,
        default=0.85,
        help="Percent (0 to 1) of data to use for Training (The remainder is used for validation, Default: 0.85)",
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of epochs for joint training"
    )
    parser.add_argument(
        "--batch-size", type=int, default=300, help="Batch size for training"
    )

    args = parser.parse_args()

    model_dir: Path = Path(args.model_dir) / args.name
    log_dir: Path = LOG_DIR / "tune" / "vae" / args.name

    if args.train_split > 1 or args.train_split < 0:
        raise ValueError("--train-split needs to be between 0 and 1")

    ## Torch Config
    torch_deterministic(args.seed)

    if args.debug:
        torch.autograd.set_detect_anomaly(True)

    ## Load and preprocess data
    print("Loading Data...")

    data = eICURatschlabDataset(args.data)
    train_subset, val_subset = random_split(
        data, lengths=[args.train_split, 1 - args.train_split]
    )

    train_loader = DataLoader(train_subset, shuffle=True, batch_size=args.batch_size)
    val_loader = DataLoader(val_subset, shuffle=True, batch_size=args.batch_size)

    # Setup Parameter Tuning
    def tuner(trial: Trial, model_dir: Path, log_dir: Path):
        conf = VaeTrainingConfig(
            max_gradient=trial.suggest_float("max_gradient", 0.5, 1.5),
            latent_dim=trial.suggest_categorical("latent_dim", [30, 50, 100]),
            layer_dims=[2000, 500, 500],
            learning_rate=trial.suggest_float("learning_rate", 1e-4, 1e-3),
            decay_factor=trial.suggest_float("decay_factor", 0.9, 0.999),
            decay_steps=trial.suggest_int("decay_steps", 1, 10),
            kl_weight=trial.suggest_float("kl_weight", 1e-7, 1e-2, log=True),
            kl_weight_max=trial.suggest_float("kl_weight_max", 0.5, 1.0),
            kl_anneal_time=trial.suggest_int("kl_anneal_time", 50, 300),
            kl_anneal_warmup=trial.suggest_categorical("kl_anneal_warmup", [5, 10, 20]),
            dropout=0.3,  # trial.suggest_float("dropout", 0.2, 0.7),
            batch_size=300,  # trial.suggest_categorical("batch_size", [100, 300, 400]),
            epochs=args.epochs,
            train_split=args.train_split,
            random_seed=args.seed,
        )

        id = trial.number
        model_dir = model_dir / f"trial_{id}"
        log_dir = log_dir / f"trial_{id}"

        # Create directories if they don't exist
        log_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)

        # Initialize Tensor Board Writer
        writer = SummaryWriter(log_dir)

        _, val_loss = train_vae(
            conf,
            train_loader,
            val_loader,
            writer,
            model_dir=model_dir,
            device=args.device,
            debug=False,
        )

        return val_loss[1]

    study = optuna.create_study(study_name=args.name)

    try:
        study.optimize(
            partial(tuner, model_dir=model_dir, log_dir=log_dir),
            n_trials=args.trials,
            n_jobs=args.jobs,
        )
    except KeyboardInterrupt:
        pass

    # Save all configs
    all_trials = {
        trial.number: {"loss": trial.values, "parameters": trial.params}
        for trial in sorted(study.trials, key=lambda t: t.value or 0.0)
    }

    with open(model_dir / "trials.json", mode="w") as f:
        json.dump(all_trials, f, indent=2)

    # Print best config
    trial = study.best_trial
    params = study.best_params
    max_key_length = max(len(k) for k in params)
    lines = [f"{k.ljust(max_key_length)}: {v}" for k, v in params.items()]

    print(f"Best Trial: {trial.number}")
    print("\n".join(lines))
