"""
Training script for DPSOM model
"""

import math
from pathlib import Path
from argparse import ArgumentParser
from random import randint
import sys
from optuna import Trial
from tqdm import tqdm
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter

from .util import (
    grad_norm,
    print_invalid_values,
    print_losses,
    torch_deterministic,
    TrainingConfig,
)
from .vae import LinearKLScheduler
from ..models import RatschlabDPSOM, ProbVAE
from ..data import eICURatschlabDataset
from ..const import DATA_DIR, MODEL_DIR, LOG_DIR


@dataclass
class RatschlabDPSOMTrainingConfig(TrainingConfig):
    latent_dim: int
    som_dim: int

    vae_epochs: int
    som_epochs: int

    learning_rate: float
    decay_factor: float
    decay_steps: int

    som_learning_rate: float
    som_decay_factor: float
    som_decay_steps: int

    alpha: float
    beta: float
    gamma: float
    theta: float
    kl_weight: float
    kl_weight_max: float
    kl_anneal_time: int
    kl_anneal_warmup: int

    dropout: float
    max_gradient: float | None = None


def run_eval(
    name: str,
    epoch: int,
    model: RatschlabDPSOM,
    val_loader: DataLoader,
    batch_size: int,
    device: str,
    writer: SummaryWriter,
) -> float:
    """Evaluate model with validation data"""

    # Validation phase
    model.eval()

    loss_titles = [
        "Total Loss",
        "Reconstruction Loss",
        "KL Loss",
        "Commitment Loss",
        "Soft SOM Loss",
    ]
    loss_sums = [0.0 for _ in loss_titles]

    with torch.no_grad():
        # Compute target distribution
        # TODO: Calculate before training epoch and pass as argument
        q_all = torch.Tensor().to(device)
        for batch, _ in val_loader:
            x = batch.to(device)
            _, _, _, _, z = model(x)
            q_all = torch.concat([q_all, model.embedding_soft_assignment(z)])

        target_p = model.target_distribution(q_all)

        # Evaluate Model
        for i, (batch, _) in enumerate(val_loader):
            x = batch.to(device)
            x_hat_mean, x_hat_std, z_mean, z_log_var, z = model(x)
            losses = model.dpsom_loss(
                x,
                x_hat_mean,
                x_hat_std,
                z_mean,
                z_log_var,
                z,
                target_p[i * batch_size : (i + 1) * batch_size],
            )

            loss_sums = [
                sum + new_loss.item() for sum, new_loss in zip(loss_sums, losses)
            ]

    batch_cnt = len(val_loader)
    for loss_name, loss_sum in zip(loss_titles, loss_sums):
        writer.add_scalar(f"{name}/{loss_name}", loss_sum / batch_cnt, epoch)

    avg_val_loss = loss_sums[0] / batch_cnt

    return avg_val_loss


def pretrain_vae(
    conf: RatschlabDPSOMTrainingConfig,
    model: RatschlabDPSOM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    writer: SummaryWriter,
    model_dir: Path,
    device: str = "cpu",
    debug: bool = False,
    tuner: Trial | None = None,
) -> tuple[tuple[int, float], tuple[int, float]]:
    """Pretrain VAE with ELBO loss"""

    # Initial Evaluation
    run_eval("Pretrain (Val)", 0, model, val_loader, conf.batch_size, device, writer)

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

    epochs = conf.vae_epochs
    for epoch in range(1, epochs + 1):
        model.train()

        loss_sums = [0.0 for _ in loss_titles]
        grad_norm_sum = 0.0

        pbar = tqdm(train_loader, desc=f"Pretrain Epoch {epoch}/{epochs}")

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

            if debug:
                print_invalid_values(
                    x=x, x_hat_mean=x_hat_mean, x_hat_log_var=x_hat_log_var
                )
                print_invalid_values(z=z, z_mean=z_mean, z_log_var=z_log_var)

            losses = model.vae_loss(x, x_hat_mean, x_hat_log_var, z_mean, z_log_var)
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

            pbar.set_postfix(loss=loss.item())

        scheduler.step()
        model.kl_weight = kl_scheduler.step(model.kl_weight)

        batch_cnt = len(train_loader)
        for name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(f"Pretrain/{name}", loss_sum / batch_cnt, epoch)

        writer.add_scalar("Pretrain/KL Weight", model.kl_weight, epoch)
        writer.add_scalar("Pretrain/Grad", grad_norm_sum / batch_cnt, epoch)

        avg_train_loss = loss_sums[0] / batch_cnt
        if avg_train_loss <= best_train_loss[1]:
            best_train_loss = (epoch, avg_train_loss)

        print(f"Train Loss: {avg_train_loss:.4f}")

        # Validation phase
        avg_val_loss = run_eval(
            "Pretrain (Val)", epoch, model, val_loader, conf.batch_size, device, writer
        )
        if avg_val_loss <= best_val_loss[1]:
            best_val_loss = (epoch, avg_val_loss)

        print(f"Val Loss: {avg_val_loss:.4f}")
        print("-" * 50)

    model.save(model_dir / "vae_pretrained.pth")

    print(f"Best Train Loss: {best_train_loss[1]:.4f} (Epoch: {best_train_loss[0]})")
    print(f"Best Val Loss: {best_val_loss[1]:.4f} (Epoch: {best_val_loss[0]})")

    return best_train_loss, best_val_loss


def initialize_som(
    conf: RatschlabDPSOMTrainingConfig,
    model: RatschlabDPSOM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    writer: SummaryWriter,
    model_dir: Path,
    device: str = "cpu",
    debug: bool = False,
    tuner: Trial | None = None,
) -> tuple[tuple[int, float], tuple[int, float]]:
    """Initialize SOM with standard clustering loss"""

    # Initial Evaluation
    run_eval("SOM Init (Val)", 0, model, val_loader, conf.batch_size, device, writer)

    optimizer = torch.optim.Adam(model.parameters(), lr=conf.som_learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=conf.decay_steps,
        gamma=conf.decay_factor,
    )

    best_train_loss: tuple[int, float] = (0, math.inf)
    best_val_loss: tuple[int, float] = (0, math.inf)

    loss_titles = ["Total Loss", "Commitment Loss", "SOM Loss"]

    epochs = conf.som_epochs
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sums = [0.0 for _ in loss_titles]

        pbar = tqdm(train_loader, desc=f"SOM Init Epoch {epoch}/{epochs}")

        for batch, _ in pbar:
            x = batch.to(device)
            mean, log_var = model.encode(x)
            losses = model.som_loss_orig(
                mean, log_var
            )  # Use original implementation as faster implementation produces different results
            loss = losses[0]  # Total Loss

            if debug:
                print_losses(loss_titles, losses)

            if loss.isinf().any() or loss.isnan().any():
                print("WARNING: skipping batch because of Inf/NaN loss")
                continue

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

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

            pbar.set_postfix(loss=loss.item())

        scheduler.step()
        batch_cnt = len(train_loader)
        for name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(f"SOM Init/{name}", loss_sum / batch_cnt, epoch)

        avg_train_loss = loss_sums[0] / batch_cnt
        if avg_train_loss <= best_train_loss[1]:
            best_train_loss = (epoch, avg_train_loss)

        print(f"Train Loss: {avg_train_loss:.4f}")

        # Validation phase
        avg_val_loss = run_eval(
            "SOM Init (Val)", epoch, model, val_loader, conf.batch_size, device, writer
        )
        if avg_val_loss <= best_val_loss[1]:
            best_val_loss = (epoch, avg_val_loss)

        print(f"Val Loss: {avg_val_loss:.4f}")
        print("-" * 50)

    model.save(
        model_dir / "som_pretrained.pth",
    )

    print(f"Best Train Loss: {best_train_loss[1]:.4f} (Epoch: {best_train_loss[0]})")
    print(f"Best Val Loss: {best_val_loss[1]:.4f} (Epoch: {best_val_loss[0]})")

    return best_train_loss, best_val_loss


def train_ratschlab_dpsom(
    conf: RatschlabDPSOMTrainingConfig,
    model: RatschlabDPSOM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    writer: SummaryWriter,
    model_dir: Path,
    skip_vae: bool,
    skip_som: bool,
    device: str = "cpu",
    debug: bool = False,
    tuner: Trial | None = None,
):
    """
    Train the DPSOM model with tree-phase training:
    1. Pretrain VAE without clustering loss
    2. Initialize SOM using standard SOM loss
    3. Joint training with full DPSOM loss
    """

    # Phase 1: Pretrain VAE without clustering loss
    if not skip_vae:
        print("Phase 1: Pretraining VAE without clustering loss")
        pretrain_vae(
            conf,
            model,
            train_loader,
            val_loader,
            writer,
            model_dir,
            device,
            debug,
        )
    else:
        print("Skipping Phase 1")

    # Phase 2: Initialize SOM using standard SOM loss
    if not skip_som:
        print("Phase 2: Initializing SOM using standard SOM loss")
        initialize_som(
            conf,
            model,
            train_loader,
            val_loader,
            writer,
            model_dir,
            device,
            debug,
        )
    else:
        print("Skipping Phase 2")

    # Phase 3: Joint training with full DPSOM loss
    if conf.epochs <= 0:
        print("Skipping Phase 3")
        return

    print("Phase 3: Joint training with full DPSOM loss")

    # Initial Evaluation
    run_eval("Val", 0, model, val_loader, conf.batch_size, device, writer)

    optimizer = torch.optim.Adam(model.parameters(), lr=conf.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=conf.decay_steps,
        gamma=conf.decay_factor,
    )

    model.kl_weight = model.vae._initial_kl_weight  # Reset KL weight
    kl_scheduler = LinearKLScheduler(
        m=1 / conf.kl_anneal_time, warmup=conf.kl_anneal_warmup, max=conf.kl_weight_max
    )

    best_train_loss: tuple[int, float] = (0, math.inf)
    best_val_loss: tuple[int, float] = (0, math.inf)

    loss_titles = [
        "Total Loss",
        "Reconstruction Loss",
        "KL Loss",
        "Commitment Loss",
        "Soft SOM Loss",
    ]

    epochs = conf.epochs
    for epoch in range(1, epochs + 1):
        model.train()

        loss_sums = [0.0 for _ in loss_titles]

        # Compute target distribution
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Target Distribution]")

        with torch.no_grad():
            q_all = []

            for batch, _ in pbar:
                x = batch.to(device)
                _, _, _, _, z = model(x)
                q_all.append(model.embedding_soft_assignment(z))

            target_p = model.target_distribution(torch.concat(q_all))

        # Train Model
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]")
        for i, (batch, _) in enumerate(pbar):
            x = batch.to(device)
            x_hat_mean, x_hat_log_var, z_mean, z_log_var, z = model(x)

            writer.add_scalar(
                "Values/X Std",
                torch.exp(0.5 * x_hat_log_var).mean(),
                ((conf.vae_epochs + epoch - 1) * len(train_loader)) + i,
            )
            writer.add_scalar(
                "Values/Z Std",
                torch.exp(0.5 * z_log_var).mean(),
                (conf.vae_epochs + epoch - 1) * len(train_loader) + i,
            )

            if debug:
                print_invalid_values(
                    x=x, x_hat_mean=x_hat_mean, x_hat_log_var=x_hat_log_var
                )
                print_invalid_values(z=z, z_mean=z_mean, z_log_var=z_log_var)

            losses = model.dpsom_loss(
                x,
                x_hat_mean,
                x_hat_log_var,
                z_mean,
                z_log_var,
                z,
                target_p[i * conf.batch_size : (i + 1) * conf.batch_size],
            )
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

            pbar.set_postfix(loss=loss.item())

        scheduler.step()
        model.kl_weight = kl_scheduler.step(model.kl_weight)

        batch_cnt = len(train_loader)
        for name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(f"Train/{name}", loss_sum / batch_cnt, epoch)

        avg_train_loss = loss_sums[0] / batch_cnt
        if avg_train_loss <= best_train_loss[1]:
            best_train_loss = (epoch, avg_train_loss)

        print(f"Train Loss: {avg_train_loss:.4f}")

        # Validation phase
        avg_val_loss = run_eval(
            "Val", epoch, model, val_loader, conf.batch_size, device, writer
        )
        if avg_val_loss <= best_val_loss[1]:
            best_val_loss = (epoch, avg_val_loss)

        print(f"Val Loss: {avg_val_loss:.4f}")
        print("-" * 50)

        # Save model checkpoint
        model.save(
            model_dir / f"dpsom_epoch_{epoch}.pth",
        )

    print(f"Best Train Loss: {best_train_loss[1]:.4f} (Epoch: {best_train_loss[0]})")
    print(f"Best Val Loss: {best_val_loss[1]:.4f} (Epoch: {best_val_loss[0]})")

    return best_train_loss, best_val_loss


def main():
    parser = ArgumentParser(description="Train DPSOM as in the original paper")

    parser.add_argument("name", help="Name of the Model (for checkpoint saving)")

    parser.add_argument(
        "--data",
        type=str,
        default=DATA_DIR / "eicu" / "ratschlab" / "eICU_data.h5",
        help="Path to the preprocessed eICU data",
    )
    parser.add_argument("--model-dir", type=str, default=MODEL_DIR / "ratschlab_dpsom")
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
        "--from-vae",
        type=Path,
        default=None,
        help="Load VAE checkpoint and initialize DPSOM with it. Will skip VAE pretraining and ignore all configurations already specified with the VAE",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=randint(0, sys.maxsize * 2 + 1),
        help="Seed for pseudo random processes. (Default: Random)",
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.85,
        help="Percent (0 to 1) of data to use for Training (The remainder is used for validation, Default: 0.85)",
    )
    parser.add_argument(
        "-c",
        "--checkpoint",
        type=str,
        help="Checkpoint from which to initialize the model",
    )

    parser.add_argument("--skip-vae", action="store_true", help="Skip VAE pretraining")
    parser.add_argument(
        "--skip-som", action="store_true", help="Skip SOM initialization"
    )
    parser.add_argument("--skip", action="store_true", help="Skip joint training")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debugging (Verbose logging, Autograd anomaly detection)",
    )

    parser.add_argument("--latent-dim", type=int, default=100, help="Latent dimension")
    parser.add_argument(
        "--som-dim", type=int, default=8, help="Number of rows/columns for the SOM"
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of epochs for joint training"
    )
    parser.add_argument(
        "--vae-epochs",
        type=int,
        default=20,
        help="Number of epochs for VAE pretraining",
    )
    parser.add_argument(
        "--som-epochs",
        type=int,
        default=10,
        help="Number of epochs for SOM initialization",
    )
    parser.add_argument(
        "--batch-size", type=int, default=300, help="Batch size for training"
    )
    parser.add_argument(
        "--max-gradient", type=float, help="Max gradient value for gradient clipping"
    )

    parser.add_argument(
        "--som-lr",
        type=float,
        default=0.1,
        help="Learning rate for SOM initialization",
    )
    parser.add_argument(
        "--som-decay-factor",
        type=float,
        default=0.1,
        help="Decay factor for SOM initialization",
    )
    parser.add_argument(
        "--som-decay-steps",
        type=float,
        default=16,
        help="Number of epochs after which the decay factor is applied for SOM initialization",
    )

    parser.add_argument(
        "--beta", type=float, default=0.25, help="Wheight for soft SOM loss"
    )
    parser.add_argument("--gamma", type=float, default=20, help="Wheight for CAH loss")
    parser.add_argument("--theta", type=float, default=1, help="Wheight for VAE loss")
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

    args = parser.parse_args()

    model_dir: Path = Path(args.model_dir) / args.name
    log_dir: Path = LOG_DIR / "dpsom" / args.name

    # Create directories if they don't exist
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if args.train_split > 1 or args.train_split < 0:
        raise ValueError("--train-split needs to be between 0 and 1")

    if args.from_config:
        conf = RatschlabDPSOMTrainingConfig.load(args.from_config)
    else:
        conf = RatschlabDPSOMTrainingConfig(
            max_gradient=args.max_gradient,
            random_seed=args.seed,
            train_split=args.train_split,
            latent_dim=args.latent_dim,
            som_dim=args.som_dim,
            batch_size=args.batch_size,
            epochs=args.epochs,
            vae_epochs=args.vae_epochs,
            som_epochs=args.som_epochs,
            learning_rate=args.learning_rate,
            decay_factor=args.decay_factor,
            decay_steps=args.decay_steps,
            som_learning_rate=args.som_lr,
            som_decay_factor=args.som_decay_factor,
            som_decay_steps=args.som_decay_steps,
            alpha=10,
            beta=args.beta,
            gamma=args.gamma,
            theta=args.theta,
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

    data = eICURatschlabDataset(Path(args.data))
    train_subset, val_subset = random_split(
        data, lengths=[conf.train_split, 1 - conf.train_split], generator=data_generator
    )

    train_loader = DataLoader(train_subset, shuffle=False, batch_size=conf.batch_size)
    val_loader = DataLoader(val_subset, shuffle=False, batch_size=conf.batch_size)
    data_shape = data[0][0].shape

    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir)

    ## Load/Initialize Model
    print("Loading Model...")

    if args.from_vae:
        vae, _ = ProbVAE.load(args.from_vae, args.device)
        model = RatschlabDPSOM.from_vae(
            vae,
            (conf.som_dim, conf.som_dim),
            conf.alpha,
            conf.beta,
            conf.gamma,
            conf.theta,
            conf.kl_weight,
        )
        model.to(args.device)

        # Save VAE checkpoint for reproducebility
        model.save(model_dir / "vae_pretrained.pth")

        # Adjust config
        conf.latent_dim = vae.latent_dim
        conf.dropout = vae.dropout

        # Skip VAE pretraining
        args.skip_vae = True
    elif args.checkpoint:
        model, _ = RatschlabDPSOM.load(
            Path(args.checkpoint),
            beta=conf.beta,
            gamma=conf.gamma,
            theta=conf.theta,
            dropout=conf.dropout,
            kl_weight=conf.kl_weight,
            device=args.device,
        )
        model.to(args.device)
    else:
        # Initialize model with specified parameters
        model = RatschlabDPSOM(
            latent_dim=conf.latent_dim,
            som_dim=(conf.som_dim, conf.som_dim),
            learning_rate=conf.learning_rate,
            decay_factor=conf.decay_factor,
            decay_steps=conf.decay_steps,
            input_channels=data_shape[1],
            input_length=data_shape[0],
            alpha=conf.alpha,
            beta=conf.beta,
            gamma=conf.gamma,
            theta=conf.theta,
            dropout=conf.dropout,
            kl_weight=conf.kl_weight,
            device=args.device,
        ).to(args.device)

    ## Start training
    print(f"Starting Training on device: {args.device}")
    train_ratschlab_dpsom(
        conf,
        model,
        train_loader,
        val_loader,
        writer,
        model_dir,
        args.skip_vae,
        args.skip_som,
        args.device,
        args.debug,
    )
