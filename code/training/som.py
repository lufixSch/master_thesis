import math
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from optuna import Trial
import optuna
import torch
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..data import eICUDataset
from ..models import SOM, SOMKernel, GaussianKernel, PlusKernel, SquareKernel, ProbVAE
from ..const import LOG_DIR
from ..benchmark import som_purity, som_nmi
from .util import TrainingConfig, grad_norm, torch_deterministic
from .vae import VaeTrainingConfig
from . import _som_args as cli_args


@dataclass
class SomTrainingConfig(TrainingConfig):
    dim: tuple[int, int]
    learning_rate: float
    decay_factor: float
    decay_steps: int
    sample_z: bool

    kernel: str
    kernel_params: dict[str, Any]

    max_gradient: float | None = None


def get_kernel_args(args: Namespace, prefix="") -> dict[str, Any]:
    """Fetch kernel specific parameters from cli arguments"""

    kernel = getattr(args, f"{prefix}kernel")

    if kernel == PlusKernel.__name__ or kernel == SquareKernel.__name__:
        return {"weight": getattr(args, f"{prefix}kernel_weight")}
    if kernel == GaussianKernel.__name__:
        return {
            "sigma": getattr(args, f"{prefix}kernel_sigma"),
            "decay": getattr(args, f"{prefix}kernel_decay"),
        }

    raise ValueError(f"Unknown Kernel: {kernel}")


def train_som(
    conf: SomTrainingConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    writer: SummaryWriter,
    model_dir: Path,
    vae: ProbVAE,
    kernel: SOMKernel | None = None,
    som: SOM | None = None,
    device: str = "cpu",
    debug: bool = False,
    tuner: Trial | None = None,
    stage_name: tuple[str, str] = ("Train", "Val"),
) -> tuple[tuple[int, float], tuple[int, float]]:
    # Save training config for reproducebility
    conf.save(model_dir / "training_config.json", overwrite=True)

    vae = vae.to(device)

    # Initialize Kernel if not provided
    if kernel is None:
        kernel = SOMKernel.build(conf.kernel, conf.dim, **conf.kernel_params)

    # Initialize SOM if not provided
    if som is None:
        som = SOM(
            dim=conf.dim,
            feature_dim=vae.latent_dim,
            device=device,
        ).to(device)

    # Initialize Optimizers
    optimizer = torch.optim.Adam(som.parameters(), lr=conf.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=conf.decay_steps,
        gamma=conf.decay_factor,
    )

    # Training loop
    best_train_loss: tuple[int, float] = (0, math.inf)
    best_val_loss: tuple[int, float] = (0, math.inf)

    loss_titles = ["Total Loss", "Commitment Loss"]
    for epoch in range(1, conf.epochs + 1):
        ## Training phase
        som.train()
        loss_sums = [0.0 for _ in loss_titles]
        grad_norm_sum = 0.0

        pbar = tqdm(train_loader, desc=f"Training Epoch {epoch}/{conf.epochs}")

        for x, s, _, _ in pbar:
            x = x.to(device)
            s = s.to(device)

            # Get latent representation from VAE
            with torch.no_grad():
                z_dist = vae.encode(x, s)

                if conf.sample_z:
                    z = z_dist.sample()
                else:
                    z = z_dist.mean

            # Calculate loss
            losses = som.loss(z, kernel.get().to(device))
            loss = losses[0]  # Total Loss

            optimizer.zero_grad()
            loss.backward()

            if conf.max_gradient:
                torch.nn.utils.clip_grad_norm_(
                    som.parameters(), max_norm=conf.max_gradient
                )

            if debug:
                print(f"Gradient: {grad_norm(som)}")

            optimizer.step()

            loss_sums = [
                sum + new_loss.item() for sum, new_loss in zip(loss_sums, losses)
            ]
            grad_norm_sum += grad_norm(som)

        batch_cnt = len(train_loader)
        for name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(f"{stage_name[0]}/{name}", loss_sum / batch_cnt, epoch)

        writer.add_scalar(
            f"{stage_name[0]} (Values)/Grad", grad_norm_sum / batch_cnt, epoch
        )

        avg_train_loss = loss_sums[0] / batch_cnt

        if avg_train_loss <= best_train_loss[1]:
            best_train_loss = (epoch, avg_train_loss)

        print(f"Train Loss: {avg_train_loss:.4f}")

        ## Validation phase
        som.eval()
        loss_sums = [0.0 for _ in loss_titles]
        metric_sums = {"NMI": 0.0, "Purity": 0.0}

        with torch.no_grad():
            for x, s, y, _ in val_loader:
                x = x.to(device)
                s = s.to(device)

                # Get latent representation from VAE
                z_dist = vae.encode(x, s)

                if conf.sample_z:
                    z = z_dist.sample()
                else:
                    z = z_dist.mean

                # Calculate loss
                losses = som.loss(z, kernel.get().to(device))
                loss = losses[0]  # Total Loss

                loss_sums = [
                    sum + new_loss.item() for sum, new_loss in zip(loss_sums, losses)
                ]

                # Calculate metrics
                k = torch.stack(som.forward(z), dim=2).flatten(0, 1).cpu().numpy()

                # Select Mortality labels (12h look ahead)
                y_mortality = y[:, :, 2].flatten(0, 1).numpy()
                metric_sums["NMI"] += som_nmi(k, y_mortality, som.dim)
                metric_sums["Purity"] += som_purity(k, y_mortality, som.dim)

        batch_cnt = len(val_loader)
        for name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(f"{stage_name[1]}/{name}", loss_sum / batch_cnt, epoch)

        for name, metric_sum in metric_sums.items():
            writer.add_scalar(f"{stage_name[1]}/{name}", metric_sum / batch_cnt, epoch)

        avg_val_loss = loss_sums[0] / batch_cnt

        if avg_val_loss <= best_val_loss[1]:
            best_val_loss = (epoch, avg_val_loss)

            som.save(
                model_dir / "best.pth",
                training_state={
                    "epoch": epoch,
                    "lr": scheduler.get_last_lr()[0],
                },
            )

        print(f"Val Loss: {avg_val_loss:.4f}")

        # Save model checkpoint
        if epoch % 10 == 0:
            som.save(
                model_dir / f"epoch_{epoch}.pth",
                training_state={
                    "epoch": epoch,
                    "lr": scheduler.get_last_lr()[0],
                },
            )

        # Update for parameter tuning
        if tuner:
            tuner.report(avg_val_loss, epoch)

            if tuner.should_prune():
                raise optuna.exceptions.TrialPruned()

        # Update schedulers
        scheduler.step()
        kernel.compute(epoch)

    som.save(model_dir / "final.pth")

    print(f"Best Train Loss: {best_train_loss[1]:.4f} (Epoch: {best_train_loss[0]})")
    print(f"Best Val Loss: {best_val_loss[1]:.4f} (Epoch: {best_val_loss[0]})")

    return best_train_loss, best_val_loss


def main():
    parser = ArgumentParser(description="Train SOM on eICU data using VAE latent space")

    cli_args.default(parser)
    cli_args.hyperparameters(parser)
    cli_args.kernel(parser)

    args = parser.parse_args()

    model_dir: Path = Path(args.model_dir) / args.name
    log_dir: Path = LOG_DIR / "som" / args.name

    # Create directories if they don't exist
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if args.train_split > 1 or args.train_split < 0:
        raise ValueError("--train-split needs to be between 0 and 1")

    if args.from_config:
        conf = SomTrainingConfig.load(args.from_config)
    else:
        conf = SomTrainingConfig(
            dim=(args.dim_h, args.dim_w),
            learning_rate=args.learning_rate,
            decay_factor=args.decay_factor,
            decay_steps=args.decay_steps,
            batch_size=args.batch_size,
            epochs=args.epochs,
            train_split=args.train_split,
            random_seed=args.seed,
            sample_z=args.sample_z,
            max_gradient=args.max_gradient,
            kernel=args.kernel,
            kernel_params=get_kernel_args(args),
        )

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

    data = eICUDataset(args.data)
    train_subset, val_subset = random_split(
        data, lengths=[conf.train_split, 1 - conf.train_split], generator=data_generator
    )

    train_loader = DataLoader(train_subset, shuffle=True, batch_size=conf.batch_size)
    val_loader = DataLoader(val_subset, shuffle=True, batch_size=conf.batch_size)

    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir)

    # Load VAE and freeze weights
    vae, _ = ProbVAE.load(args.vae, args.device)
    vae.save(model_dir / "vae.pth")

    for param in vae.parameters():
        param.requires_grad = False

    vae_conf = VaeTrainingConfig.find(args.vae)
    if vae_conf:
        vae_conf.save(model_dir / "vae_training_config.json", overwrite=True)

    print(f"Starting Training on device: {args.device}")
    train_som(
        conf,
        train_loader,
        val_loader,
        writer,
        model_dir,
        vae,
        device=args.device,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
