"""
Training script for T-DPSOM model
"""

from pathlib import Path
from argparse import ArgumentParser
from tqdm import tqdm
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter

from .util import grad_norm, print_invalid_values, torch_deterministic, TrainingConfig
from ..models import RatschlabTDPSOM
from ..data import eICURatschlabDataset
from ..const import DATA_DIR, MODEL_DIR, LOG_DIR


@dataclass
class TDPSOMTrainingConfig(TrainingConfig):
    random_seed: int
    train_split: float

    lstm_dim: int
    latent_dim: int
    som_dim: int
    batch_size: int

    epochs: int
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
    kappa: float
    prior: float
    prior_anneal_time: int
    prior_anneal_warmup: int
    max_prior: float

    dropout: float


def run_eval(
    name: str,
    epoch: int,
    model: RatschlabTDPSOM,
    val_loader: DataLoader,
    batch_size: int,
    device: str,
    writer: SummaryWriter,
):
    """Evaluate model with validation data"""

    # Validation phase
    model.eval()
    val_loss = 0.0
    val_recon_loss = 0.0
    val_kl_loss = 0.0
    val_commit_loss = 0.0
    val_som_loss = 0.0
    val_smoothness_loss = 0.0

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
            x_hat_mean, x_hat_std, z_mean, z_log_var, _ = model(x)
            loss, recon_loss, kl_loss, commit_loss, som_loss, smoothness_loss = (
                model.tdpsom_loss(
                    x,
                    x_hat_mean,
                    x_hat_std,
                    z_mean,
                    z_log_var,
                    target_p[i * batch_size : (i + 1) * batch_size],
                )
            )

            val_loss += loss.item()
            val_recon_loss += recon_loss.item()
            val_kl_loss += kl_loss.item()
            val_commit_loss += commit_loss.item()
            val_som_loss += som_loss.item()
            val_smoothness_loss += smoothness_loss.item()

    # Calculate average validation losses
    avg_val_loss = val_loss / len(val_loader)
    avg_val_recon_loss = val_recon_loss / len(val_loader)
    avg_val_kl_loss = val_kl_loss / len(val_loader)
    avg_val_commit_loss = val_commit_loss / len(val_loader)
    avg_val_som_loss = val_som_loss / len(val_loader)
    avg_val_smoothness_loss = val_smoothness_loss / len(val_loader)

    writer.add_scalar(f"{name}/Total Loss", avg_val_loss, epoch)
    writer.add_scalar(f"{name}/Reconstruction Loss", avg_val_recon_loss, epoch)
    writer.add_scalar(f"{name}/KL Loss", avg_val_kl_loss, epoch)
    writer.add_scalar(f"{name}/Commitment Loss", avg_val_commit_loss, epoch)
    writer.add_scalar(f"{name}/SOM Loss", avg_val_som_loss, epoch)
    writer.add_scalar(f"{name}/Smoothness Loss", avg_val_smoothness_loss, epoch)

    print(f"Val Loss: {avg_val_loss:.4f}")


def pretrain_vae(
    model: RatschlabTDPSOM,
    epochs: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    batch_size: int,
    model_dir: Path,
    device: str,
    writer: SummaryWriter,
    debug: bool,
) -> RatschlabTDPSOM:
    """Pretrain VAE with ELBO loss"""

    model.init_optimizer()
    model.step(reset=True)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_recon_loss = 0.0
        train_kl_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Pretrain Epoch {epoch}/{epochs}")

        for i, (batch, _) in enumerate(pbar):
            x = batch.to(device)
            x_hat_mean, x_hat_std, z_mean, z_log_var, z = model(x)

            writer.add_scalar("Values/X Std", x_hat_std.mean(), epoch * i)
            writer.add_scalar(
                "Values/Z Std", torch.exp(0.5 * z_log_var).mean(), epoch * i
            )

            if debug:
                print_invalid_values(x=x, x_hat_mean=x_hat_mean, x_hat_std=x_hat_std)
                print_invalid_values(z=z, z_mean=z_mean, z_log_var=z_log_var)

            loss, recon_loss, kl_loss = model.vae_loss(
                x, x_hat_mean, x_hat_std, z_mean, z_log_var
            )

            if debug:
                print(f"Loss: {loss}, Recon: {recon_loss}, KL: {kl_loss}")

            if loss.isinf().any() or loss.isnan().any():
                print("WARNING: skipping batch because of Inf/NaN loss")
                continue

            model.optimizer.zero_grad()

            loss.backward()
            # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1e9)

            if debug:
                print(f"Gradient: {grad_norm(model)}")

            model.optimizer.step()

            train_loss += loss.item()
            train_recon_loss += recon_loss.item()
            train_kl_loss += kl_loss.item()

            pbar.set_postfix(loss=loss.item())

        avg_train_loss = train_loss / len(train_loader)
        avg_train_recon_loss = train_recon_loss / len(train_loader)
        avg_train_kl_loss = train_kl_loss / len(train_loader)

        writer.add_scalar("Pretrain/Prior", model.dpsom.prior, epoch)
        writer.add_scalar("Pretrain/Total Loss", avg_train_loss, epoch)
        writer.add_scalar("Pretrain/Reconstruction Loss", avg_train_recon_loss, epoch)
        writer.add_scalar("Pretrain/KL Loss", avg_train_kl_loss, epoch)

        print(f"Train Loss: {avg_train_loss:.4f}")

        # Validation phase
        run_eval("Pretrain (Val)", epoch, model, val_loader, batch_size, device, writer)
        print("-" * 50)

        model.step()
        model.scheduler.step()

    model.save(
        model_dir / "vae_pretrained.pth",
    )

    return model


def initialize_som(
    model: RatschlabTDPSOM,
    epochs: int,
    learning_rate: float,
    decay_factor: float,
    decay_steps: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    batch_size: int,
    model_dir: Path,
    device: str,
    writer: SummaryWriter,
    debug: bool,
) -> RatschlabTDPSOM:
    """Initialize SOM with standard clustering loss"""

    model.init_optimizer(learning_rate, decay_steps, decay_factor)
    model.step(reset=True)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_commit_loss = 0.0
        train_som_loss = 0.0

        pbar = tqdm(train_loader, desc=f"SOM Init Epoch {epoch}/{epochs}")

        for batch, _ in pbar:
            x = batch.to(device)
            mean, log_var = model.encode(x)
            loss, commit_loss, som_loss = model.som_loss_orig(
                mean, log_var
            )  # Use original implementation as faster implementation produces different results

            model.optimizer.zero_grad()
            loss.backward()
            model.optimizer.step()

            train_loss += loss.item()
            train_commit_loss += commit_loss.item()
            train_som_loss += som_loss.item()

            pbar.set_postfix(loss=loss.item())

        avg_train_loss = train_loss / len(train_loader)
        avg_train_commit_loss = train_commit_loss / len(train_loader)
        avg_train_som_loss = train_som_loss / len(train_loader)

        writer.add_scalar("SOM Init/Total Loss", avg_train_loss, epoch)
        writer.add_scalar("SOM Init/Commitment Loss", avg_train_commit_loss, epoch)
        writer.add_scalar("SOM Init/SOM Loss", avg_train_som_loss, epoch)

        print(f"Train Loss: {avg_train_loss:.4f}")

        # Validation phase
        run_eval("SOM Init (Val)", epoch, model, val_loader, batch_size, device, writer)
        print("-" * 50)

        model.step()
        model.scheduler.step()

    model.save(
        model_dir / "som_pretrained.pth",
    )

    return model


def train_tdpsom(
    model: RatschlabTDPSOM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    batch_size: int = 128,
    som_epochs: int = 10,
    som_learning_rate: float = 0.1,
    som_decay_factor: float = 0.1,
    som_decay_steps: int = 16,
    vae_epochs: int = 20,
    epochs: int = 100,
    log_dir: Path = LOG_DIR / "dpsom",
    model_dir: Path = MODEL_DIR / "dpsom",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    debug: bool = False,
):
    """
    Train the DPSOM model with tree-phase training:
    1. Pretrain VAE without clustering loss
    2. Initialize SOM using standard SOM loss
    3. Joint training with full DPSOM loss

    Args:
        model (DPSOM): DPSOM model to train.
        train_loader (DataLoader): Training data loader.
        val_loader (DataLoader): Validation data loader.
        som_epochs (int): Number of epochs for SOM initialization.
        som_learning_rate (float): Learning rate for the SOM optimizer.
        som_decay_factor (float): Factor by which the learning rate is decayed.
        som_decay_steps (int): Number of steps (epochs) after which the learning rate decay is applied.
        vae_epochs (int): Number of VAE pretraining epochs.
        epochs (int): Number of joint training epochs.
        log_dir (str): Directory for TensorBoard logs.
        model_dir (str): Directory for saving model checkpoints.
        device (str): Device to use for training (cuda or cpu).
    """

    # Move model to device
    model.to(device)

    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir)

    # Phase 1: Pretrain VAE without clustering loss
    if vae_epochs > 0:
        print("Phase 1: Pretraining VAE without clustering loss")
        model = pretrain_vae(
            model,
            vae_epochs,
            train_loader,
            val_loader,
            batch_size,
            model_dir,
            device,
            writer,
            debug,
        )
    else:
        print("Skipping Phase 1")

    # Phase 2: Initialize SOM using standard SOM loss
    if som_epochs > 0:
        print("Phase 2: Initializing SOM using standard SOM loss")
        model = initialize_som(
            model,
            som_epochs,
            som_learning_rate,
            som_decay_factor,
            som_decay_steps,
            train_loader,
            val_loader,
            batch_size,
            model_dir,
            device,
            writer,
            debug,
        )
    else:
        print("Skipping Phase 2")

    # Phase 3: Joint training with full DPSOM loss
    if epochs <= 0:
        print("Skipping Phase 3")
        return

    print("Phase 3: Joint training with full T-DPSOM loss")
    model.init_optimizer()
    model.step(reset=True)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_recon_loss = 0.0
        train_kl_loss = 0.0
        train_commit_loss = 0.0
        train_som_loss = 0.0
        train_smoothness_loss = 0.0

        # Compute target distribution
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Target Distribution]")
        q_all = torch.Tensor().to(device)

        with torch.no_grad():
            for batch, _ in pbar:
                x = batch.to(device)
                _, _, _, _, z = model(x)
                q_all = torch.concat([q_all, model.embedding_soft_assignment(z)])

        target_p = model.target_distribution(q_all)

        # Train Model
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]")
        for i, (batch, _) in enumerate(pbar):
            x = batch.to(device)
            x_hat_mean, x_hat_std, z_mean, z_log_var, z = model(x)

            writer.add_scalar("Values/X Std", x_hat_std.mean(), vae_epochs + epoch * i)
            writer.add_scalar(
                "Values/Z Std",
                torch.exp(0.5 * z_log_var).mean(),
                vae_epochs + epoch * i,
            )

            if debug:
                print_invalid_values(x=x, x_hat_mean=x_hat_mean, x_hat_std=x_hat_std)
                print_invalid_values(z=z, z_mean=z_mean, z_log_var=z_log_var)

            loss, recon_loss, kl_loss, commit_loss, som_loss, smoothness_loss = (
                model.tdpsom_loss(
                    x,
                    x_hat_mean,
                    x_hat_std,
                    z_mean,
                    z_log_var,
                    target_p[i * batch_size : (i + 1) * batch_size],
                )
            )

            model.optimizer.zero_grad()

            if debug:
                print(
                    f"Loss: {loss}, Recon: {recon_loss}, KL: {kl_loss}, Commit: {commit_loss}, SOM: {som_loss}, Smoothness: {smoothness_loss}"
                )

            if loss.isinf().any() or loss.isnan().any():
                print("WARNING: skipping batch because of Inf/NaN loss")
                continue

            loss.backward()
            # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1e9)

            if debug:
                print(f"Gradient: {grad_norm(model)}")

            model.optimizer.step()

            train_loss += loss.item()
            train_recon_loss += recon_loss.item()
            train_kl_loss += kl_loss.item()
            train_commit_loss += commit_loss.item()
            train_som_loss += som_loss.item()
            train_smoothness_loss += smoothness_loss.item()

            pbar.set_postfix(loss=loss.item())

        # Calculate average losses for the epoch
        avg_train_loss = train_loss / len(train_loader)
        avg_train_recon_loss = train_recon_loss / len(train_loader)
        avg_train_kl_loss = train_kl_loss / len(train_loader)
        avg_train_commit_loss = train_commit_loss / len(train_loader)
        avg_train_som_loss = train_som_loss / len(train_loader)
        avg_train_smoothness_loss = train_smoothness_loss / len(train_loader)

        # Log metrics to TensorBoard
        writer.add_scalar("Train/Total Loss", avg_train_loss, epoch)
        writer.add_scalar("Train/Reconstruction Loss", avg_train_recon_loss, epoch)
        writer.add_scalar("Train/KL Loss", avg_train_kl_loss, epoch)
        writer.add_scalar("Train/Commitment Loss", avg_train_commit_loss, epoch)
        writer.add_scalar("Train/SOM Loss", avg_train_som_loss, epoch)
        writer.add_scalar("Train/Smoothness Loss", avg_train_smoothness_loss, epoch)

        print(f"Train Loss: {avg_train_loss:.4f}")

        # Validation phase
        run_eval("Val", epoch, model, val_loader, batch_size, device, writer)

        print("-" * 50)

        model.step()
        model.scheduler.step()

        # Save model checkpoint
        model.save(
            model_dir / f"dpsom_epoch_{epoch}.pth",
        )


def main():
    parser = ArgumentParser(description="Train DPSOM as in the original paper")

    parser.add_argument("name", help="Name of the Model (for checkpoint saving)")

    parser.add_argument(
        "--data",
        type=str,
        default=DATA_DIR / "eicu" / "ratschlab" / "eICU_data.h5",
        help="Path to the preprocessed eICU data",
    )
    parser.add_argument("--model-dir", type=str, default=MODEL_DIR)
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
        default=42,
        help="Seed for pseudo random processes. (Default: 42)",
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
        "--lstm-dim", type=int, default=100, help="Dimension of the LSTM hidden state"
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
        "--batch-size", type=int, default=300, help="Batch size for training"
    )

    parser.add_argument(
        "--beta", type=float, default=0.25, help="Wheight for soft SOM loss"
    )
    parser.add_argument("--gamma", type=float, default=20, help="Wheight for CAH loss")
    parser.add_argument(
        "--kappa", type=float, default=1, help="Wheight for Smoothness loss"
    )
    parser.add_argument("--theta", type=float, default=1, help="Wheight for VAE loss")
    parser.add_argument(
        "--prior",
        type=float,
        default=0.5,
        help="Weight of the regularization term of the ELBO",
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

    args = parser.parse_args()

    model_dir: Path = Path(args.model_dir) / args.name
    log_dir: Path = LOG_DIR / args.name

    # Create directories if they don't exist
    log_dir.mkdir(exist_ok=True)
    model_dir.mkdir(exist_ok=True)

    if args.train_split > 1 or args.train_split < 0:
        raise ValueError("--train-split needs to be between 0 and 1")

    if args.from_config:
        conf = TDPSOMTrainingConfig.load(args.from_config)
    else:
        conf = TDPSOMTrainingConfig(
            random_seed=args.seed,
            train_split=args.train_split,
            latent_dim=args.latent_dim,
            som_dim=args.som_dim,
            lstm_dim=args.lstm_dim,
            batch_size=args.batch_size,
            epochs=args.epochs,
            vae_epochs=args.vae_epochs,
            som_epochs=args.som_epochs,
            learning_rate=args.learning_rate,
            decay_factor=0.99,
            decay_steps=3,
            som_learning_rate=args.som_lr,
            som_decay_factor=args.som_decay_factor,
            som_decay_steps=args.som_decay_steps,
            alpha=10,
            beta=args.beta,
            gamma=args.gamma,
            kappa=args.kappa,
            theta=args.theta,
            prior=args.prior,
            prior_anneal_time=200,
            prior_anneal_warmup=10,
            max_prior=1,
            dropout=args.dropout,
        )

    conf.save(model_dir / "training_config.json", overwrite=True)

    print("Training Configuration:")
    print("-" * 30)
    print(conf.display())
    print("-" * 30 + "\n")

    ## Torch Config
    torch_deterministic(conf.random_seed)

    if args.debug:
        torch.autograd.set_detect_anomaly(True)

    ## Load and preprocess data
    print("Loading Data...")

    data = eICURatschlabDataset(Path(args.data))
    train_subset, val_subset = random_split(
        data, lengths=[conf.train_split, 1 - conf.train_split]
    )

    train_loader = DataLoader(train_subset, shuffle=True, batch_size=conf.batch_size)
    val_loader = DataLoader(val_subset, shuffle=True, batch_size=conf.batch_size)

    x = data[0][0]

    ## Load/Initialize Model
    if args.checkpoint:
        model = RatschlabTDPSOM.load(
            Path(args.checkpoint),
            beta=conf.beta,
            gamma=conf.gamma,
            theta=conf.theta,
            dropout=conf.dropout,
            prior=conf.prior,
        )
    else:
        # Initialize model with specified parameters
        model = RatschlabTDPSOM(
            latent_dim=conf.latent_dim,
            som_dim=(conf.som_dim, conf.som_dim),
            lstm_dim=conf.lstm_dim,
            learning_rate=conf.learning_rate,
            decay_factor=conf.decay_factor,
            decay_steps=conf.decay_steps,
            input_channels=x.shape[1],
            input_length=x.shape[0],
            alpha=conf.alpha,
            beta=conf.beta,
            gamma=conf.gamma,
            kappa=conf.kappa,
            theta=conf.theta,
            dropout=conf.dropout,
            prior=conf.prior,
            prior_anneal_time=conf.prior_anneal_time,
            prior_anneal_warmup=conf.prior_anneal_warmup,
            max_prior=conf.max_prior,
            device=args.device,
        )

    ## Start training
    print(f"Starting Training on device: {args.device}")
    train_tdpsom(
        model,
        train_loader,
        val_loader,
        args.batch_size,
        0 if args.skip_som else conf.som_epochs,
        conf.som_learning_rate,
        conf.som_decay_factor,
        conf.som_decay_steps,
        0 if args.skip_vae else conf.vae_epochs,
        0 if args.skip else conf.epochs,
        log_dir=log_dir,
        model_dir=model_dir,
        device=args.device,
        debug=args.debug,
    )
