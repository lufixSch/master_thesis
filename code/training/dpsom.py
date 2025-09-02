"""
Training script for DPSOM model
"""

import os
from pathlib import Path
import torch
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from argparse import ArgumentParser

from ..models.dpsom import DPSOM
from ..data import eICURatschlabDatasetFlat
from ..const import DATA_DIR, MODEL_DIR, LOG_DIR


def train_dpsom(
    model: DPSOM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    som_epochs: int = 10,
    vae_epochs: int = 30,
    epochs: int = 100,
    log_dir: Path = LOG_DIR / "dpsom",
    model_dir: Path = MODEL_DIR / "dpsom",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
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
        vae_epochs (int): Number of VAE pretraining epochs.
        epochs (int): Number of joint training epochs.
        log_dir (str): Directory for TensorBoard logs.
        model_dir (str): Directory for saving model checkpoints.
        device (str): Device to use for training (cuda or cpu).
    """

    # Move model to device
    model.to(device)

    # Create directories if they don't exist
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir)

    # Phase 1: Pretrain VAE without clustering loss
    print("Phase 1: Pretraining VAE without clustering loss")
    for epoch in range(vae_epochs):
        model.train()
        train_loss = 0.0
        train_recon_loss = 0.0
        train_kl_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Pretrain Epoch {epoch + 1}/{vae_epochs}")

        for batch, _ in pbar:
            x = batch.to(device)
            x_hat, mean, log_var, z = model(x)
            loss, recon_loss, kl_loss = model.vae_loss(x, x_hat, mean, log_var)

            model.optimizer.zero_grad()
            loss.backward()
            model.optimizer.step()

            train_loss += loss.item()
            train_recon_loss += recon_loss.item()
            train_kl_loss += kl_loss.item()

            pbar.set_postfix(loss=loss.item())

        avg_train_loss = train_loss / len(train_loader)
        avg_train_recon_loss = train_recon_loss / len(train_loader)
        avg_train_kl_loss = train_kl_loss / len(train_loader)

        writer.add_scalar("Pretrain/Total Loss", avg_train_loss, epoch)
        writer.add_scalar("Pretrain/Reconstruction Loss", avg_train_recon_loss, epoch)
        writer.add_scalar("Pretrain/KL Loss", avg_train_kl_loss, epoch)

    # Phase 2: Initialize SOM using standard SOM loss
    print("Phase 2: Initializing SOM using standard SOM loss")
    for epoch in range(som_epochs):  # 5 epochs for SOM initialization
        model.train()
        train_loss = 0.0
        train_commit_loss = 0.0
        train_som_loss = 0.0

        pbar = tqdm(train_loader, desc=f"SOM Init Epoch {epoch + 1}/{som_epochs}")

        for batch, _ in pbar:
            x = batch.to(device)
            mean, log_var = model.encode(x)
            loss, commit_loss, som_loss = model.som_loss(mean, log_var)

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

    # Phase 3: Joint training with full DPSOM loss
    print("Phase 3: Joint training with full DPSOM loss")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_recon_loss = 0.0
        train_kl_loss = 0.0
        train_commit_loss = 0.0
        train_som_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [Train]")

        for batch, _ in pbar:
            x = batch.to(device)
            x_hat, mean, log_var, _ = model(x)
            loss, recon_loss, kl_loss, commit_loss, som_loss = model.dpsom_loss(
                x, x_hat, mean, log_var
            )

            model.optimizer.zero_grad()
            loss.backward()
            model.optimizer.step()
            model.scheduler.step()

            train_loss += loss.item()
            train_recon_loss += recon_loss.item()
            train_kl_loss += kl_loss.item()
            train_commit_loss += commit_loss.item()
            train_som_loss += som_loss.item()

            pbar.set_postfix(loss=loss.item())

        # Calculate average losses for the epoch
        avg_train_loss = train_loss / len(train_loader)
        avg_train_recon_loss = train_recon_loss / len(train_loader)
        avg_train_kl_loss = train_kl_loss / len(train_loader)
        avg_train_commit_loss = train_commit_loss / len(train_loader)
        avg_train_som_loss = train_som_loss / len(train_loader)

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_recon_loss = 0.0
        val_kl_loss = 0.0
        val_commit_loss = 0.0
        val_som_loss = 0.0

        with torch.no_grad():
            for batch, _ in val_loader:
                x = batch.to(device)
                x_hat, mean, log_var, _ = model(x)
                loss, recon_loss, kl_loss, commit_loss, som_loss = model.dpsom_loss(
                    x, x_hat, mean, log_var
                )

                val_loss += loss.item()
                val_recon_loss += recon_loss.item()
                val_kl_loss += kl_loss.item()
                val_commit_loss += commit_loss.item()
                val_som_loss += som_loss.item()

        # Calculate average validation losses
        avg_val_loss = val_loss / len(val_loader)
        avg_val_recon_loss = val_recon_loss / len(val_loader)
        avg_val_kl_loss = val_kl_loss / len(val_loader)
        avg_val_commit_loss = val_commit_loss / len(val_loader)
        avg_val_som_loss = val_som_loss / len(val_loader)

        # Log metrics to TensorBoard
        writer.add_scalar("Train/Total Loss", avg_train_loss, epoch)
        writer.add_scalar("Train/Reconstruction Loss", avg_train_recon_loss, epoch)
        writer.add_scalar("Train/KL Loss", avg_train_kl_loss, epoch)
        writer.add_scalar("Train/Commitment Loss", avg_train_commit_loss, epoch)
        writer.add_scalar("Train/SOM Loss", avg_train_som_loss, epoch)

        writer.add_scalar("Val/Total Loss", avg_val_loss, epoch)
        writer.add_scalar("Val/Reconstruction Loss", avg_val_recon_loss, epoch)
        writer.add_scalar("Val/KL Loss", avg_val_kl_loss, epoch)
        writer.add_scalar("Val/Commitment Loss", avg_val_commit_loss, epoch)
        writer.add_scalar("Val/SOM Loss", avg_val_som_loss, epoch)

        # Save model checkpoint
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": model.optimizer.state_dict(),
                "loss": avg_train_loss,
            },
            model_dir / f"dpsom_epoch_{epoch}.pth",
        )

        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss: {avg_val_loss:.4f}")
        print("-" * 50)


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
        default=30,
        help="Number of epochs for VAE pretraining",
    )
    parser.add_argument(
        "--som-epochs",
        type=int,
        default=10,
        help="Number of epochs for SOM initialization",
    )
    parser.add_argument(
        "--batch-size", type=int, default=128, help="Batch size for training"
    )

    parser.add_argument(
        "--beta", type=float, default=20, help="Wheight for soft SOM loss"
    )
    parser.add_argument(
        "--gamma", type=float, default=20, help="Wheight for CAH loss"
    )
    parser.add_argument(
        "--theta", type=float, default=1, help="Wheight for VAE loss"
    )

    args = parser.parse_args()

    # Load and preprocess data
    print("Loading Data...")
    data = eICURatschlabDatasetFlat(Path(args.data))
    train_subset, val_subset = random_split(data, lengths=[0.85, 0.15])

    train_loader = DataLoader(train_subset, shuffle=True, batch_size=args.batch_size)
    val_loader = DataLoader(val_subset, shuffle=True, batch_size=args.batch_size)

    x = data[0][0]

    # Initialize model with specified parameters
    model = DPSOM(
        latent_dim=args.latent_dim,
        som_dim=(args.som_dim, args.som_dim),
        input_channels=1,
        input_length=x.shape[0],
        beta=args.beta,
        gamma=args.gamma,
        theta=args.theta,
        device=args.device
    )

    # Start training
    print(f"Starting Training on device: {args.device}")
    train_dpsom(
        model,
        train_loader,
        val_loader,
        args.som_epochs,
        args.vae_epochs,
        args.epochs,
        log_dir=LOG_DIR / args.name,
        model_dir=args.model_dir / args.name,
        device=args.device,
    )
