import json
import math
from argparse import ArgumentParser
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
from ..models import MultiVariableClassifier, Classifier, ProbVAE
from ..const import LOG_DIR
from .util import TrainingConfig, grad_norm
from .vae import LinearKLScheduler
from . import _classifier_args as cli_args


@dataclass
class ClassifierTrainingConfig(TrainingConfig):
    learning_rate: float
    max_gradient: float | None
    decay_steps: int
    decay_factor: float

    hidden_dims: list[int]
    dropout: float

    joint_training: bool
    label_config: dict[str, dict[str, Any]]

    kl_weight: float
    kl_weight_max: float
    kl_anneal_time: int
    kl_anneal_warmup: int
    theta: float


def label_config_from_encoding_config(
    encoding_config: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    label_config = {}

    current_idx = 0
    for name, var_config in encoding_config.items():
        num_classes = len(var_config["config"]["categories"])
        encoding_type = var_config["config"]["method"]

        start = current_idx
        current_idx += 1 if encoding_type == "label" else num_classes

        label_config[name] = {
            "num_classes": num_classes,
            "encoding_type": encoding_type,
            "slice": (start, current_idx),
        }

        for variant in var_config["config"]["back_fill"]:
            var_name = f"{name}_{variant}"

            start = current_idx
            current_idx += 1 if encoding_type == "label" else num_classes

            label_config[var_name] = {
                "num_classes": num_classes,
                "encoding_type": encoding_type,
                "slice": (start, current_idx),
            }

    return label_config


def save_models(
    name: str,
    model_dir: Path,
    classifier: MultiVariableClassifier,
    joint_training: bool,
    lr: float,
    epoch: int,
):
    """Save classifier and vae (if joint training) checkpoints"""

    classifier.save(
        model_dir / f"{name}.pth",
        training_state={
            "epoch": epoch,
            "lr": lr,
        },
    )

    if joint_training:
        classifier.vae.save(
            model_dir / "vae" / f"{name}.pth",
            training_state={
                "epoch": epoch,
                "lr": lr,
                "kl_weight": classifier.vae.kl_weight,
            },
        )


def train_classifier(
    conf: ClassifierTrainingConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    writer: SummaryWriter,
    model_dir: Path,
    vae: ProbVAE,
    classifier: MultiVariableClassifier | None = None,
    device: str = "cpu",
    debug: bool = False,
    tuner: Trial | None = None,
    stage_name: tuple[str, str] = ("Train", "Val"),
) -> tuple[tuple[int, float], tuple[int, float]]:
    # Save training config for reproducibility
    conf.save(model_dir / "training_config.json", overwrite=True)

    # Initialize VAE and classifier
    vae = vae.to(device)

    # Initialize classifier if not provided
    if classifier is None:
        # Create classifiers for each variable
        classifiers = {}
        for var_name, var_config in conf.label_config.items():
            classifiers[var_name] = Classifier(
                vae.latent_dim,
                var_config["num_classes"],
                conf.hidden_dims,
                conf.dropout,
                var_config["encoding_type"],
            )

        classifier = MultiVariableClassifier(
            vae, classifiers, conf.theta, device=device
        ).to(device)

    # Build slices from label config
    label_slices = {
        name: slice(*config["slice"]) for name, config in conf.label_config.items()
    }

    # Initialize optimizers
    optimizer = torch.optim.Adam(classifier.parameters(), lr=conf.learning_rate)
    kl_scheduler = LinearKLScheduler(
        m=1 / conf.kl_anneal_time,
        warmup=conf.kl_anneal_warmup,
        max=conf.kl_weight_max,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=conf.decay_steps,
        gamma=conf.decay_factor,
    )

    # Freeze VAE
    if not conf.joint_training:
        classifier.freeze_vae()

    # Training loop
    best_train_loss: tuple[int, float] = (0, math.inf)
    best_val_loss: tuple[int, float] = (0, math.inf)

    loss_titles = list(classifier.classifiers.keys())
    vae_loss_titles = ["VAE Loss", "Reconstruction Loss", "KL Loss"]
    for epoch in range(1, conf.epochs + 1):
        ## Training phase
        classifier.train()

        total_loss_sum = 0.0
        loss_sums = [0.0 for _ in loss_titles]
        vae_loss_sums = [0.0 for _ in vae_loss_titles]
        grad_norm_sum = 0.0

        pbar = tqdm(train_loader, desc=f"Training Epoch {epoch}/{conf.epochs}")

        for x, s, y in pbar:
            x = x.to(device)
            s = s.to(device)
            y = {k: y[:, :, slice].to(device) for k, slice in label_slices.items()}

            # Forward pass through classifier
            x_hat, z_dist, z, logits = classifier.forward(x, s)

            # Calculate loss
            total_loss, *vae_losses, losses = classifier.loss(
                x, x_hat, z_dist, logits, y, s
            )

            optimizer.zero_grad()
            total_loss.backward()

            if conf.max_gradient:
                torch.nn.utils.clip_grad_norm_(
                    classifier.parameters(),
                    max_norm=conf.max_gradient,
                )

            if debug:
                print(f"Gradient: {grad_norm(classifier)}")

            optimizer.step()

            total_loss_sum += total_loss.item()
            loss_sums = [
                curr_loss + losses[name].item()
                for name, curr_loss in zip(loss_titles, loss_sums)
            ]
            vae_loss_sums = [
                sum + new_loss.item()
                for sum, new_loss in zip(vae_loss_sums, vae_losses)
            ]

            grad_norm_sum += grad_norm(classifier)

        batch_cnt = len(train_loader)

        writer.add_scalar(
            f"{stage_name[0]}/Total Loss", total_loss_sum / batch_cnt, epoch
        )

        for name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(f"{stage_name[0]}/{name}", loss_sum / batch_cnt, epoch)

        for name, loss_sum in zip(vae_loss_titles, vae_loss_sums):
            writer.add_scalar(f"{stage_name[0]}/{name}", loss_sum / batch_cnt, epoch)

        writer.add_scalar(
            f"{stage_name[0]} (Values)/Grad", grad_norm_sum / batch_cnt, epoch
        )

        avg_train_loss = loss_sums[0] / batch_cnt

        if avg_train_loss <= best_train_loss[1]:
            best_train_loss = (epoch, avg_train_loss)

        print(f"Train Loss: {avg_train_loss:.4f}")

        ## Validation phase
        classifier.eval()
        vae.eval()
        total_loss_sum = 0.0
        loss_sums = [0.0 for _ in loss_titles]
        vae_loss_sums = [0.0 for _ in vae_loss_titles]

        with torch.no_grad():
            for x, s, y in val_loader:
                x = x.to(device)
                s = s.to(device)
                y = {k: y[:, :, slice].to(device) for k, slice in label_slices.items()}

                # Forward pass through classifier
                x_hat, z_dist, z, logits = classifier.forward(x, s)

                # Calculate loss
                total_loss, *vae_losses, losses = classifier.loss(
                    x, x_hat, z_dist, logits, y, s
                )

                total_loss_sum += total_loss.item()
                loss_sums = [
                    curr_loss + losses[name].item()
                    for name, curr_loss in zip(loss_titles, loss_sums)
                ]
                vae_loss_sums = [
                    sum + new_loss.item()
                    for sum, new_loss in zip(vae_loss_sums, vae_losses)
                ]

        batch_cnt = len(val_loader)

        writer.add_scalar(
            f"{stage_name[1]}/Total Loss", total_loss_sum / batch_cnt, epoch
        )

        for name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(f"{stage_name[1]}/{name}", loss_sum / batch_cnt, epoch)

        for name, loss_sum in zip(vae_loss_titles, vae_loss_sums):
            writer.add_scalar(f"{stage_name[1]}/{name}", loss_sum / batch_cnt, epoch)

        avg_val_loss = total_loss_sum / batch_cnt

        if avg_val_loss <= best_val_loss[1]:
            best_val_loss = (epoch, avg_val_loss)

            save_models(
                "best",
                model_dir,
                classifier,
                conf.joint_training,
                optimizer.param_groups[0]["lr"],
                epoch,
            )

        print(f"Val Loss: {avg_val_loss:.4f}")

        # Save model checkpoint
        if epoch % 10 == 0:
            save_models(
                f"epoch_{epoch}",
                model_dir,
                classifier,
                conf.joint_training,
                optimizer.param_groups[0]["lr"],
                epoch,
            )

        # Update for parameter tuning
        if tuner:
            tuner.report(avg_val_loss, epoch)

            if tuner.should_prune():
                raise optuna.exceptions.TrialPruned()

        # Update schedulers
        scheduler.step()
        classifier.vae.kl_weight = kl_scheduler.step(classifier.vae.kl_weight)

    classifier.save(model_dir / "final.pth")
    if conf.joint_training:
        classifier.vae.save(model_dir / "vae" / "final.pth")

    print(f"Best Train Loss: {best_train_loss[1]:.4f} (Epoch: {best_train_loss[0]})")
    print(f"Best Val Loss: {best_val_loss[1]:.4f} (Epoch: {best_val_loss[0]})")

    return best_train_loss, best_val_loss


def main():
    parser = ArgumentParser(
        description="Train MultiVariableClassifier on eICU data using VAE latent space"
    )

    cli_args.default(parser)
    cli_args.hyperparameters(parser)

    args = parser.parse_args()

    model_dir: Path = Path(args.model_dir) / args.name
    log_dir: Path = LOG_DIR / "classifier" / args.name

    # Create directories if they don't exist
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if args.train_split > 1 or args.train_split < 0:
        raise ValueError("--train-split needs to be between 0 and 1")

    if args.from_config:
        conf = ClassifierTrainingConfig.load(args.from_config)
    else:
        with open(args.label_config, mode="r") as f:
            encoding_config = json.load(f)

        label_config = label_config_from_encoding_config(encoding_config)

        conf = ClassifierTrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            train_split=args.train_split,
            learning_rate=args.learning_rate,
            decay_factor=args.decay_factor,
            decay_steps=args.decay_steps,
            max_gradient=args.max_gradient,
            hidden_dims=args.hidden_dims,
            dropout=args.dropout,
            joint_training=args.joint_training,
            label_config=label_config,
            random_seed=args.seed,
            kl_weight=args.kl_weight,
            kl_weight_max=args.kl_weight_max,
            kl_anneal_time=args.kl_anneal_time,
            kl_anneal_warmup=args.kl_anneal_warmup,
            theta=args.theta,
        )

    print("Training Configuration:")
    print("-" * 30)
    print(conf.display())
    print("-" * 30 + "\n")

    ## Torch Config
    torch.manual_seed(conf.random_seed)

    ## Load and preprocess data
    print("Loading Data...")

    data = eICUDataset(args.data)
    train_subset, val_subset = random_split(
        data, lengths=[conf.train_split, 1 - conf.train_split]
    )

    train_loader = DataLoader(train_subset, shuffle=True, batch_size=conf.batch_size)
    val_loader = DataLoader(val_subset, shuffle=True, batch_size=conf.batch_size)

    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir)

    # Load VAE and freeze weights
    vae, _ = ProbVAE.load(args.vae, args.device)
    vae.save(model_dir / "vae.pth")

    if conf.joint_training:
        (model_dir / "vae").mkdir(parents=True, exist_ok=True)

    print(f"Starting Training on device: {args.device}")
    train_classifier(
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
