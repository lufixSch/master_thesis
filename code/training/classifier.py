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
from . import _classifier_args as cli_args


@dataclass
class ClassifierTrainingConfig(TrainingConfig):
    learning_rate: float
    max_gradient: float | None
    hidden_dims: list[int]
    dropout: float
    joint_training: bool
    sample_z: bool
    label_config: dict[str, dict[str, Any]]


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
    vae = vae.eval()  # Freeze VAE weights unless doing joint training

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

        classifier = MultiVariableClassifier(classifiers, device=device).to(device)

    # Build slices from label config
    label_slices = {
        name: slice(*config["slice"]) for name, config in conf.label_config.items()
    }

    # Initialize optimizers
    if conf.joint_training:
        optimizer = torch.optim.Adam(
            list(vae.parameters()) + list(classifier.parameters()),
            lr=conf.learning_rate,
        )
    else:
        optimizer = torch.optim.Adam(classifier.parameters(), lr=conf.learning_rate)

    # Training loop
    best_train_loss: tuple[int, float] = (0, math.inf)
    best_val_loss: tuple[int, float] = (0, math.inf)

    loss_titles = ["Total Loss", *classifier.classifiers.keys()]
    for epoch in range(1, conf.epochs + 1):
        ## Training phase
        classifier.train()
        if conf.joint_training:
            vae.train()
        loss_sums = [0.0 for _ in loss_titles]
        grad_norm_sum = 0.0

        pbar = tqdm(train_loader, desc=f"Training Epoch {epoch}/{conf.epochs}")

        for x, s, y in pbar:
            x = x.to(device)
            s = s.to(device)
            y = {k: y[:, :, slice].to(device) for k, slice in label_slices.items()}

            # Get latent representation from VAE
            if conf.joint_training:
                z_dist = vae.encode(x, s)

                if conf.sample_z:
                    z = z_dist.sample()
                else:
                    z = z_dist.mean
            else:
                with torch.no_grad():
                    z_dist = vae.encode(x, s)

                    if conf.sample_z:
                        z = z_dist.sample()
                    else:
                        z = z_dist.mean

            # Forward pass through classifier
            logits = classifier(z)

            # Calculate loss
            total_loss, loss = classifier.loss(logits, y)

            optimizer.zero_grad()
            total_loss.backward()

            if conf.max_gradient:
                torch.nn.utils.clip_grad_norm_(
                    list(vae.parameters()) + list(classifier.parameters())
                    if conf.joint_training
                    else classifier.parameters(),
                    max_norm=conf.max_gradient,
                )

            if debug:
                print(f"Gradient: {grad_norm(classifier)}")

            optimizer.step()

            loss_sums[0] += total_loss.item()
            loss_sums[1:] = [
                curr_loss + loss[name].item()
                for name, curr_loss in zip(loss_titles[1:], loss_sums[1:])
            ]
            grad_norm_sum += grad_norm(classifier)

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
        classifier.eval()
        vae.eval()
        loss_sums = [0.0 for _ in loss_titles]

        with torch.no_grad():
            for x, s, y in val_loader:
                x = x.to(device)
                s = s.to(device)
                y = {k: y[:, :, slice].to(device) for k, slice in label_slices.items()}

                # Get latent representation from VAE
                z_dist = vae.encode(x, s)
                if conf.sample_z:
                    z = z_dist.sample()
                else:
                    z = z_dist.mean

                # Forward pass through classifier
                logits = classifier(z)

                # Calculate loss
                total_loss, loss = classifier.loss(logits, y)

                loss_sums[0] += total_loss.item()
                loss_sums[1:] = [
                    curr_loss + loss[name].item()
                    for name, curr_loss in zip(loss_titles[1:], loss_sums[1:])
                ]

        batch_cnt = len(val_loader)
        for name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(f"{stage_name[1]}/{name}", loss_sum / batch_cnt, epoch)

        avg_val_loss = loss_sums[0] / batch_cnt

        if avg_val_loss <= best_val_loss[1]:
            best_val_loss = (epoch, avg_val_loss)

            classifier.save(
                model_dir / "best.pth",
                training_state={
                    "epoch": epoch,
                    "lr": optimizer.param_groups[0]["lr"],
                },
            )

        print(f"Val Loss: {avg_val_loss:.4f}")

        # Save model checkpoint
        if epoch % 10 == 0:
            classifier.save(
                model_dir / f"epoch_{epoch}.pth",
                training_state={
                    "epoch": epoch,
                    "lr": optimizer.param_groups[0]["lr"],
                },
            )

        # Update for parameter tuning
        if tuner:
            tuner.report(avg_val_loss, epoch)

            if tuner.should_prune():
                raise optuna.exceptions.TrialPruned()

    classifier.save(model_dir / "final.pth")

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
            max_gradient=args.max_gradient,
            hidden_dims=args.hidden_dims,
            dropout=args.dropout,
            joint_training=args.joint_training,
            label_config=label_config,
            random_seed=args.seed,
            sample_z=args.sample_z,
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
