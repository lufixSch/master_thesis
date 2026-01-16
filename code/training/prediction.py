import json
import math
from argparse import ArgumentParser
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from optuna import Trial
import optuna
import torch
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..data import eICUDataset, eICUImbalancedSampler
from ..models import DeepMultiVariablePredictor, Classifier, Regressor, Predictor, ProbVAE
from ..const import LOG_DIR, MODEL_DIR
from .util import TrainingConfig, grad_norm, torch_deterministic
from .vae import LinearKLScheduler
from . import _prediction_args as cli_args

DEFAULT_LABEL_CONFIG = {
    "mortality": (
        Classifier.__name__,
        {"num_classes": 2, "encoding_type": "label"},
        (0, 1),
    ),
    "mortality_6": (
        Classifier.__name__,
        {"num_classes": 2, "encoding_type": "label"},
        (1, 2),
    ),
    "mortality_12": (
        Classifier.__name__,
        {"num_classes": 2, "encoding_type": "label"},
        (2, 3),
    ),
    "mortality_24": (
        Classifier.__name__,
        {"num_classes": 2, "encoding_type": "label"},
        (3, 4),
    ),
    "discharge": (
        Classifier.__name__,
        {"num_classes": 4, "encoding_type": "label"},
        (4, 5),
    ),
    "discharge_6": (
        Classifier.__name__,
        {"num_classes": 4, "encoding_type": "label"},
        (5, 6),
    ),
    "discharge_12": (
        Classifier.__name__,
        {"num_classes": 4, "encoding_type": "label"},
        (6, 7),
    ),
    "discharge_24": (
        Classifier.__name__,
        {"num_classes": 4, "encoding_type": "label"},
        (7, 8),
    ),
    "apache": (
        Regressor.__name__,
        {"bounded": False},
        (8, 9),
    ),
    "apache_6": (
        Regressor.__name__,
        {"bounded": False},
        (9, 10),
    ),
    "apache_12": (
        Regressor.__name__,
        {"bounded": False},
        (10, 11),
    ),
    "apache_24": (
        Regressor.__name__,
        {"bounded": False},
        (11, 12),
    ),
}


@dataclass
class PredictionTrainingConfig(TrainingConfig):
    learning_rate: float
    max_gradient: float | None
    decay_steps: int
    decay_factor: float

    hidden_dims: list[int]
    dropout: float

    joint_training: bool

    kl_weight: float
    kl_weight_max: float
    kl_anneal_time: int
    kl_anneal_warmup: int
    theta: float


def save_models(
    name: str,
    model_dir: Path,
    classifier: DeepMultiVariablePredictor,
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


def train_predictor(
    conf: PredictionTrainingConfig,
    label_conf: dict[str, tuple[str, dict[str, Any], tuple[int, int]]],
    train_loader: DataLoader,
    val_loader: DataLoader,
    writer: SummaryWriter,
    model_dir: Path,
    vae: ProbVAE,
    predictor: DeepMultiVariablePredictor | None = None,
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
    if predictor is None:
        # Create classifiers for each variable
        classifiers = {}
        for var_name, (cls_name, var_config, _) in label_conf.items():
            classifiers[var_name] = Predictor.build(
                cls_name,
                vae.latent_dim,
                conf.hidden_dims,
                conf.dropout,
                **var_config,
                device=device,
            )

        predictor = DeepMultiVariablePredictor(
            vae, classifiers, conf.theta, device=device
        ).to(device)

    # Build slices from label config
    label_slices = {name: slice(*slices) for name, (_, _, slices) in label_conf.items()}

    # Initialize optimizers
    optimizer = torch.optim.Adam(predictor.parameters(), lr=conf.learning_rate)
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
        predictor.freeze_vae()

    # Training loop
    best_train_loss: tuple[int, float] = (0, math.inf)
    best_val_loss: tuple[int, float] = (0, math.inf)

    loss_titles = list(label_conf.keys())
    vae_loss_titles = ["VAE Loss", "Reconstruction Loss", "KL Loss", "Temporal Smoothness"]
    for epoch in range(1, conf.epochs + 1):
        ## Training phase
        predictor.train()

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
            x_hat, z_dist, z, logits = predictor.forward(x, s)

            # Calculate loss
            total_loss, *vae_losses, losses = predictor.loss(
                x, x_hat, z_dist, z, logits, y, s
            )

            optimizer.zero_grad()
            total_loss.backward()

            if conf.max_gradient:
                torch.nn.utils.clip_grad_norm_(
                    predictor.parameters(),
                    max_norm=conf.max_gradient,
                )

            if debug:
                print(f"Gradient: {grad_norm(predictor)}")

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

            grad_norm_sum += grad_norm(predictor)

        batch_cnt = len(train_loader)
        avg_train_loss = total_loss_sum / batch_cnt

        writer.add_scalar(f"{stage_name[0]}/Total Loss", avg_train_loss, epoch)

        for name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(f"{stage_name[0]}/{name}", loss_sum / batch_cnt, epoch)

        for name, loss_sum in zip(vae_loss_titles, vae_loss_sums):
            writer.add_scalar(f"{stage_name[0]}/{name}", loss_sum / batch_cnt, epoch)

        writer.add_scalar(
            f"{stage_name[0]} (Values)/Grad", grad_norm_sum / batch_cnt, epoch
        )

        if avg_train_loss <= best_train_loss[1]:
            best_train_loss = (epoch, avg_train_loss)

        print(f"Train Loss: {avg_train_loss:.4f}")

        ## Validation phase
        predictor.eval()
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
                x_hat, z_dist, z, logits = predictor.forward(x, s)

                # Calculate loss
                total_loss, *vae_losses, losses = predictor.loss(
                    x, x_hat, z_dist, z, logits, y, s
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
        avg_val_loss = total_loss_sum / batch_cnt

        writer.add_scalar(f"{stage_name[1]}/Total Loss", avg_val_loss, epoch)

        for name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(f"{stage_name[1]}/{name}", loss_sum / batch_cnt, epoch)

        for name, loss_sum in zip(vae_loss_titles, vae_loss_sums):
            writer.add_scalar(f"{stage_name[1]}/{name}", loss_sum / batch_cnt, epoch)

        if avg_val_loss <= best_val_loss[1]:
            best_val_loss = (epoch, avg_val_loss)

            save_models(
                "best",
                model_dir,
                predictor,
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
                predictor,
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
        predictor.vae.kl_weight = kl_scheduler.step(predictor.vae.kl_weight)

    predictor.save(model_dir / "final.pth")
    if conf.joint_training:
        predictor.vae.save(model_dir / "vae" / "final.pth")

    print(f"Best Train Loss: {best_train_loss[1]:.4f} (Epoch: {best_train_loss[0]})")
    print(f"Best Val Loss: {best_val_loss[1]:.4f} (Epoch: {best_val_loss[0]})")

    return best_train_loss, best_val_loss


def main():
    parser = ArgumentParser(
        description="Train label prediction on eICU data using VAE latent space"
    )

    parser.add_argument("--model-dir", type=str, default=MODEL_DIR / "prediction")

    cli_args.default(parser)
    cli_args.hyperparameters(parser)

    args = parser.parse_args()

    model_dir: Path = args.model_dir / args.name
    log_dir: Path = LOG_DIR / "prediction" / args.name

    # Create directories if they don't exist
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if args.train_split > 1 or args.train_split < 0:
        raise ValueError("--train-split needs to be between 0 and 1")

    if args.from_config:
        conf = PredictionTrainingConfig.load(args.from_config)
    else:
        conf = PredictionTrainingConfig(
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

    label_config_path: Path = args.label_config or model_dir / "label_config.json"
    if label_config_path.exists():
        with open(label_config_path, "r") as f:
            label_config = json.load(f)
    else:
        label_config = DEFAULT_LABEL_CONFIG

    with open(model_dir / "label_config.json", "w") as f:
        json.dump(label_config, f, indent=2)

    print("Label Configuration:")
    print("-" * 30)
    for name, var_conf in label_config.items():
        print(f"{name:20}: {var_conf}")
    print("-" * 30 + "\n")

    ## Torch Config
    data_generator = torch_deterministic(args.seed)

    if args.debug:
        torch.autograd.set_detect_anomaly(True)

    ## Load and preprocess data
    print("Loading Data...")

    data = eICUDataset(args.data)
    train_subset, val_subset = random_split(
        data, lengths=[conf.train_split, 1 - conf.train_split], generator=data_generator
    )

    train_sampler = eICUImbalancedSampler(train_subset, label_idx=0) # Mortality Rate
    val_sampler = eICUImbalancedSampler(val_subset, label_idx=0) # Mortality Rate
    train_loader = DataLoader(train_subset, batch_size=conf.batch_size, sampler=train_sampler)
    val_loader = DataLoader(val_subset, batch_size=conf.batch_size, sampler=val_sampler)

    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir)

    # Load VAE
    vae, _ = ProbVAE.load(args.vae, args.device)
    vae.save(model_dir / "vae.pth")

    if conf.joint_training:
        (model_dir / "vae").mkdir(parents=True, exist_ok=True)

    print(f"Starting Training on device: {args.device}")
    train_predictor(
        conf,
        label_config,
        train_loader,
        val_loader,
        writer,
        model_dir,
        vae,
        device=args.device,
        debug=args.debug,
    )


def tune():
    parser = ArgumentParser(description="Tune Prediction Hyperparameters with Optuna")

    parser.add_argument(
        "--model-dir", type=str, default=MODEL_DIR / "tune" / "prediction"
    )
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=100)

    cli_args.default(parser)

    args = parser.parse_args()

    model_dir: Path = args.model_dir / args.name
    log_dir: Path = LOG_DIR / "tune" / "prediction" / args.name

    if args.train_split > 1 or args.train_split < 0:
        raise ValueError("--train-split needs to be between 0 and 1")

    ## Label Config
    label_config_path: Path = args.label_config or model_dir / "label_config.json"
    if label_config_path.exists():
        with open(label_config_path, "r") as f:
            label_config = json.load(f)
    else:
        label_config = DEFAULT_LABEL_CONFIG

    with open(model_dir / "label_config.json", "w") as f:
        json.dump(label_config, f, indent=2)

    print("Label Configuration:")
    print("-" * 30)
    for name, var_conf in label_config.items():
        print(f"{name:20}: {var_conf}")
    print("-" * 30 + "\n")

    ## Torch Config
    data_generator = torch_deterministic(args.seed)

    if args.debug:
        torch.autograd.set_detect_anomaly(True)

    ## Load and preprocess data
    print("Loading Data...")

    data = eICUDataset(args.data)
    train_subset, val_subset = random_split(
        data, lengths=[args.train_split, 1 - args.train_split], generator=data_generator
    )

    # Setup Parameter Tuning
    def tuner(trial: Trial, model_dir: Path, log_dir: Path):
        conf = PredictionTrainingConfig(
            epochs=args.epochs,
            batch_size=trial.suggest_categorical(
                "batch_size", [50, 100, 200, 300, 400]
            ),
            train_split=args.train_split,
            learning_rate=trial.suggest_float("learning_rate", 1e-6, 1e-2, log=True),
            decay_factor=trial.suggest_float("decay_factor", 0.9, 1.0),
            decay_steps=trial.suggest_int("decay_steps", 1, 20),
            max_gradient=trial.suggest_float("max_gradient", 0.01, 100, log=True),
            hidden_dims=[
                trial.suggest_int(f"hidden_dim_{i}", 5, 100)
                for i in range(trial.suggest_int("n_layers", 1, 5))
            ],
            dropout=trial.suggest_float("dropout", 0.0, 0.5),
            joint_training=args.joint_training,
            random_seed=args.seed,
            kl_weight=trial.suggest_float("kl_weight", 0.0, 0.01),
            kl_weight_max=trial.suggest_float("kl_weight_max", 0.01, 1.0),
            kl_anneal_time=trial.suggest_int("kl_anneal_time", 50, 800),
            kl_anneal_warmup=trial.suggest_int("kl_anneal_warmup", 0, 50),
            theta=trial.suggest_float("theta", 0.1, 10.0),
        )

        print("Training Configuration:")
        print("-" * 30)
        print(conf.display())
        print("-" * 30 + "\n")

        id = trial.number
        model_dir = model_dir / f"trial_{id}"
        log_dir = log_dir / f"trial_{id}"

        # Create directories if they don't exist
        log_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)

        # Initialize data loader
        train_loader = DataLoader(
            train_subset, shuffle=True, batch_size=conf.batch_size
        )
        val_loader = DataLoader(val_subset, shuffle=True, batch_size=conf.batch_size)

        # Initialize Tensor Board Writer
        writer = SummaryWriter(log_dir)

        # Load VAE
        vae, _ = ProbVAE.load(args.vae, args.device)
        vae.save(model_dir / "vae.pth")

        if conf.joint_training:
            (model_dir / "vae").mkdir(parents=True, exist_ok=True)

        # Run training
        _, val_loss = train_predictor(
            conf,
            label_config,
            train_loader,
            val_loader,
            writer,
            model_dir,
            vae,
            device=args.device,
            debug=False,
            tuner=trial,
        )

        return val_loss[1]

    # Create Optuna study
    study = optuna.create_study(study_name=args.name, direction="minimize")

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
