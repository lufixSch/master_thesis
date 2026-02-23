import json
import math
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, cast

import torch
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import optuna
from optuna import Trial

from ..data import eICUDataset
from .util import (
    TrainingConfig,
    grad_norm,
    has_invalid_values,
    print_invalid_values,
    torch_deterministic,
    print_losses,
)
from ..models import (
    ProbVAE,
    ConditionalProbVae,
    MultimodalProbVAE,
    EncoderDecoder,
    FCNNEncoderDecoder,
    RnnEncoderDecoder,
    TCNEncoderDecoder,
    RetNetEncoderDecoder,
    MultimodalLstmEncoderDecoder,
    RnnFormerEncoderDecoder,
)
from ..const import MODEL_DIR, LOG_DIR

from . import _vae_args as cli_args


@dataclass
class VaeTrainingConfig(TrainingConfig):
    latent_dim: int

    learning_rate: float
    decay_factor: float
    decay_steps: int

    skip_connections: bool

    kl_weight: float
    kl_weight_max: float
    kl_anneal_time: int
    kl_anneal_warmup: int

    ts_weight: float
    ts_weight_max: float
    ts_anneal_time: int
    ts_anneal_warmup: int

    dropout: float

    encoder_decoder_type: str
    type_specific: dict[str, Any]
    conditional_layers: list[int]

    max_gradient: float | None = None
    norm: Literal["batch", "layer"] | None = None
    conditional: bool = False
    gated: bool = False
    gate_dropout: float = 0.0
    use_static: bool = True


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


def get_type_specific_args(args: Namespace) -> dict[str, Any]:
    """Fetch encoder/decoder specific parameters from cli arguments"""

    if args.type == FCNNEncoderDecoder.__name__:
        return {"layer_dims": args.layer_dims}
    if args.type == RnnEncoderDecoder.__name__:
        return {
            "rnn_type": args.rnn_type,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
        }
    if args.type == MultimodalLstmEncoderDecoder.__name__:
        return {
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "static_layers": args.static_layers,
        }
    if args.type == RnnFormerEncoderDecoder.__name__:
        return {
            "rnn_type": args.rnn_type,
            "hidden_dim": args.hidden_dim,
            "proj_dims": args.proj_dims,
        }
    if args.type == TCNEncoderDecoder.__name__:
        return {
            "layer_dims": args.layer_dims,
            "kernel_size": args.kernel_size,
        }
    if args.type == RetNetEncoderDecoder.__name__:
        return {
            "hidden_dim": args.hidden_dim,
            "proj_dims": args.proj_dims,
            "heads": args.num_heads,
        }

    raise ValueError(f"Unknown EncoderDecoder: {args.type}")


def _run_vae_step(
    model: ProbVAE,
    x: torch.Tensor,
    x_mask: torch.Tensor | None,
    s: torch.Tensor,
    epoch: int,
    i_batch: int,
    n_batches: int,
    debug: bool,
    stage_name: tuple[str, str],
    writer: SummaryWriter | None = None,
):
    x_hat, z_dist, z = model.forward(x, s)

    if writer:
        step = ((epoch - 1) * n_batches) + i_batch
        writer.add_scalar(f"{stage_name[0]} (Values)/X Std", x_hat.std.mean(), step)
        writer.add_scalar(f"{stage_name[0]} (Values)/Z Std", z_dist.std.mean(), step)
        writer.add_scalar(
            f"{stage_name[0]} (Values)/Z Mean (abs)", z_dist.mean.abs().mean(), step
        )

    if (
        has_invalid_values(
            x, x_hat.mean, x_hat.log_var, s, z, z_dist.mean, z_dist.log_var
        )
        or debug
    ):
        print_invalid_values(x=x, x_hat_mean=x_hat.mean, x_hat_log_var=x_hat.log_var)
        print_invalid_values(s=s)
        print_invalid_values(z=z, z_mean=z_dist.mean, z_log_var=z_dist.log_var)

    return model.loss(x, x_hat, z_dist, z, s, x_mask=x_mask)


def train_vae(
    conf: VaeTrainingConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    writer: SummaryWriter,
    model_dir: Path,
    model: ProbVAE | None = None,
    device: str = "cpu",
    debug: bool = False,
    tuner: Trial | None = None,
    stage_name: tuple[str, str] = ("Train", "Val"),
) -> tuple[tuple[int, float], tuple[int, float]]:
    # Save training config for reproducebility
    conf.save(model_dir / "training_config.json", overwrite=True)

    # Initialize Model if not provided
    if model is None:
        x_data_shape = train_loader.dataset[0][0].shape
        s_data_shape = train_loader.dataset[0][1].shape

        encoder_decoder = EncoderDecoder.build(
            conf.encoder_decoder_type,
            input_length=x_data_shape[0],
            input_channels=x_data_shape[1],
            input_channels_static=s_data_shape[0] if conf.use_static else 0,
            latent_dim=conf.latent_dim,
            dropout=conf.dropout,
            norm=conf.norm,
            conditional_dims=conf.conditional_layers,
            skip_con=conf.skip_connections,
            **conf.type_specific,
        )

        if conf.use_static:
            model = (ConditionalProbVae if conf.conditional else MultimodalProbVAE)(
                encoder_decoder,
                kl_weight=conf.kl_weight,
                ts_weight=conf.ts_weight,
                gated=conf.gated,
                gate_dropout=conf.gate_dropout,
                device=device,
            ).to(device)
        else:
            assert not conf.conditional, (
                "Conditional VAE can only be trained if static data is allowed!"
            )
            assert not conf.gated, (
                "Gated Inputs can only be used when Conditional VAE is trained!"
            )

            model = ProbVAE(
                encoder_decoder,
                kl_weight=conf.kl_weight,
                ts_weight=conf.ts_weight,
                device=device,
            ).to(device)

    # Initialize Optimizers
    optimizer = torch.optim.Adam(model.parameters(), lr=conf.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=conf.decay_steps,
        gamma=conf.decay_factor,
    )
    kl_scheduler = LinearKLScheduler(
        m=1 / conf.kl_anneal_time, warmup=conf.kl_anneal_warmup, max=conf.kl_weight_max
    )
    ts_scheduler = LinearKLScheduler(
        m=1 / conf.ts_anneal_time, warmup=conf.ts_anneal_warmup, max=conf.ts_weight_max
    )

    # Training loop
    best_train_loss: tuple[int, float] = (0, math.inf)
    best_val_loss: tuple[int, float] = (0, math.inf)

    loss_titles = [
        "Total Loss",
        "Reconstruction Loss",
        "KL Loss",
        "Temporal Smoothness",
    ]
    for epoch in range(1, conf.epochs + 1):
        ## Training phase
        model.train()
        loss_sums = [0.0 for _ in loss_titles]
        grad_norm_sum = 0.0

        pbar = tqdm(train_loader, desc=f"Training Epoch {epoch}/{conf.epochs}")

        for i, (x, s, _, x_mask) in enumerate(pbar):
            x = x.to(device)
            x_mask = x_mask.to(device)
            s = s.to(device)

            losses = _run_vae_step(
                model,
                x,
                None,
                s,
                epoch,
                i,
                len(train_loader),
                debug,
                stage_name,
                writer,
            )
            loss = losses[0]  # Total Loss

            if debug:
                print_losses(loss_titles, losses)

            if loss.isinf().any() or loss.isnan().any():
                print("WARNING: skipping batch because of Inf/NaN loss")
                if tuner:
                    raise optuna.exceptions.TrialPruned()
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

        batch_cnt = len(train_loader)
        for name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(f"{stage_name[0]}/{name}", loss_sum / batch_cnt, epoch)

        writer.add_scalar(f"{stage_name[0]} (Values)/KL Weight", model.kl_weight, epoch)
        writer.add_scalar(f"{stage_name[0]} (Values)/TS Weight", model.ts_weight, epoch)
        writer.add_scalar(
            f"{stage_name[0]} (Values)/Grad", grad_norm_sum / batch_cnt, epoch
        )

        avg_train_loss = loss_sums[0] / batch_cnt

        if avg_train_loss <= best_train_loss[1]:
            best_train_loss = (epoch, avg_train_loss)

        print(f"Train Loss: {avg_train_loss:.4f}")

        ## Validation phase
        model.eval()
        loss_sums = [0.0 for _ in loss_titles]

        with torch.no_grad():
            for i, (x, s, _, x_mask) in enumerate(val_loader):
                x = x.to(device)
                x_mask = x_mask.to(device)
                s = s.to(device)

                losses = _run_vae_step(
                    model,
                    x,
                    None,
                    s,
                    epoch,
                    i,
                    len(val_loader),
                    debug,
                    stage_name,
                )

                if debug:
                    print_losses(loss_titles, losses)

                loss_sums = [
                    sum + new_loss.item() for sum, new_loss in zip(loss_sums, losses)
                ]

        batch_cnt = len(val_loader)
        for name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(f"{stage_name[1]}/{name}", loss_sum / batch_cnt, epoch)

        avg_val_loss = loss_sums[0] / batch_cnt

        if avg_val_loss <= best_val_loss[1]:
            best_val_loss = (epoch, avg_val_loss)

            model.save(
                model_dir / "best.pth",
                training_state={
                    "epoch": epoch,
                    "kl_weight": model.kl_weight,
                    "ts_weight": model.ts_weight,
                    "lr": scheduler.get_last_lr()[0],
                },
            )

        print(f"Val Loss: {avg_val_loss:.4f}")

        # Save model checkpoint
        if epoch % 10 == 0:
            model.save(
                model_dir / f"epoch_{epoch}.pth",
                training_state={
                    "epoch": epoch,
                    "kl_weight": model.kl_weight,
                    "ts_weight": model.ts_weight,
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
        model.kl_weight = kl_scheduler.step(model.kl_weight)
        model.ts_weight = ts_scheduler.step(model.ts_weight)

    model.save(
        model_dir / "final.pth",
    )

    print(f"Best Train Loss: {best_train_loss[1]:.4f} (Epoch: {best_train_loss[0]})")
    print(f"Best Val Loss: {best_val_loss[1]:.4f} (Epoch: {best_val_loss[0]})")

    return best_train_loss, best_val_loss


def main():
    parser = ArgumentParser(description="Train VAE on eICU data")

    parser.add_argument("--model-dir", type=str, default=MODEL_DIR / "vae")
    parser.add_argument(
        "--from-config",
        type=Path,
        default=None,
        help="Load training configuration from JSON file. All training options provided to as command line argument will be ignored",
    )

    cli_args.default(parser)
    cli_args.hyperparameters(parser)
    cli_args.model_specific(parser)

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
            conditional=args.conditional,
            gated=args.gated,
            use_static=not args.no_static,
            max_gradient=args.max_gradient,
            norm=args.norm,
            random_seed=args.seed,
            train_split=args.train_split,
            epochs=args.epochs,
            batch_size=args.batch_size,
            latent_dim=args.latent_dim,
            learning_rate=args.learning_rate,
            decay_factor=args.decay_factor,
            decay_steps=args.decay_steps,
            skip_connections=args.skip_connections,
            kl_weight=args.kl_weight,
            kl_weight_max=args.kl_weight_max,
            kl_anneal_time=args.kl_anneal_time,
            kl_anneal_warmup=args.kl_anneal_warmup,
            ts_weight=args.ts_weight,
            ts_weight_max=args.ts_weight_max,
            ts_anneal_time=args.ts_anneal_time,
            ts_anneal_warmup=args.ts_anneal_warmup,
            dropout=args.dropout,
            encoder_decoder_type=args.type,
            type_specific=get_type_specific_args(args),
            conditional_layers=args.conditional_layers,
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


def suggest_layer_dims(
    name: str,
    min: int,
    max: int,
    dims: list[int],
    trial: Trial,
):
    """Dynamically build layers array for parameter tuning"""

    n_layers = trial.suggest_int(f"{name}_n_layers", min, max)

    return [
        trial.suggest_categorical(f"{name}_layer_{i}", dims) for i in range(n_layers)
    ]


def get_type_specific_ranges(args: Namespace, trial: Trial) -> dict[str, Any]:
    """Build encoder/decoder specific parameter variations for parameter tuning"""

    if args.type == FCNNEncoderDecoder.__name__:
        return {
            "layer_dims": [1000]  # suggest_layer_dims(
            #     "layer_dims", 1, 5, [50, 100, 200, 400, 600, 800, 1000], trial
            # )
        }
    if args.type == RnnEncoderDecoder.__name__:
        return {
            "rnn_type": "lstm",  # trial.suggest_categorical("rnn_type", ["lstm", "rnn", "gru"]),
            "hidden_dim": 800,  # trial.suggest_categorical(
            # "hidden_dim", [100, 200, 400, 600, 800]
            # ),
            "num_layers": 2,  # trial.suggest_int("num_layers", 1, 8),
        }
    if args.type == RnnFormerEncoderDecoder.__name__:
        return {
            "rnn_type": "lstm",  # trial.suggest_categorical("rnn_type", ["lstm", "rnn", "gru"]),
            "hidden_dim": trial.suggest_categorical(
                "hidden_dim", [50, 100, 200, 400, 600, 800]
            ),
            "proj_dims": suggest_layer_dims(
                "proj_dims", 1, 4, [50, 100, 400, 800, 1200, 1600, 2000], trial
            ),
        }
    if args.type == TCNEncoderDecoder.__name__:
        return {
            "layer_dims": suggest_layer_dims(
                "layer_dims", 1, 5, [50, 100, 200, 400, 600, 800, 1000], trial
            ),
            "kernel_size": trial.suggest_categorical(
                "kernel_size", [2, 4, 8, 16, 32, 64]
            ),
        }
    if args.type == RetNetEncoderDecoder.__name__:
        return {
            "hidden_dim": trial.suggest_categorical(
                "hidden_dim", [64, 128, 256, 512, 768, 1024]
            ),
            "proj_dims": suggest_layer_dims(
                "proj_dims_layers", 1, 4, [64, 128, 256, 512, 1024, 2048], trial
            ),
            "heads": trial.suggest_categorical("heads", [1, 2, 4, 8]),
        }

    raise ValueError(f"Unknown EncoderDecoder: {args.type}")


def tune():
    parser = ArgumentParser(description="Tune VAE Hyperparameters with Optuna")

    parser.add_argument("--model-dir", type=str, default=MODEL_DIR / "tune" / "vae")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=100)

    cli_args.default(parser)
    # cli_args.model_specific(parser)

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

    data = eICUDataset(args.data)
    train_subset, val_subset = random_split(
        data, lengths=[args.train_split, 1 - args.train_split]
    )

    # Setup Parameter Tuning
    def tuner(trial: Trial, model_dir: Path, log_dir: Path):
        conf = VaeTrainingConfig(
            random_seed=args.seed,
            train_split=args.train_split,
            batch_size=50,  # trial.suggest_int("batch_size", 20, 300),
            epochs=args.epochs,
            latent_dim=50,  # trial.suggest_categorical("latent_dim", [20, 30, 50, 100, 120]),
            learning_rate=0.0001,  # trial.suggest_float("learning_rate", 1e-5, 3e-3),
            decay_factor=1,  # trial.suggest_float("decay_factor", 0.9, 1.0),
            decay_steps=5,  # trial.suggest_int("decay_steps", 1, 20),
            skip_connections=True,  # trial.suggest_categorical(
            #    "skip_connections", [True, False]
            # ),
            kl_weight=0.3,  # trial.suggest_float("kl_weight", 0, 1e-2),
            kl_weight_max=0.3,  # trial.suggest_float("kl_weight_max", 0.01, 1.0),
            kl_anneal_time=200,  # trial.suggest_int("kl_anneal_time", 50, 800),
            kl_anneal_warmup=10,  # trial.suggest_int("kl_anneal_warmup", 0, 50),
            ts_weight=0,  # trial.suggest_float("kl_weight", 0, 1),
            ts_weight_max=0,  # trial.suggest_float("kl_weight_max", 0.01, 1.0),
            ts_anneal_time=200,  # trial.suggest_int("kl_anneal_time", 50, 800),
            ts_anneal_warmup=0,  # trial.suggest_int("kl_anneal_warmup", 0, 50),
            dropout=0.1,  # trial.suggest_categorical("dropout", [0, 0.1, 0.2, 0.3, 0.4, 0.5]),
            encoder_decoder_type=args.type,
            conditional_layers=suggest_layer_dims(
                "conditional_layers", 1, 4, [5, 10, 20, 40, 80, 100, 200, 400], trial
            ),
            type_specific=get_type_specific_ranges(args, trial),
            max_gradient=20,  # trial.suggest_categorical(
            #     "max_gradient", [0.1, 0.5, 1.0, 20.0, 50.0, None]
            # ),
            norm="layer",  # cast(
            #     Literal["batch", "layer"] | None,
            #     trial.suggest_categorical("norm", ["layer", None]),
            # ),
            conditional=args.conditional,
            gated=args.gated,
            gate_dropout=args.gate_dropout,
            use_static=not args.no_static,
        )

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

        _, val_loss = train_vae(
            conf,
            train_loader,
            val_loader,
            writer,
            model_dir=model_dir,
            device=args.device,
            debug=False,
            tuner=trial,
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
