import math
from pathlib import Path
from argparse import ArgumentParser
from typing import Any, Literal
from optuna import Trial
import optuna
from tqdm import tqdm
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter


from .util import (
    grad_norm,
    has_invalid_values,
    print_invalid_values,
    print_losses,
    torch_deterministic,
    TrainingConfig,
)
from .vae import LinearKLScheduler, train_vae, VaeTrainingConfig, get_type_specific_args
from .som import train_som, SomTrainingConfig
from ..models import (
    DPSOM,
    ProbVAE,
    PlusKernel,
    EncoderDecoder,
    ConditionalProbVae,
    MultimodalProbVAE,
)
from ..data import eICUDataset
from ..const import LOG_DIR
from ..plot import savefig, som_grid
from . import _dpsom_args as cli_args


@dataclass
class DPSOMTrainingConfig(TrainingConfig):
    latent_dim: int
    som_dim: tuple[int, int]

    vae_epochs: int
    som_epochs: int

    learning_rate: float
    decay_factor: float
    decay_steps: int

    sample_z: bool
    skip_connections: bool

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
    use_static: bool = True


def _run_dpsom_step(
    model: DPSOM,
    x: torch.Tensor,
    s: torch.Tensor,
    p_target: torch.Tensor,
    epoch: int,
    i_batch: int,
    n_batches: int,
    sample_z: bool,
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

    return model.loss(x, x_hat, z_dist, z if sample_z else z_dist.mean, p_target)


def train_dpsom(
    conf: DPSOMTrainingConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    writer: SummaryWriter,
    model_dir: Path,
    model: DPSOM,
    device: str = "cpu",
    debug: bool = False,
    tuner: Trial | None = None,
    stage_name: tuple[str, str] = ("Train", "Val"),
):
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
    ts_scheduler = LinearKLScheduler(
        m=1 / conf.ts_anneal_time, warmup=conf.ts_anneal_warmup, max=conf.ts_weight_max
    )

    best_train_loss: tuple[int, float] = (0, math.inf)
    best_val_loss: tuple[int, float] = (0, math.inf)

    loss_titles = [
        "Total Loss",
        "Reconstruction Loss",
        "KL Loss",
        "Temporal Smoothness",
        "Commitment Loss",
        "Soft SOM Loss",
    ]

    epochs = conf.epochs
    for epoch in range(1, epochs + 1):
        model.train()

        loss_sums = [0.0 for _ in loss_titles]
        grad_norm_sum = 0.0

        # Compute target distribution
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Target Distribution]")

        with torch.no_grad():
            q_all = []

            for x, s, _ in pbar:
                x = x.to(device)
                s = s.to(device)

                _, z_dist, z = model(x, s)
                q_all.append(model.soft_assignment(z if conf.sample_z else z_dist.mean))

            q_all = torch.concat(q_all)
            target_p = model.target_distribution(q_all)

        # print(q_all.shape)
        # print(target_p.shape)
        # som_grid(q_all[:10, -1, :].cpu().numpy(), dim=conf.som_dim)
        # savefig(model_dir / "q.pdf", close=True)
        # som_grid(target_p[:10, -1, :].cpu().numpy(), dim=conf.som_dim)
        # savefig(model_dir / "target_p.pdf", close=True)

        # Compute target distribution (Val)
        pbar = tqdm(
            val_loader, desc=f"Epoch {epoch}/{epochs} [Val Target Distribution]"
        )

        with torch.no_grad():
            q_all = []

            for batch, _, _ in pbar:
                x = batch.to(device)
                _, z_dist, z = model(x)
                q_all.append(model.soft_assignment(z if conf.sample_z else z_dist.mean))

            target_p_val = model.target_distribution(torch.concat(q_all))

        # Train Model
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]")
        for i, (x, s, _, _)) in enumerate(pbar):
            x = x.to(device)
            s = s.to(device)

            losses = _run_dpsom_step(
                model,
                x,
                s,
                target_p[i * conf.batch_size : (i + 1) * conf.batch_size],
                epoch,
                i,
                len(train_loader),
                conf.sample_z,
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

        # Validation phase
        model.eval()

        loss_sums = [0.0 for _ in loss_titles]
        with torch.no_grad():
            for i, (x, s, _, _)) in enumerate(val_loader):
                x = x.to(device)
                s = s.to(device)

                losses = _run_dpsom_step(
                    model,
                    x,
                    s,
                    target_p_val[i * conf.batch_size : (i + 1) * conf.batch_size],
                    epoch,
                    i,
                    len(train_loader),
                    conf.sample_z,
                    debug,
                    stage_name,
                    writer,
                )

                loss_sums = [
                    sum + new_loss.item() for sum, new_loss in zip(loss_sums, losses)
                ]

        batch_cnt = len(val_loader)
        for loss_name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(
                f"{stage_name[1]}/{loss_name}", loss_sum / batch_cnt, epoch
            )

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
        print("-" * 50)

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


def train_dpsom_full(
    conf: DPSOMTrainingConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    writer: SummaryWriter,
    model_dir: Path,
    skip_vae: bool,
    skip_som: bool,
    model: DPSOM | None = None,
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
            vae = (ConditionalProbVae if conf.conditional else MultimodalProbVAE)(
                encoder_decoder,
                kl_weight=conf.kl_weight,
                ts_weight=conf.ts_weight,
                gated=conf.gated,
                device=device,
            ).to(device)
        else:
            assert not conf.conditional, (
                "Conditional VAE can only be trained if static data is allowed!"
            )
            assert not conf.gated, (
                "Gated Inputs can only be used when Conditional VAE is trained!"
            )

            vae = ProbVAE(
                encoder_decoder,
                kl_weight=conf.kl_weight,
                ts_weight=conf.ts_weight,
                device=device,
            ).to(device)

        model = DPSOM(
            vae,
            som_dim=(conf.som_dim[0], conf.som_dim[1]),
            alpha=conf.alpha,
            beta=conf.beta,
            gamma=conf.gamma,
            theta=conf.theta,
            device=device,
        ).to(device)

    # Phase 1: Pretrain VAE without clustering loss
    if not skip_vae:
        print("Phase 1: Pretraining VAE without clustering loss")
        (model_dir / "vae").mkdir(parents=True, exist_ok=True)

        train_vae(
            VaeTrainingConfig(
                conf.random_seed,
                conf.train_split,
                conf.batch_size,
                conf.vae_epochs,
                conf.latent_dim,
                conf.learning_rate,
                conf.decay_factor,
                conf.decay_steps,
                conf.skip_connections,
                conf.kl_weight,
                conf.kl_weight_max,
                conf.kl_anneal_time,
                conf.kl_anneal_warmup,
                conf.ts_weight,
                conf.ts_weight_max,
                conf.ts_anneal_time,
                conf.ts_anneal_warmup,
                conf.dropout,
                conf.encoder_decoder_type,
                conf.type_specific,
                conf.conditional_layers,
                conf.max_gradient,
                conf.norm,
                conf.conditional,
                conf.gated,
                conf.use_static,
            ),
            train_loader,
            val_loader,
            writer,
            model_dir / "vae",
            model.vae,
            device,
            debug,
            stage_name=("Pretrain", "Pretrain (Val)"),
        )
    else:
        print("Skipping Phase 1")

    # Phase 2: Initialize SOM using standard SOM loss
    if not skip_som:
        print("Phase 2: Initializing SOM using standard SOM loss")
        (model_dir / "som").mkdir(parents=True, exist_ok=True)

        # Freeze VAE
        for param in model.vae.parameters():
            param.requires_grad = False

        train_som(
            SomTrainingConfig(
                conf.random_seed,
                conf.train_split,
                conf.batch_size,
                conf.som_epochs,
                conf.som_dim,
                conf.som_learning_rate,
                conf.som_decay_factor,
                conf.som_decay_steps,
                conf.sample_z,
                PlusKernel.__name__,
                {"weight": 0.25},
                conf.max_gradient,
            ),
            train_loader,
            val_loader,
            writer,
            model_dir / "som",
            model.vae,
            None,
            model.psom.som,
            device,
            debug,
            stage_name=("SOM Init", "SOM Init (Val)"),
        )

        # Unfreeze VAE
        for param in model.vae.parameters():
            param.requires_grad = True
    else:
        print("Skipping Phase 2")

    # Phase 3: Joint training with full DPSOM loss
    if conf.epochs <= 0:
        print("Skipping Phase 3")
        return

    print("Phase 3: Joint training with full DPSOM loss")

    train_dpsom(
        conf, train_loader, val_loader, writer, model_dir, model, device, debug, tuner
    )


def main():
    parser = ArgumentParser(description="Train DPSOM model")

    cli_args.default(parser)
    cli_args.hyperparameters(parser)
    cli_args.model_specific(parser)

    args = parser.parse_args()

    model_dir: Path = Path(args.model_dir) / args.name
    log_dir: Path = LOG_DIR / "dpsom" / args.name

    # Create directories if they don't exist
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if args.train_split > 1 or args.train_split < 0:
        raise ValueError("--train-split needs to be between 0 and 1")

    if args.from_config:
        conf = DPSOMTrainingConfig.load(args.from_config)
    else:
        conf = DPSOMTrainingConfig(
            random_seed=args.seed,
            train_split=args.train_split,
            batch_size=args.batch_size,
            epochs=args.epochs,
            latent_dim=args.latent_dim,
            som_dim=(args.som_dim, args.som_dim),
            vae_epochs=args.vae_epochs,
            som_epochs=args.som_epochs,
            learning_rate=args.learning_rate,
            decay_factor=args.decay_factor,
            decay_steps=args.decay_steps,
            sample_z=args.sample_z,
            skip_connections=args.skip_connections,
            som_learning_rate=args.som_lr,
            som_decay_factor=args.som_decay_factor,
            som_decay_steps=args.som_decay_steps,
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
            theta=args.theta,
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
            max_gradient=args.max_gradient,
            norm=args.norm,
            conditional=args.conditional,
            gated=args.gated,
            use_static=not args.no_static,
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

    data = eICUDataset(Path(args.data))
    train_subset, val_subset = random_split(
        data, lengths=[conf.train_split, 1 - conf.train_split], generator=data_generator
    )

    train_loader = DataLoader(train_subset, shuffle=False, batch_size=conf.batch_size)
    val_loader = DataLoader(val_subset, shuffle=False, batch_size=conf.batch_size)

    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir)

    ## Load/Initialize Model
    print("Loading Model...")

    model = None
    if args.from_vae:
        vae, _ = ProbVAE.load(args.from_vae, args.device)
        model = DPSOM(
            vae,
            (conf.som_dim[0], conf.som_dim[1]),
            conf.alpha,
            conf.beta,
            conf.gamma,
            conf.theta,
            args.device,
        )
        model.to(args.device)

        # Save VAE checkpoint for reproducebility
        (model_dir / "vae").mkdir(parents=True, exist_ok=True)
        vae.save(model_dir / "vae" / "final.pth")

        # Adjust config
        conf.latent_dim = vae.latent_dim
        conf.dropout = vae.dropout

        # Skip VAE pretraining
        args.skip_vae = True
    elif args.checkpoint:
        model, _ = DPSOM.load(
            Path(args.checkpoint),
            beta=conf.beta,
            gamma=conf.gamma,
            theta=conf.theta,
            dropout=conf.dropout,
            kl_weight=conf.kl_weight,
            device=args.device,
        )
        model.to(args.device)

    ## Start training
    print(f"Starting Training on device: {args.device}")
    train_dpsom_full(
        conf,
        train_loader,
        val_loader,
        writer,
        model_dir,
        args.skip_vae,
        args.skip_som,
        model,
        device=args.device,
        debug=args.debug,
    )
