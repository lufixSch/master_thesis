"""Full training pipeline for deep SOM with optional joint training and finetuning"""

import json
import math
from pathlib import Path
from argparse import ArgumentParser
from typing import Any, Literal
from optuna import Trial
import optuna
from tqdm import tqdm
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pool
import sys
from random import randint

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
from .som import train_som, SomTrainingConfig, get_kernel_args
from .prediction import DEFAULT_LABEL_CONFIG
from ..models import (
    ProbVAE,
    SOM,
    DSOM,
    Predictor,
    MultiVariablePredictor,
    SOMKernel,
    PlusKernel,
    EncoderDecoder,
    ConditionalProbVae,
    MultimodalProbVAE,
)
from ..data import eICUDataset, eICUImbalancedSampler
from ..const import LOG_DIR
from . import _dsom_args as cli_args


@dataclass
class DSOMTrainingConfig(TrainingConfig):
    latent_dim: int
    som_dim: tuple[int, int]

    vae_epochs: int
    som_epochs: int
    ft_epochs: int

    learning_rate: float
    decay_factor: float
    decay_steps: int

    ft_learning_rate: float
    ft_decay_factor: float
    ft_decay_steps: int

    sample_z: bool
    skip_connections: bool

    som_learning_rate: float
    som_decay_factor: float
    som_decay_steps: int
    som_kernel: str
    som_kernel_params: dict[str, Any]

    pred_hidden_dims: list[int]

    theta: float
    eta: float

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
    ft_balanced: int | None = None


def _run_dsom_step(
    model: DSOM,
    x: torch.Tensor,
    s: torch.Tensor,
    kernel: SOMKernel,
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

    return model.loss(
        x,
        x_hat,
        z_dist,
        z if sample_z else z_dist.mean,
        kernel.get().to(model.device),
        s,
    )


def train_joint(
    conf: DSOMTrainingConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    writer: SummaryWriter,
    model_dir: Path,
    model: DSOM,
    kernel: SOMKernel,
    device: str = "cpu",
    debug: bool = False,
    tuner: Trial | None = None,
    stage_name: tuple[str, str] = ("Train", "Val"),
):
    optimizer = torch.optim.Adam(model.vae.parameters(), lr=conf.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=conf.decay_steps,
        gamma=conf.decay_factor,
    )

    som_optimizer = torch.optim.Adam(model.som.parameters(), lr=conf.som_learning_rate)
    som_scheduler = torch.optim.lr_scheduler.StepLR(
        som_optimizer,
        step_size=conf.som_decay_steps,
        gamma=conf.som_decay_factor,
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
        "SOM Loss",
        "Commitment Loss",
    ]

    epochs = conf.epochs
    for epoch in range(1, epochs + 1):
        model.train()

        loss_sums = [0.0 for _ in loss_titles]
        grad_norm_sum = 0.0

        # Train Model
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]")
        for i, (x, s, _, _)) in enumerate(pbar):
            x = x.to(device)
            s = s.to(device)

            losses = _run_dsom_step(
                model,
                x,
                s,
                kernel,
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
            som_optimizer.zero_grad()
            loss.backward()

            if conf.max_gradient:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=conf.max_gradient
                )

            if debug:
                print(f"Gradient: {grad_norm(model)}")

            optimizer.step()
            som_optimizer.step()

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

                losses = _run_dsom_step(
                    model,
                    x,
                    s,
                    kernel,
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
        som_scheduler.step()
        model.kl_weight = kl_scheduler.step(model.kl_weight)
        model.ts_weight = ts_scheduler.step(model.ts_weight)

    model.save(model_dir / "final.pth")
    model.vae.save(model_dir / "vae.pth")
    model.som.save(model_dir / "som.pth")

    print(f"Best Train Loss: {best_train_loss[1]:.4f} (Epoch: {best_train_loss[0]})")
    print(f"Best Val Loss: {best_val_loss[1]:.4f} (Epoch: {best_val_loss[0]})")

    return best_train_loss, best_val_loss


def _run_dsom_ft_step(
    model: DSOM,
    x: torch.Tensor,
    s: torch.Tensor,
    y: dict[str, torch.Tensor],
    kernel: SOMKernel,
    epoch: int,
    i_batch: int,
    n_batches: int,
    sample_z: bool,
    debug: bool,
    stage_name: tuple[str, str],
    writer: SummaryWriter | None = None,
):
    x_hat, z_dist, z = model(x, s)
    prediction = model.predict(z if sample_z else z_dist.mean)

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

    return model.ft_loss(
        x,
        x_hat,
        z_dist,
        z if sample_z else z_dist.mean,
        kernel.get().to(model.device),
        prediction,
        y,
        s,
    )


def train_prediction(
    conf: DSOMTrainingConfig,
    label_conf: dict[str, tuple[str, dict[str, Any], tuple[int, int]]],
    train_loader: DataLoader,
    val_loader: DataLoader,
    writer: SummaryWriter,
    model_dir: Path,
    model: DSOM,
    kernel: SOMKernel,
    device: str = "cpu",
    debug: bool = False,
    tuner: Trial | None = None,
    stage_name: tuple[str, str] = ("Finetune", "Finetune (Val)"),
):
    # Save training config for reproducibility
    conf.save(model_dir / "training_config.json", overwrite=True)

    # Build slices from label config
    label_slices = {name: slice(*slices) for name, (_, _, slices) in label_conf.items()}

    # Initialize optimizers
    assert model.predictor is not None, "Predictor required for finetuning!"
    optimizer = torch.optim.Adam(
        [
            {"params": model.vae.parameters()},
            {"params": model.predictor.parameters()},
        ],
        lr=conf.ft_learning_rate,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=conf.ft_decay_steps,
        gamma=conf.ft_decay_factor,
    )

    som_optimizer = torch.optim.Adam(model.som.parameters(), lr=conf.som_learning_rate)
    som_scheduler = torch.optim.lr_scheduler.StepLR(
        som_optimizer,
        step_size=conf.som_decay_steps,
        gamma=conf.som_decay_factor,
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

    pred_loss_titles = list(label_conf.keys())
    loss_titles = [
        "Total Loss",
        "Reconstruction Loss",
        "KL Loss",
        "Temporal Smoothness",
        "SOM Loss",
        "Commitment Loss",
        "Prediction Loss",
    ]

    epochs = conf.ft_epochs
    for epoch in range(1, epochs + 1):
        model.train()

        pred_loss_sums = [0.0 for _ in pred_loss_titles]
        loss_sums = [0.0 for _ in loss_titles]
        grad_norm_sum = 0.0

        # Train Model
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]")
        for i, (x, s, y, _)) in enumerate(pbar):
            x = x.to(device)
            s = s.to(device)
            y = {k: y[:, :, slice].to(device) for k, slice in label_slices.items()}

            *losses, pred_losses = _run_dsom_ft_step(
                model,
                x,
                s,
                y,
                kernel,
                epoch,
                i,
                len(train_loader),
                conf.sample_z,
                debug,
                stage_name,
                writer,
            )
            total_loss = losses[0]  # Total Loss

            if total_loss.isinf().any() or total_loss.isnan().any():
                print("WARNING: skipping batch because of Inf/NaN loss")
                if tuner:
                    raise optuna.exceptions.TrialPruned()
                continue

            optimizer.zero_grad()
            som_optimizer.zero_grad()
            total_loss.backward()

            if conf.max_gradient:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=conf.max_gradient,
                )

            if debug:
                print(f"Gradient: {grad_norm(model)}")

            optimizer.step()
            som_optimizer.step()

            pred_loss_sums = [
                sum + pred_losses[name].item()
                for name, sum in zip(pred_loss_titles, pred_loss_sums)
            ]
            loss_sums = [
                sum + new_loss.item() for sum, new_loss in zip(loss_sums, losses)
            ]
            grad_norm_sum += grad_norm(model)

        batch_cnt = len(train_loader)
        for name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(f"{stage_name[0]}/{name}", loss_sum / batch_cnt, epoch)
        for name, loss_sum in zip(pred_loss_titles, pred_loss_sums):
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

        pred_loss_sums = [0.0 for _ in pred_loss_titles]
        loss_sums = [0.0 for _ in loss_titles]

        with torch.no_grad():
            for i, (x, s, y, _)) in enumerate(val_loader):
                x = x.to(device)
                s = s.to(device)
                y = {k: y[:, :, slice].to(device) for k, slice in label_slices.items()}

                *losses, pred_losses = _run_dsom_ft_step(
                    model,
                    x,
                    s,
                    y,
                    kernel,
                    epoch,
                    i,
                    len(train_loader),
                    conf.sample_z,
                    debug,
                    stage_name,
                    writer,
                )

                pred_loss_sums = [
                    sum + pred_losses[name].item()
                    for name, sum in zip(pred_loss_titles, pred_loss_sums)
                ]
                loss_sums = [
                    sum + new_loss.item() for sum, new_loss in zip(loss_sums, losses)
                ]

        batch_cnt = len(val_loader)
        for loss_name, loss_sum in zip(loss_titles, loss_sums):
            writer.add_scalar(
                f"{stage_name[1]}/{loss_name}", loss_sum / batch_cnt, epoch
            )
        for name, loss_sum in zip(pred_loss_titles, pred_loss_sums):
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
        som_scheduler.step()
        model.kl_weight = kl_scheduler.step(model.kl_weight)
        model.ts_weight = ts_scheduler.step(model.ts_weight)

    model.save(model_dir / "final.pth")
    model.vae.save(model_dir / "vae.pth")
    model.som.save(model_dir / "som.pth")

    print(f"Best Train Loss: {best_train_loss[1]:.4f} (Epoch: {best_train_loss[0]})")
    print(f"Best Val Loss: {best_val_loss[1]:.4f} (Epoch: {best_val_loss[0]})")

    return best_train_loss, best_val_loss


def train_dsom_full(
    conf: DSOMTrainingConfig,
    label_conf: dict[str, tuple[str, dict[str, Any], tuple[int, int]]],
    train_loader: DataLoader,
    val_loader: DataLoader,
    writer: SummaryWriter,
    model_dir: Path,
    skip_vae: bool,
    skip_som: bool,
    skip_joint: bool,
    skip_ft: bool,
    model: DSOM | None = None,
    kernel: SOMKernel | None = None,
    device: str = "cpu",
    debug: bool = False,
    tuner: Trial | None = None,
    balanced_train_loader: DataLoader | None = None,
    balanced_val_loader: DataLoader | None = None,
):
    """
    Train the DSOM model with four-phase training:
    1. Pretrain VAE without clustering loss
    2. Initialize SOM using standard SOM loss
    3. Joint training with full DSOM loss
    4. Finetuning with multi-variable prediction head
    """

    # Initialize Kernel if not provided
    if kernel is None:
        kernel = SOMKernel.build(
            conf.som_kernel, conf.som_dim, **conf.som_kernel_params
        )

    # Initialize Model if not provided
    if model is None:
        x_data_shape = train_loader.dataset[0][0].shape
        s_data_shape = train_loader.dataset[0][1].shape

        # Build VAE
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

            vae = ProbVAE(
                encoder_decoder,
                kl_weight=conf.kl_weight,
                ts_weight=conf.ts_weight,
                device=device,
            ).to(device)

        # Build SOM
        som = SOM(
            dim=conf.som_dim,
            feature_dim=vae.latent_dim,
            device=device,
        ).to(device)

        # Build Predictor
        predictors = {}
        for var_name, (cls_name, var_config, _) in label_conf.items():
            predictors[var_name] = Predictor.build(
                cls_name,
                vae.latent_dim,
                conf.pred_hidden_dims,
                conf.dropout,
                **var_config,
                device=device,
            )

        predictor = MultiVariablePredictor(predictors, device=device).to(device)

        model = DSOM(
            vae,
            som,
            theta=conf.theta,
            predictor=predictor,
            eta=conf.eta,
            device=device,
        ).to(device)

    # Phase 1: Pretrain VAE without clustering loss
    if not skip_vae:
        print("Phase 1: Pretraining VAE without SOM loss")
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
                conf.gate_dropout,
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

        model.save(model_dir / "pretrain.pth")
    else:
        print("Skipping Phase 1")

    # Phase 2: Initialize SOM using standard SOM loss
    if not skip_som:
        print("Phase 2: Initializing SOM using standard SOM loss")
        (model_dir / "som").mkdir(parents=True, exist_ok=True)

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
            kernel,
            model.som,
            device,
            debug,
            stage_name=("SOM Init", "SOM Init (Val)"),
        )

        model.save(model_dir / "som_init.pth")
    else:
        print("Skipping Phase 2")

    # Phase 3: Joint training with full DSOM loss
    if not skip_joint:
        print("Phase 3: Joint training of SOM and VAE")

        train_joint(
            conf,
            train_loader,
            val_loader,
            writer,
            model_dir,
            model,
            kernel,
            device,
            debug,
            tuner,
        )
    else:
        print("Skipping Phase 3")

    # Phase 4: Finetuning with multi-variable prediction head
    if not skip_ft:
        print("Phase 4: Finetuning with multi-variable prediction head")
        (model_dir / "ft").mkdir(parents=True, exist_ok=True)

        if balanced_val_loader and balanced_train_loader:
            print("Using balanced dataset!")

        train_prediction(
            conf,
            label_conf,
            balanced_train_loader or train_loader,
            balanced_val_loader or val_loader,
            writer,
            model_dir / "ft",
            model,
            kernel,
            device,
            debug,
            tuner,
        )
    else:
        print("Skipping Phase 4")


def main():
    parser = ArgumentParser(description="Full training pipeline for deep SOM model")

    cli_args.default(parser)
    cli_args.hyperparameters(parser)
    cli_args.model_specific(parser)
    cli_args.kernel(parser)

    args = parser.parse_args()

    model_dir: Path = Path(args.model_dir) / args.name
    log_dir: Path = LOG_DIR / "dsom" / args.name

    # Create directories if they don't exist
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if args.train_split > 1 or args.train_split < 0:
        raise ValueError("--train-split needs to be between 0 and 1")

    if args.from_config:
        conf = DSOMTrainingConfig.load(args.from_config)
    else:
        conf = DSOMTrainingConfig(
            random_seed=args.seed,
            train_split=args.train_split,
            batch_size=args.batch_size,
            epochs=args.epochs,
            latent_dim=args.latent_dim,
            som_dim=(args.som_dim, args.som_dim),
            vae_epochs=args.vae_epochs,
            som_epochs=args.som_epochs,
            ft_epochs=args.ft_epochs,
            learning_rate=args.learning_rate,
            decay_factor=args.decay_factor,
            decay_steps=args.decay_steps,
            ft_learning_rate=args.ft_learning_rate,
            ft_decay_factor=args.ft_decay_factor,
            ft_decay_steps=args.ft_decay_steps,
            sample_z=args.sample_z,
            skip_connections=args.skip_connections,
            som_learning_rate=args.som_lr,
            som_decay_factor=args.som_decay_factor,
            som_decay_steps=args.som_decay_steps,
            som_kernel=args.som_kernel,
            som_kernel_params=get_kernel_args(args, prefix="som_"),
            pred_hidden_dims=args.pred_hidden_dims,
            theta=args.theta,
            eta=args.eta,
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
            gate_dropout=args.gate_dropout,
            use_static=not args.no_static,
            ft_balanced=args.ft_balanced,
        )

    conf.save(model_dir / "training_config.json", overwrite=True)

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
    data_generator = torch_deterministic(conf.random_seed)

    if args.debug:
        torch.autograd.set_detect_anomaly(True)

    ## Load and preprocess data
    print("Loading Data...")

    data = eICUDataset(Path(args.data))
    train_subset, val_subset = random_split(
        data, lengths=[conf.train_split, 1 - conf.train_split], generator=data_generator
    )

    train_loader = DataLoader(train_subset, shuffle=True, batch_size=conf.batch_size)
    val_loader = DataLoader(val_subset, shuffle=True, batch_size=conf.batch_size)

    balanced_train_loader = None
    balanced_val_loader = None
    if conf.ft_balanced is not None:
        train_sampler = eICUImbalancedSampler(train_subset, label_idx=conf.ft_balanced)
        val_sampler = eICUImbalancedSampler(val_subset, label_idx=conf.ft_balanced)
        balanced_train_loader = DataLoader(
            train_subset, sampler=train_sampler, batch_size=conf.batch_size
        )
        balanced_val_loader = DataLoader(
            val_subset, sampler=val_sampler, batch_size=conf.batch_size
        )

    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir)

    # Load Checkpoint
    checkpoint: Path | None = args.checkpoint
    model = None
    if checkpoint:
        print("Loading Checkpoint...")
        model, _ = DSOM.load(
            checkpoint, theta=conf.theta, eta=conf.eta, device=args.device
        )
        model = model.to(args.device)

    ## Start training
    print(f"Starting Training on device: {args.device}")
    train_dsom_full(
        conf,
        label_config,
        train_loader,
        val_loader,
        writer,
        model_dir,
        args.skip_vae,
        args.skip_som,
        args.skip_joint,
        args.skip_ft,
        model=model,
        device=args.device,
        debug=args.debug,
        balanced_val_loader=balanced_val_loader,
        balanced_train_loader=balanced_train_loader,
    )


def _run_single_batch_job(
    base_model_dir: Path,
    base_log_dir: Path,
    conf: DSOMTrainingConfig,
    label_config: dict,
    data_path: Path,
    run_index: int,
    device: str,
    debug: bool,
    skip_vae: bool,
    skip_som: bool,
    skip_joint: bool,
    skip_ft: bool,
):
    """Execute a single DSOM training run as part of a batch"""
    run_dir = base_model_dir / str(run_index)
    run_log_dir = base_log_dir / str(run_index)

    run_dir.mkdir(parents=True, exist_ok=True)
    run_log_dir.mkdir(parents=True, exist_ok=True)

    conf.save(run_dir / "training_config.json", overwrite=True)

    print(f"\n{'=' * 50}")
    print(f"Run {run_index} with seed {conf.random_seed}")
    print(f"{'=' * 50}\n")

    print("Training Configuration:")
    print("-" * 30)
    print(conf.display())
    print("-" * 30 + "\n")

    with open(run_dir / "label_config.json", "w") as f:
        json.dump(label_config, f, indent=2)

    data_generator = torch_deterministic(conf.random_seed)

    data = eICUDataset(data_path)
    train_subset, val_subset = random_split(
        data,
        lengths=[conf.train_split, 1 - conf.train_split],
        generator=data_generator,
    )

    train_loader = DataLoader(train_subset, shuffle=True, batch_size=conf.batch_size)
    val_loader = DataLoader(val_subset, shuffle=True, batch_size=conf.batch_size)

    balanced_train_loader = None
    balanced_val_loader = None
    if conf.ft_balanced is not None:
        train_sampler = eICUImbalancedSampler(train_subset, label_idx=conf.ft_balanced)
        val_sampler = eICUImbalancedSampler(val_subset, label_idx=conf.ft_balanced)
        balanced_train_loader = DataLoader(
            train_subset, sampler=train_sampler, batch_size=conf.batch_size
        )
        balanced_val_loader = DataLoader(
            val_subset, sampler=val_sampler, batch_size=conf.batch_size
        )

    writer = SummaryWriter(run_log_dir)

    print(f"Starting Training on device: {device}")
    train_dsom_full(
        conf,
        label_config,
        train_loader,
        val_loader,
        writer,
        run_dir,
        skip_vae,
        skip_som,
        skip_joint,
        skip_ft,
        device=device,
        debug=debug,
        balanced_val_loader=balanced_val_loader,
        balanced_train_loader=balanced_train_loader,
    )


def batch():
    """Train a batch of DSOM models"""
    parser = ArgumentParser(description="Batch training pipeline for deep SOM model")

    cli_args.default(parser)
    cli_args.hyperparameters(parser)
    cli_args.model_specific(parser)
    cli_args.kernel(parser)
    cli_args.batch_args(parser)

    args = parser.parse_args()

    base_model_dir: Path = Path(args.model_dir) / args.name
    base_log_dir: Path = LOG_DIR / "dsom" / args.name

    base_model_dir.mkdir(parents=True, exist_ok=True)

    if args.train_split > 1 or args.train_split < 0:
        raise ValueError("--train-split needs to be between 0 and 1")

    if args.from_config:
        base_conf = DSOMTrainingConfig.load(args.from_config)
    else:
        base_conf = DSOMTrainingConfig(
            random_seed=args.seed,
            train_split=args.train_split,
            batch_size=args.batch_size,
            epochs=args.epochs,
            latent_dim=args.latent_dim,
            som_dim=(args.som_dim, args.som_dim),
            vae_epochs=args.vae_epochs,
            som_epochs=args.som_epochs,
            ft_epochs=args.ft_epochs,
            learning_rate=args.learning_rate,
            decay_factor=args.decay_factor,
            decay_steps=args.decay_steps,
            ft_learning_rate=args.ft_learning_rate,
            ft_decay_factor=args.ft_decay_factor,
            ft_decay_steps=args.ft_decay_steps,
            sample_z=args.sample_z,
            skip_connections=args.skip_connections,
            som_learning_rate=args.som_lr,
            som_decay_factor=args.som_decay_factor,
            som_decay_steps=args.som_decay_steps,
            som_kernel=args.som_kernel,
            som_kernel_params=get_kernel_args(args, prefix="som_"),
            pred_hidden_dims=args.pred_hidden_dims,
            theta=args.theta,
            eta=args.eta,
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
            gate_dropout=args.gate_dropout,
            use_static=not args.no_static,
            ft_balanced=args.ft_balanced,
        )

    label_config_path: Path = args.label_config or base_model_dir / "label_config.json"
    if label_config_path.exists():
        with open(label_config_path, "r") as f:
            label_config = json.load(f)
    else:
        label_config = DEFAULT_LABEL_CONFIG

    data_path = Path(args.data)
    device = args.device
    debug = args.debug
    skip_vae = args.skip_vae
    skip_som = args.skip_som
    skip_joint = args.skip_joint
    skip_ft = args.skip_ft

    if args.seeds:
        seeds = args.seeds
        if args.runs != 3:
            print(f"Warning: --runs ({args.runs}) ignored because --seeds provided")
    else:
        seeds = [randint(0, sys.maxsize * 2 + 1) for _ in range(args.runs)]

    configs = []
    for seed in seeds:
        conf_dict = base_conf.__dict__.copy()
        conf_dict["random_seed"] = seed
        configs.append(DSOMTrainingConfig(**conf_dict))

    print(f"Starting batch training with {len(seeds)} runs")
    print(f"Parallel jobs: {args.jobs}\n")

    torch.multiprocessing.set_start_method("spawn")
    with Pool(processes=args.jobs) as pool:
        pool.starmap(
            _run_single_batch_job,
            [
                (
                    base_model_dir,
                    base_log_dir,
                    conf,
                    label_config,
                    data_path,
                    run_index,
                    device,
                    debug,
                    skip_vae,
                    skip_som,
                    skip_joint,
                    skip_ft,
                )
                for run_index, conf in enumerate(configs)
            ],
        )

    batch_summary = {
        "base_config": base_conf.__dict__,
        "seeds": seeds,
    }

    with open(base_model_dir / "batch_summary.json", "w") as f:
        json.dump(batch_summary, f, indent=2)

    print(f"\n{'=' * 50}")
    print("Batch training completed!")
    print(f"{'=' * 50}\n")
