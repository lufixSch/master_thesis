"""Seperate module containing the CLI args for DSOM training to clean up main file and reduce repeated code"""

from argparse import ArgumentParser
from pathlib import Path
from random import randint
import sys

import torch

from ..models import EncoderDecoder, FCNNEncoderDecoder
from ..const import DATA_DIR, MODEL_DIR
from ._vae_args import model_specific
from ._som_args import kernel as som_kernel

__all__ = ["default", "hyperparameters", "model_specific", "kernel", "batch_args"]


def default(parser: ArgumentParser):
    """Default Arguments"""

    parser.add_argument("name", help="Name of the Model (for checkpoint saving)")

    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR / "dsom")
    parser.add_argument(
        "--data",
        type=str,
        default=DATA_DIR / "eicu" / "processed" / "data.h5",
        help="Path to the preprocessed eICU data",
    )
    parser.add_argument(
        "--label-config",
        type=Path,
        help="Path to the label configuration file (Will search in the model directory or create new by default)",
    )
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
        default=randint(0, sys.maxsize * 2 + 1),
        help="Seed for pseudo random processes. (Default: Random)",
    )
    parser.add_argument(
        "-c",
        "--checkpoint",
        type=str,
        help="Checkpoint from which to initialize the model",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debugging")
    parser.add_argument("--skip-vae", action="store_true", help="Skip VAE pretraining")
    parser.add_argument(
        "--skip-som", action="store_true", help="Skip SOM initialization"
    )
    parser.add_argument("--skip-joint", action="store_true", help="Skip joint training")
    parser.add_argument(
        "--skip-ft", action="store_true", help="Skip SOM initialization"
    )
    parser.add_argument(
        "--conditional",
        action="store_true",
        help="Use Conditional VAE architecture",
    )
    parser.add_argument(
        "--gated",
        action="store_true",
        help="Use gated input to VAE encoder and decoder (Only works when `--conditional` is set)",
    )

    parser.add_argument(
        "--no-static",
        action="store_true",
        help="Don't use static data when training the VAE",
    )

    parser.add_argument(
        "--ft-balanced",
        type=int,
        help="Index specifying which label to use for finetuning with balanced data (if none is provided unbalanced dataset will be used)",
    )


def hyperparameters(parser: ArgumentParser):
    """Hyperparameter arguments"""

    parser.add_argument("--latent-dim", type=int, default=50, help="Latent dimension")
    parser.add_argument(
        "--som-dim", type=int, default=10, help="Height and width of the SOM grid"
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of epochs for joint training"
    )
    parser.add_argument(
        "--vae-epochs",
        type=int,
        default=50,
        help="Number of epochs for VAE pretraining",
    )
    parser.add_argument(
        "--som-epochs",
        type=int,
        default=30,
        help="Number of epochs for SOM initialization",
    )
    parser.add_argument(
        "--ft-epochs",
        type=int,
        default=30,
        help="Number of epochs for finetuning",
    )
    parser.add_argument(
        "--batch-size", type=int, default=100, help="Batch size for training"
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.85,
        help="Percent (0 to 1) of data to use for Training (The remainder is used for validation, Default: 0.85)",
    )
    parser.add_argument(
        "--max-gradient", type=float, help="Max gradient value for gradient clipping"
    )
    parser.add_argument(
        "--sample-z",
        action="store_true",
        help="Whether to sample from the latent space or use the latent mean as input for the PSOM",
    )
    parser.add_argument(
        "--type",
        choices=EncoderDecoder.subclass_names(),
        default=FCNNEncoderDecoder.__name__,
        help="Type of the Encoder/Decoder network in the VAE",
    )

    parser.add_argument(
        "--som-lr",
        type=float,
        default=0.1,
        help="Learning rate for SOM during any of the training phases",
    )
    parser.add_argument(
        "--som-decay-factor",
        type=float,
        default=0.5,
        help="Decay factor for SOM during any of the training phases",
    )
    parser.add_argument(
        "--som-decay-steps",
        type=float,
        default=10,
        help="Number of epochs after which the decay factor is applied for SOM during any ot the training phases",
    )

    parser.add_argument(
        "--pred-hidden-dims",
        type=int,
        nargs="+",
        default=[10],
        help="List of hidden layer dimensions for each predictor",
    )

    parser.add_argument("--theta", type=float, default=1, help="Weight for VAE loss")
    parser.add_argument(
        "--eta", type=float, default=1, help="Weight for prediction loss"
    )

    parser.add_argument(
        "--skip-connections",
        action="store_true",
        help="Use residual connections",
    )

    parser.add_argument(
        "--kl-weight",
        type=float,
        default=0,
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
        "--ts-weight",
        type=float,
        default=0,
        help="Initial weight of the temporal smoothness loss",
    )
    parser.add_argument(
        "--ts-weight-max",
        type=float,
        default=1.0,
        help="Maximum weight of the temporal smoothness loss",
    )
    parser.add_argument(
        "--ts-anneal-time",
        type=int,
        default=200,
        help="How many epochs it should take for the TS weight to increase by one",
    )
    parser.add_argument(
        "--ts-anneal-warmup",
        type=int,
        default=10,
        help="Number of epochs before the TS weight is increased the first time",
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.3,
        help="Dropout factor for the feed-forward layers of the VAE",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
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
        default=5,
        help="The number of steps (epochs) after which the decay factor is applied",
    )

    parser.add_argument(
        "--ft-learning-rate",
        type=float,
        default=1e-4,
        help="The learning rate for the optimization during finetuning",
    )
    parser.add_argument(
        "--ft-decay-factor",
        type=float,
        default=0.99,
        help="The decay factor of the learning rate during finetuning",
    )
    parser.add_argument(
        "--ft-decay-steps",
        type=int,
        default=5,
        help="The number of steps (epochs) after which the decay factor is applied during finetuning",
    )

    parser.add_argument(
        "--norm",
        type=str,
        choices=["batch", "layer"],
        help="Adds layer- or batchnorm to encoder",
    )
    parser.add_argument(
        "--conditional-layers",
        type=int,
        nargs="+",
        default=[],
        help="Dimensions of the hidden layers for embedding the static data as condition (Only used when `--conditional` is set)",
    )

    parser.add_argument(
        "--gate-dropout",
        type=float,
        default=0.0,
        help="Dropout in the GRN (Only used when `--gated` is set)",
    )


def kernel(parser: ArgumentParser):
    """SOM Kernel arguments"""

    som_kernel(parser, prefix="som-")


def batch_args(parser: ArgumentParser):
    """Batch training arguments"""

    parser.add_argument(
        "--runs", type=int, default=3, help="Number of training runs to execute"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="List of seeds to use for each run (overrides --runs)",
    )
    parser.add_argument("--jobs", type=int, default=1, help="Number of parallel jobs")
