"""Seperate module containing the CLI args for SOM training to clean up main file and reduce repeated code"""

from argparse import ArgumentParser
from pathlib import Path
from random import randint
import sys

import torch

from ..const import DATA_DIR, MODEL_DIR
from ..models import SOMKernel, GaussianKernel


def default(parser: ArgumentParser):
    """Default Arguments"""

    parser.add_argument("name", help="Name of the Model (for checkpoint saving)")
    parser.add_argument(
        "vae",
        type=Path,
        help="Path to VAE checkpoint which will be used to encode the input data into the feature space",
    )

    parser.add_argument("--model-dir", type=str, default=MODEL_DIR / "som")
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_DIR / "eicu" / "processed" / "data.h5",
        help="Path to the preprocessed eICU data",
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
    parser.add_argument("--debug", action="store_true", help="Enable debugging")


def hyperparameters(parser: ArgumentParser):
    """Hyperparameter arguments"""

    parser.add_argument("--dim-h", type=int, default=10, help="Height of the SOM grid")
    parser.add_argument("--dim-w", type=int, default=10, help="Width of the SOM grid")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.1,
        help="The learning rate for the optimization",
    )
    parser.add_argument(
        "--decay-factor",
        type=float,
        default=0.1,
        help="The decay factor of the learning rate",
    )
    parser.add_argument(
        "--decay-steps",
        type=int,
        default=10,
        help="The number of steps (epochs) after which the decay factor is applied",
    )

    parser.add_argument(
        "--epochs", type=int, default=30, help="Number of epochs for training"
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
        help="Whether to sample from the latent space or use the latent mean as input for the SOM",
    )


def kernel(parser: ArgumentParser, prefix=""):
    """Kernel arguments

    Args:
        prefix (str): Prefix to add to all arguments (useful for reuse in full DSOM training pipeline)
    """

    parser.add_argument(
        f"--{prefix}kernel",
        choices=SOMKernel.subclass_names(),
        default=GaussianKernel.__name__,
        help="Type of kernel to use",
    )

    parser.add_argument(
        f"--{prefix}kernel-weight",
        type=float,
        default=0.25,
        help="[Plus] Weight applied to direct neighbours",
    )

    parser.add_argument(
        f"--{prefix}kernel-sigma",
        type=float,
        default=1.0,
        help="[Gaussian] Initial sigma of the gaussian distribution",
    )

    parser.add_argument(
        f"--{prefix}kernel-decay",
        type=float,
        default=100,
        help="[Gaussian] Decay factor over epochs where larger means slower decay",
    )
