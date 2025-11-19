"""Separate module containing the CLI args for classifier training to clean up main file and reduce repeated code"""

from argparse import ArgumentParser
from pathlib import Path
from random import randint
import sys

import torch

from ..const import DATA_DIR, MODEL_DIR


def default(parser: ArgumentParser):
    """Default Arguments"""
    parser.add_argument("name", help="Name of the Model (for checkpoint saving)")
    parser.add_argument(
        "vae",
        type=Path,
        help="Path to VAE checkpoint which will be used to encode the input data into the feature space",
    )
    parser.add_argument("--model-dir", type=str, default=MODEL_DIR / "classifier")
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_DIR / "eicu" / "processed" / "data.h5",
        help="Path to the preprocessed eICU data",
    )
    parser.add_argument(
        "--label-config",
        type=Path,
        default=DATA_DIR / "eicu" / "processed" / "label_encoding.json",
        help="Path to the label encoding configuration file",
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
    parser.add_argument(
        "--joint-training",
        action="store_true",
        help="Whether to train the VAE and classifier jointly",
    )


def hyperparameters(parser: ArgumentParser):
    """Hyperparameter arguments"""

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
        default=4,
        help="The number of steps (epochs) after which the decay factor is applied",
    )
    parser.add_argument(
        "--max-gradient", type=float, help="Max gradient value for gradient clipping"
    )
    parser.add_argument(
        "--hidden-dims",
        type=int,
        nargs="+",
        default=[100],
        help="List of hidden layer dimensions for the classifier",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout probability for the classifier",
    )

    parser.add_argument(
        "--kl-weight",
        type=float,
        default=0.0,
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

    parser.add_argument("--theta", type=float, default=1, help="Weight for VAE loss")
