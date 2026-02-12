"""Seperate module containing the CLI args for VAE training to clean up main file and reduce repeated code"""

from argparse import ArgumentParser
from random import randint
import sys
import torch

from ..const import DATA_DIR
from ..models import EncoderDecoder, FCNNEncoderDecoder


def default(parser: ArgumentParser):
    """Default Arguments"""

    parser.add_argument("name", help="Name of the Model (for checkpoint saving)")

    parser.add_argument(
        "--data",
        type=str,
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
        "--seed",
        type=int,
        default=randint(0, sys.maxsize * 2 + 1),
        help="Seed for pseudo random processes. (Default: Random)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debugging (Verbose logging, Autograd anomaly detection)",
    )

    parser.add_argument(
        "--type",
        choices=EncoderDecoder.subclass_names(),
        default=FCNNEncoderDecoder.__name__,
        help="Type of the Encoder/Decoder network in the VAE",
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.85,
        help="Percent (0 to 1) of data to use for Training (The remainder is used for validation, Default: 0.85)",
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of epochs for joint training"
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


def hyperparameters(parser: ArgumentParser):
    """Hyberparameter arguments"""

    parser.add_argument(
        "--batch-size", type=int, default=300, help="Batch size for training"
    )
    parser.add_argument(
        "--max-gradient", type=float, help="Max gradient value for gradient clipping"
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.5,
        help="Dropout factor for the feed-forward layers of the VAE",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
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
        "--skip-connections",
        action="store_true",
        help="Use residual connections",
    )

    parser.add_argument(
        "--kl-weight",
        type=float,
        default=1e-7,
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
        "--latent-dim", type=int, default=100, help="Dimensions of the latent space"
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



def model_specific(parser: ArgumentParser):
    """Model specific hyperparameters"""

    # FCNN Specific
    parser.add_argument(
        "--layer-dims",
        type=int,
        nargs="+",
        default=[500, 500, 2000],
        help="[FCNN, TCM] Dimensions of the hidden layers in the VAE",
    )

    # RNN Specific
    parser.add_argument(
        "--rnn-type",
        choices=["lstm", "rnn", "gru"],
        default="rnn",
        help="[(Hybrid) RNN] Type of RNN to use",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=800,
        help="[(Hybrid) RNN, RetNet] Dimension of the hidden staten in the RNN layers",
    )
    parser.add_argument(
        "--num-layers", type=int, default=3, help="[RNN] Number of layers to use"
    )

    # RetNet
    parser.add_argument(
        "--num-heads",
        type=int,
        default=5,
        help="[RetNet] Number of heads for Multi-Scale Retention",
    )

    # Multimodal LSTM Specific
    parser.add_argument(
        "--static-layers",
        type=int,
        nargs="+",
        default=[250],
        help="[Multimodal LSTM] Dimensions of the hidden layers for processing the static data",
    )

    # Hybrid RNN Specific
    parser.add_argument(
        "--proj-dims",
        type=int,
        nargs="+",
        default=[2000],
        help="[Hybrid RNN, RetNet] Dimensions of the hidden layers in the feed-forward block",
    )

    # TCM Specific
    parser.add_argument(
        "--kernel-size",
        type=int,
        default=4,
        help="[TCM] Size of the kernel for the convolutional layers",
    )
