from pathlib import Path
from typing import Any, Literal, Self

import torch
from torch import Tensor, nn
from torch.nn.functional import softplus

from .distributions import IndependentNormal
from .base import Model
from .encoder_decoder import EncoderDecoder


class VAE(Model):
    """VAE base class to reduce repeating implementations"""

    kl_weight: float

    base: EncoderDecoder

    latent_mean: nn.Module
    latent_logvar: nn.Module

    def __init__(
        self,
        base: EncoderDecoder,
        kl_weight: float,
        device: str = "cpu",
    ) -> None:
        super(VAE, self).__init__()

        self.base = base

        self._initial_kl_weight = kl_weight
        self.kl_weight = kl_weight
        self.device = device

    @property
    def latent_dim(self):
        return self.base.latent_dim

    @property
    def input_length(self):
        return self.base.input_length

    @property
    def input_channels(self):
        return self.base.input_channels

    @property
    def dropout(self):
        return self.base.dropout

    def _model_latent_distribution(self, h: Tensor) -> IndependentNormal:
        """Models the latent representation of the input from the encoder output

        Args:
            h (torch.Tensor): Encoder output

        Returns:
            IndependentNormal: Latent distribution
        """

        mean, log_var = self.latent_mean(h), self.latent_logvar(h)
        return IndependentNormal(
            mean.view(-1, self.base.input_length, self.base.latent_dim),
            log_var.view(-1, self.base.input_length, self.base.latent_dim),
        )

    @property
    def hyperparameters(self) -> dict[str, Any]:
        """Dictionary containing all hyperparameter needed to initialize the model"""

        return {
            "base": self.base.hyperparameters,
            "kl_weight": self._initial_kl_weight,
            "model_type": {
                "error": "mse" if isinstance(self, MseVAE) else "prob",
                "base": self.base.__class__.__name__,
            },
        }

    @classmethod
    def load(cls, path: Path, device: str = "cpu", **overwrite) -> tuple[Self, dict]:
        """Load model checkpoint from file

        Args:
            path (Path): Path to the model checkpoint
            device (str): Device to use for the model
            **overwrite: Overwrite VAE model arguments (see model init, don't overwrite arguments affecting the parameter count)

        Returns: Tuple[Self, dict]: A tuple containing:
            - The model instance,
            - The training state for this checkpoint
        """

        assert cls.__name__ != "VAE", "Method can not be called on VAE baseclass!"

        ckp = torch.load(path)
        hyperparameters = {**ckp["hyperparameters"], **overwrite}

        model = cls.from_hyperparameters(**hyperparameters, device=device)
        model.load_state_dict(ckp["state_dict"])

        return model, ckp["training_state"]

    @classmethod
    def from_hyperparameters(
        cls,
        base: dict[str, Any],
        model_type: dict[str, Any],
        device: str = "cpu",
        **kwargs,
    ) -> Self:
        """Initialize VAE just from Hyperparameters

        This will initialize the correct Encoder/Decoder model based on `model_type`

        Raises error if this is called on the `VAE` base class. Error type must be chosen manually
        """

        assert cls.__name__ != "VAE", "Method can not be called on VAE baseclass!"

        base_name = model_type["base"]
        base_class = EncoderDecoder.build(base_name, **base)

        return cls(base_class, **kwargs, device=device)


class MseVAE(VAE):
    """Wrapper class to build a VAE with MSE for reconstruction error from any EncoderDecoder model"""

    def __init__(
        self,
        base: EncoderDecoder,
        kl_weight: float,
        device: str = "cpu",
    ) -> None:
        super(MseVAE, self).__init__(base, kl_weight, device)

        self.latent_mean = nn.Linear(base.encoder_out_dim, base.latent_dim)
        self.latent_logvar = nn.Linear(base.encoder_out_dim, base.latent_dim)

        self.out_proj = nn.Linear(base.decoder_out_dim, base.input_channels)

    def encode(self, x: Tensor) -> IndependentNormal:
        """Encode the input values

        Returns:
            IndependentNormal: Latent distribution
        """

        h = self.base.encode(x)
        return self._model_latent_distribution(h)

    def decode(self, z: Tensor) -> Tensor:
        """Decoder that models the likelihood of different inputs given the latent embedding as a multivariate independant normal distribution.

        Returns:
            torch.Tensor: The reconstructed input:
        """

        h = self.base.decode(z)

        return self.out_proj(h).view(
            -1, self.base.input_length, self.base.input_channels
        )

    def forward(self, x: Tensor) -> tuple[Tensor, IndependentNormal, Tensor]:
        """Forward pass through the VAE (For training)

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Reconstructed tensor.
                - Latent distribution
                - Sampled latent space tensor.
        """

        z = self.encode(x)
        z_sample = z.sample()

        x_hat = self.decode(z_sample)

        return x_hat, z, z_sample

    def loss(
        self, x: torch.Tensor, x_hat: torch.Tensor, z: IndependentNormal
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculate the ELBO loss for the VAE.

        Args:
            x (torch.Tensor): Input tensor in original dimensions.
            x_hat (torch.Tensor): Reconstructed input tensor.
            z (IndependentNormal): Latent distribution

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total ELBO loss tensor.
                - Reconstruction loss tensor.
                - KL divergence loss tensor.
        """

        # Reconstruction loss
        mse_loss = nn.functional.mse_loss(x_hat, x)

        # KL divergence loss
        kl_div = z.kl_div().mean()

        return mse_loss + self.kl_weight * kl_div, mse_loss, kl_div


class ProbVAE(VAE):
    """Wrapper class to build VAE with log probability as reconstruction error from any EncoderDecoder model"""

    def __init__(
        self,
        base: EncoderDecoder,
        kl_weight: float,
        device: str = "cpu",
    ) -> None:
        super(ProbVAE, self).__init__(base, kl_weight, device)

        self.latent_mean = nn.Linear(base.encoder_out_dim, base.latent_dim)
        self.latent_logvar = nn.Linear(base.encoder_out_dim, base.latent_dim)

        self.decoder_mean = nn.Linear(base.decoder_out_dim, base.input_channels)
        self.decoder_log_var = nn.Linear(base.decoder_out_dim, base.input_channels)

    def encode(self, x: Tensor) -> IndependentNormal:
        """Encode the input values

        Returns:
            IndependentNormal: Latent distribution
        """

        h = self.base.encode(x)
        return self._model_latent_distribution(h)

    def decode(self, z: Tensor) -> IndependentNormal:
        """Decoder that models the likelihood of different inputs given the latent embedding as a multivariate independant normal distribution.

        Returns:
            IndependentNormal: Reconstruction space distribution
        """

        h = self.base.decode(z)
        return self._model_decoder_distribution(h)

    def _model_decoder_distribution(self, h: Tensor) -> IndependentNormal:
        """Models the likelihood of different inputs given the latent embedding as a multivariate independant normal distribution from the decoder output

        Args:
            h (torch.Tensor): Decoder output

        Returns:
            IndependentNormal: Distribution
        """

        mean, log_var = self.decoder_mean(h), self.decoder_log_var(h)

        # Soft Upper and lower bound for log_var (to prevent just learning arbitrary high variance and getting stuck at 0/+inf)
        # TODO: Make upper bound a hyperparameter
        log_var = (10.0 - softplus(10.0 - log_var)).clamp(min=-1e2)
        # log_var = torch.clamp(log_var, min=-1e2, max=1e2)

        return IndependentNormal(
            mean.view(-1, self.base.input_length, self.base.input_channels),
            log_var.view(-1, self.base.input_length, self.base.input_channels),
        )

    def forward(self, x: Tensor) -> tuple[IndependentNormal, IndependentNormal, Tensor]:
        """Forward pass through the VAE (For training)

        Returns:
            Tuple[IndependentNormal, IndependentNormal, torch.Tensor]: A tuple containing:
                - Distribution modeling the reconstruction space given the latent representation
                - Distribution modeling the latent space given the input
                - Sampled latent space tensor.
        """

        z = self.encode(x)
        z_sample = z.sample()

        x_hat = self.decode(z_sample)

        return x_hat, z, z_sample

    def loss(
        self,
        x: torch.Tensor,
        x_hat: IndependentNormal,
        z: IndependentNormal,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculate the ELBO loss for the VAE.

        Args:
            x (torch.Tensor): Input tensor in original dimensions.
            x_hat (IndependentNormal): Distribution modeling the reconstruction space given the latent sample
            z (IndependentNormal): Distribution modeling the latent space given the input

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total ELBO loss tensor.
                - Reconstruction loss tensor.
                - KL divergence loss tensor.
        """

        # Reconstruction loss
        log_lh_loss = -torch.mean(x_hat.log_prob(x))

        # KL divergence loss
        kl_div = z.kl_div().mean()

        return log_lh_loss + self.kl_weight * kl_div, log_lh_loss, kl_div
