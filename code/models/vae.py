from pathlib import Path
from typing import Self

import torch
from torch import Tensor, nn
from torch.nn.functional import softplus
from torch.distributions import Independent, Normal

from ..const import EPSILON
from .distributions import IndependentNormal


class VAE(nn.Module):
    """Variational Autoencoder Module"""

    _epochs = 0

    def __init__(
        self,
        input_length: int,
        input_channels: int,
        latent_dim: int,
        layer_dims: list[int],
        kl_weight: float,
        dropout: float = 0,
        device: str = "cpu",
    ) -> None:
        """
        Args:
            input_length (int): The length of the input sequence.
            input_channels (int): The number of channels of the input data points.
            latent_dim (int): The dimensionality of the latent embeddings.
            layer_dims (list[int]): A list of dimensions for the hidden layers.
            kl_weight (float): Weight of the regularization term of the ELBO loss.
            dropout (float): Dropout factor for the feed-forward layers of the VAE (Default: 0).
            device (str): The device the model is running on (Default: cpu).
        """

        super(VAE, self).__init__()

        self.input_length = input_length
        self.input_channels = input_channels
        self.latent_dim = latent_dim
        self.layer_dims = layer_dims

        self._initial_kl_weight = kl_weight
        self.kl_weight = kl_weight
        self.dropout = dropout
        self.device = device

        # Build encoder
        layers = []
        current_dim = input_channels
        for dim in layer_dims:
            layers.append(
                nn.Sequential(
                    nn.Linear(current_dim, dim),
                    nn.LeakyReLU(),
                    nn.Dropout(dropout),
                    # nn.BatchNorm1d(dim),
                )
            )
            current_dim = dim

        self.encoder = nn.Sequential(*layers)
        self.latent_mean = nn.Linear(current_dim, latent_dim)
        self.latent_logvar = nn.Linear(current_dim, latent_dim)

        # Build decoder
        layers = []
        current_dim = latent_dim
        for dim in reversed(layer_dims):
            layers.append(
                nn.Sequential(
                    nn.Linear(current_dim, dim),
                    nn.LeakyReLU(),
                    # nn.BatchNorm1d(dim),
                )
            )
            current_dim = dim

        self.decoder = nn.Sequential(*layers)
        self.decoder_mean = nn.Linear(current_dim, input_channels)
        self.decoder_log_var = nn.Linear(current_dim, input_channels)

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Encode the input values

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - Latent mean tensor.
                - Latent log variance tensor.
        """

        x = x.view(-1, self.input_channels)
        h = self.encoder(x)

        mean, log_var = self.latent_mean(h), self.latent_logvar(h)
        return (
            mean.view(-1, self.input_length, self.latent_dim),
            log_var.view(-1, self.input_length, self.latent_dim),
        )

    def decode(self, z: Tensor) -> tuple[Tensor, Tensor]:
        """Decoder that models the likelihood of different inputs given the latent embedding as a multivariate independant normal distribution.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - Distribution mean.
                - Distribution log variance.
        """

        z = z.view(-1, self.latent_dim)  # .clamp(
        # min=-1e10, max=1e10
        # )  # Clamp large values because otherwise decoder can produce NaN values

        h = self.decoder(z)
        mean, log_var = self.decoder_mean(h), self.decoder_log_var(h)

        # Soft Upper and lower bound for log_var (to prevent just learning arbitrary high variance and getting stuck at 0/+inf)
        # TODO: Make upper bound a hyperparameter
        log_var = (
            softplus((10.0 - softplus(10.0 - log_var)) + 100.0) - 100.0
        )  # .clamp(min=-1e2)
        # log_var = torch.clamp(log_var, min=-1e2, max=1e2)

        return (
            mean.view(-1, self.input_length, self.input_channels),
            log_var.view(-1, self.input_length, self.input_channels),
        )

    def sample(self, mean: Tensor, log_var: Tensor) -> Tensor:
        """Reparameterization trick to sample from latent space."""

        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mean + eps * std

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Forward pass through the VAE (For training)

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Reconstructed input mean tensor.
                - Reconstructed input log variance tensor.
                - Latent mean tensor.
                - Latent log variance tensor.
                - Sampled latent space tensor.
        """

        z_mean, z_log_var = self.encode(x)
        z = self.sample(z_mean, z_log_var)

        x_hat_mean, x_hat_log_var = self.decode(z)

        return x_hat_mean, x_hat_log_var, z_mean, z_log_var, z

    def loss(
        self,
        x: torch.Tensor,
        x_hat_mean: torch.Tensor,
        x_hat_log_var: torch.Tensor,
        z_mean: torch.Tensor,
        z_log_var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculate the ELBO loss for the VAE.

        Args:
            x (torch.Tensor): Input tensor in original dimensions.
            x_hat_mean (torch.Tensor): Reconstructed input mean tensor.
            x_hat_log_var (torch.Tensor): Reconstructed input log variance tensor.
            z_mean (torch.Tensor): Latent mean tensor.
            z_log_var (torch.Tensor): Latent log variance tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total ELBO loss tensor.
                - Reconstruction loss tensor.
                - KL divergence loss tensor.
        """

        # Reconstruction loss
        dist = IndependentNormal(x_hat_mean, (0.5 * x_hat_log_var).exp())
        # dist = Normal(x_hat_mean, torch.exp(0.5 * x_hat_log_var))
        log_lh_loss = -torch.mean(dist.log_prob(x))
        # log_lh_loss = nn.functional.mse_loss(x_hat_mean, x)

        # KL divergence loss
        kl_div = (
            -0.5
            * (1 + z_log_var - z_mean.pow(2) - torch.exp(z_log_var))  # .sum(dim=-1)
        ).mean()

        return log_lh_loss + self.kl_weight * kl_div, log_lh_loss, kl_div

    def save(self, path: Path, training_state: dict = {}):
        """Save model to the given path"""

        torch.save(
            {
                "state_dict": self.state_dict(),
                "training_state": training_state,
                "hyperparameters": {
                    "input_length": self.input_length,
                    "input_channels": self.input_channels,
                    "latent_dim": self.latent_dim,
                    "layer_dims": self.layer_dims,
                    "kl_weight": self.kl_weight,
                    "dropout": self.dropout,
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str = "cpu", **overwrite) -> tuple[Self, dict]:
        """Load model checkpoint from file

        Args:
            path (Path): Path to the model checkpoint
            device (str): Device to use for the model
            **overwrite: Overwrite model arguments (see model init, don't overwrite arguments affecting the parameter count)

        Returns: Tuple[Self, dict]: A tuple containing:
            - The model instance,
            - The training state for this checkpoint
        """

        ckp = torch.load(path)
        hyperparameters = {**ckp["hyperparameters"], **overwrite}
        model = cls(**hyperparameters, device=device)
        model.load_state_dict(ckp["state_dict"])

        return model, ckp["training_state"]
