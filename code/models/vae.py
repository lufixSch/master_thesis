from pathlib import Path
from typing import Any, Literal, Self
from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn
from torch.nn.functional import softplus

from .distributions import IndependentNormal
from .base import Model


class EncoderDecoder(Model, ABC):
    """Base class for Encoder/Decoder models used to build a VAE"""

    _type_name: str

    input_length: int
    input_channels: int

    latent_dim: int

    encoder_out_dim: int
    decoder_out_dim: int

    dropout: float

    @classmethod
    def subclass_names(cls) -> list[str]:
        """List of class names of all subclasses of the `EncoderDecoder` class"""

        return [cl.__name__ for cl in EncoderDecoder.__subclasses__()]

    @classmethod
    def build(cls, class_name: str, **kwargs) -> "EncoderDecoder":
        """Build specific EncoderDecoder model from its type string"""

        for cl in EncoderDecoder.__subclasses__():
            if cl.__name__ != class_name:
                continue

            return cl(**kwargs)

        raise ValueError(f"Invalid Encoder/Decoder Class: {class_name}")

    @abstractmethod
    def encode(self, x: Tensor) -> Tensor:
        """Encode the input values

        Args:
            x (torch.Tensor): Input tensor [B x T x N]

        Returns:
            torch.Tensor: Latent tensor [(B * T) x encoder_out_dim] or [B x T x encoder_out_dim]
        """

        raise NotImplementedError()

    @abstractmethod
    def decode(self, z: Tensor) -> Tensor:
        """Decode the latent vector

        Args:
            z (torch.Tensor): Latent tensor [B x T x D]

        Returns:
            torch.Tensor: Output tensor [(B * T) x decoder_out_dim] or [B x T x decoder_out_dim]
        """

        raise NotImplementedError()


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

    def _model_latent_distribution(self, h: Tensor) -> tuple[Tensor, Tensor]:
        """Models the latent representation of the input from the encoder output

        Args:
            h (torch.Tensor): Encoder output

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - Distribution mean.
                - Distribution log variance.
        """

        mean, log_var = self.latent_mean(h), self.latent_logvar(h)
        return (
            mean.view(-1, self.base.input_length, self.base.latent_dim),
            log_var.view(-1, self.base.input_length, self.base.latent_dim),
        )

    def sample(self, mean: Tensor, log_var: Tensor) -> Tensor:
        """Reparameterization trick to sample from latent space."""

        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mean + eps * std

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

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Encode the input values

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - Latent mean tensor.
                - Latent log variance tensor.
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

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Forward pass through the VAE (For training)

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Reconstructed tensor.
                - Latent mean tensor.
                - Latent log variance tensor.
                - Sampled latent space tensor.
        """

        z_mean, z_log_var = self.encode(x)
        z = self.sample(z_mean, z_log_var)

        x_hat = self.decode(z)

        return x_hat, z_mean, z_log_var, z

    def loss(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        z_mean: torch.Tensor,
        z_log_var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculate the ELBO loss for the VAE.

        Args:
            x (torch.Tensor): Input tensor in original dimensions.
            x_hat (torch.Tensor): Reconstructed input tensor.
            z_mean (torch.Tensor): Latent mean tensor.
            z_log_var (torch.Tensor): Latent log variance tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total ELBO loss tensor.
                - Reconstruction loss tensor.
                - KL divergence loss tensor.
        """

        # Reconstruction loss
        mse_loss = nn.functional.mse_loss(x_hat, x)

        # KL divergence loss
        kl_div = (
            -0.5
            * (1 + z_log_var - z_mean.pow(2) - torch.exp(z_log_var))  # .sum(dim=-1)
        ).mean()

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

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Encode the input values

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - Latent mean tensor.
                - Latent log variance tensor.
        """

        h = self.base.encode(x)
        return self._model_latent_distribution(h)

    def decode(self, z: Tensor) -> tuple[Tensor, Tensor]:
        """Decoder that models the likelihood of different inputs given the latent embedding as a multivariate independant normal distribution.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - Distribution mean.
                - Distribution log variance.
        """

        h = self.base.decode(z)
        return self._model_decoder_distribution(h)

    def _model_decoder_distribution(self, h: Tensor) -> tuple[Tensor, Tensor]:
        """Models the likelihood of different inputs given the latent embedding as a multivariate independant normal distribution from the decoder output

        Args:
            h (torch.Tensor): Decoder output

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - Distribution mean.
                - Distribution log variance.
        """

        mean, log_var = self.decoder_mean(h), self.decoder_log_var(h)

        # Soft Upper and lower bound for log_var (to prevent just learning arbitrary high variance and getting stuck at 0/+inf)
        # TODO: Make upper bound a hyperparameter
        log_var = (10.0 - softplus(10.0 - log_var)).clamp(min=-1e2)
        # log_var = torch.clamp(log_var, min=-1e2, max=1e2)

        return (
            mean.view(-1, self.base.input_length, self.base.input_channels),
            log_var.view(-1, self.base.input_length, self.base.input_channels),
        )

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

        # KL divergence loss
        kl_div = (
            -0.5
            * (1 + z_log_var - z_mean.pow(2) - torch.exp(z_log_var))  # .sum(dim=-1)
        ).mean()

        return log_lh_loss + self.kl_weight * kl_div, log_lh_loss, kl_div


class FCNNEncoderDecoder(EncoderDecoder):
    def __init__(
        self,
        input_length: int,
        input_channels: int,
        latent_dim: int,
        layer_dims: list[int],
        dropout: float = 0,
        norm: Literal["batch", "layer"] | None = None,
        **_,  # Drop not required parameters
    ) -> None:
        """
        Args:
            input_length (int): The length of the input sequence.
            input_channels (int): The number of channels of the input data points.
            latent_dim (int): The dimensionality of the latent embeddings.
            layer_dims (list[int]): A list of dimensions for the hidden layers.
            dropout (float): Dropout factor for the feed-forward layers of the VAE (Default: 0).
            norm ("batch" | "layer" | None): Optionally add layer- or batchnorm to encoder (Default: None).
        """

        super(FCNNEncoderDecoder, self).__init__()

        self.latent_dim = latent_dim
        self.input_channels = input_channels
        self.input_length = input_length

        self.layer_dims = layer_dims
        self.norm = norm
        self.dropout = dropout

        # Build encoder
        layers = []
        current_dim = input_channels
        for dim in layer_dims:
            layer = [
                nn.Linear(current_dim, dim),
                nn.LeakyReLU(),
                nn.Dropout(dropout),
            ]

            if norm == "batch":
                layer.append(nn.BatchNorm1d(dim))
            elif norm == "layer":
                layer.append(nn.LayerNorm(dim))

            layers.append(nn.Sequential(*layer))
            current_dim = dim

        self.encoder = nn.Sequential(*layers)
        self.encoder_out_dim = current_dim

        # Build decoder
        layers = []
        current_dim = latent_dim
        for dim in reversed(layer_dims):
            layer = [
                nn.Linear(current_dim, dim),
                nn.LeakyReLU(),
            ]

            if norm == "batch":
                layer.append(nn.BatchNorm1d(dim))
            elif norm == "layer":
                layer.append(nn.LayerNorm(dim))

            layers.append(nn.Sequential(*layer))
            current_dim = dim

        self.decoder = nn.Sequential(*layers)
        self.decoder_out_dim = current_dim

    def encode(self, x: Tensor) -> Tensor:
        x = x.view(-1, self.input_channels)
        return self.encoder(x)

    def decode(self, z: Tensor) -> Tensor:
        z = z.view(-1, self.latent_dim)  # .clamp(
        # min=-1e10, max=1e10
        # )  # Clamp large values because otherwise decoder can produce NaN values

        return self.decoder(z)

    @property
    def hyperparameters(self) -> dict[str, Any]:
        return {
            "input_length": self.input_length,
            "input_channels": self.input_channels,
            "latent_dim": self.latent_dim,
            "layer_dims": self.layer_dims,
            "dropout": self.dropout,
            "norm": self.norm,
        }


class RnnEncoderDecoder(EncoderDecoder):
    """RNN-based encoder/decoder module for VAE"""

    def __init__(
        self,
        input_length: int,
        input_channels: int,
        latent_dim: int,
        rnn_type: Literal["lstm", "rnn", "gru"],
        hidden_dim: int,
        num_layers: int,
        dropout: float = 0,
        norm: Literal["batch", "layer"] | None = None,
        **_,  # Drop not required parameters
    ) -> None:
        """
        Args:
            input_length (int): The length of the input sequence.
            input_channels (int): The number of channels of the input data points.
            latent_dim (int): The dimensionality of the latent embeddings.
            rnn_type ("lstm" | "rnn" | "gru"): Type of RNN to use
            hidden_dim (int): Dimension of the hidden state in the RNN.
            num_layers (int): Number of RNN layers.
            dropout (float): Dropout factor for the encoder.
            norm ("batch" | "layer" | None): Optionally add layer- or batchnorm to encoder (Default: None).
        """
        super(RnnEncoderDecoder, self).__init__()

        self.rnn_type = rnn_type
        self.latent_dim = latent_dim
        self.input_channels = input_channels
        self.input_length = input_length
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.norm_type = norm

        RNN = (
            nn.LSTM
            if rnn_type == "lstm"
            else nn.RNN
            if rnn_type == "rnn"
            else nn.GRU
            if rnn_type == "gru"
            else None
        )

        if RNN is None:
            raise ValueError(
                f"rnn_type must be either 'lstm', 'rnn' or 'gru'. '{rnn_type}' is not a valid value!"
            )

        # Encoder RNN
        self.encoder = RNN(
            input_size=input_channels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.encoder_out_dim = hidden_dim

        self.norm = (
            nn.LayerNorm(hidden_dim)
            if norm == "layer"
            else nn.BatchNorm1d(hidden_dim)
            if norm == "batch"
            else None
        )

        # Decoder LSTM
        self.decoder = RNN(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.decoder_out_dim = hidden_dim

    def encode(self, x: Tensor) -> Tensor:
        h, _ = self.encoder(x)

        if self.norm:
            h = self.norm(h)

        return h  # .contiguous().view(-1, self.hidden_dim)

    def decode(self, z: Tensor) -> Tensor:
        h, _ = self.decoder(z)

        return h  # .contiguous().view(-1, self.hidden_dim)

    @property
    def hyperparameters(self) -> dict[str, Any]:
        return {
            "rnn_type": self.rnn_type,
            "input_length": self.input_length,
            "input_channels": self.input_channels,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "norm": self.norm_type,
        }


class HybridRnnEncoderDecoder(EncoderDecoder):
    """RNN-based encoder/decoder module with interleaved fully connected layers for VAE"""

    def __init__(
        self,
        input_length: int,
        input_channels: int,
        latent_dim: int,
        rnn_type: Literal["lstm", "rnn", "gru"],
        hidden_dim: int,
        proj_dims: list[int],
        dropout: float,
        skip_con: bool,
        norm: Literal["batch", "layer"] | None = None,
        **_,  # Drop not required parameters
    ) -> None:
        """
        Args:
            input_length (int): The length of the input sequence.
            input_channels (int): The number of channels of the input data points.
            latent_dim (int): The dimensionality of the latent embeddings.
            rnn_type ("lstm" | "rnn" | "gru"): Type of RNN to use
            hidden_dim (int): Hidden dimension for the RNN layers.
            proj_dims (list[int]): A list of dimensions for the hidden layers of the feed-forward block (Also defines the number of layers).
            dropout (float): Dropout factor for the encoder.
            skip_con (bool): Whether to use skip connections or not.
            norm ("batch" | "layer" | None): Optionally add layer- or batchnorm to encoder (Default: None).
        """
        super(HybridRnnEncoderDecoder, self).__init__()

        assert len(proj_dims) > 0, "Model requires at least one layer."

        self.rnn_type = rnn_type
        self.latent_dim = latent_dim
        self.input_channels = input_channels
        self.input_length = input_length
        self.hidden_dim = hidden_dim
        self.proj_dims = proj_dims
        self.dropout = dropout
        self.skip_con = skip_con
        self.norm = norm

        RNN = (
            nn.LSTM
            if rnn_type == "lstm"
            else nn.RNN
            if rnn_type == "rnn"
            else nn.GRU
            if rnn_type == "gru"
            else None
        )

        if RNN is None:
            raise ValueError(
                f"rnn_type must be either 'lstm', 'rnn' or 'gru'. '{rnn_type}' is not a valid value!"
            )

        Norm = (
            nn.BatchNorm1d
            if norm == "batch"
            else nn.LayerNorm
            if norm == "layer"
            else None
        )

        # Encoder RNN
        self.encoder_proj = self._build_proj_layer(
            input_channels, hidden_dim, None, None
        )

        self.encoder_rnn_layers = nn.ModuleList([])
        self.encoder_rnn_norm = nn.ModuleList([])
        self.encoder_ffn_layers = nn.ModuleList([])
        self.encoder_ffn_norm = nn.ModuleList([])

        # TODO: Fix for multiple layers of different size
        for proj_dim in proj_dims:
            self.encoder_rnn_layers.append(
                RNN(hidden_dim, hidden_dim, batch_first=True)
            )

            if Norm:
                self.encoder_rnn_norm.append(Norm(hidden_dim))
                self.encoder_ffn_norm.append(Norm(hidden_dim))

            self.encoder_ffn_layers.append(
                nn.Sequential(
                    self._build_proj_layer(hidden_dim, proj_dim, dropout, None),
                    self._build_proj_layer(proj_dim, hidden_dim, dropout, None),
                )
            )

        self.encoder_out_dim = hidden_dim

        # Decoder RNN
        self.decoder_proj = self._build_proj_layer(latent_dim, hidden_dim, None, None)

        self.decoder_rnn_layers = nn.ModuleList([])
        self.decoder_rnn_norm = nn.ModuleList([])
        self.decoder_ffn_layers = nn.ModuleList([])
        self.decoder_ffn_norm = nn.ModuleList([])

        for proj_dim in reversed(proj_dims):
            self.decoder_rnn_layers.append(
                RNN(hidden_dim, hidden_dim, batch_first=True)
            )

            if Norm:
                self.decoder_rnn_norm.append(Norm(hidden_dim))
                self.decoder_ffn_norm.append(Norm(hidden_dim))

            self.decoder_ffn_layers.append(
                nn.Sequential(
                    self._build_proj_layer(hidden_dim, proj_dim, None, None),
                    self._build_proj_layer(proj_dim, hidden_dim, None, None),
                )
            )

        self.decoder_out_dim = hidden_dim

    @classmethod
    def _build_proj_layer(
        cls,
        in_dim: int,
        out_dim: int,
        dropout: float | None,
        norm: type[nn.Module] | None,
    ) -> nn.Module:
        """Build up or down projection with dropout and optional normalization"""

        proj_layers = [nn.Linear(in_dim, out_dim), nn.LeakyReLU()]

        if dropout:
            proj_layers.append(nn.Dropout(dropout))

        if norm:
            proj_layers.append(norm(out_dim))

        return nn.Sequential(*proj_layers)

    def encode(self, x: Tensor) -> Tensor:
        x = self.encoder_proj(x)

        for i, (rnn, proj) in enumerate(
            zip(self.encoder_rnn_layers, self.encoder_ffn_layers)
        ):
            x_identity = x

            if self.norm:
                x = self.encoder_rnn_norm[i](x)

            y, _ = rnn(x)

            if self.skip_con:
                y = y + x_identity

            y_identity = y

            if self.norm:
                y = self.encoder_ffn_norm[i](y)

            x = proj(y)

            if self.skip_con:
                x = x + y_identity

        return x  # .contiguous().view(-1, self.hidden_dim)

    def decode(self, z: Tensor) -> Tensor:
        z = self.decoder_proj(z)

        for i, (rnn, proj) in enumerate(
            zip(self.decoder_rnn_layers, self.decoder_ffn_layers)
        ):
            z_identity = z

            if self.norm:
                z = self.decoder_rnn_norm[i](z)

            y, _ = rnn(z)

            if self.skip_con:
                y = y + z_identity

            y_identity = y

            if self.norm:
                y = self.decoder_ffn_norm[i](y)

            z = proj(y)

            if self.skip_con:
                z = z + y_identity

        return z  # .contiguous().view(-1, self.hidden_dim)

    @property
    def hyperparameters(self) -> dict[str, Any]:
        return {
            "rnn_type": self.rnn_type,
            "input_length": self.input_length,
            "input_channels": self.input_channels,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "proj_dims": self.proj_dims,
            "dropout": self.dropout,
            "skip_con": self.skip_con,
            "norm": self.norm,
        }
