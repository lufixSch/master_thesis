from typing import Literal, TypeAlias

from torch import Tensor, nn
import torch
from .base import ResidualBlock, NormVariant
from .encoder_decoder import EncoderDecoder


class FcnnBlock(ResidualBlock):
    """Single FCNN Block"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float | None = None,
        norm: NormVariant | None = None,
        residual_con: bool = False,
    ) -> None:
        super().__init__(in_dim, out_dim, dropout, norm, residual_con)

        self.network = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LeakyReLU(),
            self.Dropout(dropout or 0),
            self.Norm(out_dim),
        )

    def _forward(self, x: Tensor) -> Tensor:
        return self.network(x)


class FCNNEncoderDecoder(EncoderDecoder):
    def __init__(
        self,
        input_length: int,
        input_channels: int,
        input_channels_static: int,
        latent_dim: int,
        layer_dims: list[int],
        dropout: float = 0,
        norm: Literal["batch", "layer"] | None = None,
        skip_con: bool = False,
        conditional_dims: list[int] = [],
        **_,  # Drop not required parameters
    ) -> None:
        """
        Args:
            input_length (int): The length of the input sequence.
            input_channels (int): The number of channels of the input data points.
            input_channels_static (int): The number of channels of the static input data.
            latent_dim (int): The dimensionality of the latent embeddings.
            layer_dims (list[int]): A list of dimensions for the hidden layers.
            dropout (float): Dropout factor for the feed-forward layers of the VAE (Default: 0).
            norm ("batch" | "layer" | None): Optionally add layer- or batchnorm to encoder (Default: None).
            skip_con (bool): Whether to use residual connections for each block or not.
            conditional_dims (list[int]): A list of dimensions for the hidden layers of the conditional projection.
        """

        super(FCNNEncoderDecoder, self).__init__()

        self.latent_dim = latent_dim
        self.input_channels = input_channels
        self.input_channels_static = input_channels_static
        self.input_length = input_length

        self.layer_dims = layer_dims
        self.conditional_dims = conditional_dims
        self.norm = norm
        self.dropout = dropout
        self.skip_con = skip_con

        # Build conditional embedder
        self.cond_proj_out_dim = 0
        if input_channels_static:
            self.cond_proj, self.cond_proj_out_dim = self.build_mlp(
                input_channels_static,
                conditional_dims,
            )

        # Build encoder
        self.encoder = nn.Sequential()
        current_dim = input_channels + self.cond_proj_out_dim
        for dim in layer_dims:
            self.encoder.append(FcnnBlock(current_dim, dim, dropout, norm, skip_con))
            current_dim = dim

        self.encoder_out_dim = current_dim

        # Build decoder
        self.decoder = nn.Sequential()
        current_dim = latent_dim + self.cond_proj_out_dim
        for dim in reversed(layer_dims):
            self.decoder.append(FcnnBlock(current_dim, dim, None, norm, skip_con))
            current_dim = dim

        self.decoder_out_dim = current_dim

    def embedd_cond(self, c: Tensor) -> Tensor:
        assert self.input_channels_static > 0

        return self.cond_proj(c)

    def encode(self, x: Tensor, s: Tensor | None = None, c: Tensor | None = None):
        if self.input_channels_static:
            if c is not None:
                c = c.unsqueeze(1).repeat(1, x.shape[1], 1)
            else:
                c = torch.zeros(x.shape[0], x.shape[1], self.cond_proj_out_dim).to(
                    x.device
                )

            x = torch.concat([x, c], dim=-1)

        return self.encoder(x)

    def decode(self, z: Tensor, c: Tensor | None = None):
        if self.input_channels_static:
            if c is not None:
                c = c.unsqueeze(1).repeat(1, z.shape[1], 1)
            else:
                c = torch.zeros(z.shape[0], z.shape[1], self.cond_proj_out_dim).to(
                    z.device
                )

            z = torch.concat([z, c], dim=-1)

        return self.decoder(z), None

    @property
    def hyperparameters(self):
        return {
            "input_length": self.input_length,
            "input_channels": self.input_channels,
            "input_channels_static": self.input_channels_static,
            "latent_dim": self.latent_dim,
            "layer_dims": self.layer_dims,
            "dropout": self.dropout,
            "norm": self.norm,
            "skip_con": self.skip_con,
            "conditional_dims": self.conditional_dims,
        }
