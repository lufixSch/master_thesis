from typing import Literal, TypeAlias

from torch import Tensor, nn
import torch
from .base import ResidualBlock, NormVariant
from .encoder_decoder import EncoderDecoder

RNNVariant: TypeAlias = Literal["lstm", "rnn", "gru"]


class RnnBlock(ResidualBlock):
    """Single RNN Block"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float | None = None,
        norm: NormVariant | None = None,
        residual_con: bool = False,
        rnn_type: RNNVariant = "rnn",
        hidden_dim: int | None = None,
    ) -> None:
        # set residual_con to False to skip residual connection implementation from `ModelBlock`
        super().__init__(in_dim, out_dim, dropout, norm, False)

        hidden_dim = hidden_dim or in_dim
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
            raise ValueError(f"Unsupported RNN type: {rnn_type}")

        self.rnn_residual_con = residual_con

        # Linear projection to project input into hidden dimension
        self.in_proj = (
            nn.Linear(in_dim, hidden_dim) if in_dim != hidden_dim else nn.Identity()
        )

        self.rnn = RNN(hidden_dim, hidden_dim, batch_first=True)
        self.norm = self.Norm(hidden_dim)
        self.out_proj = (
            nn.Linear(hidden_dim, out_dim) if out_dim != hidden_dim else nn.Identity()
        )

    def _forward(
        self, x: Tensor, h: tuple[Tensor, Tensor] | Tensor | None = None
    ) -> Tensor:
        x = self.in_proj(x)

        if h is None:
            if isinstance(self.rnn, nn.LSTM):
                h = (
                    torch.rand(1, x.shape[0], x.shape[-1]).to(x.device),
                    torch.rand(1, x.shape[0], x.shape[-1]).to(x.device),
                )
            else:
                h = torch.rand(1, x.shape[0], x.shape[-1]).to(x.device)

        y, _ = self.rnn(self.norm(x), h)

        if self.rnn_residual_con:
            y = y + x

        return self.out_proj(y)


class RnnFormerBlock(ResidualBlock):
    """Transformer like block using an RNN instead of Attention"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float | None = None,
        norm: NormVariant | None = None,
        residual_con: bool = False,
        rnn_type: RNNVariant = "rnn",
        hidden_dim: int | None = None,
        proj_dim: int | None = None,
    ) -> None:
        # set residual_con to False to skip residual connection implementation from `ModelBlock`
        super().__init__(in_dim, out_dim, dropout, norm, False)

        hidden_dim = hidden_dim or in_dim
        proj_dim = proj_dim or 4 * hidden_dim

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
            raise ValueError(f"Unsupported RNN type: {rnn_type}")

        # Linear projection to project input into hidden dimension
        self.in_proj = (
            nn.Linear(in_dim, hidden_dim) if in_dim != hidden_dim else nn.Identity()
        )

        # Linear projection to allow residual connections even with mismatched dimensions
        self.rnn_residual_con = residual_con
        if residual_con:
            self.proj_downsample = (
                nn.Linear(hidden_dim, out_dim)
                if out_dim != hidden_dim
                else nn.Identity()
            )

        self.rnn = RNN(hidden_dim, hidden_dim, batch_first=True)
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.LeakyReLU(),
            self.Dropout(dropout or 0),
            nn.Linear(proj_dim, out_dim),
            self.Dropout(dropout or 0),
        )

        self.norm1 = self.Norm(hidden_dim)
        self.norm2 = self.Norm(out_dim)

    def _forward(
        self, x: Tensor, h: tuple[Tensor, Tensor] | Tensor | None = None
    ) -> Tensor:
        x = self.in_proj(x)

        if h is None:
            if isinstance(self.rnn, nn.LSTM):
                h = (
                    torch.rand(1, x.shape[0], x.shape[-1]).to(x.device),
                    torch.rand(1, x.shape[0], x.shape[-1]).to(x.device),
                )
            else:
                h = torch.rand(1, x.shape[0], x.shape[-1]).to(x.device)

        y, _ = self.rnn(self.norm1(x), h)

        if self.rnn_residual_con:
            y = y + x

        x = self.proj(self.norm2(y))

        if self.rnn_residual_con:
            x = x + self.proj_downsample(y)

        return x


class RnnEncoderDecoder(EncoderDecoder):
    """RNN-based encoder/decoder module"""

    def __init__(
        self,
        input_length: int,
        input_channels: int,
        input_channels_static: int,
        latent_dim: int,
        rnn_type: RNNVariant,
        hidden_dim: int,
        num_layers: int,
        dropout: float = 0,
        norm: NormVariant | None = None,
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
            rnn_type ("lstm" | "rnn" | "gru"): Type of RNN to use
            hidden_dim (int): Dimension of the hidden state in the RNN.
            num_layers (int): Number of RNN layers.
            dropout (float): Dropout factor for the encoder.
            norm ("batch" | "layer" | None): Optionally add layer- or batchnorm to encoder (Default: None).
            skip_con (bool): Whether to use residual connections for each block or not.
            conditional_dims (list[int]): A list of dimensions for the hidden layers of the conditional projection.
        """
        super(RnnEncoderDecoder, self).__init__()

        self.rnn_type = rnn_type
        self.latent_dim = latent_dim
        self.input_channels = input_channels
        self.input_length = input_length
        self.input_channels_static = input_channels_static
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.norm_type = norm
        self.skip_con = skip_con
        self.conditional_dims = conditional_dims

        # Conditional projection
        self.cond_proj_out_dim = 0
        if self.input_channels_static:
            self.cond_proj, self.cond_proj_out_dim = self.build_mlp(
                input_channels_static,
                conditional_dims,
            )

        # Encoder RNN
        self.encoder = nn.ModuleList()
        current_dim = input_channels + self.cond_proj_out_dim
        for _ in range(num_layers):
            self.encoder.append(
                RnnBlock(
                    current_dim,
                    hidden_dim,
                    dropout,
                    norm,
                    skip_con,
                    rnn_type,
                    hidden_dim,
                )
            )

            current_dim = hidden_dim

        self.encoder_out_dim = current_dim

        # Decoder RNN
        self.decoder = nn.ModuleList()
        current_dim = latent_dim + self.cond_proj_out_dim
        for _ in range(num_layers):
            self.decoder.append(
                RnnBlock(
                    current_dim,
                    hidden_dim,
                    None,
                    norm,
                    skip_con,
                    rnn_type,
                    hidden_dim,
                )
            )

            current_dim = hidden_dim

        self.decoder_out_dim = current_dim

    def embedd_cond(self, c: Tensor) -> Tensor:
        assert self.input_channels_static > 0

        return self.cond_proj(c)

    def get_hidden_state(self, c: Tensor) -> tuple[Tensor, Tensor] | Tensor:
        """Builds initial hidden state from conditional"""

        if self.rnn_type == "lstm":
            return (
                c[:, : self.hidden_dim].unsqueeze(0).contiguous(),  # h_0
                c[:, self.hidden_dim :].unsqueeze(0).contiguous(),  # c_0
            )

        return c.unsqueeze(0).contiguous()  # h_0

    def encode(
        self, x: Tensor, s: Tensor | None = None, c: Tensor | None = None
    ) -> Tensor:
        if self.input_channels_static:
            if c is not None:
                c = c.unsqueeze(1).repeat(1, x.shape[1], 1)
            else:
                c = torch.zeros(x.shape[0], x.shape[1], self.cond_proj_out_dim).to(
                    x.device
                )

            x = torch.concat([x, c], dim=-1)

        for layer in self.encoder:
            x = layer(x)

        return x

    def decode(
        self, z: Tensor, c: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        if self.input_channels_static:
            if c is not None:
                c = c.unsqueeze(1).repeat(1, z.shape[1], 1)
            else:
                c = torch.zeros(z.shape[0], z.shape[1], self.cond_proj_out_dim).to(
                    z.device
                )

            z = torch.concat([z, c], dim=-1)

        for layer in self.decoder:
            z = layer(z)

        return z, None

    @property
    def hyperparameters(self):
        return {
            "rnn_type": self.rnn_type,
            "input_length": self.input_length,
            "input_channels": self.input_channels,
            "input_channels_static": self.input_channels_static,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "norm": self.norm_type,
            "skip_con": self.skip_con,
            "conditional_dims": self.conditional_dims,
        }


class RnnFormerEncoderDecoder(RnnEncoderDecoder):
    """Transformer like encoder/decoder using an RNN instead of Attention"""

    def __init__(
        self,
        input_length: int,
        input_channels: int,
        input_channels_static: int,
        latent_dim: int,
        rnn_type: RNNVariant,
        hidden_dim: int,
        proj_dims: list[int],
        dropout: float = 0,
        norm: NormVariant | None = None,
        skip_con: bool = False,
        conditional_dims: list[int] = [],
        **_,
    ) -> None:
        """
        Args:
            input_length (int): The length of the input sequence.
            input_channels (int): The number of channels of the input data points.
            input_channels_static (int): The number of channels of the static input data.
            latent_dim (int): The dimensionality of the latent embeddings.
            rnn_type ("lstm" | "rnn" | "gru"): Type of RNN to use
            hidden_dim (int): Hidden dimension for the RNN layers.
            proj_dims (list[int]): A list of dimensions for the hidden layers of the feed-forward block (Also defines the number of layers).
            dropout (float): Dropout factor for the encoder.
            skip_con (bool): Whether to use skip connections or not.
            norm ("batch" | "layer" | None): Optionally add layer- or batchnorm to encoder (Default: None).
            conditional_dims (list[int]): A list of dimensions for the hidden layers of the conditional projection.
        """

        super(RnnEncoderDecoder, self).__init__()

        assert len(proj_dims) > 0, "Model requires at least one layer."

        self.rnn_type = rnn_type
        self.latent_dim = latent_dim
        self.input_channels = input_channels
        self.input_length = input_length
        self.input_channels_static = input_channels_static
        self.hidden_dim = hidden_dim
        self.proj_dims = proj_dims
        self.dropout = dropout
        self.skip_con = skip_con
        self.norm = norm
        self.conditional_dims = conditional_dims

        # Conditional projection
        self.cond_proj_out_dim = 0
        if input_channels_static:
            self.cond_proj, self.cond_proj_out_dim = self.build_mlp(
                input_channels_static,
                conditional_dims,
            )

        # Encoder RNN
        self.encoder = nn.ModuleList()
        current_dim = input_channels + self.cond_proj_out_dim
        for proj in proj_dims:
            self.encoder.append(
                RnnFormerBlock(
                    current_dim,
                    hidden_dim,
                    dropout,
                    norm,
                    skip_con,
                    rnn_type,
                    hidden_dim,
                    proj,
                )
            )

            current_dim = hidden_dim

        self.encoder_out_dim = current_dim

        # Decoder RNN
        self.decoder = nn.ModuleList()
        current_dim = latent_dim + self.cond_proj_out_dim
        for proj in reversed(proj_dims):
            self.decoder.append(
                RnnFormerBlock(
                    current_dim,
                    hidden_dim,
                    None,
                    norm,
                    skip_con,
                    rnn_type,
                    hidden_dim,
                    proj,
                )
            )

            current_dim = hidden_dim

        self.decoder_out_dim = current_dim

    @property
    def hyperparameters(self):
        return {
            "rnn_type": self.rnn_type,
            "input_length": self.input_length,
            "input_channels": self.input_channels,
            "input_channels_static": self.input_channels_static,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "proj_dims": self.proj_dims,
            "dropout": self.dropout,
            "skip_con": self.skip_con,
            "norm": self.norm,
            "conditional_dims": self.conditional_dims,
        }
