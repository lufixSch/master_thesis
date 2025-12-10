from typing import Literal
from abc import ABC, abstractmethod

from torch import Tensor, nn
import torch

from .base import Model


class EncoderDecoder(Model, ABC):
    """Base class for Encoder/Decoder models used to build a VAE"""

    _type_name: str

    input_length: int
    input_channels: int
    input_channels_static: int

    latent_dim: int

    encoder_out_dim: int
    decoder_out_dim: int
    decoder_out_dim_static: int = 0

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
    def embedd_cond(self, c: Tensor) -> Tensor:
        """Encode static (or other) data for use as conditional tensor"""

    @abstractmethod
    def encode(
        self, x: Tensor, s: Tensor | None = None, c: Tensor | None = None
    ) -> Tensor:
        """Encode the input values

        Args:
            x (torch.Tensor): Timeseries input tensor [B x T x N]
            s (torch.Tensor): Static input tensor [B x M]
            c (torch.Tensor): Conditional tensor [B x K]

        Returns:
            torch.Tensor: Latent tensor [(B * T) x encoder_out_dim] or [B x T x encoder_out_dim]
        """

    @abstractmethod
    def decode(
        self, z: Tensor, c: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        """Decode the latent vector

        Args:
            z (torch.Tensor): Latent tensor [B x T x D]
            c (torch.Tensor): Conditional tensor [B x K]

        Returns:
            torch.Tensor: Timeseries output tensor [(B * T) x decoder_out_dim] or [B x T x decoder_out_dim]
            torch.Tensor: Static output tensor if it exists [(B * T) x decoder_out_dim_static] or [B x T x decoder_out_dim_static]
        """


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

        # Build conditional embedder
        self.cond_proj_out_dim = 0
        if input_channels_static:
            self.cond_proj, self.cond_proj_out_dim = self.build_mlp(
                input_channels_static,
                conditional_dims,
            )

        # Build encoder
        layers = []
        current_dim = input_channels + self.cond_proj_out_dim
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
        current_dim = latent_dim + self.cond_proj_out_dim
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

        # x = x.view(-1, self.input_channels + self.cond_proj_out_dim)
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

        # z = z.view(-1, self.latent_dim + self.cond_proj_out_dim)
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
            "conditional_dims": self.conditional_dims,
        }


class RnnEncoderDecoder(EncoderDecoder):
    """RNN-based encoder/decoder module for VAE"""

    def __init__(
        self,
        input_length: int,
        input_channels: int,
        input_channels_static: int,
        latent_dim: int,
        rnn_type: Literal["lstm", "rnn", "gru"],
        hidden_dim: int,
        num_layers: int,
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

        # Conditional projection
        if self.input_channels_static:
            cond_proj, cond_proj_out_dim = self.build_mlp(
                input_channels_static,
                conditional_dims,
            )

            self.cond_proj = cond_proj.append(
                nn.Linear(cond_proj_out_dim, 2 * hidden_dim)
            )

        # Encoder RNN
        self.encoder_proj = nn.Linear(input_channels, hidden_dim)
        self.encoder_layers = nn.ModuleList([])
        self.encoder_norm = nn.ModuleList([])

        for _ in range(num_layers):
            self.encoder_layers.append(RNN(hidden_dim, hidden_dim, batch_first=True))

            if Norm:
                self.encoder_norm.append(Norm(hidden_dim))

        self.encoder_out_dim = hidden_dim

        # Decoder RNN
        self.decoder_proj = nn.Linear(latent_dim, hidden_dim)

        self.decoder_layers = nn.ModuleList([])
        self.decoder_norm = nn.ModuleList([])

        for _ in range(num_layers):
            self.decoder_layers.append(RNN(hidden_dim, hidden_dim, batch_first=True))

            if Norm:
                self.decoder_norm.append(Norm(hidden_dim))

        self.decoder_out_dim = hidden_dim

    def embedd_cond(self, c: Tensor) -> Tensor:
        assert self.input_channels_static > 0

        return self.cond_proj(c)

    def encode(self, x: Tensor, s: Tensor | None = None, c: Tensor | None = None):
        h = (
            (c[:, : self.hidden_dim].unsqueeze(0), c[:, self.hidden_dim :].unsqueeze(0))
            if c is not None
            else None
        )

        x = self.encoder_proj(x)

        for i, layer in enumerate(self.encoder_layers):
            x_identity = x

            x, _ = layer(x, h)

            if self.norm_type:
                x = self.encoder_norm[i](x)

            if self.skip_con:
                x = x + x_identity

        return x  # .contiguous().view(-1, self.hidden_dim)

    def decode(self, z: Tensor, c: Tensor | None = None):
        h = (
            (c[:, : self.hidden_dim].unsqueeze(0), c[:, self.hidden_dim :].unsqueeze(0))
            if c is not None
            else None
        )

        z = self.decoder_proj(z)

        for i, layer in enumerate(self.decoder_layers):
            z_identity = z

            if self.norm_type:
                z = self.decoder_norm[i](z)

            z, _ = layer(z, h)

            if self.skip_con:
                z = z + z_identity

        return z, None  # .contiguous().view(-1, self.hidden_dim)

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


class MultimodalLstmEncoderDecoder(EncoderDecoder):
    """LSTM-based encoder/decoder module for multimodal VAE"""

    def __init__(
        self,
        input_length: int,
        input_channels: int,
        input_channels_static: int,
        latent_dim: int,
        hidden_dim: int,
        num_layers: int,
        static_layers: list[int],
        dropout: float = 0,
        norm: Literal["batch", "layer"] | None = None,
        skip_con: bool = False,
        **_,  # Drop not required parameters
    ) -> None:
        """
        Args:
            input_length (int): The length of the input sequence.
            input_channels (int): The number of channels of the input data points.
            input_channels_static (int): The number of channels of the static input data.
            latent_dim (int): The dimensionality of the latent embeddings.
            hidden_dim (int): Dimension of the hidden state in the LSTM.
            num_layers (int): Number of LSTM layers.
            static_layers (list[int]): Dimension of the layers processing the static data
            dropout (float): Dropout factor for the encoder.
            norm ("batch" | "layer" | None): Optionally add layer- or batchnorm to encoder (Default: None).
            skip_con (bool): Whether to use skip connections or not.
        """
        super(MultimodalLstmEncoderDecoder, self).__init__()

        self.latent_dim = latent_dim
        self.input_channels = input_channels
        self.input_length = input_length
        self.input_channels_static = input_channels_static
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.static_layers = static_layers
        self.dropout = dropout
        self.norm_type = norm
        self.skip_con = skip_con

        Norm = (
            nn.BatchNorm1d
            if norm == "batch"
            else nn.LayerNorm
            if norm == "layer"
            else None
        )

        # Static Encoder Projection
        layers = []
        current_dim = input_channels_static
        for dim in static_layers:
            layer = [nn.Linear(current_dim, dim), nn.LeakyReLU(), nn.Dropout(dropout)]

            if Norm:
                layer.append(Norm(dim))

            layers.append(nn.Sequential(*layer))
            current_dim = dim

        self.encoder_static = nn.Sequential(*layers)
        self.encoder_proj_c0 = nn.Linear(current_dim, hidden_dim)
        self.encoder_proj_h0 = nn.Linear(current_dim, hidden_dim)

        # Encoder RNN
        self.encoder_proj = nn.Linear(
            input_channels + input_channels_static, hidden_dim
        )
        self.encoder_layers = nn.ModuleList([])
        self.encoder_norm = nn.ModuleList([])

        for _ in range(num_layers):
            self.encoder_layers.append(
                nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
            )

            if Norm:
                self.encoder_norm.append(Norm(hidden_dim))

        self.encoder_out_dim = hidden_dim

        # Decoder RNN
        self.decoder_proj = nn.Linear(latent_dim, hidden_dim)

        self.decoder_layers = nn.ModuleList([])
        self.decoder_norm = nn.ModuleList([])

        for _ in range(num_layers):
            self.decoder_layers.append(
                nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
            )

            if Norm:
                self.decoder_norm.append(Norm(hidden_dim))

        self.decoder_out_dim = hidden_dim

    def encode(self, x: Tensor, s: Tensor | None = None, c: Tensor | None = None):
        assert s is not None

        # Static projection
        s = self.encoder_static(s)
        hidden_state = (
            self.encoder_proj_h0(s).unsqueeze(0),
            self.encoder_proj_c0(s).unsqueeze(0),
        )

        x = self.encoder_proj(x)
        # x = self.encoder_proj(torch.concat([x, conditional], dim=-1))

        for i, layer in enumerate(self.encoder_layers):
            x_identity = x

            x, _ = layer(x, hidden_state)

            if self.norm_type:
                x = self.encoder_norm[i](x)

            if self.skip_con:
                x = x + x_identity

        return x  # .contiguous().view(-1, self.hidden_dim)

    def decode(self, z: Tensor, c: Tensor | None = None):
        z = self.decoder_proj(z)

        for i, layer in enumerate(self.decoder_layers):
            z_identity = z

            if self.norm_type:
                z = self.decoder_norm[i](z)

            z, _ = layer(z)

            if self.skip_con:
                z = z + z_identity

        return (
            z,
            None,
        )  # .contiguous().view(-1, self.hidden_dim)

    @property
    def hyperparameters(self):
        return {
            "input_length": self.input_length,
            "input_channels": self.input_channels,
            "input_channels_static": self.input_channels_static,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "static_layers": self.static_layers,
            "dropout": self.dropout,
            "norm": self.norm_type,
            "skip_con": self.skip_con,
        }


class HybridRnnEncoderDecoder(EncoderDecoder):
    """RNN-based encoder/decoder module with interleaved fully connected layers for VAE"""

    def __init__(
        self,
        input_length: int,
        input_channels: int,
        input_channels_static: int,
        latent_dim: int,
        rnn_type: Literal["lstm", "rnn", "gru"],
        hidden_dim: int,
        proj_dims: list[int],
        dropout: float,
        skip_con: bool,
        norm: Literal["batch", "layer"] | None = None,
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
            hidden_dim (int): Hidden dimension for the RNN layers.
            proj_dims (list[int]): A list of dimensions for the hidden layers of the feed-forward block (Also defines the number of layers).
            dropout (float): Dropout factor for the encoder.
            skip_con (bool): Whether to use skip connections or not.
            norm ("batch" | "layer" | None): Optionally add layer- or batchnorm to encoder (Default: None).
            conditional_dims (list[int]): A list of dimensions for the hidden layers of the conditional projection.
        """
        super(HybridRnnEncoderDecoder, self).__init__()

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

        # Conditional projection
        if self.input_channels_static:
            cond_proj, cond_proj_out_dim = self.build_mlp(
                input_channels_static,
                conditional_dims,
            )

            self.cond_proj = cond_proj.append(
                nn.Linear(cond_proj_out_dim, 2 * hidden_dim)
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

    def embedd_cond(self, c: Tensor) -> Tensor:
        assert self.input_channels_static > 0

        return self.cond_proj(c)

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

    def encode(self, x: Tensor, s: Tensor | None = None, c: Tensor | None = None):
        h = (
            (
                c[:, : self.hidden_dim].contiguous().unsqueeze(0),
                c[:, self.hidden_dim :].contiguous().unsqueeze(0),
            )
            if c is not None
            else None
        )

        x = self.encoder_proj(x)

        for i, (rnn, proj) in enumerate(
            zip(self.encoder_rnn_layers, self.encoder_ffn_layers)
        ):
            x_identity = x

            if self.norm:
                x = self.encoder_rnn_norm[i](x)

            y, _ = rnn(x, h)

            if self.skip_con:
                y = y + x_identity

            y_identity = y

            if self.norm:
                y = self.encoder_ffn_norm[i](y)

            x = proj(y)

            if self.skip_con:
                x = x + y_identity

        return x  # .contiguous().view(-1, self.hidden_dim)

    def decode(self, z: Tensor, c: Tensor | None = None):
        h = (
            (
                c[:, : self.hidden_dim].contiguous().unsqueeze(0),
                c[:, self.hidden_dim :].contiguous().unsqueeze(0),
            )
            if c is not None
            else None
        )

        z = self.decoder_proj(z)

        for i, (rnn, proj) in enumerate(
            zip(self.decoder_rnn_layers, self.decoder_ffn_layers)
        ):
            z_identity = z

            if self.norm:
                z = self.decoder_rnn_norm[i](z)

            y, _ = rnn(z, h)

            if self.skip_con:
                y = y + z_identity

            y_identity = y

            if self.norm:
                y = self.decoder_ffn_norm[i](y)

            z = proj(y)

            if self.skip_con:
                z = z + y_identity

        return z, None  # .contiguous().view(-1, self.hidden_dim)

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
