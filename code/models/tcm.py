from torch import nn
import torch
from .base import ModelBlock, NormVariant
from .encoder_decoder import EncoderDecoder


class TCMBlock(ModelBlock):
    """Temporal Convolution Block"""

    def __init__(
        self,
        in_dim,
        out_dim,
        dropout=None,
        norm=None,
        residual_con=False,
        kernel_size: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__(in_dim, out_dim, dropout, norm, residual_con)

        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(in_dim, out_dim, kernel_size, padding=padding)
        self.conv2 = nn.Conv1d(out_dim, out_dim, kernel_size, padding=padding)

        self.activation1 = nn.Sequential(nn.LeakyReLU())
        self.activation2 = nn.Sequential(nn.LeakyReLU())

        if self.Norm:
            self.activation1.append(self.Norm(out_dim))
            self.activation1.append(self.Norm(out_dim))

        if dropout:
            self.activation1.append(nn.Dropout(dropout))
            self.activation1.append(nn.Dropout(dropout))

    def _forward(self, x):
        x = x.transpose(1, 2)  # Reshape for conv1d: (batch, channels, length)
        h = self.conv1(x)
        h = h.transpose(1, 2)  # Reshape back to (batch, length, channels)

        h = self.activation1(h)

        h = h.transpose(1, 2)  # Reshape for conv1d: (batch, channels, length)
        y = self.conv2(h)
        y = y.transpose(1, 2)  # Reshape back to (batch, length, channels)

        return self.activation2(y)


class TCMTransposeBlock(ModelBlock):
    """Temporal Convolution Block for the decoder"""

    def __init__(
        self,
        in_dim,
        out_dim,
        dropout=None,
        norm=None,
        residual_con=False,
        kernel_size: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__(in_dim, out_dim, dropout, norm, residual_con)

        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.ConvTranspose1d(in_dim, out_dim, kernel_size, padding=padding)
        self.conv2 = nn.ConvTranspose1d(out_dim, out_dim, kernel_size, padding=padding)

        self.activation1 = nn.Sequential(nn.LeakyReLU())
        self.activation2 = nn.Sequential(nn.LeakyReLU())

        if self.Norm:
            self.activation1.append(self.Norm(out_dim))
            self.activation1.append(self.Norm(out_dim))

        if dropout:
            self.activation1.append(nn.Dropout(dropout))
            self.activation1.append(nn.Dropout(dropout))

    def _forward(self, x):
        x = x.transpose(1, 2)  # Reshape for conv1d: (batch, channels, length)
        h = self.conv1(x)
        h = h.transpose(1, 2)  # Reshape back to (batch, length, channels)

        h = self.activation1(h)

        h = h.transpose(1, 2)  # Reshape for conv1d: (batch, channels, length)
        y = self.conv2(h)
        y = y.transpose(1, 2)  # Reshape back to (batch, length, channels)

        return self.activation2(y)


class TCMEncoderDecoder(EncoderDecoder):
    """Temporal convolutional network based encoder/decoder module"""

    def __init__(
        self,
        input_length: int,
        input_channels: int,
        input_channels_static: int,
        latent_dim: int,
        layer_dims: list[int],
        kernel_size: int,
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
            layer_dims (list[int]): A list of dimensions for the hidden layers.
            kernel_size (int): The size of the convolutional kernels.
            dropout (float): Dropout factor for the encoder.
            norm ("batch" | "layer" | None): Optionally add layer- or batchnorm to encoder (Default: None).
            skip_con (bool): Whether to use residual connections for each block or not.
            conditional_dims (list[int]): A list of dimensions for the hidden layers of the conditional projection.
        """
        super(TCMEncoderDecoder, self).__init__()

        self.latent_dim = latent_dim
        self.input_channels = input_channels
        self.input_length = input_length
        self.input_channels_static = input_channels_static
        self.kernel_size = kernel_size
        self.layer_dims = layer_dims
        self.dropout = dropout
        self.norm_type = norm
        self.skip_con = skip_con

        # Build conditional embedder
        self.cond_proj_out_dim = 0
        if input_channels_static:
            self.cond_proj, self.cond_proj_out_dim = self.build_mlp(
                input_channels_static,
                conditional_dims,
            )

        # Encoder
        encoder_layers = []
        current_dim = input_channels + self.cond_proj_out_dim

        for i, dim in enumerate(layer_dims):
            dilation = 2**i  # TODO: Add manual definition and overflow

            encoder_layers.append(
                TCMBlock(
                    current_dim,
                    dim,
                    dropout,
                    norm,
                    dilation=dilation,
                    residual_con=skip_con,
                )
            )

            current_dim = dim

        self.encoder = nn.Sequential(*encoder_layers)
        self.encoder_out_dim = current_dim

        # Decoder
        decoder_layers = []
        current_dim = latent_dim + self.cond_proj_out_dim

        for i, dim in enumerate(reversed(layer_dims)):
            # Reverse the order of layers for decoder
            dilation = 2 ** (len(layer_dims) - 1 - i)

            decoder_layers.append(
                TCMTransposeBlock(
                    current_dim,
                    dim,
                    None,
                    norm,
                    dilation=dilation,
                    residual_con=skip_con,
                )
            )

            current_dim = dim

        self.decoder = nn.Sequential(*decoder_layers)
        self.decoder_out_dim = current_dim

    def embedd_cond(self, c):
        assert self.input_channels_static > 0

        return self.cond_proj(c)

    def encode(self, x, s=None, c=None):
        if self.input_channels_static:
            if c is not None:
                c = c.unsqueeze(1).repeat(1, x.shape[1], 1)
            else:
                c = torch.zeros(x.shape[0], x.shape[1], self.cond_proj_out_dim).to(
                    x.device
                )

            x = torch.concat([x, c], dim=-1)

        return self.encoder(x)

    def decode(self, z, c=None):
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
            "kernel_size": self.kernel_size,
            "layer_dims": self.layer_dims,
            "dropout": self.dropout,
            "norm": self.norm_type,
            "skip_con": self.skip_con,
            "conditional_dims": self.cond_proj_out_dim,
        }
