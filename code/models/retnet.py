import math
from torch import Tensor, nn
import torch


from .base import ModelBlock, NormVariant
from .encoder_decoder import EncoderDecoder
from .xpos import XPOS


class Retention(nn.Module):
    """Retention block implementation based on `https://github.com/Jamie-Stirling/RetNet/blob/main/src/retention.py`
        (Licensed under the MIT License: https://github.com/Jamie-Stirling/RetNet/blob/main/license.md)

    NOTE: This only implements parallel retention for training/testing purposes
    """

    def __init__(
        self,
        hidden_dim: int,
        gamma: float,
        head_dim: int | None = None,
        double_v_dim: bool = False,
    ):
        super().__init__()

        self.gamma = gamma

        if head_dim is None:
            head_dim = hidden_dim

        v_dim = head_dim * 2 if double_v_dim else head_dim

        self.W_Q = nn.Parameter(torch.randn(hidden_dim, head_dim) / hidden_dim)
        self.W_K = nn.Parameter(torch.randn(hidden_dim, head_dim) / hidden_dim)
        self.W_V = nn.Parameter(torch.randn(hidden_dim, v_dim) / hidden_dim)

        self.xpos = XPOS(head_dim)

    def forward(self, x: Tensor):
        """
        Parallel (default) representation of the retention mechanism.
        X: (batch_size, sequence_length, hidden_size)
        """
        sequence_length = x.shape[1]
        D = self.get_D(sequence_length).to(self.W_Q.device)

        Q = x @ self.W_Q
        K = x @ self.W_K

        Q = self.xpos(Q)
        K = self.xpos(K, downscale=True)

        V = x @ self.W_V
        ret = (Q @ K.permute(0, 2, 1)) * D.unsqueeze(0)

        return ret @ V

    def get_D(self, sequence_length: int):
        n = torch.arange(sequence_length).unsqueeze(1)
        m = torch.arange(sequence_length).unsqueeze(0)

        # Broadcast self.gamma ** (n - m) with appropriate masking to set values where n < m to 0
        D = (self.gamma ** (n - m)) * (
            n >= m
        ).float()  # this results in some NaN when n is much larger than m
        # fill the NaN with 0
        D[D != D] = 0

        return D


class MultiScaleRetention(nn.Module):
    """Multi-scale retention block implementation based on `https://github.com/Jamie-Stirling/RetNet/blob/main/src/retention.py`
        (Licensed under the MIT License: https://github.com/Jamie-Stirling/RetNet/blob/main/license.md)

    NOTE: This only implements parallel retention for training/testing purposes
    """

    def __init__(self, hidden_dim: int, heads: int, double_v_dim: bool = False):
        super().__init__()

        self.v_dim = hidden_dim * 2 if double_v_dim else hidden_dim
        self.heads = heads

        assert hidden_dim % heads == 0, "hidden_dim must be divisible by heads"

        head_dim = hidden_dim // heads

        self.gammas = (
            (1 - torch.exp(torch.linspace(math.log(1 / 32), math.log(1 / 512), heads)))
            .detach()
            .cpu()
            .tolist()
        )

        self.swish = lambda x: x * torch.sigmoid(x)

        self.W_G = nn.Parameter(torch.randn(hidden_dim, self.v_dim) / hidden_dim)
        self.W_O = nn.Parameter(torch.randn(self.v_dim, hidden_dim) / hidden_dim)
        self.group_norm = nn.GroupNorm(heads, self.v_dim)

        self.retentions = nn.ModuleList(
            [
                Retention(hidden_dim, gamma, head_dim, double_v_dim)
                for gamma in self.gammas
            ]
        )

    def forward(self, x: Tensor):
        y = []
        for i in range(self.heads):
            y.append(self.retentions[i](x))

        y = torch.cat(y, dim=2)
        Y_shape = y.shape
        y = self.group_norm(y.reshape(-1, self.v_dim)).reshape(Y_shape)

        return (self.swish(x @ self.W_G) * y) @ self.W_O


class RetNetBlock(ModelBlock):
    """Single RetNet block"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float | None = None,
        norm: NormVariant | None = None,
        residual_con: bool = False,
        hidden_dim: int | None = None,
        proj_dim: int | None = None,
        heads: int = 1,
        double_v_dim: bool = False,
    ) -> None:
        # set residual_con to False to skip residual connection implementation from `ModelBlock`
        super().__init__(in_dim, out_dim, dropout, norm, False)

        hidden_dim = hidden_dim or in_dim
        proj_dim = proj_dim or 4 * hidden_dim

        # Linear projection to project input into hidden dimension
        self.in_proj = (
            nn.Linear(in_dim, hidden_dim) if in_dim != hidden_dim else nn.Identity()
        )

        # Linear projection to allow residual connections even with mismatched dimensions
        self.ret_residual_con = residual_con
        if residual_con:
            self.proj_downsample = (
                nn.Linear(hidden_dim, out_dim)
                if out_dim != hidden_dim
                else nn.Identity()
            )

        self.ret = nn.Sequential(MultiScaleRetention(hidden_dim, heads, double_v_dim))
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.GELU(),
            self.Dropout(dropout),
            nn.Linear(proj_dim, out_dim),
        )

        self.norm1 = self.Norm(hidden_dim)
        self.norm2 = self.Norm(out_dim)

    def _forward(self, x: Tensor) -> Tensor:
        x = self.in_proj(x)

        y = self.ret(self.norm1(x))

        if self.ret_residual_con:
            y = y + x

        x = self.proj(self.norm2(y))

        if self.ret_residual_con:
            x = x + self.proj_downsample(y)

        return x


class RetNetEncoderDecoder(EncoderDecoder):
    """RetNet encoder/decoder model"""

    def __init__(
        self,
        input_length: int,
        input_channels: int,
        input_channels_static: int,
        latent_dim: int,
        hidden_dim: int,
        proj_dims: list[int],
        heads: int,
        dropout: float,
        skip_con: bool,
        norm: NormVariant | None = None,
        conditional_dims: list[int] = [],
    ) -> None:
        """
        Args:
            input_length (int): The length of the input sequence.
            input_channels (int): The number of channels of the input data points.
            input_channels_static (int): The number of channels of the static input data.
            latent_dim (int): The dimensionality of the latent embeddings.
            hidden_dim (int): Hidden dimension for the RNN layers.
            proj_dims (list[int]): A list of dimensions for the hidden layers of the feed-forward block (Also defines the number of layers).
            heads (int): Number of heads for the multi-scale retention.
            dropout (float): Dropout factor for the encoder.
            skip_con (bool): Whether to use skip connections or not.
            norm ("batch" | "layer" | None): Optionally add layer- or batchnorm to encoder (Default: None).
            conditional_dims (list[int]): A list of dimensions for the hidden layers of the conditional projection.
        """

        super().__init__()

        assert len(proj_dims) > 0, "Model requires at least one layer."

        self.latent_dim = latent_dim
        self.input_channels = input_channels
        self.input_length = input_length
        self.input_channels_static = input_channels_static
        self.hidden_dim = hidden_dim
        self.proj_dims = proj_dims
        self.heads = heads
        self.dropout = dropout
        self.skip_con = skip_con
        self.norm = norm
        self.conditional_dims = conditional_dims

        # Conditional projection
        self.cond_proj_out_dim = 0
        if self.input_channels_static:
            self.cond_proj, self.cond_proj_out_dim = self.build_mlp(
                input_channels_static,
                conditional_dims,
            )

        self.encoder = nn.Sequential()
        current_dim = input_channels + self.cond_proj_out_dim
        for proj_dim in proj_dims:
            self.encoder.append(
                RetNetBlock(
                    current_dim,
                    hidden_dim,
                    dropout,
                    norm,
                    skip_con,
                    hidden_dim,
                    proj_dim,
                    heads,
                )
            )

            current_dim = hidden_dim

        self.encoder_out_dim = current_dim

        self.decoder = nn.Sequential()
        current_dim = latent_dim + self.cond_proj_out_dim
        for proj_dim in reversed(proj_dims):
            self.decoder.append(
                RetNetBlock(
                    current_dim,
                    hidden_dim,
                    None,
                    norm,
                    skip_con,
                    hidden_dim,
                    proj_dim,
                    heads,
                )
            )

            current_dim = hidden_dim

        self.decoder_out_dim = current_dim

    def embedd_cond(self, c: Tensor) -> Tensor:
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
            "hidden_dim": self.hidden_dim,
            "proj_dims": self.proj_dims,
            "heads": self.heads,
            "dropout": self.dropout,
            "skip_con": self.skip_con,
            "norm": self.norm,
            "conditional_dims": self.cond_proj_out_dim,
        }
