from torch import Tensor, nn
import torch

from .base import ModelBlock, NormVariant


class GRN(ModelBlock):
    """Implementation of a Gated Residual Network block

    As proposed in 10.1016/j.ijforecast.2021.03.012
    """

    def __init__(
        self,
        dim: int,
        c_dim: int | None = None,
        hidden_dim: int | None = None,
        dropout: float | None = None,
        norm: NormVariant | None = None,
    ) -> None:
        super().__init__(dropout=dropout, norm=norm)

        hidden_dim = hidden_dim or dim
        c_dim = c_dim or dim

        self.W1 = nn.Linear(hidden_dim, dim, bias=True)
        self.W2 = nn.Linear(dim, hidden_dim, bias=True)
        self.W3 = nn.Linear(c_dim, hidden_dim, bias=False)

        self.dropout = self.Dropout(dropout or 0)

        self.norm = self.Norm(dim)
        self.glu = nn.GLU(dim=-1)
        self.elu = nn.ELU()

    def forward(self, x: Tensor, c: Tensor | None = None):
        if c is not None:
            eta_2 = self.elu(self.W2(x) + self.W3(c))
        else:
            # If no context vector, treat c as zero
            eta_2 = self.elu(self.W2(x))

        eta_1 = self.W1(eta_2)
        eta_1 = self.dropout(eta_1)

        # double eta_1 to achieve GLU(a)=a⊗σ(a)
        eta_1_double = torch.cat([eta_1, eta_1], dim=-1)
        return self.norm(x + self.glu(eta_1_double))
