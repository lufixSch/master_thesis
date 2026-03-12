from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal, Self, TypeAlias
from torch import Tensor, nn
import torch

NormVariant: TypeAlias = Literal["batch", "layer"]


class Model(nn.Module):
    """Base class for Torch Model"""

    @property
    def hyperparameters(self) -> dict[str, Any]:
        """Dictionary containing all hyperparameter needed to initialize this model"""

        raise NotImplementedError()

    def save(self, path: Path, training_state: dict = {}):
        """Save model to the given path"""

        torch.save(
            {
                "state_dict": self.state_dict(),
                "training_state": training_state,
                "hyperparameters": self.hyperparameters,
            },
            path,
        )

    @classmethod
    def subclasses(cls) -> list[type[Self]]:
        """List of subclasses of this class. Recursively includes subclasses of subclasses"""

        classes = []
        for cl in cls.__subclasses__():
            classes.append(cl)
            classes.extend(cl.subclasses())

        return classes

    @classmethod
    def load(cls, path: Path, device: str = "cpu", **overwrite) -> tuple[Self, dict]:
        """Load model checkpoint from file

        Args:
            path (Path): Path to the model checkpoint
            device (str): Device to use for the model
            **overwrite: Overwrite model arguments (see model init, DON'T overwrite arguments affecting the parameter count)
        """

        ckp = torch.load(path)

        hyperparameters = {**ckp["hyperparameters"], **overwrite}
        model = cls(**hyperparameters, device=device)
        model.load_state_dict(ckp["state_dict"])

        return model, ckp["training_state"]

    def build_mlp(
        self,
        input_dim: int,
        layer_dims: list[int],
        dropout: float | None = None,
        norm: Literal["batch", "layer"] | None = None,
    ) -> tuple[nn.Sequential, int]:
        """Create MLP with the given configuration

        Returns:
            - nn.Sequential: MLP module
            - int: Output dimension
        """

        layers = []
        current_dim = input_dim
        for dim in layer_dims:
            layer = [
                nn.Linear(current_dim, dim),
                nn.LeakyReLU(),
            ]

            if dropout:
                layer.append(nn.Dropout(dropout))

            if norm == "batch":
                layer.append(BatchNorm(dim))
            elif norm == "layer":
                layer.append(nn.LayerNorm(dim))

            layers.append(nn.Sequential(*layer))
            current_dim = dim

        return nn.Sequential(*layers), current_dim


class ModelBlock(nn.Module):
    """Base class for a single block in a Model"""

    def __init__(
        self,
        dropout: float | None = None,
        norm: NormVariant | None = None,
    ) -> None:
        super().__init__()

        self.Norm = (
            BatchNorm
            if norm == "batch"
            else nn.LayerNorm
            if norm == "layer"
            else nn.Identity
        )

        self.Dropout = nn.Dropout if dropout else nn.Identity


class ResidualBlock(ModelBlock, ABC):
    """Base class for a single block in a Model with optional residual connection"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float | None = None,
        norm: NormVariant | None = None,
        residual_con: bool = False,
    ) -> None:
        super().__init__(dropout, norm)

        self.residual_con = residual_con
        if residual_con:
            self.downsample = (
                nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
            )
            self.final_activation = nn.LeakyReLU()

    @abstractmethod
    def _forward(self, x: Tensor, *args, **kwargs) -> Tensor:
        """Forward pass through the block implemented by subclasses"""

    def forward(self, x: Tensor, *args, **kwargs) -> Tensor:
        """Forward pass through the block"""

        out = self._forward(x, *args, **kwargs)

        if self.residual_con:
            res = self.downsample(x)
            return self.final_activation(out + res)

        return out


class BatchNorm(nn.Module):
    """BatchNorm1d wrapper which allows (N, L, C) as input instead of (N, C, L)"""

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.num_features = num_features
        self.norm = nn.BatchNorm1d(num_features, momentum=0.99, eps=0.001)

    def forward(self, x: Tensor) -> Tensor:
        shape = x.shape

        x = x.view(-1, shape[-1])
        x = self.norm(x)
        return x.view(*shape)

class Identity(nn.Module):
    """Identity, that takes more than one positional argument but only returns the first"""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()

    def forward(self, x: Tensor, *args, **kwargs) -> Tensor:
        return x
