from pathlib import Path
from typing import Any, Literal, Self
from torch import nn
import torch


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
                layer.append(nn.BatchNorm1d(dim))
            elif norm == "layer":
                layer.append(nn.LayerNorm(dim))

            layers.append(nn.Sequential(*layer))
            current_dim = dim

        return nn.Sequential(*layers), current_dim
