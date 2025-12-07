from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable, Self
from torch import Generator, Tensor, nn
import torch


def grad_norm(model: nn.Module):
    """Calculates the Norm of the Gradient of all parameters"""

    total_norm = 0

    for p in model.parameters():
        if p.grad is None or not p.requires_grad:
            continue

        param_norm = p.grad.detach().norm(2)
        total_norm += param_norm.item() ** 2

    return total_norm**0.5


def torch_deterministic(seed: int) -> Generator:
    """Configure torch to use deterministic algorithms with the given Seed and generate an independent generator for data loading
    (use to ensure same data even  when running different programs)
    """

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

    return Generator().manual_seed(seed)


def print_invalid_values(**kwargs: Tensor):
    """Count the number of NaN and Inf values in a Tensor and print in the format: Key: NaN Count / Inf Count"""

    print(
        ", ".join(
            f"{key}: {val.isnan().sum()} / {val.isinf().sum()}"
            for key, val in kwargs.items()
        )
    )


def has_invalid_values(*args: Tensor) -> bool:
    return any([t.isinf().any() or t.isnan().any() for t in args])


def print_losses(names: Iterable[str], values: Iterable[Tensor]):
    """Print all losses with the corresponding Name"""

    print(", ".join(f"{name}: {loss.item()}" for name, loss in zip(names, values)))


@dataclass
class TrainingConfig:
    random_seed: int
    train_split: float

    batch_size: int
    epochs: int

    def save(self, path: Path, overwrite: bool = False):
        """Save to JSON at the given path"""

        with open(path, "w" if overwrite else "x") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: Path):
        """Load Training config from the given JSON file"""

        with open(path, "r") as f:
            return cls(**json.load(f))

    @classmethod
    def find(cls, path: Path, names: list[str] = ["training_config"]) -> Self | None:
        """Find training config based on the path to model checkpoint or returns `None`"""

        path = path.parent / "training_config.json"
        if not path.exists():
            return None

        return cls.load(path)

    def display(self) -> str:
        """Formatted string of the training config for logging"""

        config_dict = asdict(self)
        max_key_length = max(len(k) for k in config_dict)
        lines = [f"{k.ljust(max_key_length)}: {v}" for k, v in config_dict.items()]
        return "\n".join(lines)
