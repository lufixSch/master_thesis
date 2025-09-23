import math
import torch

from ..const import EPSILON


class IndependentNormal:
    """Independent multivariate normal distribution parametrized by mean and standard deviation

    NOTE: Can be initialized with multiple batches. Always assumes dim -1 to be the dimensions of the distribution.
    """

    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        std = std + EPSILON

        if mean.shape != std.shape:
            raise ValueError(
                f"Mean and Standard deviation should have the same dimensions but are instead: {mean.shape} (mean), {std.shape} (std)"
            )

        assert (std >= 0).all(), "Standard deviation should always be positive!"

        self.mean = mean
        self.std = std

    def sample(self) -> torch.Tensor:
        """Sample from distribution with support for backpropagation"""

        eps = torch.randn_like(self.std)
        return self.mean + self.std * eps

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """
        - 0.5 ((x - mean ) ^ 2)(std ^ 2) - 0.5 log(2 pi) - log(std)
        """
        var = self.std**2
        log_std = (self.std).log()

        return (
            -0.5 * ((x - self.mean) ** 2) / (var)
            - 0.5 * math.log(2 * math.pi)
            - log_std
        )  # .sum(dim=-1)
