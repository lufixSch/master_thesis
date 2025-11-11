import math
import torch


class IndependentNormal:
    """Independent multivariate normal distribution parametrized by mean and log variance

    NOTE: Can be initialized with multiple batches. Always assumes dim -1 to be the dimensions of the distribution.
    """

    def __init__(self, mean: torch.Tensor, log_var: torch.Tensor) -> None:
        if mean.shape != log_var.shape:
            raise ValueError(
                f"Mean and Log variance should have the same dimensions but are instead: {mean.shape} (mean), {log_var.shape} (log_var)"
            )

        self._mean = mean
        self._log_var = log_var

    @property
    def mean(self) -> torch.Tensor:
        """Get the mean of the distribution."""

        return self._mean

    @property
    def log_var(self) -> torch.Tensor:
        """Get the log variance of the distribution."""

        return self._log_var

    @property
    def std(self) -> torch.Tensor:
        """Get the standard deviation of the distribution."""

        return (0.5 * self._log_var).exp()

    @property
    def shape(self) -> torch.Size:
        """Shape of the distribution Tensor"""

        return self.mean.shape

    def sample(self) -> torch.Tensor:
        """Sample from distribution with support for backpropagation"""

        eps = torch.randn_like(self._log_var)
        return self._mean + self.std * eps

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """
        - 0.5 ((x - mean ) ^ 2)(std ^ 2) - 0.5 log(2 pi) - log(std)
        """

        var = self.std**2
        log_std = self.std.log()

        return (
            -0.5 * ((x - self._mean) ** 2) / (var)
            - 0.5 * math.log(2 * math.pi)
            - log_std
        )  # .sum(dim=-1)

    def kl_div(self) -> torch.Tensor:
        """
        KL divergence between this distribution and a standard normal distribution (mean=0, std=1)

        KL(N1 || N2) = 0.5 * (log(var2/var1) + (var1 + (mean1 - mean2)^2)/var2 - 1)
        where N1 is our distribution and N2 is the standard normal.
        """

        return -0.5 * (
            1 + self.log_var - self.mean.pow(2) - self.log_var.exp()
        )  # .sum(dim=-1)
