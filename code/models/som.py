from abc import ABC, abstractmethod
from math import exp, sqrt
import torch
import torch.nn as nn

from ..const import EPSILON
from .base import Model


class SOMKernel(ABC):
    """Base class for a reusable structure to calculate SOM kernels"""

    _kernel: torch.Tensor

    def __init__(self, dim: tuple[int, int], **_) -> None:
        self.dim = dim
        self.compute(0)

    def get(self) -> torch.Tensor:
        """Returns the current kernel"""

        return self._kernel

    def normalize(self, kernel: torch.Tensor) -> torch.Tensor:
        """Normalize so that the sum over all weights per kernel is 1 by average to make kernels comparable.

        Then scales by 100 to prevent very small loss values.

        NOTE: Normalization needs to be applied by each implementation manually during kernel calculation
        """

        scale = kernel.sum(dim=1).mean()
        return kernel * 100 / scale

    @classmethod
    def subclass_names(cls) -> list[str]:
        """List of class names of all subclasses of the `SOMKernel` class"""

        return [cl.__name__ for cl in SOMKernel.__subclasses__()]

    @classmethod
    def build(cls, class_name: str, dim: tuple[int, int], **kwargs) -> "SOMKernel":
        """Build specific kernel from its type string

        Args:
            class_name (str): Name of the kernel class to instantiate
            dim (tuple[int, int]): Dimensionality of the SOM grid
            **kwargs: Additional parameters for the kernel constructor

        Returns:
            SOMKernel: Instance of the specified kernel class
        """

        for cl in SOMKernel.__subclasses__():
            if cl.__name__ != class_name:
                continue

            return cl(dim=dim, **kwargs)

        raise ValueError(f"Invalid SOMKernel Class: {class_name}")

    @abstractmethod
    def compute(self, n: int):
        """Precompute the Kernel where `n` is usually the current training epoch.

        Is called once during initialization with `n=0`
        """


class PlusKernel(SOMKernel):
    """Kernel using only the four closest neighbours"""

    def __init__(self, dim: tuple[int, int], weight: float, **_) -> None:
        self.weight = weight

        k = torch.arange(0, dim[0] * dim[1])

        # Get the coordinates of the centroids in the SOM grid
        k_1 = k // dim[1]
        k_2 = k % dim[1]

        # Find neighbour indices in the SOM grid
        k1_not_top = k_1 < (dim[0] - 1)
        k1_not_bottom = k_1 > 0
        k2_not_right = k_2 < (dim[1] - 1)
        k2_not_left = k_2 > 0

        k1_up = torch.where(k1_not_top, k_1 + 1, torch.zeros_like(k_1))
        k1_down = torch.where(k1_not_bottom, k_1 - 1, torch.full_like(k_1, dim[0] - 1))
        k2_right = torch.where(k2_not_right, k_2 + 1, torch.zeros_like(k_2))
        k2_left = torch.where(k2_not_left, k_2 - 1, torch.full_like(k_2, dim[1] - 1))

        # Get the indices of the neighbours
        k_up = (k1_up * dim[1] + k_2).long()
        k_down = (k1_down * dim[1] + k_2).long()
        k_right = (k_1 * dim[1] + k2_right).long()
        k_left = (k_1 * dim[1] + k2_left).long()

        # Create the kernel matrix with 1.0 for neighbors and 0.0 elsewhere
        kernel = torch.zeros((dim[0] * dim[1], dim[0] * dim[1]))
        kernel[k, k_up] = weight
        kernel[k, k_down] = weight
        kernel[k, k_right] = weight
        kernel[k, k_left] = weight
        kernel[k, k] = 1.0

        self._kernel = self.normalize(kernel)
        super().__init__(dim, **_)

    def compute(self, n: int):
        # PlusKernel doesn't change
        pass


class SquareKernel(SOMKernel):
    """Kernel using the 8 closest neighbours (including diagonals)"""

    def __init__(self, dim: tuple[int, int], weight: float, **_) -> None:
        self.weight = weight

        k = torch.arange(0, dim[0] * dim[1])

        # Get the coordinates of the centroids in the SOM grid
        k_1 = k // dim[1]
        k_2 = k % dim[1]

        # Find neighbour indices in the SOM grid (including diagonals)
        k1_not_top = k_1 < (dim[0] - 1)
        k1_not_bottom = k_1 > 0
        k2_not_right = k_2 < (dim[1] - 1)
        k2_not_left = k_2 > 0

        # Get the indices of the neighbours (including diagonals)
        k1_up = torch.where(k1_not_top, k_1 + 1, torch.zeros_like(k_1))
        k1_down = torch.where(k1_not_bottom, k_1 - 1, torch.full_like(k_1, dim[0] - 1))
        k2_right = torch.where(k2_not_right, k_2 + 1, torch.zeros_like(k_2))
        k2_left = torch.where(k2_not_left, k_2 - 1, torch.full_like(k_2, dim[1] - 1))

        # Convert to flat indices
        k_up = (k1_up * dim[1] + k_2).long()
        k_down = (k1_down * dim[1] + k_2).long()
        k_right = (k_1 * dim[1] + k2_right).long()
        k_left = (k_1 * dim[1] + k2_left).long()
        k_up_right = (k1_up * dim[1] + k2_right).long()
        k_up_left = (k1_up * dim[1] + k2_left).long()
        k_down_right = (k1_down * dim[1] + k2_right).long()
        k_down_left = (k1_down * dim[1] + k2_left).long()

        # Create the kernel matrix with 1.0 for neighbors and 0.0 elsewhere
        kernel = torch.zeros((dim[0] * dim[1], dim[0] * dim[1]))
        kernel[k, k_up] = weight
        kernel[k, k_down] = weight
        kernel[k, k_right] = weight
        kernel[k, k_left] = weight

        # Weight diagonal neighbours less
        weight = weight / sqrt(2)
        kernel[k, k_up_right] = weight
        kernel[k, k_up_left] = weight
        kernel[k, k_down_right] = weight
        kernel[k, k_down_left] = weight
        kernel[k, k] = 1.0

        self._kernel = self.normalize(kernel)
        super().__init__(dim, **_)

    def compute(self, n: int):
        # SquareKernel doesn't change
        pass


class GaussianKernel(SOMKernel):
    """Kernel with gaussian weights based on the euclidean distance (using koordinates) between the centroids"""

    def __init__(self, dim: tuple[int, int], sigma: float, decay: float, **_) -> None:
        self.sigma = sigma
        self.decay = decay

        k = torch.arange(0, dim[0] * dim[1])

        # Get the coordinates of the centroids in the SOM grid
        k_1 = (k // dim[1]).unsqueeze(1)
        k_2 = (k % dim[1]).unsqueeze(1)

        # Calculate Euclidean distance between all centroids based on their coordinates
        # Calculate differences with wrap-around using modulo
        k_1_diff = (k_1 - k_1.T) % dim[0]
        k_2_diff = (k_2 - k_2.T) % dim[1]
        k_1_diff = torch.min(k_1_diff, dim[0] - k_1_diff)
        k_2_diff = torch.min(k_2_diff, dim[1] - k_2_diff)

        self.dist_mat = torch.sqrt(k_1_diff**2 + k_2_diff**2)

        super().__init__(dim)

    def compute(self, n: int):
        sigma = self.sigma * exp(-n / self.decay)
        soft_neighbourhood = torch.exp(-self.dist_mat / (2 * sigma**2))

        self._kernel = self.normalize(soft_neighbourhood)


class SOM(Model):
    """Classic SOM Model"""

    def __init__(
        self, dim: tuple[int, int], feature_dim: int, device: str = "cpu", **_
    ) -> None:
        """
        Args:
            dim (tuple[int, int]): The dimensionality of the SOM (H, W)
            feature_dim (int): Feature dimensionality (D)
            device (str): The device the model is running on.
        """

        super(SOM, self).__init__()

        self.dim = dim
        self.feature_dim = feature_dim
        self.device = device

        #### Initialize the SOM embeddings
        self.embeddings = nn.Parameter(torch.Tensor(dim[0], dim[1], feature_dim))
        nn.init.trunc_normal_(self.embeddings, std=0.05)

    def dist_vec_flat(self, x: torch.Tensor) -> torch.Tensor:
        """Calculates the distance vector from the input to each SOM centroid

        Args:
            x (torch.Tensor): Input features [B x T x D]

        Returns:
            torch.Tensor: The flat distance tensor [B x T x (H * W) x D]
        """

        x_expanded = x.unsqueeze(2).unsqueeze(2)
        som_expanded = self.embeddings.unsqueeze(0).unsqueeze(0)
        return ((x_expanded - som_expanded) ** 2).view(
            x.shape[0], x.shape[1], -1, self.feature_dim
        )

    def dist_flat(self, x: torch.Tensor) -> torch.Tensor:
        """Calculates the distance from the input to each SOM centroid

        Args:
            x (torch.Tensor): Input features [B x T x D]

        Returns:
            torch.Tensor: The flat distance tensor [B x T x (H * W)]
        """

        dist_vec = self.dist_vec_flat(x)
        return dist_vec.sum(-1)

    def forward(self, x: torch.Tensor):
        """Find the closest centroid for the given Input

        Args:
            x (torch.Tensor): Input vector [B x T x D]

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - Row index [B x T]
                - Collumn index [B x T]
        """

        dist_flat = self.dist_flat(x)
        k = dist_flat.argmin(dim=-1)

        return k // self.dim[1], k % self.dim[1]

    def loss(
        self, x: torch.Tensor, kernel: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Loss consisting of SOM and commitment loss

        Args:
            x (torch.Tensor): Input vector
            kernel (torch.Tensor): Kernel that weights each centroid depending on which centroid is the BMU [(H * W) x (H * W)]

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - SOM loss tensor (Total loss).
                - Commitment loss tensor.
        """

        # Sample latent embedding
        dist_vec_flat = self.dist_vec_flat(x)

        # Uses mean over distance vector to make loss value independent of feature_dim
        dist_flat = dist_vec_flat.mean(dim=-1)

        # Commitment Loss
        # Distance between latent embedding and centroid
        dist_min, k_min = dist_flat.min(dim=-1)
        commit_loss = dist_min.mean()

        # SOM Loss
        som_loss = (kernel[k_min] * dist_flat).mean()

        # `commit_loss` is not added to total loss (`som_loss`) as it is already contained,
        # as long as kernel Tensor is one on the diagonal
        return som_loss, commit_loss

    @property
    def hyperparameters(self):
        return {"dim": self.dim, "feature_dim": self.feature_dim}


class PSOM(Model):
    """PSOM Model"""

    def __init__(
        self,
        dim: tuple[int, int],
        feature_dim: int,
        alpha: float,
        beta: float,
        gamma: float,
        device: str = "cpu",
    ):
        """
        Args:
            dim (tuple[int, int]): The dimensionality of the SOM (H, W)
            feature_dim (int): Feature dimensionality (D)
            alpha (float): The weight for the commitment loss.
            beta (float): Weight for the SOM loss.
            gamma (float): Weight for the KL term of the PSOM clustering loss.
            device (str): The device the model is running on.
        """

        super(PSOM, self).__init__()

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self.som = SOM(dim, feature_dim, device)
        self.som_loss = self.som.loss
        self.dist_flat = self.som.dist_flat

        k = torch.arange(0, dim[0] * dim[1])

        # Get the coordinates of the centroids in the SOM grid
        k_1 = k // dim[1]
        k_2 = k % dim[1]

        # Find neighbour indices in the SOM grid
        k1_not_top = k_1 < (dim[0] - 1)
        k1_not_bottom = k_1 > 0
        k2_not_right = k_2 < (dim[1] - 1)
        k2_not_left = k_2 > 0

        k1_up = torch.where(k1_not_top, k_1 + 1, torch.zeros_like(k_1))
        k1_down = torch.where(k1_not_bottom, k_1 - 1, torch.full_like(k_1, dim[0] - 1))
        k2_right = torch.where(k2_not_right, k_2 + 1, torch.zeros_like(k_2))
        k2_left = torch.where(k2_not_left, k_2 - 1, torch.full_like(k_2, dim[1] - 1))

        # Get the indices of the neighbours
        self._k_up = (k1_up * dim[1] + k_2).long().to(device)
        self._k_down = (k1_down * dim[1] + k_2).long().to(device)
        self._k_right = (k_1 * dim[1] + k2_right).long().to(device)
        self._k_left = (k_1 * dim[1] + k2_left).long().to(device)

    @property
    def feature_dim(self):
        return self.som.feature_dim

    def soft_assignment(self, x: torch.Tensor):
        """Calculate the soft assingments between a given input and each centroids

        Args:
            x (torch.Tensor): Input Tensor [B x T x D].

        Returns:
            torch.Tensor: Soft assignment [B x T x (H * W)].
        """

        dist_flat = self.dist_flat(x)

        assert (dist_flat >= 0).all(), "Distance should never be negative"

        # Add epsilon to reduce numerical instability when something is divided by q
        q = EPSILON + (1.0 / (1.0 + dist_flat / self.alpha)) ** (
            (self.alpha + 1.0) / 2.0
        )
        return q / q.sum(dim=-1, keepdim=True)

    @classmethod
    def target_distribution(cls, q: torch.Tensor) -> torch.Tensor:
        """Compute target T-Distribution

        Args:
            q (torch.Tensor): Soft assignment distribution between data points and centroids [B x T x (H * W)].

        Returns:
            torch.Tensor: Target distribution [B x T x (H * W)].
        """

        p = (q**2) / q.sum(dim=0).sum(dim=1, keepdim=True)
        return p / p.sum(dim=-1, keepdim=True)

    def soft_som_loss(self, q: torch.Tensor) -> torch.Tensor:
        """Compute the Soft SOM loss.

        Args:
            q (torch.Tensor): Soft assignment distribution between data points and centroids [B x T x (H * W)].

        Returns:
            torch.Tensor: SOM loss value [1].
        """

        # Gather soft assignment of neighbours for each centroid
        q_up = q[:, :, self._k_up]
        q_down = q[:, :, self._k_down]
        q_left = q[:, :, self._k_left]
        q_right = q[:, :, self._k_right]

        neighbour_assignments = torch.stack([q_up, q_down, q_left, q_right], dim=3)

        # log neighbour assignment and sum all neighbours for each centroid
        neighbour_log = torch.log(neighbour_assignments).sum(dim=3)

        # multiply with center embedding assignment and sum all centroids
        som_loss = -(q.detach() * neighbour_log).mean()

        return som_loss

    def commitment_loss(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Compute the SOM commitment loss.

        Args:
            q (torch.Tensor): Soft assignment distribution between data points and centroids [B x T x (H * W)].
            p (torch.Tensor): Target T-Distribution between data points and centroids [B x T x (H * W)].

        Returns:
            torch.Tensor: Commitment loss value [1].
        """

        return (p * torch.log(p / q)).mean()

    def loss(
        self, x: torch.Tensor, p: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Total loss of the PSOM model

        Args:
            x (torch.Tensor): Input tensor in original dimensions.
            p (torch.Tensor): Target distribution

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total loss tensor.
                - Commitment loss tensor.
                - Soft SOM loss tensor.
        """

        q = self.soft_assignment(x)
        q_ng = self.soft_assignment(x.detach())

        # Commitment loss
        commit_loss = self.commitment_loss(q, p)

        # SOM loss
        soft_som_loss = self.soft_som_loss(q_ng)

        # Total loss
        loss = self.gamma * commit_loss + self.beta * soft_som_loss

        return loss, commit_loss, soft_som_loss

    @property
    def hyperparameters(self):
        return {
            "dim": self.som.dim,
            "feature_dim": self.feature_dim,
            "alpha": self.alpha,
            "beta": self.beta,
            "gamma": self.gamma,
        }
