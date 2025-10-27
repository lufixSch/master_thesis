import torch
import torch.nn as nn

from ..const import EPSILON
from .base import Model


class SOM(Model):
    """Classic SOM Model"""

    def __init__(
        self, dim: tuple[int, int], feature_dim: int, device: str = "cpu"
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

        #### Precalculate neighbourhood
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

    def loss(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Loss consisting of SOM and commitment loss

        Args:
            x (torch.Tensor): Input vector

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total loss tensor.
                - Commitment loss tensor.
                - SOM loss tensor.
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
        # Average distance between latent embedding and neighbour centroids
        k_up = self._k_up[k_min]
        dist_up = dist_flat.gather(2, k_up.unsqueeze(2))

        k_down = self._k_down[k_min]
        dist_down = dist_flat.gather(2, k_down.unsqueeze(2))

        k_left = self._k_left[k_min]
        dist_left = dist_flat.gather(2, k_left.unsqueeze(2))

        k_right = self._k_right[k_min]
        dist_right = dist_flat.gather(2, k_right.unsqueeze(2))

        som_loss = torch.stack([dist_up, dist_down, dist_left, dist_right]).mean()

        return commit_loss + som_loss, commit_loss, som_loss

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

    @property
    def feature_dim(self):
        return self.som.feature_dim

    def soft_assignment(self, x: torch.Tensor):
        """Calculate the soft assingments between centroids and a

        Args:
            x (torch.Tensor): Input Tensor [B x T x D].

        Returns:
            torch.Tensor: Target distribution [B x T x (H * W)].
        """

        dist_flat = self.dist_flat(x)

        assert (dist_flat >= 0).all(), "Distance should never be negative"

        # Add epsilon to reduce numerical instability when something is divided by q
        q = (EPSILON + 1.0 / (1.0 + dist_flat / self.alpha)) ** (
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

        p = q**2 / q.sum(dim=0, keepdim=True).sum(dim=1, keepdim=True)
        return p / p.sum(dim=-1, keepdim=True)

    def soft_som_loss(self, q: torch.Tensor) -> torch.Tensor:
        """Compute the Soft SOM loss.

        Args:
            q (torch.Tensor): Soft assignment distribution between data points and centroids [B x T x (H * W)].

        Returns:
            torch.Tensor: SOM loss value [1].
        """

        # Gather soft assignment of neighbours for each centroid
        q_up = q[:, :, self.som._k_up]
        q_down = q[:, :, self.som._k_down]
        q_left = q[:, :, self.som._k_left]
        q_right = q[:, :, self.som._k_right]

        neighbour_assignments = torch.stack([q_up, q_down, q_left, q_right], dim=3)

        # log neighbour assignment and sum all neighbours for each centroid
        neighbour_log = torch.log(neighbour_assignments).sum(dim=3)

        # multiply with center embedding assignment and sum all centroids
        som_loss = -(q.detach() * neighbour_log).sum(dim=2).mean()

        return som_loss

    def commitment_loss(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Compute the SOM commitment loss.

        Args:
            q (torch.Tensor): Soft assignment distribution between data points and centroids [B x T x (H * W)].
            p (torch.Tensor): Target T-Distribution between data points and centroids [B x T x (H * W)].

        Returns:
            torch.Tensor: Commitment loss value [1].
        """

        return (p * torch.log(p / q)).sum(dim=-1).mean()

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
