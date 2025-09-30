"""
Reproduction of DPSOM from [T-DPSOM - An Interpretable Clustering Method for Unsupervised Learning of Patient Health States](https://dl.acm.org/doi/10.1145/3450439.3451872)

Original Code: https://github.com/ratschlab/dpsom
"""

from pathlib import Path
from typing import Any, Self, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..const import EPSILON
from .vae import ProbVAE, FCNNEncoderDecoder


class RatschlabDPSOM(nn.Module):
    """DPSOM Model"""

    _epochs = 0

    def __init__(
        self,
        latent_dim: int,
        som_dim: tuple[int, int],
        input_length: int,
        input_channels: int,
        alpha: float,
        beta: float,
        gamma: float,
        theta: float,
        dropout: float,
        kl_weight: float,
        device: str = "cpu",
        **_,  # Used to allow loading of models with deprecated parameters
    ):
        """Initialization method for the DPSOM model object.
        Args:
            latent_dim (int): The dimensionality of the latent embeddings.
            som_dim (list): The dimensionality of the self-organizing map.
            input_length (int): The length of the input sequence.
            input_channels (int): Dimensions of each sample.
            alpha (float): The weight for the commitment loss.
            beta (float): Weight for the SOM loss.
            gamma (float): Weight for the KL term of the PSOM clustering loss.
            theta (float): Weight for the VAE loss.
            dropout (float): Dropout factor for the feed-forward layers of the VAE.
            kl_weight (float): Weight of the regularization term of the ELBO.
            device (str): The device the model is running on.
        """

        super(RatschlabDPSOM, self).__init__()

        self.device = device

        self.latent_dim = latent_dim
        self.som_dim = som_dim

        self.input_length = input_length
        self.input_channels = input_channels

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.theta = theta
        self.dropout = dropout

        # Initialize the SOM embeddings
        self.embeddings = nn.Parameter(torch.Tensor(som_dim[0], som_dim[1], latent_dim))
        nn.init.trunc_normal_(self.embeddings, std=0.05)

        # Define encoder and decoder
        self.vae = ProbVAE(
            FCNNEncoderDecoder(
                input_length,
                input_channels,
                latent_dim,
                [500, 500, 2000],
                dropout,
            ),
            kl_weight,
            device,
        )
        self.encode = self.vae.encode
        self.decode = self.vae.decode
        self.vae_loss = self.vae.loss

        k = torch.arange(0, self.som_dim[0] * self.som_dim[1])

        # Get the coordinates of the centroids in the SOM grid
        k_1 = k // self.som_dim[0]
        k_2 = k % self.som_dim[1]

        # Find neighbour indices in the SOM grid
        k1_not_top = k_1 < (self.som_dim[0] - 1)
        k1_not_bottom = k_1 > 0
        k2_not_right = k_2 < (self.som_dim[1] - 1)
        k2_not_left = k_2 > 0

        k1_up = torch.where(k1_not_top, k_1 + 1, torch.zeros_like(k_1))
        k1_down = torch.where(
            k1_not_bottom, k_1 - 1, torch.full_like(k_1, self.som_dim[0] - 1)
        )
        k2_right = torch.where(k2_not_right, k_2 + 1, torch.zeros_like(k_2))
        k2_left = torch.where(
            k2_not_left, k_2 - 1, torch.full_like(k_2, self.som_dim[1] - 1)
        )

        # Get the indices of the neighbours
        self._k_up = (k1_up * self.som_dim[0] + k_2).long().to(device)
        self._k_down = (k1_down * self.som_dim[0] + k_2).long().to(device)
        self._k_right = (k_1 * self.som_dim[0] + k2_right).long().to(device)
        self._k_left = (k_1 * self.som_dim[0] + k2_left).long().to(device)

    @classmethod
    def from_vae(
        cls,
        vae: ProbVAE,
        som_dim: tuple[int, int],
        alpha: float,
        beta: float,
        gamma: float,
        theta: float,
        kl_weight: float,
        device: str = "cpu",
        **_,  # Used to allow loading of models with deprecated parameters
    ):
        """Initialize DPSOM with pretrained/preconfigured VAE"""

        self = cls(
            vae.latent_dim,
            som_dim,
            vae.input_length,
            vae.input_channels,
            alpha,
            beta,
            gamma,
            theta,
            vae.dropout,
            kl_weight,
            device,
        )

        # Overwrite default VAE with preconfigured VAE
        self.vae = vae.to(device)
        self.encode = self.vae.encode
        self.decode = self.vae.decode
        self.vae_loss = self.vae.loss

        return self

    @property
    def kl_weight(self):
        return self.vae.kl_weight

    @kl_weight.setter
    def kl_weight(self, value: float):
        self.vae.kl_weight = value

    def centroid(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Get coordinates of the centroid the input is assigned to when encoded

        Args:
            x (torch.Tensor): Input tensor in original dimensions.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - Row coordinate.
                - Collumn coordinate
        """

        z, _ = self.encode(x)
        dist_flat = self.embedding_dist_flat(z)

        k = dist_flat.argmin(dim=-1)
        return k // self.som_dim[0], k % self.som_dim[0]

    def sample(self, mean: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick to sample from latent space."""

        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mean + eps * std

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through the VAE (For training)

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Reconstructed input mean tensor.
                - Reconstructed input standard deviation tensor.
                - Latent mean tensor.
                - Latent log variance tensor.
                - Sampled latent space tensor.
        """

        z_mean, z_log_var = self.encode(x)
        z = self.sample(z_mean, z_log_var)

        x_hat_mean, x_hat_std = self.decode(z)

        return x_hat_mean, x_hat_std, z_mean, z_log_var, z

    def embedding_dist_flat(self, z: torch.Tensor) -> torch.Tensor:
        """Calculate the distance between the centroids and a latent embedding"""

        z_expanded = z.unsqueeze(2).unsqueeze(2)
        som_expanded = self.embeddings.unsqueeze(0).unsqueeze(0)
        return torch.sum((z_expanded - som_expanded) ** 2, dim=-1).view(
            z.shape[0], z.shape[1], -1
        )

    def embedding_soft_assignment(self, z: torch.Tensor) -> torch.Tensor:
        """Calculate the soft assingments between centroids and a latent embedding"""

        dist_flat = self.embedding_dist_flat(z)

        assert (dist_flat >= 0).all(), "Dist Flat should never be negative"

        q = (EPSILON + 1.0 / (1.0 + dist_flat / self.alpha)) ** (
            (self.alpha + 1.0) / 2.0
        )  # Add epsilon to reduce numerical instability when something is divided by q
        return q / q.sum(dim=-1, keepdim=True)

    def target_distribution(self, q: torch.Tensor) -> torch.Tensor:
        """Compute target T-Distribution"""

        p = q**2 / q.sum(dim=0, keepdim=True).sum(dim=1, keepdim=True)
        return p / p.sum(dim=-1, keepdim=True)

    def soft_som_loss(self, q: torch.Tensor) -> torch.Tensor:
        """Compute the Soft SOM loss.

        Args:
            q (torch.Tensor): Soft assignment distribution between data points and centroids.

        Returns:
            torch.Tensor: SOM loss value.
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
        som_loss = -(q.detach() * neighbour_log).sum(dim=2).mean()

        return som_loss

    def dpsom_loss(
        self,
        x: torch.Tensor,
        x_hat_mean: torch.Tensor,
        x_hat_std: torch.Tensor,
        z_mean: torch.Tensor,
        z_log_var: torch.Tensor,
        p: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculate the total loss for the DPSOM model.

        Args:
            x (torch.Tensor): Input tensor in original dimensions.
            x_hat_mean (torch.Tensor): Reconstructed input mean tensor.
            x_hat_std (torch.Tensor): Reconstructed input standard deviation tensor.
            z_mean (torch.Tensor): Latent mean tensor.
            z_log_var (torch.Tensor): Latent log variance tensor.
            p (torch.Tensor): Target distribution

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total loss tensor.
                - Reconstruction loss tensor.
                - KL divergence loss tensor.
                - Commitment loss tensor.
                - Soft SOM loss tensor.
        """

        # Sample latent embedding
        z = self.sample(z_mean, z_log_var)

        # Compute VAE Loss
        vae_loss, recon_loss, kl_div = self.vae_loss(
            x, x_hat_mean, x_hat_std, z_mean, z_log_var
        )

        # Compute SOM Loss
        q = self.embedding_soft_assignment(z)
        q_ng = self.embedding_soft_assignment(
            z.detach()
        )  # Detach so that PSOM loss doesn't influence encoder

        # Commitment loss
        commit_loss = (p * torch.log(p / q)).sum(dim=-1).mean()

        # SOM loss
        soft_som_loss = self.soft_som_loss(q_ng)

        # Total loss
        loss = (
            self.theta * (vae_loss)
            + self.gamma * commit_loss
            + self.beta * soft_som_loss
        )

        return loss, recon_loss, kl_div, commit_loss, soft_som_loss

    def som_loss_orig(
        self, mean: torch.Tensor, log_var: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Standard SOM loss used for initialization (original but less efficient implementation)

        Args:
            mean (torch.Tensor): Latent mean tensor.
            log_var (torch.Tensor): Latent log variance tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total loss tensor.
                - Commitment loss tensor.
                - SOM loss tensor.
        """

        # Sample latent embedding
        z_ng = self.sample(mean, log_var).detach()
        dist_flat = self.embedding_dist_flat(z_ng)

        k_min = dist_flat.argmin(dim=-1).to(self.device)
        k_1, k_2 = k_min // self.som_dim[0], k_min % self.som_dim[0]

        # Commitment Loss
        # Distance between latent embedding and centroid
        embedding = self.embeddings[k_1, k_2, :]
        commit_loss = F.mse_loss(z_ng, embedding)

        # SOM Loss
        # Average distance between latent embedding and neighbour centroids
        embeddings_flat = self.embeddings.view(-1, self.latent_dim)

        k_up = self._k_up[k_min]
        emb_up = embeddings_flat[k_up]

        k_down = self._k_down[k_min]
        emb_down = embeddings_flat[k_down]

        k_left = self._k_left[k_min]
        emb_left = embeddings_flat[k_left]

        k_right = self._k_right[k_min]
        emb_right = embeddings_flat[k_right]

        neighbours = torch.stack([emb_up, emb_down, emb_left, emb_right], dim=2)
        som_loss = F.mse_loss(z_ng.unsqueeze(2).expand_as(neighbours), neighbours)

        return commit_loss + som_loss, commit_loss, som_loss

    def som_loss(
        self, mean: torch.Tensor, log_var: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Standard SOM loss used for initialization (Faster than original implementation, Training results may differ)

        Args:
            mean (torch.Tensor): Latent mean tensor.
            log_var (torch.Tensor): Latent log variance tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total loss tensor.
                - Commitment loss tensor.
                - SOM loss tensor.
        """

        # Sample latent embedding
        z = self.sample(mean, log_var)
        dist_flat = self.embedding_dist_flat(z.detach())

        # Commitment Loss
        # Distance between latent embedding and centroid
        dist_min, k_min = dist_flat.min(dim=-1)
        commit_loss = (
            dist_min.mean() / self.latent_dim
        )  # Norm so the loss is equivalent to the original implementation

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

        som_loss = (
            torch.stack([dist_up, dist_down, dist_left, dist_right]).mean()
            / self.latent_dim
        )  # Norm so the loss is equivalent to the original implementation

        return commit_loss + som_loss, commit_loss, som_loss

    def save(self, path: Path, training_state: dict = {}):
        """Save model to the given path"""

        torch.save(
            {
                "state_dict": self.state_dict(),
                "training_state": training_state,
                "hyperparameters": {
                    "vae": self.vae.hypermarameter,
                    "som_dim": self.som_dim,
                    "alpha": self.alpha,
                    "beta": self.beta,
                    "gamma": self.gamma,
                    "theta": self.theta,
                    "dropout": self.dropout,
                    "kl_weight": self.kl_weight,
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str = "cpu", **overwrite) -> tuple[Self, dict]:
        """Load model checkpoint from file

        Args:
            path (Path): Path to the model checkpoint
            device (str): Device to use for the model
            **overwrite: Overwrite model arguments (see model init, don't overwrite arguments affecting the parameter count)
        """

        ckp = torch.load(path)
        hypr: dict[str, Any] = ckp["hyperparameters"]

        # Preinitialize VAE to allow compatibility with arbitrary VAE configuration
        vae = ProbVAE.from_hyperparameters(**hypr.pop("vae"))

        hyperparameters = {**ckp["hyperparameters"], **overwrite}
        model = cls.from_vae(vae, **hyperparameters, device=device)
        
        model.load_state_dict(ckp["state_dict"])

        return model, ckp["training_state"]
