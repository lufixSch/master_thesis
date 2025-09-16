"""
Reproduction of DPSOM from [T-DPSOM - An Interpretable Clustering Method for Unsupervised Learning of Patient Health States](https://dl.acm.org/doi/10.1145/3450439.3451872)

Original Code: https://github.com/ratschlab/dpsom
"""

import math
from pathlib import Path
from typing import Self, Tuple
import torch
import torch.nn as nn
import torch.distributions as D
import torch.optim as optim
import torch.nn.functional as F

from ..const import EPSILON


class IndependentNormal:
    """Independent multivariate normal distribution parametrized by mean and standard deviation

    NOTE: Can be initialized with multiple batches. Always assumes dim 0 to be batches.
    """

    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        if mean.shape != std.shape:
            raise ValueError(
                f"Mean and Standard deviation should have the same dimensions but are instead: {mean.shape} (mean), {std.shape} (std)"
            )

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
            -0.5 * ((x - self.mean) ** 2) / (var + EPSILON)
            - 0.5 * math.log(2 * math.pi)
            - log_std
        )  # .sum(dim=1)


class DPSOM(nn.Module):
    """DPSOM Model"""

    _epochs = 0

    def __init__(
        self,
        latent_dim: int = 100,
        som_dim: tuple[int, int] = (8, 8),
        learning_rate: float = 1e-4,
        decay_factor: float = 0.99,
        decay_steps: int = 1000,
        input_length: int = 28,
        input_channels: int = 1,
        alpha: float = 10.0,
        beta: float = 0.25,
        gamma: float = 20.0,
        theta: float = 1.0,
        dropout: float = 0.5,
        prior: float = 0.5,
        max_prior: float = 1.0,
        prior_anneal_time: int = 200,
        prior_anneal_warmup: int = 10,
        device: str = "cpu",
    ):
        """Initialization method for the DPSOM model object.
        Args:
            latent_dim (int): The dimensionality of the latent embeddings (default: 100).
            som_dim (list): The dimensionality of the self-organizing map (default: [8,8]).
            learning_rate (float): The learning rate for the optimization (default: 1e-4).
            decay_factor (float): The factor for the learning rate decay (default: 0.95).
            decay_steps (int): The number of optimization steps before every learning rate
                decay (default: 1000).
            input_length (int): The length of the input data points (default: 28).
            input_channels (int): The number of channels of the input data points (default: 1).
            alpha (float): The weight for the commitment loss (default: 10.).
            beta (float): Weight for the SOM loss (default: 20).
            gamma (float): Weight for the KL term of the PSOM clustering loss (default: 20).
            theta (float): Weight for the VAE loss (default: 1).
            dropout (float): Dropout factor for the feed-forward layers of the VAE (default: 0.5).
            prior (float): Weight of the regularization term of the ELBO (default: 0.5).
            max_prior (float): Maximum weight of the regularization term of the ELBO (default: 1.0).
            prior_anneal_time (int): Factor to increase `prior` during training (default: 200).
            prior_anneal_warmup (int): Number of epochs to wait before changing `prior` (default: 10).
            device (str): The device the model is running on (default: cpu).
        """

        super(DPSOM, self).__init__()

        self.device = device

        self.latent_dim = latent_dim
        self.som_dim = som_dim
        self.learning_rate = learning_rate
        self.decay_factor = decay_factor
        self.decay_steps = decay_steps

        self.input_length = input_length
        self.input_channels = input_channels
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.theta = theta
        self.dropout = dropout

        self.prior = prior
        self.max_prior = max_prior
        self.prior_anneal_time = prior_anneal_time
        self.prior_anneal_warmup = prior_anneal_warmup

        self._initial_factors = {"prior": prior}
        """Saves initial values for loss factors in case the training state gets reset.

        See `step(reset=True)`
        """

        # Initialize the SOM embeddings
        self.embeddings = nn.Parameter(torch.Tensor(som_dim[0], som_dim[1], latent_dim))
        nn.init.trunc_normal_(self.embeddings, std=0.05)

        # Define encoder and decoder
        self.encoder = nn.Sequential(
            # First Layer
            nn.Linear(input_length * input_channels, 500),
            nn.LeakyReLU(),
            nn.Dropout(p=self.dropout),
            nn.BatchNorm1d(500),
            # Second Layer
            nn.Linear(500, 500),
            nn.LeakyReLU(),
            nn.Dropout(p=self.dropout),
            nn.BatchNorm1d(500),
            # Third Layer
            nn.Linear(500, 2000),
            nn.BatchNorm1d(2000),
            nn.LeakyReLU(),
            nn.Dropout(p=self.dropout),
        )

        self.latent_mean = nn.Linear(2000, self.latent_dim)
        self.latent_logvar = nn.Linear(2000, self.latent_dim)

        self.decoder = nn.Sequential(
            # Input Layer
            nn.Linear(self.latent_dim, 2000),
            nn.LeakyReLU(),
            nn.BatchNorm1d(2000),
            # Third Layer
            nn.Linear(2000, 500),
            nn.LeakyReLU(),
            nn.BatchNorm1d(500),
            # Second Layer
            nn.Linear(500, 500),
            nn.LeakyReLU(),
            nn.BatchNorm1d(500),
        )

        self.decoder_mean = nn.Sequential(
            nn.Linear(500, input_length * input_channels),
        )
        self.decoder_std = nn.Sequential(
            nn.Linear(500, input_length * input_channels), nn.Softplus()
        )

        # Optimizer and learning rate scheduler
        self.init_optimizer()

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

    def init_optimizer(
        self,
        learning_rate: float | None = None,
        decay_steps: int | None = None,
        decay_factor: float | None = None,
    ):
        """Uses the hyperparameters given during model creation to (re-)initialize optimizer and scheduler

        Arguments can be used to overwrite the default. If none is provided defaults from model initialization are used.
        """

        self.optimizer = optim.Adam(
            self.parameters(), lr=learning_rate or self.learning_rate
        )
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=decay_steps or self.decay_steps,
            gamma=decay_factor or self.decay_factor,
        )

    def step(self, reset: bool = False):
        """Step for internal changes to loss factors and similar. Run once per epoch.

        NOTE: Manual calling of `optimizer.step()` and `scheduler.step()` is still required
        """

        if reset:
            self._epochs = 0
            self.prior = self._initial_factors["prior"]
        else:
            self._epochs += 1

        if self._epochs > self.prior_anneal_warmup:
            self.prior += min(1.0 / self.prior_anneal_time, self.max_prior)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encoder that returns parameters of latent distribution.

        Args:
            x (torch.Tensor): Input tensor in original dimensions.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - Latent mean tensor.
                - Latent log variance tensor.
        """

        x = x.view(-1, self.input_channels * self.input_length)
        h = self.encoder(x)

        mean, log_var = self.latent_mean(h), self.latent_logvar(h)
        return mean, log_var

    def decode(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decoder that models the likelihood of different inputs given the latent embedding as a multivariate independant normal distribution.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - Distribution mean.
                - Distribution standard deviation.
        """

        h = self.decoder(z)
        mean, std = self.decoder_mean(h), self.decoder_std(h)
        return mean, std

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

        k = dist_flat.argmin(dim=1)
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

        z_expanded = z.unsqueeze(1).unsqueeze(1)
        som_expanded = self.embeddings.unsqueeze(0)
        return torch.sum((z_expanded - som_expanded) ** 2, dim=-1).view(z.shape[0], -1)

    def embedding_soft_assignment(self, z: torch.Tensor) -> torch.Tensor:
        """Calculate the soft assingments between centroids and a latent embedding"""

        dist_flat = self.embedding_dist_flat(z)

        assert (dist_flat >= 0).all(), "Dist Flat should never be negative"

        q = (EPSILON + 1.0 / (1.0 + dist_flat / self.alpha)) ** (
            (self.alpha + 1.0) / 2.0
        )  # Add epsilon to reduce numerical instability when something is divided by q
        return q / q.sum(dim=1, keepdim=True)

    def target_distribution(self, q: torch.Tensor) -> torch.Tensor:
        """Compute target T-Distribution"""

        p = q**2 / q.sum(dim=0)
        return p / p.sum(dim=1, keepdim=True)

    def vae_loss(
        self,
        x: torch.Tensor,
        x_hat_mean: torch.Tensor,
        x_hat_std: torch.Tensor,
        z_mean: torch.Tensor,
        z_log_var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculate the ELBO loss for the VAE.

        Args:
            x (torch.Tensor): Input tensor in original dimensions.
            x_hat_mean (torch.Tensor): Reconstructed input mean tensor.
            x_hat_log_var (torch.Tensor): Reconstructed input standard deviation tensor.
            z_mean (torch.Tensor): Latent mean tensor.
            z_log_var (torch.Tensor): Latent log variance tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total ELBO loss tensor.
                - Reconstruction loss tensor.
                - KL divergence loss tensor.
        """

        x = x.view(-1, self.input_length * self.input_channels)

        # Reconstruction loss
        dist = IndependentNormal(x_hat_mean, x_hat_std)
        log_lh_loss = -torch.mean(dist.log_prob(x))

        # KL divergence loss
        kl_div = (
            -0.5 * (1 + z_log_var - z_mean.pow(2) - z_log_var.exp()).sum(dim=1)
        ).mean()

        return log_lh_loss + self.prior * kl_div, log_lh_loss, kl_div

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

        x = x.view(-1, self.input_length * self.input_channels)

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
        commit_loss = (p * torch.log(p / q)).sum(dim=1).mean()

        # SOM loss
        soft_som_loss = self.soft_som_loss(q_ng)

        # Total loss
        loss = (
            self.theta * (vae_loss)
            + self.gamma * commit_loss
            + self.beta * soft_som_loss
        )

        return loss, recon_loss, kl_div, commit_loss, soft_som_loss

    def soft_som_loss(self, q: torch.Tensor) -> torch.Tensor:
        """Compute the Soft SOM loss.

        Args:
            q (torch.Tensor): Soft assignment distribution between data points and centroids.

        Returns:
            torch.Tensor: SOM loss value.
        """

        # Gather soft assignment of neighbours for each centroid
        # NOTE: Previous: q.gather(1, self._k_up.unsqueeze(0).unsqueeze(0))
        q_up = q[:, self._k_up]
        q_down = q[:, self._k_down]
        q_left = q[:, self._k_left]
        q_right = q[:, self._k_right]

        neighbour_assignments = torch.stack([q_up, q_down, q_left, q_right], dim=2)

        # log neighbour assignment and sum all neighbours for each centroid
        neighbour_log = torch.log(neighbour_assignments).sum(dim=2)

        # multiply with center embedding assignment and sum all centroids
        som_loss = -(q.detach() * neighbour_log).sum(dim=1).mean()

        return som_loss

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
        z = self.sample(mean, log_var)
        dist_flat = self.embedding_dist_flat(z)

        k_min = dist_flat.argmin(dim=1).to(self.device)
        k_1, k_2 = k_min // self.som_dim[0], k_min % self.som_dim[0]

        # Commitment Loss
        # Distance between latent embedding and centroid
        embedding = self.embeddings[k_1, k_2, :]
        commit_loss = torch.mean((z.detach() - embedding) ** 2)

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

        neighbours = torch.stack([emb_up, emb_down, emb_left, emb_right], dim=1)
        som_loss = torch.mean((z.detach().unsqueeze(1) - neighbours) ** 2)

        return commit_loss + som_loss, commit_loss, som_loss

    def som_loss(
        self, mean: torch.Tensor, log_var: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Standard SOM loss used for initialization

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
        dist_flat = (
            self.embedding_dist_flat(z.detach()) / self.latent_dim
        )  # Norm so the loss is equivalent to the original implementation

        # Commitment Loss
        # Distance between latent embedding and centroid
        dist_min, k_min = dist_flat.min(dim=1)
        commit_loss = dist_min.mean()

        # SOM Loss
        # Average distance between latent embedding and neighbour centroids
        k_up = self._k_up[k_min]
        dist_up = dist_flat.gather(1, k_up.unsqueeze(1))

        k_down = self._k_down[k_min]
        dist_down = dist_flat.gather(1, k_down.unsqueeze(1))

        k_left = self._k_left[k_min]
        dist_left = dist_flat.gather(1, k_left.unsqueeze(1))

        k_right = self._k_right[k_min]
        dist_right = dist_flat.gather(1, k_right.unsqueeze(1))

        som_loss = torch.stack([dist_up, dist_down, dist_left, dist_right]).mean()

        return commit_loss + som_loss, commit_loss, som_loss

    def save(self, path: Path):
        """Save model to the given path"""

        torch.save(
            {
                "state_dict": self.state_dict(),
                "hyperparameters": {
                    "latent_dim": self.latent_dim,
                    "som_dim": self.som_dim,
                    "learning_rate": self.learning_rate,
                    "decay_factor": self.decay_factor,
                    "decay_steps": self.decay_steps,
                    "input_length": self.input_length,
                    "input_channels": self.input_channels,
                    "alpha": self.alpha,
                    "beta": self.beta,
                    "gamma": self.gamma,
                    "theta": self.theta,
                    "dropout": self.dropout,
                    "prior": self.prior,
                    "max_prior": self.max_prior,
                    "prior_anneal_time": self.prior_anneal_time,
                    "prior_anneal_warmup": self.prior_anneal_warmup,
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str = "cpu", **overwrite) -> Self:
        """Load model checkpoint from file

        Args:
            path (Path): Path to the model checkpoint
            device (str): Device to use for the model
            **overwrite: Overwrite model arguments (see model init, don't overwrite arguments affecting the parameter count)
        """

        ckp = torch.load(path)
        hyperparameters = {**ckp["hyperparameters"], **overwrite}
        model = cls(**hyperparameters, device=device)
        model.load_state_dict(ckp["state_dict"])

        return model
