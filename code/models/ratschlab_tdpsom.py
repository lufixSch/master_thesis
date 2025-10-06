"""
Reproduction of TDPSOM from [T-DPSOM - An Interpretable Clustering Method for Unsupervised Learning of Patient Health States](https://dl.acm.org/doi/10.1145/3450439.3451872)

Original Code: https://github.com/ratschlab/dpsom
"""

from pathlib import Path
from typing import Self
from torch import nn, optim
import torch

from ..const import EPSILON
from .ratschlab_dpsom import RatschlabDPSOM
from .distributions import IndependentNormal


class RatschlabTDPSOM(nn.Module):
    """TDPSOM Model"""

    _epoch = 0

    def __init__(
        self,
        latent_dim: int,
        som_dim: tuple[int, int],
        lstm_dim: int,
        learning_rate: float,
        decay_factor: float,
        decay_steps: int,
        input_length: int,
        input_channels: int,
        alpha: float,
        beta: float,
        gamma: float,
        kappa: float,
        theta: float,
        dropout: float,
        prior: float,
        max_prior: float,
        prior_anneal_time: int,
        prior_anneal_warmup: int,
        device: str = "cpu",
    ):
        """Initialization method for the DPSOM model object.
        Args:
            latent_dim (int): The dimensionality of the latent embeddings.
            som_dim (list): The dimensionality of the self-organizing map.
            learning_rate (float): The learning rate for the optimization.
            decay_factor (float): The factor for the learning rate decay.
            decay_steps (int): The number of optimization steps before every learning rate
                decay.
            input_length (int): The length of the input sequence.
            input_channels (int): The number of channels of the input data points.
            alpha (float): The weight for the commitment loss.
            beta (float): Weight for the SOM loss.
            gamma (float): Weight for the KL term of the PSOM clustering loss.
            kappa (float): Weight for the smoothness loss.
            theta (float): Weight for the VAE loss.
            dropout (float): Dropout factor for the feed-forward layers of the VAE.
            prior (float): Weight of the regularization term of the ELBO.
            max_prior (float): Maximum weight of the regularization term of the ELBO.
            prior_anneal_time (int): Factor to increase `prior` during training.
            prior_anneal_warmup (int): Number of epochs to wait before changing `prior`.
            device (str): The device the model is running on.
        """

        super(RatschlabTDPSOM, self).__init__()

        self.device = device
        self.input_length = input_length
        self.input_channels = input_channels

        self.latent_dim = latent_dim
        self.lstm_dim = lstm_dim

        self.learning_rate = learning_rate
        self.decay_steps = decay_steps
        self.decay_factor = decay_factor

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.kappa = kappa
        self.theta = theta
        self.dropout = dropout

        self._initial_factors = {}
        """Saves initial values for loss factors in case the training state gets reset.

        See `step(reset=True)`
        """

        self.dpsom = RatschlabDPSOM(
            latent_dim,
            som_dim,
            learning_rate,
            decay_factor,
            decay_steps,
            input_length,
            input_channels,
            alpha,
            beta,
            gamma,
            theta,
            dropout,
            prior,
            max_prior,
            prior_anneal_time,
            prior_anneal_warmup,
            device,
        )

        self.lstm = nn.LSTM(latent_dim, lstm_dim, batch_first=True, num_layers=1)
        self.predictor = nn.Sequential(
            nn.Linear(lstm_dim, lstm_dim),
            nn.LeakyReLU(),
        )
        self.pred_mean = nn.Linear(lstm_dim, latent_dim)
        self.pred_std = nn.Sequential(nn.Linear(lstm_dim, latent_dim), nn.Softplus())

        # Optimizer and learning rate scheduler
        self.init_optimizer()

        # Map DPSOM functions
        self.encode = self.dpsom.encode
        self.decode = self.dpsom.decode
        self.centroid = self.dpsom.centroid
        self.sample = self.dpsom.sample
        self.embedding_dist_flat = self.dpsom.embedding_dist_flat
        self.embedding_soft_assignment = self.dpsom.embedding_soft_assignment
        self.target_distribution = self.dpsom.target_distribution
        self.vae_loss = self.dpsom.vae_loss
        self.soft_som_loss = self.dpsom.soft_som_loss
        self.som_loss_orig = self.dpsom.som_loss_orig
        self.som_loss = self.dpsom.som_loss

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

        self.dpsom.step(reset)

        if reset:
            self._epochs = 0
        else:
            self._epochs += 1

    def predict(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Model the likelihood of the next latent state as a multivariate independant normal distribution.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - Distribution mean.
                - Distribution standard deviation
        """

        lstm_out, _ = self.lstm(z)
        lstm_out = lstm_out.view(-1, self.lstm_dim)

        pred = self.predictor(lstm_out)
        z_next_mean, z_next_std = self.pred_mean(pred), self.pred_std(pred)

        return (
            z_next_mean.view(-1, self.input_length, self.dpsom.latent_dim),
            z_next_std.view(-1, self.input_length, self.dpsom.latent_dim),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Forward pass through the VAE (For training)

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Reconstructed input mean tensor.
                - Reconstructed input standard deviation tensor.
                - Latent mean tensor.
                - Latent log variance tensor.
                - Sampled latent space tensor.
        """

        return self.dpsom.forward(x)

    def prediction_loss(
        self, z: torch.Tensor, z_next_mean: torch.Tensor, z_next_std: torch.Tensor
    ):
        """Calculate the prediction loss

        Args:
            z (torch.Tensor): Sampled latent space tensor.
            z_next_mean (torch.Tensor): Predicted mean of the next latent state.
            z_next_std (torch.Tensor): Predicted standard deviation of the next latent state.

        Returns:
            torch.Tensor: The log likelihood loss for the prediction.
        """

        z_next = torch.concat([z[:, 1:], z[:, -1:]]).detach()

        dist = IndependentNormal(z_next_mean, z_next_std)
        log_lh_loss = -torch.mean(dist.log_prob(z_next))

        return log_lh_loss

    def smoothness_loss(self, z: torch.Tensor):
        """Calculate the smoothness loss for the SOM.

        Args:
            z (torch.Tensor): Sampled latent space tensor.
            k_min (torch.Tensor): Indices of the minimum distance nodes in the SOM grid.

        Returns:
            torch.Tensor: The smoothness loss tensor.
        """

        dist_flat = self.embedding_dist_flat(z)
        k_min = dist_flat.argmin(dim=-1).to(self.device)

        k_prev = torch.concat([k_min[:, 0:1], k_min[:, :-1]], dim=1)
        k_prev_1, k_prev_2 = (
            k_prev // self.dpsom.som_dim[0],
            k_min % self.dpsom.som_dim[0],
        )

        embeddings = self.dpsom.embeddings[k_prev_1, k_prev_2, :].detach()
        diff = torch.sum((z - embeddings) ** 2, dim=-1)

        q = (EPSILON + 1.0 / (1.0 + diff / self.alpha)) ** (
            (self.alpha + 1.0) / 2.0
        )  # Add epsilon to reduce numerical instability when something is divided by q

        return -q.mean()

    def tdpsom_loss(
        self,
        x: torch.Tensor,
        x_hat_mean: torch.Tensor,
        x_hat_std: torch.Tensor,
        z_mean: torch.Tensor,
        z_log_var: torch.Tensor,
        p: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Calculate the total loss for the T-DPSOM model.

        Args:
            x (torch.Tensor): Input tensor in original dimensions.
            x_hat_mean (torch.Tensor): Reconstructed input mean tensor.
            x_hat_std (torch.Tensor): Reconstructed input standard deviation tensor.
            z_mean (torch.Tensor): Latent mean tensor.
            z_log_var (torch.Tensor): Latent log variance tensor.
            p (torch.Tensor): Target distribution

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total loss tensor.
                - Reconstruction loss tensor.
                - KL divergence loss tensor.
                - Commitment loss tensor.
                - Soft SOM loss tensor.
                - Smoothness loss
        """

        # Sample latent embedding
        z = self.sample(z_mean, z_log_var)

        ## Compute VAE Loss
        vae_loss, recon_loss, kl_div = self.vae_loss(
            x, x_hat_mean, x_hat_std, z_mean, z_log_var
        )

        ## Compute SOM Loss
        q = self.embedding_soft_assignment(z)
        q_ng = self.embedding_soft_assignment(
            z.detach()
        )  # Detach so that PSOM loss doesn't influence encoder

        # Commitment loss
        commit_loss = (p * torch.log(p / q)).sum(dim=-1).mean()

        # Soft SOM loss
        soft_som_loss = self.soft_som_loss(q_ng)

        # Smoothness loss
        smoothness_loss = self.smoothness_loss(z)

        # Total loss
        loss = (
            self.theta * (vae_loss)
            + self.gamma * commit_loss
            + self.beta * soft_som_loss
            + self.kappa * smoothness_loss
        )

        return loss, recon_loss, kl_div, commit_loss, soft_som_loss, smoothness_loss

    def save(self, path: Path):
        """Save model to the given path"""

        torch.save(
            {
                "state_dict": self.state_dict(),
                "hyperparameters": {
                    "latent_dim": self.dpsom.latent_dim,
                    "som_dim": self.dpsom.som_dim,
                    "lstm_dim": self.lstm_dim,
                    "learning_rate": self.learning_rate,
                    "decay_factor": self.decay_factor,
                    "decay_steps": self.decay_steps,
                    "input_length": self.input_length,
                    "input_channels": self.input_channels,
                    "alpha": self.alpha,
                    "beta": self.beta,
                    "gamma": self.gamma,
                    "kappa": self.kappa,
                    "theta": self.theta,
                    "dropout": self.dropout,
                    "prior": self.dpsom.prior,
                    "max_prior": self.dpsom.kl_weight,
                    "prior_anneal_time": self.dpsom.prior_anneal_time,
                    "prior_anneal_warmup": self.dpsom.prior_anneal_warmup,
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
