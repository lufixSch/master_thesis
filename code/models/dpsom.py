"""
Modular implementation of DPSOM from [T-DPSOM - An Interpretable Clustering Method for Unsupervised Learning of Patient Health States](https://dl.acm.org/doi/10.1145/3450439.3451872)
"""

from pathlib import Path
from typing import Any, Self
import torch
from .vae import ProbVAE
from .som import PSOM
from .base import Model

from .distributions import IndependentNormal


class DPSOM(Model):
    """DPSOM Model"""

    def __init__(
        self,
        vae: ProbVAE,
        som_dim: tuple[int, int],
        alpha: float,
        beta: float,
        gamma: float,
        theta: float,
        device: str = "cpu",
    ):
        """
        Args:
            vae (ProbVAE): VAE on which the DPSOM is based
            som_dim (list): The dimensionality of the self-organizing map.
            input_length (int): The length of the input sequence.
            input_channels (int): Dimensions of each sample.
            alpha (float): The weight for the commitment loss.
            beta (float): Weight for the SOM loss.
            gamma (float): Weight for the KL term of the PSOM clustering loss.
            theta (float): Weight for the VAE loss.
            dropout (float): Dropout factor for the feed-forward layers of the VAE.
            device (str): The device the model is running on.
        """

        super(DPSOM, self).__init__()

        self.device = device

        self.theta = theta

        self.vae = vae
        self.encode = self.vae.encode
        self.decode = self.vae.decode
        self.forward = self.vae.forward

        self.psom = PSOM(som_dim, vae.latent_dim, alpha, beta, gamma, device)
        self.soft_assignment = self.psom.soft_assignment
        self.target_distribution = self.psom.target_distribution

    @property
    def kl_weight(self):
        return self.vae.kl_weight

    @kl_weight.setter
    def kl_weight(self, val: float):
        self.vae.kl_weight = val

    @property
    def ts_weight(self):
        return self.vae.ts_weight

    @ts_weight.setter
    def ts_weight(self, val: float):
        self.vae.ts_weight = val

    def loss(
        self,
        x: torch.Tensor,
        x_hat: IndependentNormal,
        z: IndependentNormal,
        z_sample: torch.Tensor,
        p: torch.Tensor,
    ):
        """Calculate the total loss for the DPSOM model.

        Args:
            x (torch.Tensor): Input tensor in original dimensions.
            x_hat (IndependentNormal): Distribution modeling the reconstruction space given the latent sample
            z (IndependentNormal): Distribution modeling the latent space given the input
            z_sample (torch.Tensor): Sampled latent variable.
            p (torch.Tensor): Target distribution

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total loss tensor.
                - Reconstruction loss tensor.
                - KL divergence loss tensor.
                - Commitment loss tensor.
                - Soft SOM loss tensor.
        """

        # Compute VAE Loss
        vae_loss, recon_loss, kl_div, ts_loss = self.vae.loss(x, x_hat, z, z_sample)

        # Compute PSOM Loss
        psom_loss, commit_loss, soft_som_loss = self.psom.loss(z_sample, p)

        return (
            self.theta * vae_loss + psom_loss,
            recon_loss,
            kl_div,
            ts_loss,
            commit_loss,
            soft_som_loss,
        )

    @property
    def hyperparameters(self):
        return {
            "vae": self.vae.hyperparameters,
            "som_dim": self.psom.som.dim,
            "alpha": self.psom.alpha,
            "beta": self.psom.beta,
            "gamma": self.psom.gamma,
            "theta": self.theta,
        }

    @classmethod
    def load(cls, path: Path, device: str = "cpu", **overwrite) -> tuple[Self, dict]:
        ckp = torch.load(path)
        hypr: dict[str, Any] = ckp["hyperparameters"]

        # Preinitialize VAE
        vae = ProbVAE.from_hyperparameters(**hypr.pop("vae"))

        hyperparameters = {**ckp["hyperparameters"], **overwrite}
        model = cls(vae, **hyperparameters, device=device)

        model.load_state_dict(ckp["state_dict"])
        return model, ckp["training_state"]
