from pathlib import Path
from typing import Any, Self
import torch

from .base import Model
from .distributions import IndependentNormal
from .vae import ProbVAE
from .som import SOM
from .prediction import MultiVariablePredictor


class DSOM(Model):
    """Deep SOM model build from VAE and SOM including optional multi-variable prediction head for finetuning"""

    def __init__(
        self,
        vae: ProbVAE,
        som: SOM,
        theta: float,
        predictor: MultiVariablePredictor | None = None,
        eta: float = 0.0,
        device: str = "cpu",
    ) -> None:
        """
        Args:
            vae (ProbVAE): VAE on which the DSOM is based
            som (SOM): SOM on which the SOM is based
            theta (float): Weight for the VAE loss
            device (str): The device the model is running on.
        """

        super().__init__()

        self.device = device

        self.theta = theta

        self.vae = vae.to(device)
        self.encode = self.vae.encode
        self.decode = self.vae.decode
        self.forward = self.vae.forward

        self.som = som.to(device)

        self.predictor = predictor.to(device) if predictor is not None else None
        self.eta = eta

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

    def predict(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict the future values of the timeseries given the latent space and static input."""

        assert self.predictor is not None, "Predictor is required for prediction!"

        return self.predictor(z)

    def loss(
        self,
        x: torch.Tensor,
        x_hat: IndependentNormal,
        z: IndependentNormal,
        z_sample: torch.Tensor,
        kernel: torch.Tensor,
        s: torch.Tensor,
        s_hat: IndependentNormal | None = None,
    ):
        """Calculate the joint DSOM loss.

        Args:
            x (torch.Tensor): Timeseries input tensor in original dimensions.
            x_hat (IndependentNormal): Distribution modeling the timeseries reconstruction space given the latent sample
            z (IndependentNormal): Distribution modeling the latent space given the input
            z_sample (torch.Tensor): Sampled latent variable
            kernel (torch.Tensor): Kernel that weights each centroid depending on which centroid is the BMU [(H * W) x (H * W)]
            s (torch.Tensor): Static input tensor in original dimensions.
            s_hat (IndependentNormal): Distribution modeling the static reconstruction space given the latent sample

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total loss tensor.
                - Reconstruction loss tensor.
                - KL divergence loss tensor.
                - Temporal smoothness loss tensor.
                - SOM loss tensor.
                - Commitment loss tensor.
        """

        # Compute VAE Loss
        vae_loss, recon_loss, kl_div, ts_loss = self.vae.loss(
            x, x_hat, z, z_sample, s, s_hat
        )

        # Compute SOM Loss
        som_loss, commit_loss = self.som.loss(z_sample, kernel)

        # `commit_loss` is not added to total loss as it is already contained in `som_loss`,
        # as long as kernel Tensor is one on the diagonal
        return (
            self.theta * vae_loss + som_loss,
            recon_loss,
            kl_div,
            ts_loss,
            som_loss,
            commit_loss,
        )

    def ft_loss(
        self,
        x: torch.Tensor,
        x_hat: IndependentNormal,
        z: IndependentNormal,
        z_sample: torch.Tensor,
        kernel: torch.Tensor,
        predictions: dict[str, torch.Tensor],
        y: dict[str, torch.Tensor],
        s: torch.Tensor,
        s_hat: IndependentNormal | None = None,
    ):
        """Calculate the finetuning DSOM loss.

        Args:
            x (torch.Tensor): Timeseries input tensor in original dimensions.
            x_hat (IndependentNormal): Distribution modeling the timeseries reconstruction space given the latent sample
            z (IndependentNormal): Distribution modeling the latent space given the input
            z_sample (torch.Tensor): Sampled latent variable
            kernel (torch.Tensor): Kernel that weights each centroid depending on which centroid is the BMU [(H * W) x (H * W)]
            predictions (Tensor): Unnormalized logits or predictions [B x T x C]
            y (dict[str, Tensor]): Dictionary mapping variable names to their targets
                [B x T] or [B x T x C] depending on the predictor type
            s (torch.Tensor): Static input tensor in original dimensions.
            s_hat (IndependentNormal): Distribution modeling the static reconstruction space given the latent sample

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total loss tensor.
                - Reconstruction loss tensor.
                - KL divergence loss tensor.
                - Temporal Smoothness loss tensor.
                - SOM loss tensor.
                - Commitment loss tensor.
                - Prediction loss tensor.
                - A dictionarry mapping variable names to their specific prediction losses
        """

        assert self.predictor is not None, "Predictor is required for finetuning"

        losses = self.loss(x, x_hat, z, z_sample, kernel, s, s_hat)

        pred_loss, pred_losses = self.predictor.loss(predictions, y)

        total_loss = losses[0] + self.eta * pred_loss

        return (total_loss, *losses[1:], pred_loss, pred_losses)

    @property
    def hyperparameters(self):
        return {
            "vae": self.vae.hyperparameters,
            "som": self.som.hyperparameters,
            "theta": self.theta,
            "predictor": self.predictor.hyperparameters if self.predictor else None,
            "eta": self.eta,
        }

    @classmethod
    def load(cls, path: Path, device: str = "cpu", **overwrite) -> tuple[Self, dict]:
        ckp = torch.load(path)
        hypr: dict[str, Any] = ckp["hyperparameters"]

        # Preinitialize VAE
        vae = ProbVAE.from_hyperparameters(**hypr.pop("vae"))
        som = SOM(**hypr.pop("som"))
        predictor = MultiVariablePredictor.from_hyperparameters(**hypr.pop("predictor"))

        hyperparameters = {**ckp["hyperparameters"], **overwrite}
        model = cls(vae, som, **hyperparameters, predictor=predictor, device=device)

        model.load_state_dict(ckp["state_dict"])
        return model, ckp["training_state"]
