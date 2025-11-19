from pathlib import Path
from typing import Any, Iterable, Literal, cast

import torch
from torch import nn, Tensor

from .base import Model
from .vae import ProbVAE

from .distributions import IndependentNormal


class Classifier(Model):
    """Feedforward neural network classifier that supports both one-hot and label encoding prediction"""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: list[int] = [],
        dropout: float = 0.0,
        encoding_type: Literal["label", "one_hot"] = "label",
        **_,
    ):
        """
        Args:
            input_dim (int): Dimension of input features
            num_classes (int): Number of classes
            hidden_dims (List[int]): List of hidden layer dimensions
            dropout (float): Dropout probability
            output_type (str): Type of output - "label" for class indices, "one_hot" for one-hot encoded vectors
        """
        super().__init__()

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims or []
        self.dropout = dropout
        self.encoding_type = encoding_type

        layers = []
        current_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(
                nn.Sequential(
                    nn.Linear(current_dim, hidden_dim),
                    nn.LeakyReLU(),
                    nn.Dropout(dropout),
                )
            )
            current_dim = hidden_dim

        # Add output layer
        layers.append(nn.Linear(current_dim, num_classes))

        self.network = nn.Sequential(*layers)
        self.criterion = (
            nn.CrossEntropyLoss()
            if encoding_type == "label"
            else nn.BCEWithLogitsLoss()
        )

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the classifier

        Args:
            x (Tensor): Input tensor [B x T x D]

        Returns:
            Tensor: Unnormalized logits [B x T x C]
        """
        return self.network(x)

    def prob(self, x: Tensor) -> Tensor:
        """Forward pass through the classifier and normalization of the logits

        Args:
            x (Tensor): Input tensor [B x T x D]

        Returns:
            Tensor: Probabilities [B x T x C]
        """
        return nn.functional.softmax(self.network(x), dim=-1)

    def predict(self, x: Tensor) -> Tensor:
        """Predict class labels from input

        Args:
            x (Tensor): Input tensor [B x T x D]

        Returns:
            Tensor: Predicted class [B x T]
        """

        logits = self.forward(x)
        return torch.argmax(logits, dim=-1)

    def loss(self, logits: Tensor, y: Tensor) -> Tensor:
        """Compute the loss for the classifier

        Args:
            logits (Tensor): Unnormalized logits [B x T x C]
            y (Tensor): Target tensor [B x T] or [B x T x C] depending on encoding_type

        Returns:
            Tensor: Loss value
        """

        logits = logits.view(-1, self.num_classes)
        y = y.type(torch.int64)

        if self.encoding_type == "label":
            y = y.view(-1)
            return self.criterion(logits, y)
        else:
            y = y.view(-1, self.num_classes)
            return self.criterion(logits, y)

    @property
    def hyperparameters(self) -> dict[str, Any]:
        """Dictionary containing all hyperparameter needed to initialize this model"""
        return {
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "encoding_type": self.encoding_type,
        }


class MultiVariableClassifier(Model):
    """Model that takes different classifiers to predict multiple variables at a time"""

    def __init__(
        self,
        vae: ProbVAE,
        classifiers: dict[str, Classifier],
        theta: float,
        device: str = "cpu",
    ):
        """
        Args:
            vae (ProbVAE): VAE model
            classifiers (dict[str, Classifier]): Dictionary mapping variable names to their classifiers
            theta (float): Wheight of the ELBO loss
        """
        super().__init__()

        self.vae = vae.to(device)
        self.classifiers = nn.ModuleDict(classifiers).to(device)

        self._initial_theta = theta
        self.theta = theta

        self.device = device

    @property
    def classifier_items(self) -> Iterable[tuple[str, Classifier]]:
        """utility function to get correct types when using referring to the `classifiers` ModuleDict"""

        return cast(Iterable[tuple[str, Classifier]], self.classifiers.items())

    def freeze_vae(self):
        """Freeze VAE weights and remove participation of VAE loss to the total loss"""

        for param in self.vae.parameters():
            param.requires_grad = False
        self.theta = 0.0

    def unfreeze_vae(self):
        """Unfreeze VAE and reactivate participation of VAE loss to the total loss"""

        for param in self.vae.parameters():
            param.requires_grad = True
        self.theta = self._initial_theta

    def forward(
        self, x: Tensor, s: Tensor
    ) -> tuple[IndependentNormal, IndependentNormal, Tensor, dict[str, Tensor]]:
        """Forward pass through the multi-variable classifier

        Args:
            x (Tensor): Input tensor [B x T x N]
            s (Tensor): Static input tensor [B x M]

        Returns:
            tuple[IndependentNormal, IndependentNormal, Tensor, dict[str, Tensor]]: Tuple containing
                - Distribution modeling the reconstruction space given the latent representation
                - Distribution modeling the latent space given the input
                - Sampled latent space tensor.
                - Dictionary mapping variable names to their predicted probabilities (Each tensor has the shape [B x T x C], where C depends on the number of classes)
        """

        x_hat, z_dist, z = self.vae(x, s)

        return (
            x_hat,
            z_dist,
            z,
            {name: classifier(z) for name, classifier in self.classifier_items},
        )

    def prob(self, x: Tensor, s: Tensor) -> dict[str, Tensor]:
        """Forward pass through the classifier and normalization of the logits

        Args:
            x (Tensor): Input tensor [B x T x N]
            s (Tensor): Static input tensor [B x M]

        Returns:
            dict[str, Tensor]: Probabilities (Each tensor has the shape [B x T x C], where C depends on the number of classes)
        """

        z_dist = self.vae.encode(x, s)

        return {
            name: classifier.prob(z_dist.mean)
            for name, classifier in self.classifier_items
        }

    def predict(self, x: Tensor, s: Tensor) -> dict[str, Tensor]:
        """Predict multiple variables from input

        Args:
            x (Tensor): Input tensor [B x T x N]
            s (Tensor): Static input tensor [B x M]

        Returns:
            dict[str, Tensor]: Dictionary mapping variable names to their predicted classes (Each tensor has the shape [B x T])
        """

        z_dist = self.vae.encode(x, s)

        return {
            name: classifier.predict(z_dist.mean)
            for name, classifier in self.classifier_items
        }

    def loss(
        self,
        x: Tensor,
        x_hat: IndependentNormal,
        z: IndependentNormal,
        logits: dict[str, Tensor],
        y: dict[str, Tensor],
        s: Tensor,
        s_hat: IndependentNormal | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Tensor]]:
        """Compute the total loss for the multi-variable classifier

        Args:
            x (torch.Tensor): Timeseries input tensor in original dimensions.
            x_hat (IndependentNormal): Distribution modeling the timeseries reconstruction space given the latent sample
            z (IndependentNormal): Distribution modeling the latent space given the input
            logits (Tensor): Unnormalized logits [B x T x C]
            y (dict[str, Tensor]): Dictionary mapping variable names to their targets
                [B x T] or [B x T x C] depending on the encoding_type of each classifier
            s (torch.Tensor): Static input tensor in original dimensions.
            s_hat (IndependentNormal): Distribution modeling the static reconstruction space given the latent sample

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total Loss
                - Total ELBO loss tensor.
                - Reconstruction loss tensor.
                - KL divergence loss tensor.
                - A dictionarry mapping variable names to their specific classification losses
        """

        vae_loss, rec_loss, kl_div = self.vae.loss(x, x_hat, z, s, s_hat)

        losses = {
            name: classifier.loss(logits[name], y[name])
            for name, classifier in self.classifier_items
        }

        pred_loss = sum(losses.values()) / len(list(self.classifiers.keys()))

        return pred_loss + self.theta * vae_loss, vae_loss, rec_loss, kl_div, losses

    @property
    def hyperparameters(self) -> dict[str, Any]:
        """Dictionary containing all hyperparameter needed to initialize this model"""
        return {
            "vae": self.vae.hyperparameters,
            "classifiers": {
                var_name: classifier.hyperparameters
                for var_name, classifier in self.classifier_items
            },
            "device": self.device,
        }

    @classmethod
    def load(cls, path: Path, device: str = "cpu", **overwrite):
        ckp = torch.load(path)

        hyperparameters = {**ckp["hyperparameters"], **overwrite}

        vae = ProbVAE.from_hyperparameters(**hyperparameters.pop("vae"), device=device)

        classifiers = {
            name: Classifier(**params)
            for name, params in hyperparameters.pop("classifiers").items()
        }

        model = cls(vae, classifiers, **hyperparameters, device=device)
        model.load_state_dict(ckp["state_dict"])

        return model, ckp["training_state"]
