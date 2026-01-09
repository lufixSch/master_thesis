from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterable, Literal, Self, cast

import torch
from torch import nn, Tensor

from .base import Model
from .vae import ProbVAE

from .distributions import IndependentNormal


class Predictor(Model, ABC):
    """Abstract class modeling a generic prediction model"""

    @abstractmethod
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        dropout: float,
        device: str = "cpu",
        *_,
        **__,
    ):
        """
        Args:
            input_dim (int): Dimension of input features
            hidden_dims (List[int]): List of hidden layer dimensions
            dropout (float): Dropout probability
        """

        super().__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.device = device

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the classifier

        Args:
            x (Tensor): Input tensor [B x T x D]

        Returns:
            Tensor: Unnormalized logits or prediction [B x T x C]
        """

    @abstractmethod
    def predict(self, x: Tensor) -> Tensor:
        """Predict value from input

        Args:
            x (Tensor): Input tensor [B x T x D]

        Returns:
            Tensor: Predicted class [B x T]
        """

    @abstractmethod
    def loss(self, predictions: Tensor, y: Tensor) -> Tensor:
        """Compute the loss for the classifier

        Args:
            predictions (Tensor): Unnormalized logits or predictions [B x T x C]
            y (Tensor): Target tensor [B x T] or [B x T x C] depending on variable type

        Returns:
            Tensor: Loss value
        """

    @property
    def hyperparameters(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
        }

    @classmethod
    def build(
        cls,
        name: str,
        input_dim: int,
        hidden_dims: list[int],
        dropout: float,
        device: str = "cpu",
        **kwargs,
    ) -> Self:
        """Build predictor model"""

        if cls.__name__ == name:
            return cls(input_dim, hidden_dims, dropout, **kwargs, device=device)

        for cl in cls.subclasses():
            if cl.__name__ != name:
                continue

            return cl(input_dim, hidden_dims, dropout, **kwargs, device=device)

        raise ValueError(f"Unknown Predictor '{name}'!")

    @classmethod
    def load(cls, path: Path, device: str = "cpu", **overwrite) -> tuple[Self, dict]:
        ckp = torch.load(path)

        hyperparameters = {**ckp["hyperparameters"], **overwrite}
        model = cls.build(**hyperparameters, device=device)
        model.load_state_dict(ckp["state_dict"])

        return model, ckp["training_state"]

    def save(self, path: Path, training_state: dict = {}):
        """Save model to the given path"""

        hyp = self.hyperparameters
        hyp["name"] = self.__class__.__name__

        torch.save(
            {
                "state_dict": self.state_dict(),
                "training_state": training_state,
                "hyperparameters": hyp,
            },
            path,
        )


class Regressor(Predictor):
    """Predicting continous variables"""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        dropout: float,
        bounded: bool,
        device: str = "cpu",
    ):
        super().__init__(input_dim, hidden_dims, dropout, device)
        self.bounded = bounded

        layers = []
        current_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(current_dim, 1))

        # Bound output between 0 and 1
        if bounded:
            layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)
        self.criterion = nn.MSELoss()

    def forward(self, x: Tensor) -> Tensor:
        # Unsqeeze to match dimensions of other predictors
        return self.network(x).unsqueeze(-1)

    def predict(self, x: Tensor) -> Tensor:
        return self.network(x)

    def loss(self, predictions: Tensor, y: Tensor) -> Tensor:
        """Compute Mean Squared Error loss for regression

        Args:
            predictions (Tensor): Predictions [B x T x 1]
            y (Tensor): Targets [B x T]

        Returns:
            Tensor: MSE loss value
        """
        return self.criterion(predictions.squeeze(-1), y)

    @property
    def hyperparameters(self) -> dict[str, Any]:
        hyp = super().hyperparameters
        hyp.update({"bounded": self.bounded})
        return hyp


class Classifier(Predictor):
    """Feedforward neural network classifier that supports both one-hot and label encoding prediction"""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        dropout: float,
        num_classes: int,
        encoding_type: Literal["label", "one_hot"],
        device: str = "cpu",
    ):
        """
        Args:
            input_dim (int): Dimension of input features
            hidden_dims (List[int]): List of hidden layer dimensions
            dropout (float): Dropout probability
            num_classes (int): Number of classes
            output_type (str): Type of output - "label" for class indices, "one_hot" for one-hot encoded vectors
        """

        super().__init__(input_dim, hidden_dims, dropout, device)
        self.num_classes = num_classes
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

    def loss(self, predictions: Tensor, y: Tensor) -> Tensor:
        """Compute the loss for the classifier

        Args:
            predictions (Tensor): Unnormalized logits [B x T x C]
            y (Tensor): Target tensor [B x T] or [B x T x C] depending on encoding_type

        Returns:
            Tensor: Loss value
        """

        logits = predictions.view(-1, self.num_classes)
        y = y.type(torch.int64)

        if self.encoding_type == "label":
            y = y.view(-1)
            return self.criterion(logits, y)
        else:
            y = y.view(-1, self.num_classes)
            return self.criterion(logits, y)

    @property
    def hyperparameters(self) -> dict[str, Any]:
        hyp = super().hyperparameters
        hyp.update(
            {
                "num_classes": self.num_classes,
                "encoding_type": self.encoding_type,
            }
        )
        return hyp


class MultiVariablePredictor(Model):
    """Model that takes different classifiers to predict multiple variables at a time"""

    def __init__(
        self,
        predictors: dict[str, Predictor],
        device: str = "cpu",
    ):
        """
        Args:
            vae (ProbVAE): VAE model
            predictors (dict[str, Predictor]): Dictionary mapping variable names to their classifiers
            theta (float): Wheight of the ELBO loss
        """

        super().__init__()

        self.predictors = nn.ModuleDict(predictors).to(device)
        self.device = device

    @property
    def predictor_items(self) -> Iterable[tuple[str, Classifier]]:
        """utility function to get correct types when using referring to the `classifiers` ModuleDict"""

        return cast(Iterable[tuple[str, Classifier]], self.predictors.items())

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        """Forward pass through the multi-variable classifier

        Args:
            x (Tensor): Input tensor [B x T x N]

        Returns:
            dict[str, Tensor]: Dictionary mapping variable names to their predicted probabilities (Each tensor has the shape [B x T x C], where C depends on the number of classes)
        """

        return {name: predictor(x) for name, predictor in self.predictor_items}

    def predict(self, x: Tensor) -> dict[str, Tensor]:
        """Predict multiple variables from input

        Args:
            x (Tensor): Input tensor [B x T x N]
            s (Tensor): Static input tensor [B x M]

        Returns:
            dict[str, Tensor]: Dictionary mapping variable names to their predicted classes (Each tensor has the shape [B x T])
        """

        return {name: predictor.predict(x) for name, predictor in self.predictor_items}

    def loss(
        self,
        predictions: dict[str, Tensor],
        y: dict[str, Tensor],
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute the total loss for the multi-variable predictor

        Args:
            predictions (Tensor): Unnormalized logits or predictions [B x T x C]
            y (dict[str, Tensor]): Dictionary mapping variable names to their targets
                [B x T] or [B x T x C] depending on the predictor type

        Returns:
            tuple[Tensor, dict[str, Tensor]: A tuple containing
                - The normalized sum of the prediction losses from each predictor
                - A dictionarry mapping variable names to their specific classification losses
        """

        losses = {
            name: predictor.loss(predictions[name], y[name])
            for name, predictor in self.predictor_items
        }

        pred_loss = sum(losses.values()) / len(list(self.predictors.keys()))

        return (cast(Tensor, pred_loss), losses)

    @property
    def hyperparameters(self) -> dict[str, Any]:
        """Dictionary containing all hyperparameter needed to initialize this model"""
        return {
            "predictors": {
                var_name: {
                    "name": predictor.__class__.__name__,
                    **predictor.hyperparameters,
                }
                for var_name, predictor in self.predictor_items
            },
        }

    @classmethod
    def from_hyperparameters(
        cls, predictors: dict[str, dict[str, Any]], device: str = "cpu"
    ):
        predictor_models = {
            name: Predictor.build(**params, device=device)
            for name, params in predictors.items()
        }

        return cls(predictor_models, device=device)

    @classmethod
    def load(cls, path: Path, device: str = "cpu", **overwrite):
        ckp = torch.load(path)

        hyperparameters = {**ckp["hyperparameters"], **overwrite}

        model = cls.from_hyperparameters(
            hyperparameters.pop("predictors"), device=device
        )
        model.load_state_dict(ckp["state_dict"])

        return model, ckp["training_state"]


class DeepMultiVariablePredictor(Model):
    """Model that takes different classifiers to predict multiple variables at a time"""

    def __init__(
        self,
        vae: ProbVAE,
        predictors: dict[str, Predictor],
        theta: float,
        device: str = "cpu",
    ):
        """
        Args:
            vae (ProbVAE): VAE model
            predictors (dict[str, Predictor]): Dictionary mapping variable names to their classifiers
            theta (float): Wheight of the ELBO loss
        """
        super().__init__()

        self.vae = vae.to(device)
        self.predictor = MultiVariablePredictor(predictors, device).to(device)

        self._initial_theta = theta
        self.theta = theta

        self.device = device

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
            self.predictor(z),
        )

    def predict(self, x: Tensor, s: Tensor) -> dict[str, Tensor]:
        """Predict multiple variables from input

        Args:
            x (Tensor): Input tensor [B x T x N]
            s (Tensor): Static input tensor [B x M]

        Returns:
            dict[str, Tensor]: Dictionary mapping variable names to their predicted classes (Each tensor has the shape [B x T])
        """

        z_dist = self.vae.encode(x, s)

        return self.predictor.predict(z_dist.mean)

    def loss(
        self,
        x: Tensor,
        x_hat: IndependentNormal,
        z: IndependentNormal,
        z_sample: Tensor,
        predictions: dict[str, Tensor],
        y: dict[str, Tensor],
        s: Tensor,
        s_hat: IndependentNormal | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, dict[str, Tensor]]:
        """Compute the total loss for the multi-variable predictor

        Args:
            x (torch.Tensor): Timeseries input tensor in original dimensions.
            x_hat (IndependentNormal): Distribution modeling the timeseries reconstruction space given the latent sample
            z (IndependentNormal): Distribution modeling the latent space given the input
            z_sample (torch.Tensor): Sampled latent variable
            predictions (Tensor): Unnormalized logits or predictions [B x T x C]
            y (dict[str, Tensor]): Dictionary mapping variable names to their targets
                [B x T] or [B x T x C] depending on the predictor type
            s (torch.Tensor): Static input tensor in original dimensions.
            s_hat (IndependentNormal): Distribution modeling the static reconstruction space given the latent sample

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Tensor]]: A tuple containing:
                - Total Loss
                - Total ELBO loss tensor.
                - Reconstruction loss tensor.
                - KL divergence loss tensor.
                - Temporal Smoothness loss tensor.
                - A dictionarry mapping variable names to their specific classification losses
        """

        vae_loss, rec_loss, kl_div, ts_loss = self.vae.loss(
            x, x_hat, z, z_sample, s, s_hat
        )

        pred_loss, losses = self.predictor.loss(predictions, y)

        return (
            pred_loss + self.theta * vae_loss,
            vae_loss,
            rec_loss,
            kl_div,
            ts_loss,
            losses,
        )

    @property
    def hyperparameters(self) -> dict[str, Any]:
        """Dictionary containing all hyperparameter needed to initialize this model"""
        return {
            "vae": self.vae.hyperparameters,
            "predictors": {
                var_name: {
                    "name": predictor.__class__.__name__,
                    **predictor.hyperparameters,
                }
                for var_name, predictor in self.predictor.predictor_items
            },
            "theta": self._initial_theta,
        }

    @classmethod
    def load(cls, path: Path, device: str = "cpu", **overwrite):
        ckp = torch.load(path)

        hyperparameters = {**ckp["hyperparameters"], **overwrite}

        vae = ProbVAE.from_hyperparameters(**hyperparameters.pop("vae"), device=device)

        predictors = {
            name: Predictor.build(**params, device=device)
            for name, params in hyperparameters.pop("predictors").items()
        }

        model = cls(vae, predictors, **hyperparameters, device=device)
        model.load_state_dict(ckp["state_dict"])

        return model, ckp["training_state"]
