from pathlib import Path
from typing import Any, Iterable, Literal, cast

import torch
from torch import int32, nn, Tensor

from .base import Model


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
        classifiers: dict[str, Classifier],
        device: str = "cpu",
    ):
        """
        Args:
            classifiers (dict[str, Classifier]): Dictionary mapping variable names to their classifiers
        """
        super().__init__()

        self.classifiers = nn.ModuleDict(classifiers)
        self.device = device

    @property
    def classifier_items(self) -> Iterable[tuple[str, Classifier]]:
        """utility function to get correct types when using referring to the `classifiers` ModuleDict"""

        return cast(Iterable[tuple[str, Classifier]], self.classifiers.items())

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        """Forward pass through the multi-variable classifier

        Args:
            x (Tensor): Input tensor [B x T x D]

        Returns:
            dict[str, Tensor]: Dictionary mapping variable names to their predicted probabilities (Each tensor has the shape [B x T x C], where C depends on the number of classes)
        """

        return {name: classifier(x) for name, classifier in self.classifier_items}

    def prob(self, x: Tensor) -> dict[str, Tensor]:
        """Forward pass through the classifier and normalization of the logits

        Args:
            x (Tensor): Input tensor [B x T x D]

        Returns:
            dict[str, Tensor]: Probabilities (Each tensor has the shape [B x T x C], where C depends on the number of classes)
        """

        return {name: classifier.prob(x) for name, classifier in self.classifier_items}

    def predict(self, x: Tensor) -> dict[str, Tensor]:
        """Predict multiple variables from input

        Args:
            x (Tensor): Input tensor [B x T x D]

        Returns:
            dict[str, Tensor]: Dictionary mapping variable names to their predicted classes (Each tensor has the shape [B x T])
        """

        return {
            name: classifier.predict(x) for name, classifier in self.classifier_items
        }

    def loss(
        self, logits: dict[str, Tensor], y: dict[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute the total loss for the multi-variable classifier

        Args:
            logits (Tensor): Unnormalized logits [B x T x C]
            y (dict[str, Tensor]): Dictionary mapping variable names to their targets
                [B x T] or [B x T x C] depending on the encoding_type of each classifier

        Returns:
            tuple[Tensor, dict[str, Tensor]]: Tuple containting total loss and dictionarry mapping variable names to their specific losses
        """

        losses = {
            name: classifier.loss(logits[name], y[name])
            for name, classifier in self.classifier_items
        }

        return sum(losses.values()) / len(list(self.classifiers.keys())), losses

    @property
    def hyperparameters(self) -> dict[str, Any]:
        """Dictionary containing all hyperparameter needed to initialize this model"""
        return {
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
        classifiers = {
            name: Classifier(**params)
            for name, params in hyperparameters.pop("classifiers").items()
        }

        model = cls(classifiers, **hyperparameters, device=device)
        model.load_state_dict(ckp["state_dict"])

        return model, ckp["training_state"]
