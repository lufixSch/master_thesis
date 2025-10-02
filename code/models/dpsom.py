"""
Modular implementation of DPSOM from [T-DPSOM - An Interpretable Clustering Method for Unsupervised Learning of Patient Health States](https://dl.acm.org/doi/10.1145/3450439.3451872)
"""

from .vae import ProbVAE
from .som import PSOM
from .base import Model


class DPSOM(Model):
    "DPSOM Model"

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

        super(DPSOM, self).__init__()
