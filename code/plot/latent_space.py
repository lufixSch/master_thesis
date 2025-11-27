import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


def latent_space_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    title: str = "t-SNE Latent Space Representation",
    seed: int | None = None,
):
    """Visualize the latent space using t-SNE.

    Args:
        embeddings (np.ndarray): Array of embedding vectors.
        labels (np.ndarray): Array of labels corresponding to each embedding.
        title (str): Plot title
        seed (int): Random seed

    Returns:
        np.ndarray: Array of embeddings projected on a 2D space using TSNE
    """

    tsne = TSNE(n_components=2, random_state=seed)
    embeddings_2d = tsne.fit_transform(embeddings)

    latent_space(embeddings_2d, labels, title)
    return embeddings_2d


def latent_space_pca(
    embeddings: np.ndarray,
    labels: np.ndarray,
    title: str = "PCA Latent Space Representation",
):
    """Visualize the latent space using PCA.

    Args:
        embeddings (np.ndarray): Array of embedding vectors.
        labels (np.ndarray): Array of labels corresponding to each embedding.
        title (str): Plot title

    Returns:
        np.ndarray: Array of embeddings projected on a 2D space using PCA
    """

    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(embeddings)

    latent_space(embeddings_2d, labels, title)
    return embeddings_2d


def latent_space(
    embeddings_2d: np.ndarray, labels: np.ndarray, title="Latent Space Representation"
):
    """Visualize arbitrary 2d projection of the latent space

    Args:
        embeddings_2d (np.ndarray): Array of 2D embedding vectors.
        labels (np.ndarray): Array of labels corresponding to each embedding.
    """

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        c=labels,
        cmap="viridis",
        s=5,
    )
    plt.title(title)
    plt.colorbar(scatter, label="Labels")
    plt.grid(True)
    plt.tight_layout()
