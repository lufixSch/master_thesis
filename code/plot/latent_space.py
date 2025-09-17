import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


def latent_space_tsne(embeddings: np.ndarray, labels: np.ndarray, seed: int = 42):
    """Visualize the latent space using t-SNE.

    Args:
        embeddings (np.ndarray): Array of embedding vectors.
        labels (np.ndarray): Array of labels corresponding to each embedding.
        seed (int): Random seed
    """

    tsne = TSNE(n_components=2, random_state=seed)
    embeddings_2d = tsne.fit_transform(embeddings)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        c=labels,
        cmap="viridis",
        alpha=0.6,
        s=5,
    )
    plt.title("TSNE Latent Space Representation")
    plt.colorbar(scatter, label="Labels")
    plt.grid(True)
    plt.tight_layout()


def latent_space_pca(embeddings: np.ndarray, labels: np.ndarray):
    """Visualize the latent space using PCA.

    Args:
        embeddings (np.ndarray): Array of embedding vectors.
        labels (np.ndarray): Array of labels corresponding to each embedding.
    """

    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(embeddings)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        c=labels,
        cmap="viridis",
        alpha=0.6,
        s=5,
    )
    plt.title("PCA Latent Space Representation")
    plt.colorbar(scatter, label="Labels")
    plt.grid(True)
    plt.tight_layout()
