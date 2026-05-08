import typing
from matplotlib.axes import Axes
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


def latent_space_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    title: str | None = "t-SNE Latent Space Representation",
    seed: int | None = None,
    components: int = 2,
) -> tuple[np.ndarray, TSNE, list[tuple[float, float]]]:
    """Visualize the latent space using t-SNE.

    Args:
        embeddings (np.ndarray): Array of embedding vectors.
        labels (np.ndarray): Array of labels corresponding to each embedding.
        title (str): Plot title
        seed (int): Random seed
        components (int): Number of dimensions for the PCA

    Returns:
        np.ndarray: Array of embeddings projected on a 2D space using TSNE
        TSNE: Sklearn TSNE fitted to the input embeddings
        list[tuple[float, float]]: Limits for each dimension
    """

    tsne = TSNE(n_components=components, random_state=seed)
    embeddings_tsne = tsne.fit_transform(embeddings)

    limits = latent_space(embeddings_tsne, labels, title)
    return embeddings_tsne, tsne, limits


def latent_space_pca(
    embeddings: np.ndarray,
    labels: np.ndarray,
    title: str | None = "PCA Latent Space Representation",
    components: int = 2,
) -> tuple[np.ndarray, PCA, list[tuple[float, float]]]:
    """Visualize the latent space using PCA.

    Args:
        embeddings (np.ndarray): Array of embedding vectors.
        labels (np.ndarray): Array of labels corresponding to each embedding.
        title (str): Plot title
        components (int): Number of dimensions for the PCA

    Returns:
        np.ndarray: Array of embeddings projected on a 2D space using PCA
        PCA: Sklearn PCA fitted to the input embeddings
        list[tuple[float, float]]: Limits for each dimension
    """

    pca = PCA(n_components=components)
    embeddings_pca = pca.fit_transform(embeddings)

    limits = latent_space(embeddings_pca, labels, title)
    return embeddings_pca, pca, limits


def latent_space(
    embeddings: np.ndarray,
    labels: np.ndarray,
    title: str | None = "Latent Space Representation",
    connect: bool = False,
    clim: tuple[float, float] | None = None,
    nlim: list[tuple[float, float]] | None = None,
) -> list[tuple[float, float]]:
    """Visualize arbitrary n dimensional projection of the latent space

    Each dimension will be plotted against the first dimension (e.g. 1 plot for 2D, 2 plots for 3D...)

    Args:
        embeddings (np.ndarray): Array of n dimensional embedding vectors.
        labels (np.ndarray): Array of labels corresponding to each embedding.
        title (str): Plot title
        connect (bool): If True, draw lines between samples in the order they are given
        clim (tuple[float, float]): Limits for all color bars in the figure
        nlim (list[tuple[float, float]]): Limits for each dimension in the embeddings

    Returns:
        list[tuple[float, float]]: The limits for each dimension in the embeddings
    """

    n_plots = embeddings.shape[-1] - 1
    assert n_plots > 0

    fig, axes = plt.subplots(n_plots, 1, figsize=(4, 3.5 * n_plots))

    if n_plots == 1:
        axes = [axes]  # Handle single plot case

    axes = typing.cast(list[Axes], axes)  # Cast type for improved linting

    dim_limits = []

    for n, axis in enumerate(axes):
        embeddings_2d = embeddings[:, [0, n + 1]]

        # Draw lines between samples if requested
        if connect and len(embeddings_2d) > 1:
            for i in range(len(embeddings_2d) - 1):
                axis.plot(
                    [embeddings_2d[i, 0], embeddings_2d[i + 1, 0]],
                    [embeddings_2d[i, 1], embeddings_2d[i + 1, 1]],
                    color="gray",
                    alpha=0.5,
                    linewidth=0.5,
                )

        scatter = axis.scatter(
            embeddings_2d[:, 0],
            embeddings_2d[:, 1],
            c=labels,
            cmap="viridis",
            s=3,
        )

        # Set limits if provided
        if clim is not None:
            scatter.set_clim(clim)

        if nlim is not None:
            axis.set_xlim(nlim[0])
            axis.set_ylim(nlim[n + 1])

        # Store the limits for this dimension
        x_lim = axis.get_xlim()
        y_lim = axis.get_ylim()

        if n == 0:
            dim_limits.append(x_lim)

        dim_limits.append(y_lim)

        plt.colorbar(scatter, ax=axis)

        axis.grid(True)
        axis.set_xlabel("Dimension 0")
        axis.set_ylabel(f"Dimension {n + 1}")

    if title:
        fig.suptitle(title)
        fig.tight_layout(rect=(0.0, 0.01, 1.0, 0.99))
    else:
        fig.tight_layout()

    # Return the limits for all dimensions
    return dim_limits
