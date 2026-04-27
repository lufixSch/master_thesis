import typing
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator
import numpy as np
from numpy import ndarray
import matplotlib.pyplot as plt

from .util import get_color


def _set_ticks(dim: tuple[int, int], ax: Axes | None = None):
    x_ticks = np.arange(0, dim[0], 5)
    y_ticks = np.arange(0, dim[1], 5)

    if ax:
        ax.set_xticks(x_ticks)
        ax.set_yticks(y_ticks)
    else:
        plt.xticks(x_ticks)
        plt.yticks(y_ticks)


def labeled_som(
    centroids: ndarray,
    labels: ndarray,
    dim: tuple[int, int],
    title: str | None = "SOM Grid",
    mean: bool = True,
):
    """plot the SOM grid with a color indicating the average label value for the centroid

    Args:
        centroids (ndarray[d, 2]): List of vectors clustered with the SOM each entry contains the row and column of the controid it was assigned to.
        labels (ndarray[d]): List of labels coresponding to the centroids entries
        dim (tuple[int, int]): Dimensions of the SOM grid
        title (str): Title of the Plot (Default: SOM Grid)
        mean (bool): Wether to average the label values or sum the up (Default: True)
    """

    # Create a grid with the given dimensions
    grid = np.zeros(dim)
    cnt = np.zeros(dim)

    for i, (x, y) in enumerate(centroids):
        grid[y, x] += labels[i]
        cnt[y, x] += 1

    if mean:
        grid = np.divide(grid, cnt)

    plt.figure(figsize=(4, 3))
    plt.imshow(
        grid,
        cmap="viridis",
        origin="lower",  # vmin=np.min(labels), vmax=np.max(labels)
    )
    plt.colorbar(ticks=MaxNLocator(4))

    _set_ticks(dim)

    if title:
        plt.title(title)

    plt.tight_layout()


def som_usage(
    centroids: ndarray, dim: tuple[int, int], title: str | None = "SOM Usage"
):
    """plot the SOM grid usage

    Args:
        centroids (ndarray[d, 2]): List of vectors clustered with the SOM each entry contains the row and column of the controid it was assigned to.
    """

    # Create a grid with the given dimensions
    cnt = np.zeros(dim)

    for x, y in centroids:
        cnt[y, x] += 1

    cnt = np.log(cnt)

    plt.figure(figsize=(4, 3))
    plt.imshow(cnt, cmap="viridis", origin="lower")
    plt.colorbar(ticks=MaxNLocator(4))
    # plt.xlabel("X")
    # plt.ylabel("Y")

    _set_ticks(dim)

    if title:
        plt.title(title)

    plt.tight_layout()


def som_trajectory(trajectories: ndarray):
    """Plot trajectory on a existing SOM grid

    NOTE: Expects the SOM grid already being plotted (for example with `som_usage` or `labeled_som`)

    Args:
        trajectories (ndarray[N, T, 2]): Multiple sequences of positions on the SOM grid
    """

    for i, trajectory in enumerate(trajectories):
        x = trajectory[:, 0]
        y = trajectory[:, 1]

        # Plot the trajectory at the center of cluster
        plt.plot(x, y, alpha=0.7, color=get_color(i))

        # Mark start and end points
        plt.scatter(x[0], y[0], color=get_color(i), s=50, marker="o")
        plt.scatter(x[-1], y[-1], color=get_color(i), s=50, marker="x")


def som_grid(labels: ndarray, dim: tuple[int, int], title: str | None = "SOM Grid"):
    """Plot one or multiple SOM grids with the given labels

    Args:
        labels (ndarray): one or multiple label vectors of shape (H*W) [N x H*W] or [H*W]
    """

    h, w = dim
    n_grids = labels.shape[0] if len(labels.shape) > 1 else 1

    # Create a figure with subplots for each possible BMU with higher resolution
    fig, axes = plt.subplots(n_grids, figsize=(4, 3 * n_grids))

    if title:
        fig.suptitle(title, fontsize=18)
        plt.subplots_adjust(top=0.95)

    if n_grids == 1:
        axes = [axes]  # Handle single grid case

    axes = typing.cast(list[Axes], axes)  # Cast type for improved linting

    # Plot each kernel
    for i, axis in enumerate(axes):
        som_grid = (labels[i] if len(labels.shape) > 1 else labels).reshape(h, w)

        im = axis.imshow(
            som_grid, cmap="viridis", origin="lower", interpolation="nearest"
        )
        plt.colorbar(im, ax=axis, shrink=0.8, aspect=20, ticks=MaxNLocator(4))
        _set_ticks(dim, ax=axis)

    plt.tight_layout()


def som_kernel(kernel: ndarray, dim: tuple[int, int], title: str | None = "SOM Kernel"):
    """Plot kernel for each possible BMU

    Args:
        kernel (ndarray): Kernel matrix of shape (H*W, H*W) where each row represents the kernel weights for a given BMU
    """

    h, w = dim

    # Create a figure with subplots for each possible BMU with higher resolution
    fig, axes = plt.subplots(h, w, figsize=(h, w))

    if title:
        fig.suptitle(title, fontsize=18)
        plt.subplots_adjust(top=0.95)

    # Flatten the axes array for easier indexing
    axes = axes.flatten()

    # Plot each kernel
    for i in range(kernel.shape[0]):
        # Reshape the kernel row to the SOM grid dimensions
        kernel_grid = kernel[i].reshape(h, w)

        # Create the subplot
        im = axes[i].imshow(
            kernel_grid, cmap="viridis", origin="lower", interpolation="nearest"
        )
        axes[i].set_xticks([])
        axes[i].set_yticks([])

        # Add a colorbar for each subplot
        plt.colorbar(im, ax=axes[i], shrink=0.8, aspect=20)

    plt.tight_layout()
