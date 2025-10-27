import numpy as np
from numpy import ndarray
import matplotlib.pyplot as plt


def labeled_som(
    centroids: ndarray,
    labels: ndarray,
    dim: tuple[int, int],
    title: str = "SOM Grid",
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
        grid[x, y] += labels[i]
        cnt[x, y] += 1

    if mean:
        grid = np.divide(grid, cnt)

    plt.imshow(
        grid,
        cmap="viridis",
        origin="lower",  # vmin=np.min(labels), vmax=np.max(labels)
    )
    plt.colorbar()
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")


def som_usage(centroids: ndarray, dim: tuple[int, int], title: str = "SOM Usage"):
    """plot the SOM grid usage

    Args:
        centroids (ndarray[d, 2]): List of vectors clustered with the SOM each entry contains the row and column of the controid it was assigned to.
    """

    # Create a grid with the given dimensions
    cnt = np.zeros(dim)

    for x, y in centroids:
        cnt[x, y] += 1

    cnt = np.log(cnt)

    plt.imshow(cnt, cmap="viridis", origin="lower")
    plt.colorbar()
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
