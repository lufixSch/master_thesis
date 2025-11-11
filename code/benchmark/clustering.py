import numpy as np
from itertools import product
from sklearn import metrics


def som_morans_i_weights(som: np.ndarray) -> np.ndarray:
    """Calculate spatial weights for SOM cluster using Manhattan distance between nodes"""
    height, width = som.shape[:2]
    weights = np.zeros((height * width, height * width))

    # Calculate Manhattan distances between all node pairs
    for i, j in product(range(height), range(width)):
        idx = i * width + j
        base = som[i, j]

        for node_i, node_j in product(range(height), range(width)):
            node_idx = node_i * width + node_j
            node = som[node_i, node_j]

            distance = np.abs(base - node).sum()  # Manhattan distance
            weights[idx, node_idx] = np.exp(-distance)

    return weights


def morans_i(labels: np.ndarray, weights: np.ndarray) -> float:
    """Calculate Moran's I for clustering evaluation.

    Args:
        labels (np.ndarray): Cluster labels or feature values for each item [N]
        w (np.ndarray): Spatial weights matrix [N x N], where
                         weights[i,j] represents the spatial relationship between
                         item i and j

    Returns:
        float: Moran's I index (range: -1 to 1)
            - Values close to 1 indicate strong positive spatial correlation
            - Values close to -1 indicate strong negative spatial correlation
            - Values around 0 indicate no spatial correlation
    """
    n = labels.shape[0]
    w = np.sum(weights)

    # Calculate the mean of the labels
    mean = np.mean(labels)

    # Calculate deviations from the mean
    deviations = labels - mean

    # Create a matrix of deviations
    deviations_matrix = np.outer(deviations, deviations)

    # Calculate the numerator using matrix operations
    numerator = np.sum(weights * deviations_matrix)

    # Calculate the denominator using matrix operations
    denominator = np.sum(deviations**2)

    # Avoid division by zero
    if denominator == 0:
        return 0.0

    morans_i = n / w * numerator / denominator

    return float(morans_i)


def som_ari(centroids: np.ndarray, som_labels: np.ndarray, labels: np.ndarray) -> float:
    """Calculate rand index adjusted for chance of centroids based on SOM cluster labels and ground truth labels

    Args:
        centroids (ndarray[N, 2]): List of vectors clustered with the SOM each entry contains the row and column of the controid it was assigned to.
        som_labels (ndarray[N]): SOM cluster labels for each data point
        labels (ndarray[N]): Ground truth labels for each data point

    Returns:
        float: ARI of the clustering
    """

    pred_labels = som_labels[centroids[:, 0], centroids[:, 1]]
    labels_nan = np.isnan(pred_labels)
    pred_labels = pred_labels[~labels_nan]
    labels = labels[~labels_nan]

    return float(metrics.adjusted_rand_score(labels, pred_labels))


def som_nmi(centroids: np.ndarray, som_labels: np.ndarray, labels: np.ndarray) -> float:
    """Calculate normalized mutual information of centroids based on SOM cluster labels and ground truth labels

    Args:
        centroids (ndarray[N, 2]): List of vectors clustered with the SOM each entry contains the row and column of the controid it was assigned to.
        som_labels (ndarray[N]): SOM cluster labels for each data point
        labels (ndarray[N]): Ground truth labels for each data point

    Returns:
        float: ARI of the clustering
    """

    pred_labels = som_labels[centroids[:, 0], centroids[:, 1]]
    labels_nan = np.isnan(pred_labels)
    pred_labels = pred_labels[~labels_nan]
    labels = labels[~labels_nan]

    return float(metrics.normalized_mutual_info_score(labels, pred_labels))
