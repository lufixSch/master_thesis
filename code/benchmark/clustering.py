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

            if idx == node_idx:
                weights[idx, node_idx] = 0
                continue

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

    mean = np.mean(labels)

    deviations = labels - mean
    deviations_matrix = np.outer(deviations, deviations)

    numerator = np.sum(weights * deviations_matrix)
    denominator = np.sum(deviations**2)

    # Avoid division by zero
    if denominator == 0:
        return 0.0

    morans_i = n / w * numerator / denominator

    return float(morans_i)


def som_ari(centroids: np.ndarray, labels: np.ndarray, dim: tuple[int, int]) -> float:
    """Calculate rand index adjusted for chance of centroids based on SOM cluster labels and ground truth labels

    Args:
        centroids (ndarray[N, 2]): List of vectors clustered with the SOM each entry contains the row and column of the controid it was assigned to.
        labels (ndarray[N]): Ground truth labels for each data point
        dim (tuple[int, int]): SOM dimensions

    Returns:
        float: ARI of the clustering
    """

    pred_labels = centroids[:, 0] * dim[1] + centroids[:, 1]
    return float(metrics.adjusted_rand_score(labels, pred_labels))


def som_nmi(centroids: np.ndarray, labels: np.ndarray, dim: tuple[int, int]) -> float:
    """Calculate normalized mutual information of centroids based on SOM cluster labels and ground truth labels

    Args:
        centroids (ndarray[N, 2]): List of vectors clustered with the SOM each entry contains the row and column of the controid it was assigned to.
        labels (ndarray[N]): Ground truth labels for each data point
        dim (tuple[int, int]): SOM dimensions

    Returns:
        float: NMI of the clustering
    """

    pred_labels = centroids[:, 0] * dim[1] + centroids[:, 1]
    return float(
        metrics.normalized_mutual_info_score(
            labels, pred_labels, average_method="geometric"
        )
    )


def som_ami(centroids: np.ndarray, labels: np.ndarray, dim: tuple[int, int]) -> float:
    """Calculate adjusted mutual information of centroids based on SOM cluster labels and ground truth labels

    Args:
        centroids (ndarray[N, 2]): List of vectors clustered with the SOM each entry contains the row and column of the controid it was assigned to.
        labels (ndarray[N]): Ground truth labels for each data point
        dim (tuple[int, int]): SOM dimensions

    Returns:
        float: AMI of the clustering
    """

    pred_labels = centroids[:, 0] * dim[1] + centroids[:, 1]
    return float(
        metrics.adjusted_mutual_info_score(
            labels, pred_labels, average_method="geometric"
        )
    )


def cluster_purity(labels_true: np.ndarray, labels_pred: np.ndarray):
    """
    Calculate clustering purity

    Args:
        labels_true (ndarray[N]): true labels
        labels_pred (ndarray[N]): predicted labels

    Returns
        float: Cluster purity
    """

    assert labels_pred.size == labels_true.size

    D = max(labels_pred.max(), labels_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)

    for pred, true in zip(labels_pred, labels_true):
        w[pred, true] += 1

    label_mapping = w.argmax(axis=1)
    labels_pred_voted = labels_pred.copy()
    for i, pred in enumerate(labels_pred):
        labels_pred_voted[i] = label_mapping[pred]

    return float(metrics.accuracy_score(labels_pred_voted, labels_true))


def som_purity(
    centroids: np.ndarray, labels: np.ndarray, dim: tuple[int, int]
) -> float:
    """Calculate cluster purity of centroids based on SOM cluster labels and ground truth labels

    Args:
        centroids (ndarray[N, 2]): List of vectors clustered with the SOM each entry contains the row and column of the controid it was assigned to.
        labels (ndarray[N]): Ground truth labels for each data point
        dim (tuple[int, int]): SOM dimensions

    Returns:
        float: AMI of the clustering
    """

    pred_labels = (centroids[:, 0] * dim[1] + centroids[:, 1]).astype(np.int64)
    labels = labels.astype(np.int64)

    return cluster_purity(labels, pred_labels)
