import numpy as np
from typing import Tuple


def morans_i(labels: np.ndarray, weights: np.ndarray) -> float:
    """Calculate Moran's I for clustering evaluation.

    Args:
        labels (np.ndarray): Cluster labels or feature values for each item [N]
        w (np.ndarray): Spatial weights matrix [N x N], where
                         weights[i,j] represents the spatial relationship between
                         item i and j

    Returns:
        float: Moran's I index (range: -1 to 1)
            - Values close to 1 indicate strong positive spatial autocorrelation
            - Values close to -1 indicate strong negative spatial autocorrelation
            - Values around 0 indicate no spatial autocorrelation
    """
    n = labels.shape[0]
    w = np.sum(weights, axis=1)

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
    return morans_i
