import numpy as np
from numpy import linalg, typing


def trajectory_smoothness(trajectories: typing.NDArray) -> float:
    """Calculates the average distance between adjecent timestamps over all patients

    Args:
        trajectories (np.ndarray): Latent vectors for each patient trajectory [N x T x D]

    Returns:
        float: Trajectory Smoothness
            - Values close to 0 indicate large jumps between adjecent samples
            - Values close to 1 indicate small changes between adjecent samples
    """

    diff = np.diff(trajectories, axis=1)
    dist = np.mean(linalg.norm(diff, axis=2) ** 2)

    return float(1 / (1 + dist))


def trajectory_jerk_score(trajectories: typing.NDArray) -> float:
    """Calculates the average change of direction to the next timestamp over all patients

    Args:
        trajectories (np.ndarray): Latent vectors for each patient trajectory [N x T x D]

    Returns:
        float: Trajectory Smoothness
            - Values close to 1 indicate a jerking trajectory with many directional changes
            - Values close to 0 indicate a smooth, predictable trajectory
    """

    direction_vectors = np.diff(trajectories, axis=1)

    norms = np.linalg.norm(direction_vectors, axis=2, keepdims=True)
    norms[norms == 0] = 1  # Avoid division by zero
    unit_directions = direction_vectors / norms

    jerk = np.abs(np.einsum('ntd,ntd->nt', unit_directions[:,:-1], unit_directions[:,1:]))

    return float(np.mean(jerk))
