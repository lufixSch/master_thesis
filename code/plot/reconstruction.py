import typing
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import numpy as np


def reconstruction_error(
    original: np.ndarray, reconstructed: np.ndarray, mean: np.ndarray
) -> tuple[float, float]:
    """Plot reconstruction error between original and reconstructed data using box plots.

    Args:
        original (np.ndarray): Original input data.
        reconstructed (np.ndarray): Reconstructed data from the model.
        mean (np.ndarray): Mean value for each feature.

    Returns:
        tuple[float, float, float, float]: A tuple containing
            - the mean square reconstruction error
            - the median square reconstruction error
    """

    # Calculate the error and average over features
    square_error = np.square(original - reconstructed)
    reconstruction_error = np.mean(square_error, axis=1)

    mean_prediction_error = np.mean(np.square(original - mean), axis=1)
    error = np.column_stack((reconstruction_error, mean_prediction_error))

    # Create box plot of reconstruction error
    plt.boxplot(error, showfliers=False)
    plt.title("Reconstruction Error")
    plt.ylabel("Mean Error over all Features")
    plt.xticks(
        [1, 2],
        [
            "Reconstruction Error",
            "Mean Prediction Error",
        ],
    )
    plt.grid(True)

    ylim = plt.ylim()
    plt.ylim(0, ylim[1])

    plt.tight_layout()

    return (
        float(np.mean(reconstruction_error)),
        float(np.median(reconstruction_error)),
    )


def feature_reconstruction_error(
    original: np.ndarray, reconstructed: np.ndarray
) -> tuple[list[float], list[float]]:
    """Plot reconstruction error between original and reconstructed data for each feature using box plots.

    Args:
        original (np.ndarray): Original input data.
        reconstructed (np.ndarray): Reconstructed data from the model.

    Returns:
        tuple[list[float], list[float]]: A tuple containing
            - the mean square reconstruction error for each feature
            - the median square reconstruction error for each feature
    """

    # Calculate the error
    error = np.square(original - reconstructed)

    # Create box plot of reconstruction error
    fig = plt.figure(figsize=(original.shape[-1] / 5, 5))
    plt.boxplot(error, showfliers=False)
    plt.title("Reconstruction Error")
    plt.ylabel("Mean Error over all Features")
    plt.grid(True)

    ylim = plt.ylim()
    plt.ylim(0, ylim[1])

    plt.tight_layout()

    return (
        [float(e) for e in np.mean(error, axis=0).tolist()],
        [float(e) for e in np.median(error, axis=0).tolist()],
    )


def reconstruction_sequence(
    original: np.ndarray, reconstructed: np.ndarray, mean: np.ndarray
):
    """Plot original and reconstructed sequences for each feature in subplots.

    Args:
        original (np.ndarray): Original input data.
        reconstructed (np.ndarray): Reconstructed data from the model.
    """
    n_features = original.shape[1]

    # Create subplots - 1 row per feature
    fig, axes = plt.subplots(n_features, 1, figsize=(12, 4 * n_features))

    if n_features == 1:
        axes = [axes]  # Handle single feature case

    axes = typing.cast(list[Axes], axes)  # Cast type for improved linting

    for i, axis in enumerate(axes):
        # Plot original and reconstructed sequences for this feature
        axis.plot(original[:, i], label="Original", alpha=0.7)
        axis.plot(reconstructed[:, i], label="Reconstructed", alpha=0.7)
        axis.axhline(mean[i], color="red", linestyle="--", label="Feature Mean")
        axis.set_ylim(-0.1, 1.1)
        axis.set_title(f"Feature {i + 1}")
        axis.set_xlabel("Time Step")
        axis.set_ylabel("Value")
        axis.legend()
        axis.grid(True)

    # Add global legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")

    plt.tight_layout()
    plt.subplots_adjust(right=0.85)  # Make space for legend
