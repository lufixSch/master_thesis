import typing
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import numpy as np


def timeseries_multiple(
    *sequences: np.ndarray,
    labels: list[str] | None = None,
    features: list[str] | None = None,
):
    """Plot multiple features of a timeseries sequence. If multiple sequences are provided multiple graphs are plotted per feature"""

    if not sequences:
        raise ValueError("At least one sequence must be provided")

    n_features = sequences[0].shape[1]

    # Create subplots - one row per sequence, one column per feature
    fig, axes = plt.subplots(n_features, sharex=True, figsize=(12, 4 * n_features))

    if n_features == 1:
        axes = [axes]  # Handle single feature case

    axes = typing.cast(list[Axes], axes)  # Cast type for improved linting

    for i, axis in enumerate(axes):
        for j, s in enumerate(sequences):
            axis.plot(s[:, i], label=labels[j] if labels else f"Sequence {j + 1}")

        axis.set_title(features[i] if features else f"Feature {i + 1}")
        axis.set_xlabel("Time Step")
        axis.set_ylabel("Value")
        axis.legend()
        axis.grid(True)

    # Add global legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")

    plt.tight_layout()
    plt.subplots_adjust(right=0.85)  # Make space for legend
