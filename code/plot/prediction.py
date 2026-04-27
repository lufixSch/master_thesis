import typing
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import numpy as np


def prediction_error(
    target: dict[str, np.ndarray],
    prediction: dict[str, np.ndarray],
    title: str | None = "Prediction Error",
):
    """Plot square error between target and prediction using box plots for multiple predictors.

    Args:
        target (dict[str, np.ndarray): Target data for each predictor.
        prediction (dict[str, np.ndarray]): Predictions for each predictor.

    Returns: Mean square and median square prediction error for each predictor
    """

    # Calculate the error and average over features
    error = np.column_stack(
        [np.square(target - prediction[k]) for k, target in target.items()]
    )

    # Create box plot of prediction error for each predictor
    plt.boxplot(error, showfliers=False)
    plt.ylabel("Absolute Error per Feature")
    plt.xticks(range(1, len(target) + 1), [k for k in target.keys()])
    plt.grid(True)

    ylim = plt.ylim()
    plt.ylim(0, ylim[1])

    if title:
        plt.title(title)

    plt.tight_layout()

    return {k: float(err) for k, err in zip(target.keys(), error.mean(axis=0))}, {
        k: float(err) for k, err in zip(target.keys(), np.median(error, axis=0))
    }


def prediction_sequence(
    original: np.ndarray,
    prediction: np.ndarray,
    names: list[str] | None = None,
    legend: bool = True,
    ylabels: bool = True
):
    """Plot original and predicted sequences for multiple patients.

    Args:
        original (np.ndarray): Original input data.
        prediction (np.ndarray): Predicted data from the model.
    """

    n_patients = original.shape[0]
    y_min, y_max = original.min() - 0.1 if original.min() < 0 else 0, original.max() + 0.1


    time_steps = original.shape[1]
    xticks = np.linspace(0, time_steps, num=5)

    # Create subplots - 1 row per feature
    fig, axes = plt.subplots(n_patients, 1, figsize=(4, 2 * n_patients))

    if n_patients == 1:
        axes = [axes]  # Handle single feature case

    if names is None:
        names = [f"Patient {i + 1}" for i in range(n_patients)]

    axes = typing.cast(list[Axes], axes)  # Cast type for improved linting

    for i, axis in enumerate(axes):
        # Plot original and predicted sequences for this feature
        axis.plot(original[i], label="Label", alpha=0.7)
        axis.plot(prediction[i], label="Prediction", alpha=0.7)
        axis.set_ylim(y_min, y_max)
        axis.set_xticks(xticks, [])  # fixed xticks without labels

        if ylabels:
            axis.set_ylabel(names[i])

        if i == 0 and legend:
            axis.legend()
        if i == n_patients - 1:
            axis.set_xlabel("Time Step")
            axis.set_xticks(
                xticks, xticks.astype("int16")
            )  # Show default labels for xticks

        axis.grid(True)

    plt.tight_layout()
