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

    Returns: Mean square prediction error for each predictor
    """

    # Calculate the error and average over features
    error = np.column_stack(
        [np.abs(target - prediction[k]) for k, target in target.items()]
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

    return {k: float(err) for k, err in zip(target.keys(), error.mean(axis=0))}
