import numpy as np
import matplotlib.pyplot as plt

from .util import get_color


def metric_comparison(
    *experiments: np.ndarray,
    names: list[str] | None = None,
    metric_names: list[str] | None = None,
    title: str | None = "Comparison of different metrics and experiments",
    ylabel: str | None = None,
) -> None:
    """Create a Bar plot of the given metrics where each entry per experiment is a metric.
    Experiments are shown side by side on each metric.

    Args:
        *experiments (np.ndarray): Variable number of 1D arrays, where each array contains
            metric values for one experiment. All arrays must have the same length.
        names (list[str] | None): Optional list of names for each experiment.
            If None no legend is shown
        metric_names: (list[str] | None): Optional list of names for each metric.
        title (str): Plot title.
        ylabel (str): Label for the y-axis.
    """
    if len(experiments) == 0:
        raise ValueError("At least one experiment must be provided")

    n_experiments = len(experiments)
    n_metrics = len(experiments[0])

    # Create figure and axis
    fig, ax = plt.subplots(figsize=(0.75 * n_metrics * n_experiments, 4))

    x = np.arange(n_metrics)
    bar_width = 0.9 / n_experiments

    # Plot bars for each experiment
    for i, exp in enumerate(experiments):
        offset = i * bar_width - ((n_experiments - 1) * bar_width / 2)

        ax.bar(
            x + offset,
            exp,
            bar_width,
            label=names[i] if names else None,
            color=get_color(i),
            edgecolor="black",
            linewidth=0.5,
        )

    # Set x-axis tick positions and labels
    ax.set_xticks(
        x,
        labels=metric_names,
        rotation=45 if n_experiments == 1 else 0,
        ha="right" if n_experiments == 1 else "center",
    )

    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)

    # Add legend
    if names:
        ax.legend()

    # Add grid for better readability
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
