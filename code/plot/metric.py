import numpy as np
import matplotlib.pyplot as plt

from .util import get_color


def metric_comparison(
    *experiments: np.ndarray,
    names: list[str] | None = None,
    metric_names: list[str] | None = None,
    title: str | None = "Comparison of different metrics and experiments",
    ylabel: str | None = None,
    legend_outside: bool = False,
    padding: tuple[int, int] = (0, 0)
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

    # Create figure
    plt.figure(
        figsize=(0.8 * n_metrics * n_experiments + padding[0], (5 if n_experiments <= 3 else 4) + padding[1])
    )

    x = np.arange(n_metrics)
    bar_width = 0.9 / n_experiments

    # Plot bars for each experiment
    for i, exp in enumerate(experiments):
        offset = i * bar_width - ((n_experiments - 1) * bar_width / 2)

        bars = plt.bar(
            x + offset,
            exp,
            bar_width,
            label=names[i] if names else None,
            color=get_color(i),
            edgecolor="black",
            linewidth=0.5,
            alpha=0.8,
        )

        for bar, val in zip(bars, exp):
            height = bar.get_height()

            plt.annotate(
                f"{val:.0e}" if abs(val) < 1e-3 else f"{val:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3 if height >= 0 else -3),
                textcoords="offset points",
                ha="center",
                va="bottom" if height >= 0 else "top",
            )

    # Set x-axis tick positions and labels
    plt.xticks(
        x,
        labels=metric_names,
        rotation=45 if n_experiments <= 3 else 0,
        ha="right" if n_experiments <= 3 else "center",
    )

    min_val, max_val = (
        min([e.min() for e in experiments]),
        max([e.max() for e in experiments]),
    )
    max_range = max(abs(min_val), abs(max_val))
    plt.ylim(
        0 if min_val >= 0 else min_val - 0.15 * max_range,
        0 if max_val <= 0 else max_val + 0.15 * max_range,
    )

    if ylabel:
        plt.ylabel(ylabel)
    if title:
        plt.title(title)

    # Add legend
    if names:
        if legend_outside:
            plt.legend(loc="upper left", bbox_to_anchor=(1.04, 1))
        else:
            plt.legend()

    plt.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
