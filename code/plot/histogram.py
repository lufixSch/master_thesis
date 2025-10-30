import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from numpy import ndarray
import pandas as pd


def _get_color(i: int):
    """Returns a color from the matlab tableau color table based on the integer provided

    The first color (blue) is skipped
    """

    return list(mcolors.TABLEAU_COLORS.values())[
        (i % (len(mcolors.TABLEAU_COLORS.values()) - 1)) + 1
    ]


def histograms_with_percentile(
    df: pd.DataFrame,
    ignore_columns: list[str] = [],
    include_columns: list[str] | None = None,
    bins: int = 50,
    use_log: bool = False,
    percentiles: list[float] = [],
):
    """
    Plot histograms for each column in a pandas DataFrame and their 5th and 95th percentiles.

    Args:
        df: Input pandas DataFrame
        ignore_columns: List of column names to ignore
        include_columns: List of column names to include (If set, `ignore_columns` will be ignored)
        bins: Number of bins for the histograms
        use_log: Whether to use logarithmic scale for the frequency axes
        percentiles: The percentiles to calculate and show in the plot
    """

    if include_columns:
        columns = include_columns
    else:
        columns = [col for col in df.columns if col not in ignore_columns]

    n_columns = len(columns)

    # Calculate grid dimensions
    n_rows = (n_columns + 2) // 3

    _, axes = plt.subplots(n_rows, 3, figsize=(18, 6 * n_rows))
    axes: ndarray = axes.flatten()

    for i, col in enumerate(columns):
        df[col].hist(ax=axes[i], bins=bins, alpha=0.6)
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Frequency")
        if use_log:
            axes[i].set_yscale("log")

        # Calculate and add percentile markers
        data = df[col].dropna()
        for pi, p in enumerate(percentiles):
            px = data.quantile(p)

            axes[i].axvline(
                px,
                color=_get_color(pi),
                linestyle="dashed",
                linewidth=2,
                label=f"{p * 100:g}th percentile ({px:g})",
            )

        if len(percentiles) > 0:
            axes[i].legend()

    # Hide any unused subplots
    for j in range(len(columns) + 1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
