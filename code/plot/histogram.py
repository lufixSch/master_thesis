import matplotlib.pyplot as plt
from numpy import ndarray
import pandas as pd


def histograms_with_percentile(
    df: pd.DataFrame,
    ignore_columns: list[str] = [],
    bins: int = 50,
    use_log: bool = False,
):
    """
    Plot histograms for each column in a pandas DataFrame and their 5th and 95th percentiles.

    Args:
        df: Input pandas DataFrame
        ignore_columns: List of column names to ignore
        bins: Number of bins for the histograms
        use_log: Whether to use logarithmic scale for the frequency axes
    """
    columns = [col for col in df.columns if col not in ignore_columns]
    n_columns = len(columns)

    # Calculate grid dimensions
    n_rows = (n_columns + 2) // 3

    _, axes = plt.subplots(n_rows, 3, figsize=(18, 6 * n_rows))
    axes: ndarray = axes.flatten()

    for i, col in enumerate(columns):
        df[col].hist(ax=axes[i], bins=bins, density=True, alpha=0.6)
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Frequency")
        if use_log:
            axes[i].set_yscale("log")

        # Calculate and add percentile markers
        data = df[col].dropna()
        p5 = data.quantile(0.05)
        p95 = data.quantile(0.95)

        # Add special marker if percentiles are equal
        if p5 == p95:
            axes[i].axvline(
                p5,
                color="purple",
                linestyle="dashed",
                linewidth=2,
                label="5th=95th percentile",
            )
            axes[i].legend()
        else:
            axes[i].axvline(
                p5, color="r", linestyle="dashed", linewidth=2, label="5th percentile"
            )
            axes[i].axvline(
                p95, color="g", linestyle="dashed", linewidth=2, label="95th percentile"
            )
            axes[i].legend()

    # Hide any unused subplots
    for j in range(len(columns) + 1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()

