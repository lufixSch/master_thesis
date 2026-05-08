import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from numpy import ndarray
import pandas as pd
from pandas.api.types import is_numeric_dtype

from .util import get_color, style_bar_plot


def histograms_with_percentile(
    df: pd.DataFrame,
    ignore_columns: list[str] = [],
    include_columns: list[str] | None = None,
    bins: int = 50,
    use_log: bool = False,
    percentiles: list[float] = [],
    show_mean: bool = False,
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
        show_mean: Whether to calculate and show the mean in the plot
    """

    if include_columns:
        columns = include_columns
    else:
        columns = [col for col in df.columns if col not in ignore_columns]

    n_columns = len(columns)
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

        if not is_numeric_dtype(df[col]):
            continue

        for pi, p in enumerate(percentiles):
            px = data.quantile(p)

            axes[i].axvline(
                px,
                color=get_color(pi + 1),
                linestyle="dashed",
                linewidth=2,
                label=f"{p * 100:g}th percentile ({px:g})",
            )

        if show_mean:
            px = data.mean()

            axes[i].axvline(
                px,
                color=get_color(0),
                linestyle="dashed",
                linewidth=2,
                label=f"Mean ({px:.3g})",
            )

        if len(percentiles) > 0:
            axes[i].legend()

    # Hide any unused subplots
    for j in range(len(columns), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()


def missing_values(
    df: pd.DataFrame,
    ignore_columns: list[str] = [],
    include_columns: list[str] | None = None,
):
    """
    Plot percentage of missing values for each column

    Returns percentage
    """

    if include_columns:
        columns = include_columns
    else:
        columns = [col for col in df.columns if col not in ignore_columns]

    missing_pct: dict = {}
    for col in columns:
        missing_pct[col] = df[col].isna().mean() * 100

    plt.figure(figsize=(1 * len(columns), 5))

    bars = plt.bar(list(missing_pct.keys()), list(missing_pct.values()), alpha=0.8)
    style_bar_plot(bars, "Missing Values (%)", list(missing_pct.values()), unit="%")

    return {key: float(val) for key, val in missing_pct.items()}


def missing_patients(
    df: pd.DataFrame,
    ignore_columns: list[str] = [],
    include_columns: list[str] | None = None,
) -> dict[str, float]:
    """
    Plot percentage of patients having no entry for each column

    Returns percentage
    """

    if include_columns:
        columns = include_columns
    else:
        columns = [col for col in df.columns if col not in ignore_columns]

    # Reset index to access patientunitstayid as a column
    df_reset = df.reset_index()

    missing_pct: dict = {}
    for col in columns:
        patients_with_data = df_reset.groupby("patientunitstayid")[col].agg(
            lambda x: not x.isna().all()
        )

        pct_no_data = (1 - patients_with_data.mean()) * 100
        missing_pct[col] = pct_no_data

    plt.figure(figsize=(max(1 * len(columns), 4), 5))

    bars = plt.bar(list(missing_pct.keys()), list(missing_pct.values()), alpha=0.8)
    style_bar_plot(bars, "Missing Values (%)", list(missing_pct.values()), unit="%")

    return {key: float(val) for key, val in missing_pct.items()}


def compare_categories(
    df: pd.Series,
) -> dict[str, float]:
    """
    Plot percentage of categories against each other in a bar plot

    Returns percentage
    """

    category_counts = df.dropna().value_counts(normalize=True) * 100

    plt.figure(figsize=(max(0.8 * len(category_counts), 5), 5))

    bars = plt.bar(category_counts.index.astype(str), category_counts.values, alpha=0.8)
    style_bar_plot(bars, "Category Distribution", category_counts.values, unit="%")

    return {key: float(category_counts[key]) for key in category_counts.index}
