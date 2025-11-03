import typing
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import numpy as np
from pandas import DataFrame, Series

linestyles = ["-", "--", "-.", ":"]


def timeseries_multiple(
    *sequences: np.ndarray,
    x: list[np.ndarray] | np.ndarray | None = None,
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
            line_seq = linestyles[j % len(linestyles)]

            if x:
                x_seq = x[j] if isinstance(x, list) else x

                axis.plot(
                    x_seq,
                    s[:, i],
                    label=labels[j] if labels else f"Sequence {j + 1}",
                    linestyle=line_seq,
                )
            else:
                axis.plot(
                    s[:, i],
                    label=labels[j] if labels else f"Sequence {j + 1}",
                    linestyle=line_seq,
                )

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


def timeseries_frequency(
    df: DataFrame,
    ignore_columns: list[str] = [],
    include_columns: list[str] | None = None,
    bins: int = 50,
    use_log: bool = False,
    show_mean: bool = True,
):
    """Plot the frequency (per patient) of measurements for each column"""

    if include_columns:
        columns = include_columns
    else:
        columns = [col for col in df.columns if col not in ignore_columns]

    # Calculate measurement counts per patient per column
    measurement_freq: dict[str, Series] = {}

    df_time = typing.cast(
        Series, df.reset_index(level="time").groupby(level="patientunitstayid")["time"]
    )
    ts_diff = (df_time.max() - df_time.min()).apply(lambda t: t.total_seconds() / 3600)

    for col in columns:
        cnt = typing.cast(Series, df.groupby(level="patientunitstayid")[col]).count()
        measurement_freq[col] = cnt / ts_diff
        measurement_freq[col] = typing.cast(
            Series,
            measurement_freq[col][np.isfinite(measurement_freq[col])],
        )

    # Create subplots
    n_columns = len(columns)
    n_rows = (n_columns + 2) // 3

    _, axes = plt.subplots(n_rows, 3, figsize=(18, 6 * n_rows))
    axes: np.ndarray = axes.flatten()

    # Plot distribution of measurement frequency for each column
    for i, (col, counts) in enumerate(measurement_freq.items()):
        counts.hist(ax=axes[i], bins=bins, alpha=0.6)

        axes[i].set_title(col)
        axes[i].set_xlabel("Frequency in Measurements per Hour")
        axes[i].set_ylabel("Number of patients")
        if use_log:
            axes[i].set_yscale("log")

        if show_mean:
            mean_freq = counts.mean()
            axes[i].axvline(mean_freq, color="r", linestyle="--")
            axes[i].text(
                mean_freq,
                axes[i].get_ylim()[1] * 0.95,
                f"Mean: {mean_freq:.2f}",
                color="r",
                verticalalignment="top",
            )

    # Hide any unused subplots
    for j in range(len(columns), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()


def timeseries_max_missing(
    df: DataFrame,
    ignore_columns: list[str] = [],
    include_columns: list[str] | None = None,
    bins: int = 50,
    use_log: bool = False,
    show_mean: bool = True,
):
    """Plot the longest time (per patient) without any measurement for each column"""

    if include_columns:
        columns = include_columns
    else:
        columns = [col for col in df.columns if col not in ignore_columns]

    # Calculate longest missing time per patient per column
    max_missing: dict[str, Series] = {}

    for col in columns:
        diff_times = (
            df[col]
            .reset_index(level="time")
            .dropna()
            .groupby(level="patientunitstayid")["time"]
            .diff()
        )
        missing_times = diff_times.groupby(level="patientunitstayid").max()
        max_missing[col] = missing_times.dropna().dt.total_seconds() / 3600

    # Create subplots
    n_columns = len(columns)
    n_rows = (n_columns + 2) // 3

    _, axes = plt.subplots(n_rows, 3, figsize=(18, 6 * n_rows))
    axes: np.ndarray = axes.flatten()

    # Plot distribution of longest missing time for each column
    for i, (col, missing) in enumerate(max_missing.items()):
        missing.hist(ax=axes[i], bins=bins, alpha=0.6)

        axes[i].set_title(col)
        axes[i].set_xlabel("Longest Missing Time (hours)")
        axes[i].set_ylabel("Number of patients")
        if use_log:
            axes[i].set_yscale("log")

        if show_mean:
            mean_missing = missing.mean()
            axes[i].axvline(mean_missing, color="r", linestyle="--")
            axes[i].text(
                mean_missing,
                axes[i].get_ylim()[1] * 0.95,
                f"Mean: {mean_missing:.2f}h",
                color="r",
                verticalalignment="top",
            )

    # Hide any unused subplots
    for j in range(len(columns), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
