import json
from pathlib import Path
from argparse import ArgumentParser

from ..const import PLOT_DIR
from ..plot import (
    missing_values,
    missing_patients,
    histograms_with_percentile,
    compare_categories,
    timeseries_frequency_hist,
    timeseries_frequency,
    timeseries_max_missing_hist,
    timeseries_missing,
    savefig,
    set_font_sizes
)
from .tables import eICUTable, eICUTimeseriesTable

from ..benchmark.util import savemetrics


def main():
    parser = ArgumentParser(
        description="Analyze a eICU Table where each collumn contains one variable"
    )
    parser.add_argument(
        "name", help="Name of the data analysis (Will be used as a base to save plots)"
    )
    parser.add_argument("file", type=Path, help="Input HDF files")
    parser.add_argument("--ignore", nargs="*", default=[], help="Columns to ignore")
    parser.add_argument(
        "--include",
        nargs="*",
        help="Columns to include (If set `--ignore` will be ignored, Either provide a list of columns or one string comma separated names as a workaround for column names starting with '-')",
    )
    parser.add_argument(
        "--categorical",
        nargs="*",
        help="Columns to include in categorical analysis",
    )

    parser.add_argument(
        "--plots",
        type=Path,
        default=PLOT_DIR / "data",
        help="Path to the plots directory (Plots will be added to a subdirectory called <name>",
    )
    parser.add_argument(
        "--bins", type=int, default=50, help="Number of bins in the histogram"
    )

    parser.add_argument(
        "--percentiles",
        type=float,
        default=[0.05, 0.95],
        nargs="*",
        help="Percentiles to display in histogram",
    )
    parser.add_argument(
        "--mean",
        action="store_true",
        help="Whether to display the mean in histogram",
    )

    parser.add_argument(
        "--log",
        action="store_true",
        help="Whether to use logarithmic scales",
    )
    parser.add_argument(
        "--n-cpu",
        type=int,
        default=1,
        help="Number of processes to use for parallel file loading.",
    )
    parser.add_argument(
        "--time-column",
        type=str,
        help="Name of the column containing the timestamps (only for timeseries data)",
    )
    parser.add_argument(
        "--patients",
        type=Path,
        help="Path to patients.json from preprocessing. Only patients in this file will be used to analyze the data.",
    )

    args = parser.parse_args()

    set_font_sizes(12, 22, 18)

    is_timeseries = args.time_column is not None
    has_categorical = args.categorical is not None

    # workaround to allow column names starting with '-'
    if args.include is not None and len(args.include) == 1:
        args.include = args.include[0].split(",")

    save_dir = args.plots / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    metrics: dict = { "mean": {}}

    # Load and combine HDF files
    print("Loading data...")
    if is_timeseries:
        table = eICUTimeseriesTable.from_path(args.file, args.time_column)
    else:
        table = eICUTable.from_path(args.file)

    df = table.load(columns=args.include)

    if args.patients:
        with open(args.patients, mode="r") as f:
            patients = json.load(f)["patients"]

        df = df.query("patientunitstayid in @patients")

    print("Creating histograms...")
    histograms_with_percentile(
        df,
        ignore_columns=args.ignore,
        include_columns=args.include,
        bins=args.bins,
        use_log=args.log,
        percentiles=args.percentiles,
        show_mean=args.mean
    )
    savefig(save_dir / "histogram.pdf")

    print("Calculate missing values...")
    percentage = missing_values(
        df,
        ignore_columns=args.ignore,
        include_columns=args.include,
    )
    savefig(save_dir / "missing_values.pdf")
    metrics["missing_values"] = percentage
    metrics["mean"]["missing_values"] = sum(list(percentage.values())) / len(percentage)

    print("Calculate missing patients...")
    percentage = missing_patients(
        df,
        ignore_columns=args.ignore,
        include_columns=args.include,
    )
    savefig(save_dir / "missing_patients.pdf")
    metrics["missing_patients"] = percentage
    metrics["mean"]["missing_patients"] = sum(list(percentage.values())) / len(percentage)

    if is_timeseries:
        print("Calculate Frequency...")
        timeseries_frequency_hist(
            df,
            ignore_columns=args.ignore,
            include_columns=args.include,
            bins=args.bins,
            use_log=args.log,
        )
        savefig(save_dir / "frequency_hist.pdf")

        freq = timeseries_frequency(
            df,
            ignore_columns=args.ignore,
            include_columns=args.include,
        )
        savefig(save_dir / "frequency.pdf")
        metrics["frequency"] = freq
        metrics["mean"]["frequency"] = sum(list(freq.values())) / len(freq)

        print("Calculate Missing...")
        timeseries_max_missing_hist(
            df,
            ignore_columns=args.ignore,
            include_columns=args.include,
            bins=args.bins,
            use_log=args.log,
        )
        savefig(save_dir / "max_missing_hist.pdf")

        timeseries_missing(
            df,
            ignore_columns=args.ignore,
            include_columns=args.include,
            aggregation="max",
        )
        savefig(save_dir / "max_missing.pdf")

        timeseries_missing(
            df,
            ignore_columns=args.ignore,
            include_columns=args.include,
            aggregation="mean",
        )
        savefig(save_dir / "mean_missing.pdf")

    if has_categorical:
        metrics["categories"] = {}
        for col in args.categorical:
            metrics["categories"][col] = compare_categories(df[col])
            savefig(save_dir / f"categories_{col}.pdf")

    savemetrics(save_dir / "metrics.json", metrics)


if __name__ == "__main__":
    main()
