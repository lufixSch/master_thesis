from pathlib import Path
import pandas as pd
import parmap
from argparse import ArgumentParser

from ..const import PLOT_DIR
from ..plot import histograms_with_percentile, savefig
from .tables import eICUTable


def main():
    parser = ArgumentParser(
        description="Analyze a eICU Table where each collumn contains one variable"
    )
    parser.add_argument(
        "name", help="Name of the data analysis (Will be used as a base to save plots)"
    )
    parser.add_argument("file", type=Path, help="Input HDF files")
    parser.add_argument(
        "--ignore", nargs="*", default=["patientunitstayid"], help="Columns to ignore"
    )
    parser.add_argument(
        "--include",
        nargs="*",
        help="Columns to include (If set `--ignore` will be ignored, Either provide a list of columns or one string comma separated names as a workaround for column names starting with '-')",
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
    args = parser.parse_args()

    # workaround to allow column names starting with '-'
    if args.include is not None and len(args.include) == 1:
        args.include = args.include[0].split(",")

    save_dir = args.plots / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    # Load and combine HDF files
    print("Loading data...")
    table = eICUTable.from_path(args.file)
    df = table.load(columns=args.include)

    # Create and save plot
    print("Creating histograms...")
    histograms_with_percentile(
        df,
        ignore_columns=args.ignore,
        include_columns=args.include,
        bins=args.bins,
        use_log=args.log,
        percentiles=args.percentiles
    )
    savefig(save_dir / "histogram.pdf")


if __name__ == "__main__":
    main()
