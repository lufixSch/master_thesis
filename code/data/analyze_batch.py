from pathlib import Path
import pandas as pd
import parmap
import matplotlib.pyplot as plt
from argparse import ArgumentParser

from ..const import PLOT_DIR
from ..plot import histograms_with_percentile, savefig


def main():
    parser = ArgumentParser(description="Analyze a set of HDF files")
    parser.add_argument(
        "name", help="Name of the data analysis (Will be used as a base to save plots)"
    )
    parser.add_argument("files", nargs="+", help="Input HDF files")
    parser.add_argument(
        "--ignore", nargs="*", default=["patientunitstayid"], help="Columns to ignore"
    )
    parser.add_argument(
        "--plots",
        type=str,
        default=PLOT_DIR / "data",
        help="Path to the plots directory (Plots will be added to a subdirectory called <name>",
    )
    parser.add_argument(
        "--bins", type=int, default=50, help="Number of bins in the histogram"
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

    save_dir = Path(args.plots) / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    # Load and combine HDF files
    print("Loading data...")
    df = pd.concat(parmap.map(pd.read_hdf, args.files, pm_processes=args.n_cpu))

    # Create and save plot
    print("Creating histograms...")
    histograms_with_percentile(
        df, ignore_columns=args.ignore, bins=args.bins, use_log=args.log
    )
    savefig(save_dir / "histogram.pdf")


if __name__ == "__main__":
    main()
