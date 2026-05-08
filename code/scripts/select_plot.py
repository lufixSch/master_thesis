"""Script, that selects the run which best represents the average result in multi run experiment in order to select plots for the report"""

import argparse
import json
from pathlib import Path


def get_metric_value(data: dict, metric_path: str) -> int | float:
    """Extract a metric value from nested JSON using dot-separated path."""

    keys = metric_path.split(".")
    value = data
    for key in keys:
        value = value[key]

    if not isinstance(value, (int, float)):
        raise ValueError("Metric needs to be either 'int' or 'float'")

    return value


def find_relevant_experiment(
    experiments_dir: Path, json_filename: str, metric_path: str
) -> tuple[float | int, float | int, float | int]:
    """Find the experiment with the median, best and worst metric value."""

    metrics = {}

    for entry in experiments_dir.iterdir():
        if not entry.is_dir():
            continue

        json_path = entry / f"{json_filename}.json"
        if not json_path.exists():
            print(f"Skipping '{entry}' because metric was not found.")
            continue

        with open(json_path, "r") as f:
            data = json.load(f)

        value = get_metric_value(data, metric_path)

        metrics[entry.name] = value

    if not metrics:
        raise ValueError("No valid metrics found!")

    sorted_exps = sorted(metrics.items(), key=lambda x: x[1])
    n = len(sorted_exps)
    median_idx = n // 2

    return sorted_exps[0][0], sorted_exps[median_idx][0], sorted_exps[-1][0]


def main():
    parser = argparse.ArgumentParser(
        description="Select the experiment with median metric value for plotting"
    )
    parser.add_argument(
        "directory", type=Path, help="Directory containing experiment subdirectories"
    )
    parser.add_argument("json_file", help="Name of the JSON file to read metrics from")
    parser.add_argument(
        "metric", help="Metric path (dot-separated keys, e.g., 'eval.loss')"
    )

    args = parser.parse_args()

    smallest, median, greatest = find_relevant_experiment(args.directory, args.json_file, args.metric)

    print(f"Smallest: {smallest}")
    print(f"Median: {median}")
    print(f"Greatest: {greatest}")


if __name__ == "__main__":
    main()
