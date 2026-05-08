from pathlib import Path
import json

import numpy as np

from ..const import PLOT_DIR


def get_metric_values(data: dict | list[dict], metric_path: str) -> list[
    int | float
] | (int | float):
    """Extract a metric value from nested dict using dot-separated path.

    Also works with a list of dicst, which returns a list of metrics
    """

    is_list = type(data) is list
    if type(data) is dict:
        data = [data]

    keys = metric_path.split(".")
    results = []

    for el in data:
        value = el
        for key in keys:
            value = value[key]

        if not isinstance(value, (int, float)):
            raise ValueError("Metric needs to be either 'int' or 'float'")

        results.append(value)

    return results if is_list else results[0]


def get_experiment_by_path(
    path: Path, json_filename: str, metric_names: list[str], n: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the mean and std of the given metrics over all existing experiments in this directory"""

    experiments_dir = path
    experiment_data = []

    for i in range(n):
        entry = experiments_dir / str(i)

        if not entry.is_dir():
            raise ValueError(f"{entry} is not a Directory!")

        json_path = entry / f"{json_filename}.json"
        if not json_path.exists():
            raise ValueError(f"Metric not Found for entry {i} ({json_path})!")

        with open(json_path, "r") as f:
            data = json.load(f)

        experiment_data.append(data)

    mean = []
    std = []
    for name in metric_names:
        values = get_metric_values(experiment_data, name)

        mean.append(np.mean(values))
        std.append(np.std(values))

    return np.array(mean), np.array(std)


def get_experiment(
    name: str,
    json_filename: str,
    metric_names: list[str],
    path: Path = PLOT_DIR / "benchmarks",
    n: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the mean and std of the given metrics over all existing experiments in this directory"""

    return get_experiment_by_path(path / name, json_filename, metric_names, n)


def get_experiment_improvement_by_path(
    path: Path,
    baseline_path: Path,
    json_filename: str,
    metric_names: list[str],
    n: int = 10,
) -> np.ndarray:
    """Returns the difference between mean and baseline mean of the given metrics over all existing experiments in both directories"""

    new_res = get_experiment_by_path(path, json_filename, metric_names, n)[0]
    baseline_res = get_experiment_by_path(
        baseline_path, json_filename, metric_names, n
    )[0]

    return new_res - baseline_res
