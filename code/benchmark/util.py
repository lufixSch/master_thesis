import json
from pathlib import Path


def savemetrics(path: Path, metrics: dict):
    """Save benchmark metrics as formatted JSON (and log save directory)"""

    with open(path, mode="w") as f:
        json.dump(metrics, f, indent=4)

    print(f"Saved metrics: {path}")
