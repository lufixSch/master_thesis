import json
from pathlib import Path

from numpy import ndarray, random, arange


def savemetrics(path: Path, metrics: dict):
    """Save benchmark metrics as formatted JSON (and log save directory)"""

    with open(path, mode="w") as f:
        json.dump(metrics, f, indent=4)

    print(f"Saved metrics: {path}")


def pick_patients(
    n: int, N: int | list[int], rng: random.RandomState | None = None
) -> list[int]:
    """Pick `n` patients in the given range/from the given IDs"""

    available_patients = list(range(N)) if isinstance(N, int) else N
    choice_fnc = rng.choice if rng else random.choice

    return list(choice_fnc(available_patients, n, replace=False))


def pick_patient_groups(
    n: int, labels: list[int], rng: random.RandomState | None = None
) -> list[list[int]]:
    """Pick `n` random patients from each possible group of labels"""

    unique_labels = list(set(labels))
    groups = []

    for label in unique_labels:
        # Find all patient indices with this label
        indices = [i for i, pat_label in enumerate(labels) if pat_label == label]

        # Pick n patients from this group
        picked = pick_patients(n, indices, rng)
        groups.append(picked)

    return groups


def downsample_trajectory(trajectories: ndarray, step: int | None = None):
    """Downsample the trajectories with a given step size or return original trajectory if none is provided"""

    if step is None:
        return trajectories

    n = arange(start=0, stop=trajectories.shape[1], step=step) + (
        step - 1
    )  # ensure, last sample is always included after downsampling

    res = trajectories[:, n]

    print(f"{trajectories.shape} -> {res.shape}")

    return res


def title_from_column(column_name: str):
    """Create plot title from column name

    Removes '_', adds upercase and detects 'look ahead'
    """

    parts = column_name.split("_")

    try:
        look_ahead = int(parts[-1])
        parts.pop()
    except ValueError:
        look_ahead = None

    return " ".join(parts).title() + (
        f" ({look_ahead}h look ahead)" if look_ahead else ""
    )
