import h5py
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

from ..const import DATA_DIR


class eICURatschlabDataset(Dataset):
    """Dataset for loading eICU data from Ratschlab preprocessing (original DPSOM paper) for training"""

    def __init__(
        self,
        path: Path = DATA_DIR / "eicu" / "ratschlab" / "eICU_data.h5",
        n_patients: int | None = None,
        n_samples: int | None = None,
        clamp: bool = False,
    ):
        dataset = h5py.File(path, mode="r")
        self._data = torch.Tensor(np.array(dataset["x"]))[
            : (n_patients or -1), -(n_samples or 0) :
        ]
        self._labels = torch.Tensor(np.array(dataset["y"]))[
            : (n_patients or -1), -(n_samples or 0) :
        ]

        if clamp:
            self._data = self._data.clamp(min=0, max=1)

    def __len__(self) -> int:
        return self._data.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._data[idx], self._labels[idx]


class eICURatschlabDatasetFlat(Dataset):
    """Dataset for loading eICU data from Ratschlab preprocessing (original DPSOM paper) for training.

    Flattens the data for time unaware training usage
    """

    def __init__(self, path: Path = DATA_DIR / "eicu" / "ratschlab" / "eICU_data.h5"):
        dataset = h5py.File(path, mode="r")

        self._data = torch.Tensor(np.array(dataset["x"]))
        self._data = self._data.reshape(self._data.shape[0] * self._data.shape[1], -1)

        self._labels = torch.Tensor(np.array(dataset["y"]))
        self._labels = self._labels.reshape(
            self._labels.shape[0] * self._labels.shape[1], -1
        )

    def __len__(self) -> int:
        return self._data.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._data[idx], self._labels[idx]
