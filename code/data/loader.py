from pathlib import Path
import h5py

import numpy as np

import torch
from torch.utils.data import Dataset

from ..const import DATA_DIR


class eICUDataset(Dataset):
    """Dataset for loading preprocessed eICU data"""

    def __init__(
        self,
        path: Path = DATA_DIR / "eicu" / "preprocessed" / "data.h5",
        n_patients: int | None = None,
        n_samples: int | None = None,
        clamp: bool = False,
    ):
        dataset = h5py.File(path, mode="r")

        self._timeseries = torch.Tensor(np.array(dataset["timeseries"]))[
            : (n_patients or -1), -(n_samples or 0) :
        ]
        self._static = torch.Tensor(np.array(dataset["static"]))[: (n_patients or -1)]
        self._labels = torch.Tensor(np.array(dataset["labels"]))[
            : (n_patients or -1), -(n_samples or 0) :
        ]

        if clamp:
            self._timeseries = self._timeseries.clamp(min=0, max=1)
            self._labels = self._labels.clamp(min=0, max=1)

        dataset.close()

    def __len__(self) -> int:
        return self._timeseries.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._timeseries[idx], self._static[idx], self._labels[idx]




