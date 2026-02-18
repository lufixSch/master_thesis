from pathlib import Path
import h5py

import pandas as pd
import numpy as np

import torch
from torch.utils.data import Dataset, Sampler

from ..const import DATA_DIR


class eICUDataset(Dataset):
    """Dataset for loading preprocessed eICU data"""

    def __init__(
        self,
        path: Path = DATA_DIR / "eicu" / "processed" / "data.h5",
        n_patients: int | None = None,
        n_samples: int | None = None,
        clamp: bool = False,
    ):
        dataset = h5py.File(path, mode="r")

        self._timeseries = torch.Tensor(np.array(dataset["timeseries"]))[
            : (n_patients or -1), -(n_samples or 0) :
        ]
        self._timeseries_mask = torch.Tensor(np.array(dataset["nan_mask"]))[
            : (n_patients or -1), -(n_samples or 0) :
        ]
        self._static = torch.Tensor(np.array(dataset["static"]))[: (n_patients or -1)]
        self._labels = torch.Tensor(np.array(dataset["labels"]))[
            : (n_patients or -1), -(n_samples or 0) :
        ]

        if clamp:
            self._timeseries = self._timeseries.clamp(min=0, max=1)
            self._labels = self._labels.clamp(min=0, max=1)

        self.timeseries_columns = [
            b.decode("utf-8") for b in np.array(dataset["columns/timeseries"])
        ]
        self.static_columns = [
            b.decode("utf-8") for b in np.array(dataset["columns/static"])
        ]
        self.label_columns = [
            b.decode("utf-8") for b in np.array(dataset["columns/labels"])
        ]

        dataset.close()

    def __len__(self) -> int:
        return self._timeseries.shape[0]

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self._timeseries[idx],
            self._static[idx],
            self._labels[idx],
            self._timeseries_mask[idx],
        )


class eICUImbalancedSampler(Sampler):
    """Samples elements randomly from a given list of indices for imbalanced dataset

    Modified version of the ImbalancedDatasetSampler from https://github.com/ufoym/imbalanced-dataset-sampler
    """

    def __init__(
        self,
        data_source: eICUDataset | Dataset,
        label_idx: int,
        num_samples: int | None = None,
    ) -> None:
        # if indices is not provided, all elements in the dataset will be considered
        self.indices = list(range(len(data_source)))

        # if num_samples is not provided, draw `len(indices)` samples in each iteration
        self.num_samples = len(self.indices) if num_samples is None else num_samples

        # Use last value of the sequence as indicator
        labels = [
            int(round(data_source[i][-1][-1, label_idx].item()))
            for i in range(len(data_source))
        ]

        # distribution of classes in the dataset
        df = pd.DataFrame()
        df["label"] = labels
        df.index = self.indices
        df = df.sort_index()

        label_to_count = df["label"].value_counts()

        weights = 1.0 / label_to_count[df["label"]]
        self.weights = torch.DoubleTensor(weights.tolist())

    def __iter__(self):
        return (
            self.indices[i]
            for i in torch.multinomial(self.weights, self.num_samples, replacement=True)
        )

    def __len__(self):
        return self.num_samples
