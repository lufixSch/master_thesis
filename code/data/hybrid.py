"""Logic for selecting and processing hybrid features

Hybrid features are features, that are not part of the standard timeseries eICU tables (vitalPeriodic, vitalAperiodic...)
but can/should still be transformed into a timeseries signal
"""

from abc import ABC, abstractmethod
from typing import Any, Literal

import pandas as pd
from pandas import DataFrame, Timedelta

from .tables import eICUTable
from .static import CategoricalFeature


class HybridFeature(ABC):
    """Abstract feature class to make selection and encoding of hybrid features extensible and modular"""

    @classmethod
    def subclass_names(cls) -> list[str]:
        """List of class names of all subclasses of the `HybridFeature` class"""

        return [cl.__name__ for cl in HybridFeature.__subclasses__()]

    @classmethod
    def get_cls(cls, class_name: str) -> type["HybridFeature"]:
        """Get specific StaticFeature from its type string"""

        for cl in HybridFeature.__subclasses__():
            if cl.__name__ != class_name:
                continue

            return cl

        raise ValueError(f"Invalid HybridFeature Class: {class_name}")

    @classmethod
    @abstractmethod
    def default_config(cls, df: DataFrame, **kwargs) -> dict[str, Any]:
        """Default encoding config

        Returns: A dictionary containing the default values for the arguments that are expected by the
        """

    @abstractmethod
    def encode(self, df: DataFrame) -> DataFrame:
        """Encodes the feature as an input to the neural Network

        NOTE: `df` must contain the required columns for this feature

        Returns:
            DataFrame: Only containing the encoded feature
        """

    @abstractmethod
    def timegrid(
        self, df: DataFrame, start: Timedelta, end: Timedelta, resolution: str
    ) -> DataFrame:
        """Build timegrid from original data

        NOTE: `df` must contain the required columns for this feature for only ONE patient

        Args:
            df (DataFrame): Data frame containing the required columns for this feature for only ONE patient
            start (Timedelta): The starting point of the timegrid
            end (Timedelta): The end point of the timegrid
            resolution (str): Timegrid resolution as string ('5min', '1h', ...)

        Returns:
            DataFrame: Timegrid only containing the feature with timesteps as index
        """


class DischargeFeature(HybridFeature):
    """Feature representing the discharge status"""

    def __init__(
        self,
        column: str,
        categories: list[str],
        default: int,
        method: Literal["one-hot", "label"],
    ) -> None:
        self.cat = CategoricalFeature(column, categories, default, method)

    @classmethod
    def default_config(cls, df: DataFrame, **kwargs) -> dict[str, Any]:
        return CategoricalFeature.default_config(df, **kwargs)

    def encode(self, df: DataFrame) -> DataFrame:
        return self.cat.encode(df)

    def timegrid(
        self, df: DataFrame, start: Timedelta, end: Timedelta, resolution: str
    ) -> DataFrame:
        # Create empty DataFrame with time index
        time_index = pd.timedelta_range(start=start, end=end, freq=resolution)
        timegrid = pd.DataFrame(index=time_index)

        # Set last value to the discharge value
        if not df.empty:
            timegrid.iloc[-1] = df.iloc[0][self.cat.column]

        return timegrid


def hybrid_encoding_values_bulk(
    table: eICUTable, features: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Compute the default config for a list of static features

    Args:
        table (eICUTable): The table which contains all features
        features (list[dict[str, Any]]): List containing the feature class name and the required kwargs for `default_config()`

    Returns:
        list[dict[str, Any]]: List of encoding parameters
    """

    df = table.load()

    return [
        HybridFeature.get_cls(feat["class"]).default_config(df, **feat)
        for feat in features
    ]
