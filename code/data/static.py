from abc import ABC, abstractmethod
from typing import Any, Literal, cast

import numpy as np
from numpy import float64, int8
from numpy.typing import NDArray
import pandas as pd
from pandas import DataFrame, Series
from tables import Unknown

from .tables import eICUTable


class StaticFeature(ABC):
    """Abstract feature class to make selection and encoding of static features extensible and modular"""

    dtype: str | type
    """DType to which the column should be casted"""

    @classmethod
    def subclass_names(cls) -> list[str]:
        """List of class names of all subclasses of the `StaticFeature` class"""

        return [cl.__name__ for cl in StaticFeature.__subclasses__()]

    @classmethod
    def get_cls(cls, class_name: str) -> type["StaticFeature"]:
        """Get specific StaticFeature from its type string"""

        for cl in StaticFeature.__subclasses__():
            if cl.__name__ != class_name:
                continue

            return cl

        raise ValueError(f"Invalid StaticFeature Class: {class_name}")

    @classmethod
    @abstractmethod
    def default_config(
        cls, df: DataFrame, column: str, kwargs: dict = {}
    ) -> dict[str, Any]:
        """Default encoding config

        Returns: A dictionary containing the default values for the arguments that are expected by the feature
        """

    @abstractmethod
    def encode(self, df: DataFrame, column: str) -> DataFrame:
        """Encodes the feature as an input to the neural Network

        NOTE: `df` must contain the required columns for this feature

        Returns:
            DataFrame: Only containing the encoded feature
        """


class NumericFeature(StaticFeature):
    """Feature that is a float or integer value

    NOTE: During encoding all features will be casted to float64
    """

    dtype = float64

    def __init__(
        self,
        min: float,
        max: float,
        normal: float,
        outlier_min: float,
        outlier_max: float,
        outlier_rejection: Literal["clip", "normal"],
    ) -> None:
        assert outlier_rejection in ["clip", "normal"], (
            "`outlier_rejection` must be one of 'clip' or 'normal'"
        )

        self.min = min
        self.max = max
        self.normal = normal
        self.outlier_min = outlier_min
        self.outlier_max = outlier_max
        self.outlier_rejection = outlier_rejection

    @classmethod
    def default_config(
        cls, df: DataFrame, column: str, kwargs: dict = {}
    ) -> dict[str, Any]:
        feat = cast(Series, df[column])

        return {
            "min": feat.quantile(0.05),
            "max": feat.quantile(0.95),
            "normal": feat.mean(),
            "outlier_min": feat.quantile(0.01),
            "outlier_max": feat.quantile(0.99),
            "outlier_rejection": "normal",
        }

    def encode(self, df: DataFrame, column: str) -> DataFrame:
        feat = cast(Series, df[column]).astype(float64)

        # Reject outliers
        if self.outlier_rejection == "normal":
            feat[(feat > self.outlier_max) | (feat < self.outlier_min)] = self.normal
        else:
            feat[feat > self.outlier_max] = self.outlier_max
            feat[feat < self.outlier_min] = self.outlier_min

        # Normalize values
        feat: Series = (feat - self.min) / (self.max - self.min)

        return feat.to_frame()


class NumericStringFeature(StaticFeature):
    """Feature that is a float or integer encoded string with some non numeric values which need to mapped to valid values

    NOTE: During encoding all features will be casted to float64
    """

    dtype = "object"

    def __init__(
        self,
        min: float,
        max: float,
        normal: float,
        outlier_min: float,
        outlier_max: float,
        outlier_rejection: Literal["clip", "normal"],
        mappings: dict[str, str],
    ) -> None:
        self.numeric = NumericFeature(
            min, max, normal, outlier_max, outlier_min, outlier_rejection
        )

        self.mappings = mappings

    @classmethod
    def default_config(
        cls, df: DataFrame, column: str, kwargs: dict = {}
    ) -> dict[str, Any]:
        mappings: dict[str, str] = kwargs["mappings"]
        assert type(mappings) is dict, "`mappings` must be of type `dict[str, str]`"

        feat: Series = cast(Series, df[column].copy())
        for key, val in mappings.items():
            feat[feat == key] = val

        feat = feat.astype(float64)

        conf = NumericFeature.default_config(feat.to_frame(), column, kwargs)
        conf["mappings"] = mappings

        return conf

    def encode(self, df: DataFrame, column: str) -> DataFrame:
        feat: Series = cast(Series, df[column].copy())
        for key, val in self.mappings.items():
            feat[feat == key] = val

        feat = feat.astype(float64)
        return self.numeric.encode(feat.to_frame(), column)


class CategoricalFeature(StaticFeature):
    """Categorical features"""

    dtype = "category"

    def __init__(
        self,
        categories: list[str],
        default: int,
        method: Literal["one-hot", "label"],
    ) -> None:
        assert method in ["one-hot", "label"], (
            "Encoding method must be one of 'one-hot' or 'label'"
        )

        self.categories = categories
        self.default = default
        self.method = method

    @classmethod
    def default_config(
        cls, df: DataFrame, column: str, kwargs: dict = {}
    ) -> dict[str, Any]:
        feat = cast(Series, df[column]).astype("category")
        categories = feat.cat.categories.to_list()

        return {
            "categories": categories,
            "default": 0,
            "method": "one-hot",
        }

    def encode(self, df: DataFrame, column: str) -> DataFrame:
        feat: Series = cast(Series, df[column]).astype("category")

        # Overwrite categories with categories from config, unknown categories will be NaN
        feat = feat.cat.set_categories(self.categories)

        # Replace unseen categories with default value
        feat[feat.isna()] = self.categories[self.default]

        if self.method == "one-hot":
            dummies = pd.get_dummies(feat, prefix=column, drop_first=False).astype(int8)
            return dummies
        else:
            labels = feat.cat.codes
            return labels.to_frame()


def static_encoding_configs(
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
        {
            "class": feat["class"],
            "config": StaticFeature.get_cls(feat["class"]).default_config(
                df, feat["column"], feat
            ),
        }
        for feat in features
    ]


def static_join_tables(
    patients: list[int],
    tables: dict[str, eICUTable],
    features: dict[str, list[dict[str, Any]]],
) -> DataFrame:
    """Join all selected static variables in one DataFrame"""

    columns: list[DataFrame] = []

    for table, tab_features in features.items():
        # Use query instead of df.loc[patients, :] to avoid KeyError if patient doesn't exist in table
        tab_df = tables[table].load().query("patientunitstayid in @patients")

        for feat in tab_features:
            cls = StaticFeature.get_cls(feat["class"])

            col = cast(Series, tab_df[feat["column"]]).to_frame().astype(cls.dtype)
            col.columns = [feat["name"]]

            columns.append(col)

    return pd.concat(columns, axis=1)


def static_encode(
    static: eICUTable, configurations: dict[str, dict[str, Any]]
) -> DataFrame:
    """Encode all selected static variables with the given config"""

    df = static.load()

    columns = []
    for name, conf in configurations.items():
        class_name = conf["class"]
        cls = StaticFeature.get_cls(class_name)(**conf["config"])

        columns.append(cls.encode(df, name))

    return pd.concat(columns, axis=1)


def static_dataset(
    patients: list[int], static: eICUTable, configurations: dict[str, dict[str, Any]]
) -> NDArray:
    """Returns static variables as numpy array ready to use for model training"""

    df = static_encode(static, configurations)
    df = df.loc[patients]

    return df.to_numpy()
