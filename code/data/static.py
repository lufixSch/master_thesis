from abc import ABC, abstractmethod
from typing import Any, Literal, Self, cast

from numpy import float64, int8
from numpy.typing import NDArray
import pandas as pd
from pandas import DataFrame, Series

from .tables import eICUTable


class StaticFeature(ABC):
    """Abstract feature class to make selection and encoding of static features extensible and modular"""

    dtype: str | type
    """DType to which the column should be casted"""

    @classmethod
    def subclasses(cls) -> list[type[Self]]:
        """List of subclasses of this class. Recursively includes subclasses of subclasses"""

        classes = []
        for cl in cls.__subclasses__():
            classes.append(cl)
            classes.extend(cl.subclasses())

        return classes

    @classmethod
    def get_column(
        cls, df: DataFrame, column: str, dedublicate: bool = False
    ) -> Series:
        """Returns column for the feature.

        If `dedublicate` is true only the first entry for each patient is chosen
        """

        feat: Series = cast(Series, df[column]).astype(cls.dtype)

        if not dedublicate:
            return feat

        return feat.groupby(level=0).first(skipna=False)

    @classmethod
    def get_cls(cls, class_name: str) -> type["StaticFeature"]:
        """Get specific StaticFeature from its type string"""

        for cl in StaticFeature.subclasses():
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
    def encode(self, df: DataFrame, column: str, dedublicate: bool = True) -> DataFrame:
        """Encodes the feature as an input to the neural Network

        If `dedublicate` is true only one column per patient will be returned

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

    def encode(self, df: DataFrame, column: str, dedublicate: bool = True) -> DataFrame:
        feat = self.get_column(df, column, dedublicate)

        # Reject outliers
        if self.outlier_rejection == "normal":
            feat[(feat > self.outlier_max) | (feat < self.outlier_min)] = self.normal
        else:
            feat[feat > self.outlier_max] = self.outlier_max
            feat[feat < self.outlier_min] = self.outlier_min

        feat[feat.isna()] = self.normal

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

    def encode(self, df: DataFrame, column: str, dedublicate: bool = True) -> DataFrame:
        feat = self.get_column(df, column, dedublicate).copy()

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
        multiple_per_patient: bool,
    ) -> None:
        assert method in ["one-hot", "label"], (
            "Encoding method must be one of 'one-hot' or 'label'"
        )

        self.categories = categories
        self.default = default
        self.method = method
        self.multiple_per_patient = multiple_per_patient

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
            "multiple_per_patient": False,
        }

    def encode(self, df: DataFrame, column: str, dedublicate: bool = True) -> DataFrame:
        feat = self.get_column(
            df, column, dedublicate=(not self.multiple_per_patient) and dedublicate
        )

        # Overwrite categories with categories from config, unknown categories will be NaN
        feat = feat.cat.set_categories(self.categories)

        # Replace unseen categories with default value
        if self.default != -1:
            feat[feat.isna()] = self.categories[self.default]

        if self.method == "one-hot":
            dummies = pd.get_dummies(feat, prefix=column, drop_first=False)

            if self.multiple_per_patient & dedublicate:
                dummies = dummies.groupby(level=0).any()

            return dummies.astype(int8)
        else:
            labels = cast(Series, feat.cat.codes)

            if self.multiple_per_patient & dedublicate:
                print(
                    "WARNING: Grouping categories is not supported for label encoding!"
                )

            return labels.rename(column).to_frame()


class GroupedCategoricalFeature(StaticFeature):
    """Categorical features with grouped mapping"""

    dtype = "category"

    def __init__(
        self,
        categories: list[str],
        mappings: dict[str, str],
        default: int,
        method: Literal["one-hot", "label"],
    ) -> None:
        assert method in ["one-hot", "label"], (
            "Encoding method must be one of 'one-hot' or 'label'"
        )

        self.categories = categories
        self.mappings = mappings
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
            "mappings": {},
            "default": 0,
            "method": "one-hot",
        }

    def map_category(self, category: str):
        """Map category according to config"""

        return self.mappings.get(category, category)

    def encode(self, df: DataFrame, column: str, dedublicate: bool = True) -> DataFrame:
        feat = self.get_column(df, column, dedublicate)
        feat = cast(Series, feat.apply(self.map_category).astype("category"))

        # Overwrite categories with categories from config, unknown categories will be NaN
        feat = feat.cat.set_categories(self.categories)

        # Replace unseen categories with default value
        if self.default is not None:
            feat[feat.isna()] = self.categories[self.default]

        if self.method == "one-hot":
            dummies = pd.get_dummies(feat, prefix=column, drop_first=False).astype(int8)
            return dummies
        else:
            labels = feat.cat.codes
            return labels.rename(column).to_frame()


class CategoricalPathFeature(StaticFeature):
    """Categorical path based features, which require preprocessing to clean up the path"""

    dtype = "category"

    def __init__(
        self,
        categories: list[str],
        default: int,
        method: Literal["one-hot", "label"],
        multiple_per_patient: bool,
        drop: int,
        keep: int,
    ) -> None:
        assert method in ["one-hot", "label"], (
            "Encoding method must be one of 'one-hot' or 'label'"
        )

        self.cat = CategoricalFeature(categories, default, method, multiple_per_patient)
        self.drop = drop
        self.keep = keep

    @classmethod
    def _map_path(cls, path: str, drop: int, keep: int):
        """Reformat path with the given options"""

        segments = path.split("/")
        return "/".join([s.strip() for s in segments[drop : drop + keep]])

    @classmethod
    def default_config(
        cls, df: DataFrame, column: str, kwargs: dict = {}
    ) -> dict[str, Any]:
        drop: int = kwargs["drop"]
        assert type(drop) is int, "`drop` must be of type `int`"

        keep: int = kwargs["keep"]
        assert type(keep) is int, "`keep` must be of type `int`"

        feat = cast(Series, df[column]).astype("category")
        feat = feat.apply(lambda c: cls._map_path(c, drop, keep)).astype("category")

        categories = feat.cat.categories.to_list()

        return {
            "categories": categories,
            "default": 0,
            "method": "one-hot",
            "multiple_per_patient": True,
            "drop": drop,
            "keep": keep,
        }

    def encode(self, df: DataFrame, column: str, dedublicate: bool = True) -> DataFrame:
        df[column] = df[column].apply(lambda c: self._map_path(c, self.drop, self.keep))

        return self.cat.encode(df, column, dedublicate)


def static_encoding_configs(
    table: eICUTable, features: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Compute the default config for a list of static features

    Args:
        table (eICUTable): The table containing all static data
        features (list[dict[str, Any]]): List containing the feature class name and the required kwargs for `default_config()`

    Returns:
        list[dict[str, Any]]: List of encoding parameters
    """

    df = table.load()

    return {
        name: {
            "class": feat["class"],
            "config": StaticFeature.get_cls(feat["class"]).default_config(
                df, name, feat
            ),
        }
        for name, feat in features.items()
    }


def static_join_tables(
    patients: list[int],
    tables: dict[str, eICUTable],
    features: dict[str, dict[str, dict[str, Any]]],
) -> DataFrame:
    """Join all selected static variables in one DataFrame"""

    columns: list[DataFrame] = []

    for table, tab_features in features.items():
        # Use query instead of df.loc[patients, :] to avoid KeyError if patient doesn't exist in table
        tab_df = tables[table].load().query("patientunitstayid in @patients")

        for column, config in tab_features.items():
            col = cast(Series, tab_df[column])

            for key, val in config.get("mappings", {}).items():
                col[col == key] = val

            col = col.to_frame().astype(config["dtype"])
            col.columns = [config["name"]]
            columns.append(col)

    df: DataFrame = columns[0]
    for sub_df in columns[1:]:
        df = df.join(sub_df, how="outer")

    return df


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
) -> tuple[NDArray, NDArray]:
    """Returns static variables as numpy array ready to use for model training"""

    df: DataFrame = static_encode(static, configurations)
    df = df.loc[patients]

    return df.to_numpy(), df.columns.to_numpy()
