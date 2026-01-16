"""Logic for selecting and processing hybrid features

Hybrid features are features, that are not part of the standard timeseries eICU tables (vitalPeriodic, vitalAperiodic...)
but can/should still be transformed into a timeseries signal
"""

from abc import ABC, abstractmethod
from typing import Any, Literal, Self, cast

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from pandas import DataFrame, Series, Timedelta
import parmap

from .tables import eICUTable, eICUTimeseriesTable
from .static import CategoricalFeature, GroupedCategoricalFeature


class HybridFeature(ABC):
    """Abstract feature class to make selection and encoding of hybrid features extensible and modular"""

    @classmethod
    def subclasses(cls) -> list[type[Self]]:
        """List of subclasses of this class. Recursively includes subclasses of subclasses"""

        classes = []
        for cl in cls.__subclasses__():
            classes.append(cl)
            classes.extend(cl.subclasses())

        return classes

    @classmethod
    def get_cls(cls, class_name: str) -> type["HybridFeature"]:
        """Get specific StaticFeature from its type string"""

        for cl in HybridFeature.subclasses():
            if cl.__name__ != class_name:
                continue

            return cl

        raise ValueError(f"Invalid HybridFeature Class: {class_name}")

    @classmethod
    @abstractmethod
    def default_config(
        cls, st: DataFrame, column: str, kwargs: dict = {}
    ) -> dict[str, Any]:
        """Default encoding config

        Returns: A dictionary containing the default values for the arguments that are expected by the
        """

    @abstractmethod
    def encode(self, df: DataFrame, column: str, freq: str) -> DataFrame:
        """Encodes the feature as an input to the neural Network and resamples the timeseries to the given frequency

        NOTE: `df` must contain the required columns for this feature

        Returns:
            DataFrame: Only containing the encoded feature
        """

    @abstractmethod
    def timegrid(
        self,
        ts: DataFrame,
        st: DataFrame,
        column: str,
        start: Timedelta,
        end: Timedelta,
        resolution: str,
    ) -> DataFrame:
        """Build timegrid from original data

        NOTE: `df` must contain the required columns for this feature for only ONE patient

        Args:
            df (DataFrame): Data frame containing the required columns for this feature for only ONE patient
            ts (DataFrame): Timeseries features for only ONE patient
            st (DataFrame): Static features for only ONE patient
            column (str): Name of the column which contains the initial data
            start (Timedelta): The starting point of the timegrid
            end (Timedelta): The end point of the timegrid
            resolution (str): Timegrid resolution as string ('5min', '1h', ...)

        Returns:
            DataFrame: Timegrid only containing the feature with timesteps as index
        """


class HybridCategoricalFeature(HybridFeature):
    """Categorical feature extended over Time"""

    def __init__(
        self,
        categories: list[str],
        default: int,
        method: Literal["one-hot", "label"],
        multiple_per_patient: bool,
        back_fill: list[int],
    ) -> None:
        self.cat = CategoricalFeature(categories, default, method, multiple_per_patient)
        self.back_fill = back_fill

    @classmethod
    def default_config(
        cls, st: DataFrame, column: str, kwargs: dict = {}
    ) -> dict[str, Any]:
        conf = CategoricalFeature.default_config(st, column, kwargs)
        conf["back_fill"] = [6, 12, 24]

        return conf

    def encode(self, df: DataFrame, column: str, freq: str) -> DataFrame:
        df = df.resample(freq).last()

        subsets = [self.cat.encode(df, column)]
        for steps in self.back_fill:
            col = f"{column}_{steps}"
            df[col] = df[column].bfill(limit=steps)

            subsets.append(self.cat.encode(df, col, dedublicate=False))

        return pd.concat(subsets, axis=1)

    def timegrid(
        self,
        ts: DataFrame,
        st: DataFrame,
        column: str,
        start: Timedelta,
        end: Timedelta,
        resolution: str,
    ) -> DataFrame:
        # Create empty DataFrame with time index
        time_index = pd.timedelta_range(start=start, end=end, freq=resolution)
        timegrid = pd.DataFrame(index=time_index)

        # Initialize empty column
        timegrid[column] = pd.NA
        timegrid[column] = timegrid[column].astype("category")
        timegrid[column] = timegrid[column].cat.set_categories(self.cat.categories)

        # Set last value to the discharge value
        if not st.empty:
            timegrid.iloc[-1] = st.iloc[0][column]

        return timegrid


class HybridGroupedCategoricalFeature(HybridFeature):
    """Categorical feature with grouped mapping"""

    def __init__(
        self,
        categories: list[str],
        mappings: dict[str, str],
        default: int,
        method: Literal["one-hot", "label"],
        back_fill: list[int],
    ) -> None:
        self.cat = GroupedCategoricalFeature(categories, mappings, default, method)
        self.back_fill = back_fill

    @classmethod
    def default_config(
        cls, st: DataFrame, column: str, kwargs: dict = {}
    ) -> dict[str, Any]:
        conf = GroupedCategoricalFeature.default_config(st, column, kwargs)
        conf["back_fill"] = [6, 12, 24]

        return conf

    def encode(self, df: DataFrame, column: str, freq: str) -> DataFrame:
        df = df[column].resample(freq).last().to_frame()

        subsets = [self.cat.encode(df, column)]
        for steps in self.back_fill:
            col = f"{column}_{steps}"
            df[col] = df[column].bfill(limit=steps)

            subsets.append(self.cat.encode(df, col, dedublicate=False))

        return pd.concat(subsets, axis=1)

    def timegrid(
        self,
        ts: DataFrame,
        st: DataFrame,
        column: str,
        start: Timedelta,
        end: Timedelta,
        resolution: str,
    ) -> DataFrame:
        feat = cast(
            Series, st[column].apply(self.cat.map_category).astype(self.cat.dtype)
        )

        # Create empty DataFrame with time index
        time_index = pd.timedelta_range(start=start, end=end, freq=resolution)
        timegrid = pd.DataFrame(index=time_index)

        # Initialize empty column
        timegrid[column] = pd.NA
        timegrid[column] = timegrid[column].astype("category")
        timegrid[column] = timegrid[column].cat.set_categories(self.cat.categories)

        # Set last value to the discharge value
        if not st.empty:
            timegrid.iloc[-1] = feat.iloc[-1]

        return timegrid


class RiskScoreFeature(HybridFeature):
    """Interpolate risk score based on Apache mortality prediction and discharge score

    NOTE: Requires a discharge column to be part of the dataframe
    """

    def __init__(
        self,
        k: float,
        discharge_column: str,
        discharge_categories: list[str],
        discharge_mappings: dict[str, str],
        discharge_default: int,
        mortality_column: str,
    ) -> None:
        self.cat = GroupedCategoricalFeature(
            discharge_categories, discharge_mappings, discharge_default, "label"
        )

        self.discharge_column = discharge_column
        self.mortality_column = mortality_column
        self.k = k

    @classmethod
    def default_config(
        cls, st: DataFrame, column: str, kwargs: dict = {}
    ) -> dict[str, Any]:
        discharge_column: str = kwargs["discharge_column"]
        assert type(discharge_column) is str, "`discharge_column` must be of type `str`"

        mortality_column: str = kwargs["mortality_column"]
        assert type(discharge_column) is str, "`mortality_column` must be of type `str`"

        feat = cast(Series, st[discharge_column]).astype("category")
        categories = feat.cat.categories.to_list()

        return {
            "k": 0.5,
            "discharge_column": discharge_column,
            "discharge_categories": categories,
            "discharge_mappings": {},
            "discharge_default": 0,
            "mortality_column": mortality_column,
        }

    def encode(self, df: DataFrame, column: str, freq: str) -> DataFrame:
        return df[column].resample(freq).last()

    def timegrid(
        self,
        ts: DataFrame,
        st: DataFrame,
        column: str,
        start: Timedelta,
        end: Timedelta,
        resolution: str,
    ) -> DataFrame:
        # WARNING: This might result in inconsistent behaviour as it is not specified, from which Apache Score version the prediction is chosen
        mortality = (
            st[self.mortality_column].groupby(level=0).first(skipna=False).to_numpy()
        )
        discharge = self.cat.encode(st, self.discharge_column)[
            self.discharge_column
        ].to_numpy()

        R0 = 0.0 if np.isnan(mortality) else mortality
        RT = discharge / len(self.cat.categories)

        # Create empty DataFrame with time index
        time_index = pd.timedelta_range(start=start, end=end, freq=resolution)
        timegrid = pd.DataFrame(index=time_index)

        t = time_index.total_seconds().to_numpy() / 60 / 60
        T0 = cast(float, t.min())
        T = cast(float, t.max())

        timegrid[column] = R0 + (RT - R0) / (
            1 + np.exp(-self.k * (t - T0 - (T - T0) / 2))
        )

        assert not timegrid[column].isna().any(), (
            f"Contained NaN with: R0: {R0}, RT: {RT}, start: {start}, end: {end}, resolution: {resolution}, T0: {T0}, t: {T}, mortality: {mortality}, discharge: {discharge}"
        )

        return timegrid


def hybrid_encoding_configs(
    timeseries: eICUTimeseriesTable,
    static: eICUTable,
    features: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute the default config for a list of static features

    Args:
        timeseries (eICUTimeseriesTable): The table that contains all timeseries variables
        static (eICUTable): The table that contains all static variables
        features (dict[str, dict[str, Any]]): Dictionary mapping each feature name to a feature class name and the required kwargs for `default_config()`

    Returns:
        dict[dict, dict[str, Any]]: Dictionary of encoding parameters
    """

    # ts = timeseries.load()  # WARNING: Could lead to memory overflow
    st = static.load()

    return {
        name: {
            "class": feat["class"],
            "config": HybridFeature.get_cls(feat["class"]).default_config(
                st, name, feat
            ),
        }
        for name, feat in features.items()
    }


def risk_score(
    patient: int,
    dischargeTable: eICUTable,
    apacheTable: eICUTable,
    start: Timedelta,
    end: Timedelta,
    resolution: str,
    k: float,
    apache_version: str,
    mortality_column: str,
    discharge_column: str,
    discharge_feature: HybridGroupedCategoricalFeature,
) -> DataFrame:
    """Creates a risk score function based on the apache predicted mortality and the discharge classes"""

    df_apache = apacheTable.where(f"patientunitstayid={patient}")
    df_apache = df_apache[df_apache["apacheVersion"] == apache_version]

    mortality = cast(Series, df_apache[mortality_column])

    df_discharge = dischargeTable.where(f"patientunitstayid={patient}")
    discharge = discharge_feature.cat.encode(df_discharge, discharge_column)[
        discharge_column
    ].iloc[0]

    R0 = mortality
    RT = discharge / len(discharge_feature.cat.categories)

    # Create empty DataFrame with time index
    time_index = pd.timedelta_range(start=start, end=end, freq=resolution)
    timegrid = pd.DataFrame(index=time_index)

    t = time_index.total_seconds() / 60
    T0 = cast(float, time_index.min())
    T = cast(float, time_index.max())

    timegrid["risk"] = R0 + (RT - R0) / (1 + np.exp(-k * (t - T0 - (T - T0) / 2)))

    return timegrid


def _hybrid_create_timegrid_patient(
    patient: int,
    timegrid: eICUTimeseriesTable,
    static: eICUTable,
    features: dict[str, dict[str, Any]],
    sampling_freq: str,
) -> DataFrame:
    """Extend all selected hybrid variables to timegrid and join in one DataFrame for one patient"""

    columns: list[DataFrame] = []

    ts_df = timegrid.where(f"patientunitstayid={patient}")
    st_df = static.where(f"patientunitstayid={patient}")

    times = ts_df.index.get_level_values("time")
    start = cast(Timedelta, times.min())
    end = cast(Timedelta, times.max())

    for name, feat in features.items():
        cls = HybridFeature.get_cls(feat["class"])(**feat["config"])

        col = cls.timegrid(ts_df, st_df, name, start, end, sampling_freq)

        columns.append(col)

    df = pd.concat(columns, axis=1)
    df.index.names = ["time"]
    df = df.reset_index()
    df["patientunitstayid"] = [patient] * len(df)
    df = df.set_index(["patientunitstayid", "time"])

    return df


def hybrid_create_timegrid(
    patients: list[int],
    timegrid: eICUTimeseriesTable,
    static: eICUTable,
    features: dict[str, dict[str, Any]],
    sampling_freq: str,
    n_cpu: int = 1,
) -> DataFrame:
    """Extend all selected hybrid variables to timegrid and join in one DataFrame"""

    subsets = parmap.map(
        _hybrid_create_timegrid_patient,
        patients,
        timegrid,
        static,
        features,
        sampling_freq,
        pm_processes=n_cpu,
    )

    return pd.concat(subsets)


def hybrid_encode_patient(
    patient: int,
    hybrid: eICUTimeseriesTable,
    configurations: dict[str, dict[str, Any]],
    sampling_freq: str,
    duration_min: int,
):
    """Return last n minutes of the timegrid from a single patient with encoded features"""

    try:
        df = hybrid.where(f"patientunitstayid={patient}").droplevel("patientunitstayid")

        # Extract the last `duration_min` minutes of the stay
        ts = df.index.get_level_values("time")
        end = cast(Timedelta, ts.max())
        start = end - Timedelta(minutes=duration_min)

        df = cast(DataFrame, df[ts > start])

        columns = []
        for name, conf in configurations.items():
            class_name = conf["class"]
            cls = HybridFeature.get_cls(class_name)(**conf["config"])

            columns.append(cls.encode(df, name, sampling_freq))

        return pd.concat(columns, axis=1)
    except Exception as err:
        print(f"Encoding failed on Patient {patient}")
        print(err)
        raise err


def hybrid_dataset(
    patients: list[int],
    hybrid: eICUTimeseriesTable,
    configurations: dict[str, dict[str, Any]],
    sampling_freq: str,
    duration_min: int,
    n_cpu: int = 1,
) -> tuple[NDArray, NDArray]:
    """Returns timeseries variables as numpy matrix ready to use for model training"""

    subsets: list[DataFrame] = parmap.map(
        hybrid_encode_patient,
        patients,
        hybrid,
        configurations,
        sampling_freq,
        duration_min,
        pm_processes=n_cpu,
    )

    return np.array([df.to_numpy() for df in subsets]), subsets[0].columns.to_numpy()
