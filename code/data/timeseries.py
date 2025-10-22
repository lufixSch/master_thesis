from dataclasses import dataclass
from typing import cast
import numpy as np
from numpy import float64
from numpy.typing import NDArray
import pandas as pd
from pandas import DataFrame, Timedelta
import parmap

from .tables import eICUTimeseriesTable


def _resample_timeseries_patient(
    patient: int,
    vars: list[str],
    normal_values: list[float],
    df: DataFrame,
    sampling_freq: str,
    fill_limit: int,
) -> DataFrame:
    """Resample periodic or aperiodic data to periodic signal with the given resolution for one patient"""

    try:
        # Round index to next step of the sampling frequency to ensure consistent timesteps between patients
        df.index = df.index.ceil(freq=sampling_freq)
        df = cast(DataFrame, df.resample(sampling_freq).mean())

        # Calculate cummulating mean to fill NaN values
        df_mean = df.expanding().mean()

        # Replace NaNs with forward fill and mean
        df = df.ffill(limit=fill_limit)

        # Replace NaNs before the first valid measurement with normal values
        for i, var in enumerate(vars):
            first_valid_idx = df[var].first_valid_index()

            if first_valid_idx is None:
                df[var] = normal_values[i]
            else:
                df.loc[df.index < first_valid_idx, var] = normal_values[i]

        # Replace remaining NaNs with expanding mean
        df[df.isna()] = df_mean

        df = df.reset_index()
        df["patientunitstayid"] = [patient] * len(df)
        df = df.set_index(["patientunitstayid", "time"])

        return df
    except Exception as err:
        print(f"Resampling failed on Patient {patient}")
        print(err)
        raise err


@dataclass
class TableInfo:
    vars: list[str]
    normal_values: dict[str, float]
    outliers: dict[str, tuple[float, float]]
    """Min and max values for outliers"""
    table: eICUTimeseriesTable
    fill_limit: int


def _resample_timeseries_tables_patient(
    patient: int,
    tables: list[TableInfo],
    continous_vars: list[str],
    sampling_freq: str,
):
    """Join multiple timeseries tables and resample to a periodic signal with the given resolution for one patient"""

    try:
        dataframes = []
        vars = []
        normal_values = {}
        outliers = {}

        for info in tables:
            dataframes.append(
                info.table.where(f"patientunitstayid={patient}")[info.vars]
                .astype(float64)
                .droplevel("patientunitstayid")
            )

            vars.extend(info.vars)
            normal_values.update(info.normal_values)
            outliers.update(info.outliers)

        df: DataFrame = dataframes[0]
        for sub_df in dataframes[1:]:
            df = df.join(sub_df, how="outer")
    except Exception as err:
        print(f"Joining tables failed on Patient {patient}")
        print(err)
        raise err

    try:
        # Select start and end point based on continous variables
        ts = df[continous_vars].dropna().index.get_level_values("time")
        end = cast(Timedelta, ts.max())
        start = cast(Timedelta, ts.min())

        # Drop outlier measurements
        for var in vars:
            min, max = outliers[var]

            df.loc[:, var] = df[var].clip(lower=min, upper=max)
            # df.loc[(df[var] < min) | (df[var] > max), var] = pd.NA

        # Round index to next step of the sampling frequency to ensure consistent timesteps between patients
        df.index = df.index.ceil(freq=sampling_freq)
        df = cast(DataFrame, df.resample(sampling_freq).mean())

        # Calculate cummulating mean to fill NaN values
        df_mean = df.expanding().mean()

        # Replace NaNs with forward fill and mean
        for info in tables:
            df[info.vars] = df[info.vars].ffill(limit=info.fill_limit)

        for var in vars:
            first_valid_idx = df[var].first_valid_index()

            # Replace NaNs before the first valid measurement with normal values
            if first_valid_idx is None:
                df[var] = normal_values[var]
            else:
                df.loc[df.index < first_valid_idx, var] = normal_values[var]

            # Replace remaining NaNs with expanding mean
            df.loc[df[var].isna(), var] = df_mean.loc[df[var].isna(), var]

        # TODO: Cleanup
        # Replace remaining NaNs with expanding mean
        # df[df.isna()] = df_mean

        df = df.reset_index()
        df["patientunitstayid"] = [patient] * len(df)
        df = df.set_index(["patientunitstayid", "time"])

        # Limit timeseries based on start and end
        ts = df.index.get_level_values("time")
        df: DataFrame = cast(DataFrame, df[(ts >= start) & (ts <= end)])

        return df
    except Exception as err:
        print(f"Resampling failed on Patient {patient}")
        print(err)
        raise err


def resample_timeseries_tables(
    patients: list[int],
    tables: list[TableInfo],
    continous_vars: list[str],
    sampling_freq: str,
    n_cpu: int = 1,
) -> DataFrame:
    """Join multiple timeseries tables and resample to a periodic signal with the given resolution"""

    subsets = parmap.map(
        _resample_timeseries_tables_patient,
        patients,
        tables,
        continous_vars,
        sampling_freq,
        pm_processes=n_cpu,
    )

    return pd.concat(subsets)


def timeseries_encode_patient(
    patient: int,
    timegrid: eICUTimeseriesTable,
    encoding: dict[str, dict[str, dict[str, float]]],
    sampling_freq: str,
    duration_min: int,
) -> DataFrame:
    """Return last n minutes of the timegrid from a single patient with normalized data and rejected outliers"""

    try:
        df = timegrid.where(f"patientunitstayid={patient}").droplevel(
            "patientunitstayid"
        )
        df = df.resample(sampling_freq).mean()

        # Flatten dictionary with normalization and outlier information
        # Nested structure was chosen for better readability
        encoding_flat = {}
        for vals in encoding.values():
            encoding_flat.update(vals)

        # Extract the last `duration_min` minutes of the stay
        ts = df.index.get_level_values("time")
        end = cast(Timedelta, ts.max())
        start = end - Timedelta(minutes=duration_min)

        df: DataFrame = cast(DataFrame, df[ts > start])

        # Scale values
        min = np.array([encoding_flat[var]["min"] for var in df.columns])
        max = np.array([encoding_flat[var]["max"] for var in df.columns])

        df = (df - min) / (max - min)

        return df
    except Exception as err:
        print(f"Encoding failed on Patient {patient}")
        print(err)
        raise err


def timeseries_dataset(
    patients: list[int],
    timegrid: eICUTimeseriesTable,
    encoding: dict[str, dict[str, dict[str, float]]],
    sampling_freq: str,
    duration_min: int,
    n_cpu: int = 1,
) -> NDArray:
    """Returns timeseries variables as numpy matrix ready to use for model training"""

    subsets = parmap.map(
        timeseries_encode_patient,
        patients,
        timegrid,
        encoding,
        sampling_freq,
        duration_min,
        pm_processes=n_cpu,
    )

    return np.array([df.to_numpy() for df in subsets])
