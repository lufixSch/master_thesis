from dataclasses import dataclass
from typing import cast
from numpy import float64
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
    normal_values: list[float]
    table: eICUTimeseriesTable
    fill_limit: int


def _resample_timeseries_tables_patient(
    patient: int,
    tables: list[TableInfo],
    sampling_freq: str,
):
    """Join multiple timeseries tables and resample to a periodic signal with the given resolution for one patient"""

    try:
        dataframes = []
        vars = []
        normal_values = []

        for info in tables:
            dataframes.append(
                info.table.where(f"patientunitstayid={patient}")[info.vars]
                .astype(float64)
                .droplevel("patientunitstayid")
            )

            vars.extend(info.vars)
            normal_values.extend(info.normal_values)

        joint_df: DataFrame = dataframes[0]
        for df in dataframes[1:]:
            joint_df = joint_df.join(df)
    except Exception as err:
        print(f"Joining tables failed on Patient {patient}")
        print(err)
        raise err

    try:
        df = joint_df

        # Round index to next step of the sampling frequency to ensure consistent timesteps between patients
        df.index = df.index.ceil(freq=sampling_freq)
        df = cast(DataFrame, df.resample(sampling_freq).mean())

        # Calculate cummulating mean to fill NaN values
        df_mean = df.expanding().mean()

        # Replace NaNs with forward fill and mean
        for info in tables:
            df[info.vars] = df[info.vars].ffill(limit=info.fill_limit)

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


def resample_timeseries_tables(
    patients: list[int],
    tables: list[TableInfo],
    sampling_freq: str,
    n_cpu: int = 1,
) -> DataFrame:
    """Join multiple timeseries tables and resample to a periodic signal with the given resolution"""

    subsets = parmap.map(
        _resample_timeseries_tables_patient,
        patients,
        tables,
        sampling_freq,
        pm_processes=n_cpu,
    )

    return pd.concat(subsets)
