import numpy as np
from typing import cast
from pandas import DataFrame, Series


def minimum_valid(df: DataFrame, columns: list[str], valid_percent: float) -> bool:
    """Checks if all the given columns have at least the minimum number of valid data points relative to all values in that column"""

    for col_name in columns:
        col = df[col_name]

        cnt = len(col)
        valid_cnt = len(col.dropna())

        if valid_cnt == 0 or (valid_cnt / cnt) < valid_percent:
            return False

    return True


def minimum_freq(
    df: DataFrame, ts_column: str, columns: list[str], freq: float
) -> bool:
    """Checks if all the given columns of a timeseries dataset have valid observation with at least the given frequency"""

    raise NotImplementedError()


def minimum_time_missing(
    df: DataFrame, ts_column: str, columns: list[str], time_missing: int
) -> bool:
    """Checks if all the given columns of a timeseries have a valid observation at leaste every `time_missing` units of time

    NOTE: Ensure that `time_missing` is of the same unit as the values in `ts_column` and that the dataset is sorted by the timestamps
    """

    for col_name in columns:
        col = df[[ts_column, col_name]].dropna()
        timesteps = cast(Series, col[ts_column]).diff()

        max_diff = timesteps.max()

        if np.isnan(max_diff) or max_diff > time_missing:
            return False

    return True
