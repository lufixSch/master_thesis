from typing import Any, TypedDict, cast

import numpy as np
import pandas as pd
from pandas import DataFrame, Series, Timedelta
from pandas.api import indexers
from .hybrid import HybridFeature


class ApacheThresholds(TypedDict):
    highs: list[tuple[float, int]]
    lows: list[tuple[float, int]]


class DynamicApacheScore(HybridFeature):
    """Dynamic calculation of the APACHE II score based on patient vital data

    Exact participation of different vital data is specified in the config
    """

    def __init__(
        self,
        ts_thresholds: dict[str, ApacheThresholds],
        st_thresholds: dict[str, ApacheThresholds],
        max_fill: list[int],
    ) -> None:
        """
        Args:
            ts_thresholds (dict[str, ApacheThresholds]): Name of the timeseries collumns mapped to its thresholds
                and the values which are added to the score (collumns must be included in the `ts` data frame)
            st_thresholds (dict[str, ApacheThresholds]): Name of the static collumns mapped to its thresholds
                and the values which are added to the score (collumns must be included in the `st` data frame)
            max_fill (list[int]): List of window sizes from which the maximum score will be chosen to create additional rows
        """

        self.ts_thresholds = ts_thresholds
        self.st_thresholds = st_thresholds
        self.max_fill = max_fill

    @classmethod
    def default_config(
        cls, st: DataFrame, column: str, kwargs: dict = {}
    ) -> dict[str, Any]:
        return {
            "ts_thresholds": {
                "temperature": ApacheThresholds(
                    highs=[(41, 4), (39, 3), (38.5, 1)],
                    lows=[(36, 1), (34, 2), (32, 3), (30, 4)],
                ),
                "systemicmean": ApacheThresholds(
                    highs=[(160, 4), (130, 3), (110, 2)],
                    lows=[(70, 2), (50, 4)],
                ),
                "heartrate": ApacheThresholds(
                    highs=[(180, 4), (140, 3), (110, 2)],
                    lows=[(70, 2), (55, 3), (40, 4)],
                ),
                "respiration": ApacheThresholds(
                    highs=[(50, 4), (35, 3), (25, 1)],
                    lows=[(12, 1), (10, 3), (6, 4)],
                ),
                "sodium": ApacheThresholds(
                    highs=[(180, 4), (160, 3), (155, 2), (150, 1)],
                    lows=[(130, 2), (120, 3), (111, 4)],
                ),
                "potassium": ApacheThresholds(
                    highs=[(7, 4), (6, 3), (5.5, 1)],
                    lows=[(3.5, 1), (3, 2), (2.5, 4)],
                ),
                "creatinine": ApacheThresholds(
                    highs=[(3.5, 4), (2, 3), (1.5, 2)],
                    lows=[(0.6, 2)],
                ),
                "HCO3": ApacheThresholds(
                    highs=[(52, 4), (41, 3), (32, 1)], lows=[(22, 2), (18, 3), (15, 4)]
                ),
            },
            "st_thresholds": {},
            "max_fill": [6, 12, 24],
        }

    def encode(self, df: DataFrame, column: str, freq: str) -> DataFrame:
        series = df[column].resample(freq).last()

        subsets = [series]
        for steps in self.max_fill:
            col_name = f"{column}_{steps}"

            indexer = indexers.FixedForwardWindowIndexer(window_size=steps)
            max_values = cast(
                Series, series.rolling(window=indexer, min_periods=1).max()
            )
            subsets.append(max_values.rename(col_name))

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
        ts.index = ts.index.droplevel(level="patientunitstayid")

        # Create empty DataFrame with time index
        time_index = pd.timedelta_range(start=start, end=end, freq=resolution)
        timegrid = pd.DataFrame(index=time_index)

        # Initialize empty column
        timegrid[column] = 0.0

        # Process timeseries thresholds
        for col_name, thresholds in self.ts_thresholds.items():
            if col_name not in ts.columns:
                print(
                    f"WARNING: Column '{col_name}' for apache score calculation not found!"
                )
                continue

            values = ts[col_name]

            # Update score based on value range
            # High thresholds: from highest to lowest
            prev_threshold = None
            for threshold, points in sorted(thresholds["highs"], reverse=True):
                if prev_threshold:
                    mask = (values > threshold) & (values <= prev_threshold)
                else:
                    mask = values > threshold

                timegrid.loc[mask, column] += points

                prev_threshold = threshold

            # Low thresholds: from lowest to highest
            prev_threshold = None
            for threshold, points in sorted(thresholds["lows"]):
                if prev_threshold:
                    mask = (values < threshold) & (values >= prev_threshold)
                else:
                    mask = values < threshold

                timegrid.loc[mask, column] += points

                prev_threshold = threshold

        # Process static thresholds
        for col_name, thresholds in self.st_thresholds.items():
            if col_name not in st.columns:
                print(
                    f"WARNING: Column '{col_name}' for apache score calculation not found!"
                )
                continue

            # Get the static value, ensure only one entry exists
            value = st[col_name].groupby(level=0).first(skipna=False).iloc[0]

            # Update score based on value range
            # High thresholds: from highest to lowest
            prev_threshold = None
            for threshold, points in sorted(thresholds["highs"], reverse=True):
                if prev_threshold:
                    if value > threshold and value <= prev_threshold:
                        timegrid[column] += points
                else:
                    if value > threshold:
                        timegrid[column] += points

                prev_threshold = threshold

            # Low thresholds: from lowest to highest
            prev_threshold = None
            for threshold, points in sorted(thresholds["lows"]):
                if prev_threshold:
                    if value < threshold and value >= prev_threshold:
                        timegrid[column] += points
                else:
                    if value < threshold:
                        timegrid[column] += points

                prev_threshold = threshold

        return timegrid
