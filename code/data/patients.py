from dataclasses import dataclass
import typing
import numpy as np
from pandas import Series, Timedelta, isnull
import parmap

from .filters import minimum_valid, minimum_time_missing
from .tables import eICUTable, eICUTimeseriesTable


def get_all_patients(patient_table: eICUTable) -> list[int]:
    """Returns a list of all patient IDs in the Dataset"""

    return list(patient_table.load()["patientunitstayid"].unique())


def get_all_patients_with_vital(
    vital_periodic_table: eICUTimeseriesTable,
    vital_aperiodic_table: eICUTimeseriesTable,
    min_days: int,
    max_days: int,
    continous_vars: list[str],
    max_disconnect_mins: int,
    n_cpu: int = 1,
) -> list[int]:
    """Returns a list of all patient IDs with vital measurements in the given range"""

    patients_periodic = set(
        vital_periodic_table.load(["patientunitstayid"])
        .index.get_level_values("patientunitstayid")
        .unique()
    )
    patients_aperiodic = set(
        vital_aperiodic_table.load(["patientunitstayid"])
        .index.get_level_values("patientunitstayid")
        .unique()
    )

    patients = patients_periodic and patients_aperiodic

    return filter_patients_by_vital(
        list(patients),
        vital_periodic_table,
        min_days,
        max_days,
        continous_vars,
        max_disconnect_mins,
        n_cpu,
    )


def _filter_patient_by_vital(
    patient: int,
    vital_periodic_table: eICUTimeseriesTable,
    min_days: int,
    max_days: int,
    continous_vars: list[str],
    max_disconnect_mins: int,
) -> bool:
    """Decides if a given patient should be kept or not based on the time they stayed in the eICU and if the selected variables are continous over this period"""

    try:
        vp_df = vital_periodic_table.where(f"patientunitstayid={patient}")

        for var in continous_vars:
            var_col = vp_df[var].dropna()

            min_ts = typing.cast(
                Timedelta, var_col.index.get_level_values("time").min()
            )
            max_ts = typing.cast(
                Timedelta, var_col.index.get_level_values("time").max()
            )
            stay_min = max_ts - min_ts

            if (
                isnull(stay_min)
                or stay_min.total_seconds() < min_days * 24 * 60 * 60
                or stay_min.total_seconds() > max_days * 24 * 60 * 60
            ):
                return False

            observation_diff = typing.cast(
                Series, var_col.index.get_level_values("time")
            ).diff()

            if observation_diff.max().total_seconds() > max_disconnect_mins * 60:
                return False

        return True
    except Exception as err:
        print(f"Filtering failed on Patient {patient}")
        print(err)
        raise err


def filter_patients_by_vital(
    patients: list[int],
    vital_periodic_table: eICUTimeseriesTable,
    min_days: int,
    max_days: int,
    continous_vars: list[str],
    max_disconnect_mins: int,
    n_cpu: int = 1,
) -> list[int]:
    """Returns a list of patient IDs which stay was in the given range (Calculated by the first and last vital measurement) and have contiouns measurements of the given variables in that range."""

    filter_mask = parmap.map(
        _filter_patient_by_vital,
        patients,
        vital_periodic_table,
        min_days,
        max_days,
        continous_vars,
        max_disconnect_mins,
        pm_processes=n_cpu,
    )

    return np.array(patients)[filter_mask].tolist()


@dataclass
class PatientFilterOptions:
    max_periodic_missing: int
    """Maximum number of minutes a measurement can be missing"""

    min_valid_percent: float
    """Minimum number of valid measurements relative to the total number of measurements for that patient"""


def _filter_patient(
    patient: int,
    vital_periodic_vars: list[str],
    vital_aperiodic_vars: list[str],
    lab_vars: list[str],
    vital_periodic_table: eICUTimeseriesTable,
    vital_aperiodic_table: eICUTimeseriesTable,
    lab_table: eICUTimeseriesTable,
    options: PatientFilterOptions,
):
    """Decides if a given patient should be kept based on the filter options"""

    try:
        vp_df = vital_periodic_table.where(f"patientunitstayid={patient}")

        # if not minimum_valid(vp_df, vital_periodic_vars, options.min_valid_percent):
        #     return False

        if not minimum_time_missing(
            vp_df,
            "observationoffset",
            vital_periodic_vars,
            options.max_periodic_missing,
        ):
            return False

        # vap_df = vital_aperiodic_table.where(f"patientunitstayid={patient}")
        #
        # if not minimum_valid(vap_df, vital_aperiodic_vars, options.min_valid_percent):
        #     return False
        #
        # lab_df = lab_table.where(f"patientunitstayid={patient}")
        #
        # for var in lab_vars:
        #     col = lab_df.where(lab_df["labname"] == var)["labresult"]
        #
        #     cnt = len(col)
        #     valid_cnt = len(col.dropna())
        #
        #     if valid_cnt == 0 or valid_cnt / cnt < options.min_valid_percent:
        #         return False

        return True
    except Exception as err:
        print(f"Filtering failed on Patient {patient}")
        print(err)
        raise err


def filter_patients(
    patients: list[int],
    vital_periodic_vars: list[str],
    vital_aperiodic_vars: list[str],
    lab_vars: list[str],
    vital_periodic_table: eICUTimeseriesTable,
    vital_aperiodic_table: eICUTimeseriesTable,
    lab_table: eICUTimeseriesTable,
    options: PatientFilterOptions,
    n_cpu: int = 1,
):
    """Returns a list of patient IDs which match the constraints given by the filter options"""

    filter_mask = parmap.map(
        _filter_patient,
        patients,
        vital_periodic_vars,
        vital_aperiodic_vars,
        lab_vars,
        vital_periodic_table,
        vital_aperiodic_table,
        lab_table,
        options,
        pm_processes=n_cpu,
    )

    return np.array(patients)[filter_mask].tolist()
