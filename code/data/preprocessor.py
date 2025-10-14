from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
import json
from pathlib import Path
from enum import Enum

import pandas as pd
from pandas import DataFrame

from .tables import (
    convert_eicu_csv_to_hdf,
    eICUTable,
    eICUTimeseriesTable,
    convert_eicu_lab_table,
)
from .patients import PatientFilterOptions, filter_patients, get_all_patients_with_vital
from .variables import filter_variables, compute_quantiles
from .timeseries import TableInfo, resample_timeseries_tables
from . import _preprocessor_args as cli_args


class PreprocessorSteps(Enum):
    TRANSFORM_LAB_TABLE = -1
    GET_PATIENTS = 0
    FILTER_VARIABLES = 1
    FILTER_PATIENTS = 2
    QUANTILES = 3
    NORMLIZATION = 4
    OUTLIERS = 5
    TIME_GRID = 6
    STATIC = 7
    LABELS = 8


def print_step(text: str):
    print(f"--- {text} ---")


def should_skip(
    task: str,
    skip: bool,
    skipped_steps: list[PreprocessorSteps],
    intermediate_results: list[Path],
    dependencies: list[PreprocessorSteps] = [],
):
    """Decide is step should be skipped based on the existence of intermediate results and if dependencies where changed"""

    results_exist = all([p.exists() for p in intermediate_results])
    dependencies_unchanged = all([d in skipped_steps for d in dependencies])

    should_skip = skip and results_exist and dependencies_unchanged
    print_step(f"Skipping: {task}" if should_skip else task)

    return should_skip


def save_hdf(
    df: DataFrame,
    out: Path,
    key: str,
    complevel: int = 5,
    complib: str = "blosc:lz4",
    chunksize: int | None = None,
):
    """Save a HDF file to the given path"""

    if chunksize:
        with pd.HDFStore(
            out,
            mode="w",
            complevel=complevel,
            complib=complib,
        ) as store:
            for i in range(0, len(df), chunksize):
                chunk = df.iloc[i : i + chunksize]
                store.append(
                    key, chunk, format="table", data_columns=["patientunitstayid"]
                )

    else:
        df.to_hdf(
            out,
            key=key,
            mode="w",
            format="table",
            data_columns=["patientunitstayid"],
            complevel=complevel,
            complib=complib,
        )


def main():
    parser = ArgumentParser(
        description="Preprocess eICU data for model training",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )

    cli_args.default(parser)

    args = parser.parse_args()

    skip: bool = args.skip
    skipped_steps: list[PreprocessorSteps] = []

    dset_key: str = args.dset_key
    chunksize: int = args.chunk_size
    n_cpu: int = args.n_cpu

    sourc_dir: Path = args.source
    hdf_dir: Path = args.hdf_out

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # Define required tables
    patient_table = eICUTable("patient", hdf_dir, dset_key, chunksize)
    vital_periodic_table = eICUTimeseriesTable(
        "vitalPeriodic", "observationoffset", hdf_dir, dset_key, chunksize
    )
    vital_aperiodic_table = eICUTimeseriesTable(
        "vitalAperiodic", "observationoffset", hdf_dir, dset_key, chunksize
    )
    lab_table = eICUTimeseriesTable(
        "lab", "labresultoffset", hdf_dir, dset_key, chunksize
    )

    # Convert to eICU data to HDF
    # Skip if HDF files already exist
    print_step("Convert to HDF")
    hdf_dir.mkdir(parents=True, exist_ok=True)

    convert_eicu_csv_to_hdf(
        sourc_dir,
        hdf_dir,
        args.tables,
        args.large_tables,
        dset_key,
        chunksize=chunksize,
        skip_existing=skip,
    )

    # Transform lab table for simpler usage
    res_path = hdf_dir / "labTransformed.h5"
    if not should_skip("Transform 'lab' table", skip, skipped_steps, [res_path]):
        lab_df = convert_eicu_lab_table(lab_table.load())
        lab_df = lab_df.reset_index()
        save_hdf(lab_df, res_path, dset_key)
    else:
        skipped_steps.append(PreprocessorSteps.TRANSFORM_LAB_TABLE)

    lab_table = eICUTimeseriesTable(
        "labTransformed", "labresultoffset", hdf_dir, dset_key, chunksize
    )

    # Get all patients based on inclusion criteria
    res_path = out_dir / "patients.json"
    patients: list[int]
    if not should_skip("Get Patients", skip, skipped_steps, [res_path]):
        patients = get_all_patients_with_vital(
            vital_periodic_table,
            vital_aperiodic_table,
            args.min_days,
            args.max_days,
            args.continous_vars,
            args.max_disconnect_mins,
            n_cpu,
        )

        with open(res_path, mode="x") as f:
            json.dump({"patients": patients}, f, indent=2)

    else:
        skipped_steps.append(PreprocessorSteps.GET_PATIENTS)

        with open(res_path, mode="r") as f:
            patients = json.load(f)["patients"]

    print(f"Collected {len(patients)} Patients")

    # Filter variables based on inclusion criteria
    res_path = out_dir / "variables.json"
    periodic_vars: list[str]
    aperiodic_vars: list[str]
    lab_vars: list[str]
    if not should_skip(
        "Filter Variables",
        skip,
        skipped_steps,
        [res_path],
    ):
        periodic_vars, aperiodic_vars, lab_vars = filter_variables(
            patients,
            vital_periodic_table,
            vital_aperiodic_table,
            lab_table,
            args.min_var_percent,
            n_cpu,
        )

        with open(res_path, mode="x") as f:
            json.dump(
                {
                    "periodic": periodic_vars,
                    "aperiodic": aperiodic_vars,
                    "lab": lab_vars,
                },
                f,
                indent=2,
            )

    else:
        skipped_steps.append(PreprocessorSteps.FILTER_VARIABLES)

        with open(res_path, mode="r") as f:
            data = json.load(f)
            periodic_vars = data["periodic"]
            aperiodic_vars = data["aperiodic"]
            lab_vars = data["lab"]

    print(
        f"Collected Variables: {len(periodic_vars) + len(aperiodic_vars) + len(lab_vars)}"
    )
    print(f"| vitalPeriodic: {len(periodic_vars)}")
    print(f"| vitalAperiodic: {len(aperiodic_vars)}")
    print(f"| lab: {len(lab_vars)}")

    # Filter patients based on data quality
    # res_path = out_dir / "filtered_patients.json"
    # patients: list[int]
    # if not should_skip("Filter Patients", skip, skipped_steps, [res_path]):
    #     patients = filter_patients(
    #         patients,
    #         periodic_vars,
    #         aperiodic_vars,
    #         lab_vars,
    #         vital_periodic_table,
    #         vital_aperiodic_table,
    #         lab_table,
    #         PatientFilterOptions(
    #             max_periodic_missing=args.max_periodic_missing,
    #             min_valid_percent=args.min_valid_percent,
    #         ),
    #         n_cpu,
    #     )
    #
    #     with open(res_path, mode="x") as f:
    #         json.dump({"patients": patients}, f, indent=2)
    #
    # else:
    #     skipped_steps.append(PreprocessorSteps.GET_PATIENTS)
    #
    #     with open(res_path, mode="r") as f:
    #         patients = json.load(f)["patients"]
    #
    # print(f"{len(patients)} Patients remaining")

    # Compute quantiles to remove outliers
    res_path = out_dir / "quantiles.json"
    periodic_quantiles: dict[str, list[float]]
    aperiodic_quantiles: dict[str, list[float]]
    lab_quantiles: dict[str, list[float]]
    if not should_skip(
        "Compute Quantiles",
        skip,
        skipped_steps,
        [res_path],
    ):
        periodic_quantiles, aperiodic_quantiles, lab_quantiles = compute_quantiles(
            patients,
            [0.01, 0.02, 0.03, 0.04, 0.05, 0.5, 0.95, 0.96, 0.97, 0.98, 0.99],
            periodic_vars,
            aperiodic_vars,
            lab_vars,
            vital_periodic_table,
            vital_aperiodic_table,
            lab_table,
        )

        with open(res_path, mode="x") as f:
            json.dump(
                {
                    "periodic": periodic_quantiles,
                    "aperiodic": aperiodic_quantiles,
                    "lab": lab_quantiles,
                },
                f,
                indent=2,
            )
    else:
        skipped_steps.append(PreprocessorSteps.QUANTILES)

        with open(res_path, mode="r") as f:
            data = json.load(f)
            periodic_quantiles = data["periodic"]
            aperiodic_quantiles = data["aperiodic"]
            lab_quantiles = data["lab"]

    # Compute normalization and normal values
    res_path = out_dir / "normalization.json"
    periodic_normalization: dict[str, dict[str, float]] = {}
    aperiodic_normalization: dict[str, dict[str, float]] = {}
    lab_normalization: dict[str, dict[str, float]] = {}
    if not should_skip(
        "Compute Normalization",
        skip,
        skipped_steps,
        [res_path],
    ):
        periodic_normalization["min"] = {
            var: q[4] for var, q in periodic_quantiles.items()
        }
        periodic_normalization["max"] = {
            var: q[-5] for var, q in periodic_quantiles.items()
        }
        periodic_normalization["normal"] = {
            var: q[5] for var, q in periodic_quantiles.items()
        }

        aperiodic_normalization["min"] = {
            var: q[4] for var, q in aperiodic_quantiles.items()
        }
        aperiodic_normalization["max"] = {
            var: q[-5] for var, q in aperiodic_quantiles.items()
        }
        aperiodic_normalization["normal"] = {
            var: q[5] for var, q in aperiodic_quantiles.items()
        }

        lab_normalization["min"] = {var: q[4] for var, q in lab_quantiles.items()}
        lab_normalization["max"] = {var: q[-5] for var, q in lab_quantiles.items()}
        lab_normalization["normal"] = {var: q[5] for var, q in lab_quantiles.items()}

        with open(res_path, mode="x") as f:
            json.dump(
                {
                    "periodic": periodic_normalization,
                    "aperiodic": aperiodic_normalization,
                    "lab": lab_normalization,
                },
                f,
                indent=2,
            )
    else:
        skipped_steps.append(PreprocessorSteps.NORMLIZATION)

        with open(res_path, mode="r") as f:
            data = json.load(f)

            periodic_normalization = data["periodic"]
            aperiodic_normalization = data["aperiodic"]
            lab_normalization = data["lab"]

    # Compute outlier values
    res_path = out_dir / "outliers.json"
    periodic_outliers: dict[str, dict[str, float]] = {}
    aperiodic_outliers: dict[str, dict[str, float]] = {}
    lab_outliers: dict[str, dict[str, float]] = {}
    if not should_skip(
        "Compute Outliers",
        skip,
        skipped_steps,
        [res_path],
    ):
        periodic_outliers["min"] = {var: q[4] for var, q in periodic_quantiles.items()}
        periodic_outliers["max"] = {var: q[-5] for var, q in periodic_quantiles.items()}

        aperiodic_outliers["min"] = {
            var: q[4] for var, q in aperiodic_quantiles.items()
        }
        aperiodic_outliers["max"] = {
            var: q[-5] for var, q in aperiodic_quantiles.items()
        }

        lab_outliers["min"] = {var: q[4] for var, q in lab_quantiles.items()}
        lab_outliers["max"] = {var: q[-5] for var, q in lab_quantiles.items()}

        with open(res_path, mode="x") as f:
            json.dump(
                {
                    "periodic": periodic_outliers,
                    "aperiodic": aperiodic_outliers,
                    "lab": lab_outliers,
                },
                f,
                indent=2,
            )
    else:
        skipped_steps.append(PreprocessorSteps.NORMLIZATION)

        with open(res_path, mode="r") as f:
            data = json.load(f)

            periodic_outliers = data["periodic"]
            aperiodic_outliers = data["aperiodic"]
            lab_outliers = data["lab"]

    # Create time grid from continous variables
    res_path = out_dir / "timeGrid.h5"
    if not should_skip(
        "Create Timegrid",
        skip,
        skipped_steps,
        [res_path],
    ):
        df = resample_timeseries_tables(
            patients,
            [
                TableInfo(
                    periodic_vars,
                    [periodic_normalization["normal"][var] for var in periodic_vars],
                    vital_periodic_table,
                    args.periodic_timegrid_fill_limit
                ),
                TableInfo(
                    aperiodic_vars,
                    [aperiodic_normalization["normal"][var] for var in aperiodic_vars],
                    vital_aperiodic_table,
                    args.aperiodic_timegrid_fill_limit
                ),
                TableInfo(
                    lab_vars,
                    [lab_normalization["normal"][var] for var in lab_vars],
                    lab_table,
                    args.lab_timegrid_fill_limit
                ),
            ],
            args.timegrid_frequency,
            n_cpu,
        )

        # Save in chunks to reduce memory usage
        save_hdf(df, res_path, dset_key, chunksize=chunksize)
        del df
    else:
        skipped_steps.append(PreprocessorSteps.TIME_GRID)

    # Create data from static variables
    res_path = out_dir / "static.hdf"
    if not should_skip("Create Static Data", skip, skipped_steps, [res_path]):
        pass
    else:
        skipped_steps.append(PreprocessorSteps.STATIC)
        # Load results
        pass

    # Create data labels
    res_path = out_dir / "labels.hdf"
    if not should_skip("Create Labels", skip, skipped_steps, [res_path]):
        pass
    else:
        skipped_steps.append(PreprocessorSteps.LABELS)
        # Load results
        pass

    # Combine Timegrid, Static data and Labels to dataset
