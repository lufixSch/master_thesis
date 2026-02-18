from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
import json
from pathlib import Path
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from pandas import DataFrame
import h5py

from .tables import (
    convert_eicu_csv_to_hdf,
    eICUTable,
    eICUTimeseriesTable,
    convert_eicu_lab_table,
)
from .patients import PatientFilterOptions, filter_patients, get_all_patients_with_vital
from .variables import filter_variables, compute_quantiles
from .timeseries import TableInfo, resample_timeseries_tables, timeseries_dataset
from .static import static_dataset, static_encoding_configs, static_join_tables
from .hybrid import hybrid_create_timegrid, hybrid_dataset, hybrid_encoding_configs
from . import _preprocessor_args as cli_args, _preprocessor_defaults as defaults


class PreprocessorSteps(Enum):
    TRANSFORM_LAB_TABLE = -1
    GET_PATIENTS = 0
    SELECT_TIMESERIES_VARIABLES = 1
    SELECT_STATIC_COLUMNS = 2
    SELECT_STATIC_VARIABLES = 3
    SELECT_LABEL_VARIABLES = 4
    FILTER_PATIENTS = 5
    TIMESERIES_ENCODING = 6
    STATIC_ENCODING = 7
    LABEL_ENCODING = 8
    TIME_GRID = 9
    STATIC = 10
    LABELS = 11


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

    # Load selection of static columns or use default
    res_path = out_dir / "static_columns.json"
    static_table_cols = dict[str, list[dict[str, Any]]]
    if not should_skip(
        "Select Columns for Static table",
        skip,
        skipped_steps,
        [res_path],
    ):
        static_table_cols = defaults.STATIC_COLUMNS
        with open(res_path, mode="x") as f:
            json.dump(
                defaults.STATIC_COLUMNS,
                f,
                indent=2,
            )

    else:
        skipped_steps.append(PreprocessorSteps.SELECT_STATIC_COLUMNS)

        with open(res_path, mode="r") as f:
            static_table_cols = json.load(f)

    print(
        f"Collected Static collumns: {sum([len(tab) for tab in static_table_cols.items()])}"
    )
    for name, items in static_table_cols.items():
        print(f"| {name}: {len(items)}")

    static_tables = {
        table: eICUTable(table, hdf_dir, dset_key, chunksize)
        for table in static_table_cols.keys()
    }
    """Contains all tables required for static data or labels"""

    # Select timeseries variables based on inclusion criteria
    res_path = out_dir / "timeseries_variables.json"
    periodic_vars: list[str]
    aperiodic_vars: list[str]
    lab_vars: list[str]
    if not should_skip(
        "Select Timeseries Variables",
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
        skipped_steps.append(PreprocessorSteps.SELECT_TIMESERIES_VARIABLES)

        with open(res_path, mode="r") as f:
            data = json.load(f)
            periodic_vars = data["periodic"]
            aperiodic_vars = data["aperiodic"]
            lab_vars = data["lab"]

    print(
        f"Collected Timeseries Variables: {len(periodic_vars) + len(aperiodic_vars) + len(lab_vars)}"
    )
    print(f"| vitalPeriodic: {len(periodic_vars)}")
    print(f"| vitalAperiodic: {len(aperiodic_vars)}")
    print(f"| lab: {len(lab_vars)}")

    # Load selection of static features or use default
    res_path = out_dir / "static_variables.json"
    static_vars: dict[str, dict[str, Any]]
    if not should_skip(
        "Select Static Variables",
        skip,
        skipped_steps,
        [res_path],
    ):
        static_vars = defaults.STATIC_VARIABLES
        with open(res_path, mode="x") as f:
            json.dump(
                defaults.STATIC_VARIABLES,
                f,
                indent=2,
            )

    else:
        skipped_steps.append(PreprocessorSteps.SELECT_STATIC_VARIABLES)

        with open(res_path, mode="r") as f:
            static_vars = json.load(f)

    print(f"Collected Static Variables: {len(static_vars.items())}")

    # Load selection of label variables or use default
    res_path = out_dir / "label_variables.json"
    label_vars: dict[str, dict[str, Any]]
    if not should_skip(
        "Select Label Variables",
        skip,
        skipped_steps,
        [res_path],
    ):
        label_vars = defaults.LABEL_VARIABLES
        with open(res_path, mode="x") as f:
            json.dump(
                label_vars,
                f,
                indent=2,
            )

    else:
        skipped_steps.append(PreprocessorSteps.SELECT_LABEL_VARIABLES)

        with open(res_path, mode="r") as f:
            label_vars = json.load(f)

    print(f"Collected Label Variables: {sum([len(tab) for tab in label_vars.items()])}")
    for name, items in label_vars.items():
        print(f"| {name}: {len(items)}")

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

    # Create joint table for all static and label variables
    res_path = out_dir / "static.h5"
    if not should_skip("Combine Static Data", skip, skipped_steps, [res_path]):
        df = static_join_tables(patients, static_tables, static_table_cols)
        df = df.reset_index()
        save_hdf(df, res_path, dset_key)
        del df
    else:
        skipped_steps.append(PreprocessorSteps.STATIC)

    static_table = eICUTable("static", out_dir, dset_key, chunksize)

    # Compute encoding values for timeseries variables
    res_path = out_dir / "timeseries_encoding.json"
    timeseries_encoding: dict[str, dict[str, dict[str, float]]]
    if not should_skip(
        "Compute encoding values for timeseries variables",
        skip,
        skipped_steps,
        [res_path],
    ):
        quantiles = compute_quantiles(
            patients,
            [0.05, 0.5, 0.95],
            [periodic_vars, aperiodic_vars, lab_vars],
            [vital_periodic_table, vital_aperiodic_table, lab_table],
        )
        timeseries_encoding = {
            name: {
                var: {
                    "min": q[0],
                    "max": q[-1],
                    "normal": q[1],
                    "outlier_min": q[0],
                    "outlier_max": q[-1],
                }
                for var, q in table_quantiles.items()
            }
            for name, table_quantiles in zip(
                ["vitalPeriodic", "vitalAperiodic", "lab"], quantiles
            )
        }

        with open(res_path, mode="x") as f:
            json.dump(
                timeseries_encoding,
                f,
                indent=2,
            )
    else:
        skipped_steps.append(PreprocessorSteps.TIMESERIES_ENCODING)

        with open(res_path, mode="r") as f:
            timeseries_encoding = json.load(f)

    # Create time grid from continous variables
    res_path = out_dir / "timeGrid.h5"
    nan_path = out_dir / "timeGridNaN.h5"
    if not should_skip(
        "Create Timegrid",
        skip,
        skipped_steps,
        [res_path, nan_path],
    ):
        df, nan_mask = resample_timeseries_tables(
            patients,
            [
                TableInfo(
                    vars,
                    {var: encoding[var]["normal"] for var in vars},
                    {
                        var: (
                            encoding[var]["outlier_min"],
                            encoding[var]["outlier_max"],
                        )
                        for var in vars
                    },
                    table,
                    fill_limit,
                )
                for vars, table, encoding, fill_limit in zip(
                    [periodic_vars, aperiodic_vars, lab_vars],
                    [vital_periodic_table, vital_aperiodic_table, lab_table],
                    [
                        timeseries_encoding["vitalPeriodic"],
                        timeseries_encoding["vitalAperiodic"],
                        timeseries_encoding["lab"],
                    ],
                    [
                        args.periodic_timegrid_fill_limit,
                        args.aperiodic_timegrid_fill_limit,
                        args.lab_timegrid_fill_limit,
                    ],
                )
            ],
            args.continous_vars,
            args.timegrid_frequency,
            n_cpu,
        )

        # Save in chunks to reduce memory usage
        df = df.reset_index()
        save_hdf(df, res_path, dset_key, chunksize=chunksize)
        del df

        # Save in chunks to reduce memory usage
        nan_mask = nan_mask.reset_index()
        save_hdf(nan_mask, nan_path, dset_key, chunksize=chunksize)
        del nan_mask
    else:
        skipped_steps.append(PreprocessorSteps.TIME_GRID)

    timegrid_table = eICUTimeseriesTable(
        "timeGrid", "time", out_dir, dset_key, chunksize
    )

    timegrid_nan_table = eICUTimeseriesTable(
        "timeGridNaN", "time", out_dir, dset_key, chunksize
    )

    # Compute encoding values for static variables
    res_path = out_dir / "static_encoding.json"
    static_encoding: dict[str, dict[str, Any]]
    if not should_skip(
        "Compute encoding values for static variables",
        skip,
        skipped_steps,
        [res_path],
    ):
        static_encoding = static_encoding_configs(static_table, static_vars)

        with open(res_path, mode="x") as f:
            json.dump(
                static_encoding,
                f,
                indent=2,
            )
    else:
        skipped_steps.append(PreprocessorSteps.STATIC_ENCODING)

        with open(res_path, mode="r") as f:
            static_encoding = json.load(f)

    # Compute encoding values for label variables
    res_path = out_dir / "label_encoding.json"
    label_encoding: dict[str, dict[str, Any]]
    if not should_skip(
        "Compute encoding values for label variables",
        skip,
        skipped_steps,
        [res_path],
    ):
        label_encoding = hybrid_encoding_configs(
            timegrid_table, static_table, label_vars
        )

        with open(res_path, mode="x") as f:
            json.dump(
                label_encoding,
                f,
                indent=2,
            )
    else:
        skipped_steps.append(PreprocessorSteps.LABEL_ENCODING)

        with open(res_path, mode="r") as f:
            label_encoding = json.load(f)

    # Create data labels
    res_path = out_dir / "labels.h5"
    if not should_skip("Create Labels Timegrid", skip, skipped_steps, [res_path]):
        df = hybrid_create_timegrid(
            patients,
            timegrid_table,
            static_table,
            label_encoding,
            args.timegrid_frequency,
            n_cpu,
        )
        df = df.reset_index()
        save_hdf(df, res_path, dset_key)
        del df
    else:
        skipped_steps.append(PreprocessorSteps.LABELS)

    label_table = eICUTimeseriesTable("labels", "time", out_dir, dset_key, chunksize)

    # Select Test Split
    indices = list(range(len(patients)))
    np.random.shuffle(indices)
    split = int(np.floor(len(patients) * args.test_split))
    test_patients = indices[:split]
    data_patients = indices[split:]

    # Combine Timegrid, Static data and Labels to dataset
    print_step("Build final dataset")
    hf = h5py.File(out_dir / "data.h5", "w")
    hf_test = h5py.File(out_dir / "test_data.h5", "w")

    col_grp = hf.create_group("columns")
    col_grp_test = hf_test.create_group("columns")

    timeseries, timeseries_nan, timeseries_cols = timeseries_dataset(
        patients,
        timegrid_table,
        timegrid_nan_table,
        timeseries_encoding,
        args.sampling_frequency,
        args.duration,
        n_cpu,
    )
    hf.create_dataset("timeseries", data=timeseries[data_patients])
    col_grp.create_dataset("timeseries", data=timeseries_cols)

    hf.create_dataset("nan_mask", data=timeseries_nan[data_patients])
    col_grp.create_dataset("nan_mask", data=timeseries_cols)

    hf_test.create_dataset("timeseries", data=timeseries[test_patients])
    col_grp_test.create_dataset("timeseries", data=timeseries_cols)

    hf_test.create_dataset("nan_mask", data=timeseries_nan[test_patients])
    col_grp_test.create_dataset("nan_mask", data=timeseries_cols)

    static, static_cols = static_dataset(
        patients,
        static_table,
        static_encoding,
    )
    hf.create_dataset("static", data=static[data_patients])
    col_grp.create_dataset("static", data=static_cols)

    hf_test.create_dataset("static", data=static[test_patients])
    col_grp_test.create_dataset("static", data=static_cols)

    labels, labels_cols = hybrid_dataset(
        patients,
        label_table,
        label_encoding,
        args.sampling_frequency,
        args.duration,
        n_cpu,
    )
    hf.create_dataset("labels", data=labels[data_patients])
    col_grp.create_dataset("labels", data=labels_cols)

    hf_test.create_dataset("labels", data=labels[test_patients])
    col_grp_test.create_dataset("labels", data=labels_cols)

    hf.close()
    hf_test.close()
