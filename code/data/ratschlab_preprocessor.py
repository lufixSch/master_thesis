from argparse import ArgumentParser
from functools import partial
import gc
from glob import glob
import json
from pathlib import Path
from multiprocessing import Pool
import pickle
import pandas as pd
import numpy as np
import h5py
import parmap

from .ratschlab_preproc import (
    save_all_pids,
    filter_patients,
    compute_patient_batches,
    filter_variables,
    timegrid_one_batch,
    label_data_one_batch,
    save_variable_quantiles,
    save_model_inputs,
)
from .tables import convert_eicu_csv_to_hdf
from ..const import DATA_DIR

NORM_VALUES_URL = "https://github.com/ratschlab/dpsom/raw/refs/heads/master/data/time_grid/normalization_values.h5"

RESULT_DIR = DATA_DIR / "eicu" / "ratschlab_preproc"

TABLES = [
    "admissionDrug",
    "admissionDx",
    "allergy",
    "apacheApsVar",
    "apachePatientResult",
    "apachePredVar",
    "carePlanCareProvider",
    "carePlanEOL",
    "carePlanGeneral",
    "carePlanGoal",
    "carePlanInfectiousDisease",
    "customLab",
    "diagnosis",
    "hospital",
    "infusionDrug",
    "intakeOutput",
    "lab",
    "medication",
    "microLab",
    "note",
    "nurseAssessment",
    "nurseCare",
    "nurseCharting",
    "pastHistory",
    "patient",
    "physicalExam",
    "respiratoryCare",
    "respiratoryCharting",
    "treatment",
    "vitalAperiodic",
]

LARGE_TABLES = [
    "vitalPeriodic",
]


def print_step(text: str):
    print(f"--- {text} ---")


def run_timegrid_one_batch(
    hdf_dir: Path,
    out_dir: Path,
    included_pids: Path,
    patient_batches: Path,
    lab_vars: Path,
    quantiles: Path,
    static: Path,
    time_grid: Path,
    create_static: bool,
    create_dynamic: bool,
    dset_key: str,
    debug: bool,
    batch: int,
):
    """Run `timegrid_one_batch` for a given batch"""

    timegrid_one_batch(
        {
            "input_patient_table": hdf_dir / "patient.h5",
            "input_admission_table": hdf_dir / "admissionDx.h5",
            "input_apache_aps_var_table": hdf_dir / "apacheApsVar.h5",
            "input_apache_patient_result_table": hdf_dir / "apachePatientResult.h5",
            "input_apache_pred_var_table": hdf_dir / "apachePredVar.h5",
            "input_lab_table": hdf_dir / "lab.h5",
            "input_vital_periodic_table": hdf_dir / "vitalPeriodic.h5",
            "input_vital_aperiodic_table": hdf_dir / "vitalAperiodic.h5",
            "selected_pid_list": included_pids,
            "pid_batch_file": patient_batches,
            "selected_lab_vars": lab_vars,
            "quantile_dict": quantiles,
            "output_static_dir": static,
            "output_dynamic_dir": time_grid,
            "log_dir": out_dir / "logs",
            "create_static": create_static,
            "create_dynamic": create_dynamic,
            "batch_id": batch,
            "run_mode": "INTERACTIVE",
            "hdf_comp_level": 5,
            "hdf_comp_alg": "blosc:lz4",
            "output_dset_id": dset_key,
            "debug": debug,
        }
    )


def run_label_one_batch(
    hdf_dir: Path,
    out_dir: Path,
    time_grid: Path,
    patient_batches: Path,
    labels: Path,
    dset_key: str,
    batch: int,
):
    """Run `timegrid_one_batch` for a given batch"""

    label_data_one_batch(
        {
            "imputed_data_dir": time_grid,
            "input_patient_table": hdf_dir / "patient.h5",
            "pid_batch_file": patient_batches,
            "output_dynamic_endpoint_dir": labels,
            "log_dir": out_dir / "logs",
            "batch_id": batch,
            "hdf_comp_level": 5,
            "hdf_comp_alg": "blosc:lz4",
            "output_dset_id": dset_key,
            "run_mode": "INTERACTIVE",
        }
    )


def parmap_batch_generator(
    data_total: list[str],
    endpoints_total: list[str],
    mins_dynamic,
    scales_dynamic,
    quantiles: Path,
    max_n_step: int,
    n_cpu: int,
):
    time_series_all = []
    time_series_endpoint_all = []

    data_frame: pd.DataFrame = pd.concat(
        parmap.map(pd.read_hdf, data_total, pm_processes=n_cpu)
    ).fillna(0)
    data_frame_endpoint: pd.DataFrame = pd.concat(
        parmap.map(pd.read_hdf, endpoints_total, pm_processes=n_cpu)
    ).fillna(0)

    # Fetch 5th and 95th quantile to clamp outliers
    # NOTE: This is not part of the original code but I believe 
    # this was still part of the preprocessing pipeline as it is stated in Section 4.3.1 of
    # https://www.research-collection.ethz.ch/entities/publication/de52a7f8-74e3-42a5-be7a-0191e15fb375
    #
    min = []
    max = []
    with open(quantiles, mode="r") as f:
         quantiles_dict = json.load(f)
    
    for col in data_frame.columns:
        # Ignore patient id or timestamp
        if col in ["patientunitstayid", "ts"]:
            min.append(data_frame[col].min())
            max.append(data_frame[col].max())
            continue
    
        if str(col).startswith("vs"):
            col = "periodic" + str(col).lstrip("vs")
        elif str(col).startswith("avs"):
            col = "aperiodic" + str(col).lstrip("avs")
    
        min.append(quantiles_dict[col][4])
        max.append(quantiles_dict[col][-5])

    data_frame = data_frame.clip(upper=max, lower=min)

    assert not data_frame.isnull().values.any(), "No NaNs allowed"
    assert not data_frame_endpoint.isnull().values.any(), "No NaNs allowed"
    patients = data_frame.patientunitstayid.unique()

    temp = parmap.map(
        save_model_inputs.get_patient_last,
        patients,
        data_frame,
        data_frame_endpoint,
        max_n_step,
        mins_dynamic,
        scales_dynamic,
        pm_processes=n_cpu,
    )

    for a in range(len(temp)):
        for b in range(len(temp[a][1])):
            time_series_endpoint_all.append(temp[a][1][b])
            time_series_all.append(temp[a][0][b])

    return np.array(time_series_all), np.array(time_series_endpoint_all)


def main():
    """Run eICU data preprocessing from the DPSOM paper"""

    parser = ArgumentParser(
        description="Run eICU data preprocessing from the DPSOM paper (https://github.com/ratschlab/dpsom)"
    )

    parser.add_argument(
        "-s",
        "--source",
        default=DATA_DIR / "eicu" / "2.0",
        help="The directory containing the original eICU data (Default: data/eicu/2.0)",
    )
    parser.add_argument(
        "--hdf-out",
        default=DATA_DIR / "eicu" / "hdf",
        help="The directory where the HDF data is saved (Default: data/eicu/hdf)",
    )
    parser.add_argument(
        "--skip",
        action="store_true",
        help="Try to skip steps if the required temporary data is already present (Note: This will skip a task even if a previous task was recomputed in that run)",
    )
    parser.add_argument(
        "-o",
        "--out",
        default=DATA_DIR / "eicu" / "ratschlab",
        help="The directory where temporary files and the preprocessed data is saved (Default: data/eicu/ratschlab)",
    )
    parser.add_argument(
        "--normalization-values",
        default=DATA_DIR / "eicu" / "ratschlab" / "normalization_values.h5",
        help=f"Path to normalization_values.h5. Download from {NORM_VALUES_URL} (Default: data/eicu/ratschlab/normalization_values.h5)",
    )
    parser.add_argument(
        "-d",
        "--debug",
        action="store_true",
        help="Run task in debug mode or dry run (depending on the task)",
    )
    parser.add_argument(
        "--n-cpu",
        type=int,
        default=4,
        help="Number of processes to use for parallel processing",
    )

    # HDF conversion configuration
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=10000,
        help="Size of chunks when reading CSV (larger chunks may increas speed on cost of memory usage)",
    )

    # Patient filtering arguments
    parser.add_argument(
        "--max-days",
        type=int,
        default=30,
        help="Maximum number of days of a valid ICU stay",
    )
    parser.add_argument(
        "--min-days",
        type=int,
        default=5,
        help="Minimum number of days of a valid ICU stay",
    )
    parser.add_argument(
        "--max-hr-disconnect",
        type=int,
        default=60,
        help="Maximum number of minutes the HR channel could be disconnected",
    )

    # Variable filtering arguments
    parser.add_argument(
        "--min-var-percent",
        type=float,
        default=0.1,
        help="Minimum percentage of patients that must have a variable for it to be included (in decimal - i.e. 1.0 = 100%%)",
    )

    # Batch configuration
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Number of patients per batch (for parallel processing)",
    )

    # Time grid creation configuration
    parser.add_argument(
        "--create-static",
        default=True,
        help="Whether to create static variables for timegrid",
    )
    parser.add_argument(
        "--create-dynamic",
        default=True,
        help="Whether to create dynamic variables for timegrid",
    )

    args = parser.parse_args()

    # Default values
    dset_key = "data"

    sourc_dir = Path(args.source)
    hdf_dir = Path(args.hdf_out)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    debug = args.debug

    # Convert to eICU data to HDF
    # Skip if HDF files already exist
    print_step("Convert to HDF")
    hdf_dir.mkdir(parents=True, exist_ok=True)

    convert_eicu_csv_to_hdf(
        sourc_dir,
        hdf_dir,
        TABLES,
        LARGE_TABLES,
        dset_key,
        chunksize=args.chunk_size,
        skip_existing=args.skip,
    )

    # Save all existing pids for filtering
    # Skip if `all_pids` already exists
    all_pids = out_dir / "all_pid_stays.txt"
    if not args.skip or not all_pids.exists():
        print_step("Save all PIDs")
        save_all_pids(
            {
                "patient_table_path": hdf_dir / "patient.h5",
                "vital_aper_path": hdf_dir / "vitalAperiodic.h5",
                "vital_per_path": hdf_dir / "vitalPeriodic.h5",
                "pid_stay_list": all_pids,
                "generic_dset_id": dset_key,
                "ASYNC_VITALS": [
                    "noninvasivesystolic",
                    "noninvasivediastolic",
                    "noninvasivemean",
                    "paop",
                    "cardiacoutput",
                    "cardiacinput",
                    "svr",
                    "svri",
                    "pvr",
                    "pvri",
                ],
                "SYNC_VITALS": [
                    "temperature",
                    "sao2",
                    "heartrate",
                    "respiration",
                    "cvp",
                    "etco2",
                    "systemicsystolic",
                    "systemicdiastolic",
                    "systemicmean",
                    "pasystolic",
                    "padiastolic",
                    "pamean",
                    "st1",
                    "st2",
                    "st3",
                    "icp",
                ],
            }
        )
    else:
        print_step("Skipping saving all PIDs")

    # Filter patients based on inclusion criteria
    # Skip if `included_pids` already exists
    included_pids = out_dir / "included_pid_stays.txt"
    if not args.skip or not included_pids.exists():
        print_step("Filter patients")
        filter_patients(
            {
                "all_pid_stay_path": all_pids,
                "vital_per_table_path": hdf_dir / "vitalPeriodic.h5",
                "output_path": included_pids,
                "min_length_days": args.min_days,
                "max_length_days": args.max_days,
                "max_hr_disconnect_mins": args.max_hr_disconnect,
            }
        )
    else:
        print_step("Skipping patient filtering")

    # Select variables to include in the multi-variate time series
    # Skip if output paths already exists
    periodic_vars = out_dir / "included_per_variables.txt"
    aperiodic_vars = out_dir / "included_aper_variables.txt"
    lab_vars = out_dir / "included_lab_variables.txt"

    if not args.skip or not any(
        [p.exists() for p in [periodic_vars, aperiodic_vars, lab_vars]]
    ):
        print_step("Filter variables")

        # omiting "output_base" as it seems unused
        filter_variables(
            {
                "included_pid_path": included_pids,
                "hdf_dir": hdf_dir,
                "output_selected_per_vars": periodic_vars,
                "output_selected_aper_vars": aperiodic_vars,
                "output_selected_lab_vars": lab_vars,
                "debug_mode": debug,
                "required_var_freq": args.min_var_percent,
            }
        )
    else:
        print_step("Skipping variable filtering")

    # Compute quantiles to remove outliers
    # Skip if `quantiles` already exists
    quantiles = out_dir / "var_quantiles.json"
    if not args.skip or not quantiles.exists():
        print_step("Calculate quantiles")

        save_variable_quantiles(
            {
                "list_per_variables": periodic_vars,
                "list_aper_variables": aperiodic_vars,
                "included_pid_path": included_pids,
                "lab_table_path": hdf_dir / "lab.h5",
                "vital_per_path": hdf_dir / "vitalPeriodic.h5",
                "vital_aper_path": hdf_dir / "vitalAperiodic.h5",
                "quantile_path": quantiles,
            }
        )
    else:
        print_step("Skipping quantile calculation")

    # Compute batches for parallelized processing
    # Skip if `patitient_batches` already exists
    patient_batches = out_dir / "patient_batches.pickle"
    if not args.skip or not patient_batches.exists():
        print_step("Compute patient batches")
        compute_patient_batches(
            {
                "included_pid_path": included_pids,
                "output_path": patient_batches,
                "batch_size_patients_per_file": args.batch_size,
            }
        )
    else:
        print_step("Skipping batch computation")

    # Load batches for timegrid creation and labeling of the time points
    # Create pool for parallel processing
    pool = Pool(args.n_cpu)
    with open(patient_batches, "rb") as fp:
        obj = pickle.load(fp)
        batch_to_lst = obj["batch_to_lst"]
        batches = list(sorted(batch_to_lst.keys()))

    # Convert eICU batches to a regular time grid format
    # Skip if `time_grid` and `static` already exist
    time_grid = out_dir / "time_grid"
    static = out_dir / "static"

    if not args.skip or not time_grid.exists() or not static.exists():
        print_step("Create time grid")

        time_grid.mkdir(parents=True, exist_ok=True)
        static.mkdir(parents=True, exist_ok=True)

        map_fnc = partial(
            run_timegrid_one_batch,
            hdf_dir,
            out_dir,
            included_pids,
            patient_batches,
            lab_vars,
            quantiles,
            static,
            time_grid,
            args.create_static,
            args.create_dynamic,
            dset_key,
            debug,
        )

        pool.map(
            map_fnc,
            batches,
        )
    else:
        print_step("Skipping time grid creation")

    # Label time points in the time series
    # Skip if `labels` already exists
    labels = out_dir / "labels"

    if not args.skip or not labels.exists():
        print_step("Create labels")
        labels.mkdir(parents=True, exist_ok=True)

        map_fnc = partial(
            run_label_one_batch,
            hdf_dir,
            out_dir,
            time_grid,
            patient_batches,
            labels,
            dset_key,
        )

        pool.map(map_fnc, batches)
    else:
        print_step("Skipping label creation")

    # Create model inputs
    # Is never skipped
    data_total = glob(str(time_grid / "batch_*.h5"))
    endpoints_total = glob(str(labels / "batch_*.h5"))

    # path of the labels of the mins/scales
    if not Path(args.normalization_values).exists():
        raise ValueError(f"Normalization Values missing. Download from {NORM_VALUES_URL} and rerun with --skip argument")

    mins_dynamic = pd.read_hdf(args.normalization_values,"mins_dynamic")
    scales_dynamic = pd.read_hdf(args.normalization_values, "scales_dynamic")

    data, labels = parmap_batch_generator(
        data_total, endpoints_total, mins_dynamic, scales_dynamic, quantiles, max_n_step=72, n_cpu=args.n_cpu
    )
    labels = np.array(labels)
    data = np.array(data)
    hf = h5py.File(out_dir / "eICU_data.h5", "w")
    hf.create_dataset("x", data=data)
    hf.create_dataset("y", data=labels)
    hf.close()
