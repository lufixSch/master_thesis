"""Seperate module containing the CLI args for the data preprocessor to clean up main file"""

from argparse import ArgumentParser
from pathlib import Path

from ..const import DATA_DIR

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


def default(parser: ArgumentParser):
    """Default Arguments"""

    parser.add_argument(
        "-s",
        "--source",
        type=Path,
        default=DATA_DIR / "eicu" / "2.0",
        help="The directory containing the original eICU data",
    )
    parser.add_argument(
        "--hdf-out",
        type=Path,
        default=DATA_DIR / "eicu" / "hdf",
        help="The directory where the HDF data is saved",
    )
    parser.add_argument(
        "--skip",
        action="store_true",
        help="Try to skip steps if the required temporary data is already present",
    )
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=DATA_DIR / "eicu" / "processed",
        help="The directory where temporary files and the preprocessed data is saved",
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

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="Number of patients per batch when handling operations with high memory requirements. A larger batch size will lead to faster processing at the cost of a higher memory usage.",
    )

    # HDF conversion configuration
    parser.add_argument(
        "--tables",
        type=str,
        nargs="*",
        help="List of tables to convert to HDF with regular conversion (whole table is converted at once)",
        default=TABLES,
    )
    parser.add_argument(
        "--large-tables",
        type=str,
        nargs="*",
        help="List of large tables to convert to HDF in chunks (chunk wise conversion requires `EICU_TYPES` for each collumn otherwise crashes due to misinterpreted types may occur. See `code/data/tables.py`)",
        default=LARGE_TABLES,
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=10000,
        help="Size of chunks when reading CSV (larger chunks may increas speed on cost of memory usage)",
    )
    parser.add_argument(
        "--dset-key",
        type=str,
        default="data",
        help="DSet key to use when writing to hdf file",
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
        "--continous-vars",
        type=str,
        default=["heartrate"],
        nargs="+",
        help="List of variables from vitalPeriodic which are checked in order to initially select patients",
    )
    parser.add_argument(
        "--max-disconnect-mins",
        type=int,
        default=60,
        help="Maximum number of minutes a continous variable can be disconnected",
    )

    # TODO: Implement feature
    # parser.add_argument(
    #     "--variable-ranges",
    #     type=Path,
    #     help="Path to .json file with range of possible values for variables (Will use defaults from code if not provided)"
    # )

    # Variable filtering arguments
    parser.add_argument(
        "--min-var-percent",
        type=float,
        default=0.1,
        help="Minimum percentage of patients that must have a variable for it to be included (in decimal - i.e. 1.0 = 100%%)",
    )

    # Timegrid imputation
    parser.add_argument(
        "--timegrid-frequency",
        type=str,
        default="5min",
        help="Sampling frequency of the intermediate timegrid",
    )
    parser.add_argument(
        "--periodic-timegrid-fill-limit",
        type=int,
        default=12,
        help="Maximum number of steps to forward fill NaN values in the timegrid for vitalPeriodic data",
    )
    parser.add_argument(
        "--aperiodic-timegrid-fill-limit",
        type=int,
        default=12,
        help="Maximum number of steps to forward fill NaN values in the timegrid for vitalAperiodic data",
    )
    parser.add_argument(
        "--lab-timegrid-fill-limit",
        type=int,
        default=12 * 24,
        help="Maximum number of steps to forward fill NaN values in the timegrid for lab data",
    )

    # Final Dataset
    parser.add_argument(
        "--sampling-frequency",
        type=str,
        default="30min",
        help="Sampling frequency of the resulting dataset. Period must be larger or equal to '--timegrid-frequency'",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=3 * 24 * 60,
        help="The last n minutes of the patient stay choose to build the resulting dataset"
    )
    parser.add_argument(
        "--test-split",
        type=float,
        default=0.10,
        help="Percent (0 to 1) of data to use for the test data (Default: 0.10)",
    )
