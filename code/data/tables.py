import csv
import gc
import typing
from pathlib import Path

import pandas as pd
from pandas import DataFrame, read_csv, read_hdf
from numpy import float64, int32, int64, uint32, uint8
from pandas.io.parsers import TextFileReader
from pandas.io.pytables import TableIterator

from ..const import DATA_DIR

# DTypes for table collumns to improve loading time and memory footprint
# NOTE: Some int/uint types are smaller than described in the schema.
# All changes where checked for overflows.
EICU_DTYPES = {
    "admissionDrug": {
        "drugnotetype": "category",
        "specialtytype": "category",
        "usertype": "category",
        "drugname": "category",
        "drugunit": "category",
        "drugadmitfrequency": "category",
    },
    "admissionDx": {
        "admitdxpath": "category",
        "admitdxname": "category",
        "admitdxtext": "category",
    },
    "carePlanCareProvider": {
        "specialty": "category",
        "interventioncategory": "category",
        "managingphysician": "category",
    },
    "carePlanGeneral": {"cplgroup": "category", "cplitemvalue": "category"},
    "diagnosis": {
        "diagnosisstring": "category",
        "icd9code": "category",
        "diagnosispriority": "category",
    },
    "infusionDrug": {
        "drugname": "category",
        "drugrate": object,  # Mostly float but some values are strings
    },
    "intakeOutput": {
        "intakeoutputid": uint32,
        "cellpath": "category",
        "celllabel": "category",
    },
    "lab": {
        "labid": uint32,
        "labtypeid": uint8,
        "labname": "category",
        "labresulttext": object,  # Mostly float but some values are strings
        "labmeasurenamesystem": "category",
        "labmeasurenameinterface": "category",
    },
    "medication": {
        "medicationid": uint32,
        "drugivadmixture": "category",
        "drugordercancelled": "category",
        "drugname": "category",
        "dosage": "category",
        "routeadmin": "category",
        "frequency": "category",
        "loadingdose": "category",
        "prn": "category",
    },
    "note": {
        "notetype": "category",
        "notepath": "category",
        "notevalue": "category",
        "notetext": "category",
    },
    "nurseAssessment": {
        "nurseassessid": uint32,
        "cellattributepath": "category",
        "celllabel": "category",
        "cellattribute": "category",
        "cellattributevalue": "category",
    },
    "nurseCare": {
        "nurseid": uint32,
        "celllabel": "category",
        "cellattributepath": "category",
        "cellattribute": "category",
        "cellattributevalue": "category",
    },
    "nurseCharting": {
        "nursingchartoffset": int32,
        "nursingchartentryoffset": int32,
        "nursingchartid": uint32,
        "nursingchartcelltypecat": "category",
        "nursingchartcelltypevallabel": "category",
        "nursingchartcelltypevalname": "category",
        "nursingchartvalue": "category",
    },
    "pastHistory": {
        "pasthistoryid": uint32,
        "pasthistorynotetype": "category",
        "pasthistorypath": "category",
        "pasthistoryvalue": "category",
        "pasthistoryvaluetext": "category",
    },
    "physicalExam": {
        "physicalexamid": uint32,
        "physicalexampath": "category",
        "physicalexamvalue": "category",
        "physicalexamtext": "category",
    },
    "respiratoryCare": {
        "airwayposition": object,
        "airwaysize": object,
        "apneaparms": object,
        "setapneafio2": object,
        "setapneainsptime": object,
        "setapneainterval": object,
        "setapneaippeephigh": object,
        "setapneapeakflow": object,
        "setapneatv": object,
    },
    "respiratoryCharting": {
        "respchartid": uint32,
        "respcharttypecat": "category",
        "respchartvaluelabel": "category",
        "respchartvalue": object,
    },
    "treatment": {
        "treatmentid": uint32,
        "treatmentstring": "category",
    },
    "vitalAperiodic": {"vitalaperiodicid": uint32},
    "vitalPeriodic": {
        "vitalperiodicid": uint32,
        "observationoffset": int64,
        "temperature": float64,
        "sao2": float64,
        "heartrate": float64,
        "respiration": float64,
        "cvp": float64,
        "etco2": float64,
        "systemicsystolic": float64,
        "systemicdiastolic": float64,
        "systemicmean": float64,
        "pasystolic": float64,
        "padiastolic": float64,
        "pamean": float64,
        "st1": float64,
        "st2": float64,
        "st3": float64,
        "icp": float64,
    },
}

EICU_DTYPES_DEFAULT = {"patientunitstayid": uint32}


def load_eicu_table(name: str, location: Path = DATA_DIR / "eicu" / "2.0") -> DataFrame:
    """Load a table from the eICU dataset.

    Args:
        name: Name of the table to load (without file extension).
        location: Path to the directory containing the eICU data (default is DATA_DIR / "eicu" / "2.0").

    Returns:
        A pandas DataFrame containing the loaded data.
    """

    dtype_dict: dict = EICU_DTYPES.get(name, {})
    dtype_dict.update(EICU_DTYPES_DEFAULT)

    return read_csv(
        location / f"{name}.csv.gz",
        quoting=csv.QUOTE_ALL,
        compression="gzip",
        dtype=dtype_dict,
    )


def load_eicu_table_chunks(
    name: str, location: Path = DATA_DIR / "eicu" / "2.0", chunksize: int = 10000
) -> TextFileReader:
    """Load a table from the eICU dataset in chunks

    Args:
        name: Name of the table to load (without file extension).
        location: Path to the directory containing the eICU data (default is DATA_DIR / "eicu" / "2.0").
        chunksize: Rows per chunk

    Returns:
        A pandas TextFileReader containing the loaded data.
    """

    dtype_dict: dict = EICU_DTYPES.get(name, {})
    dtype_dict.update(EICU_DTYPES_DEFAULT)

    return read_csv(
        location / f"{name}.csv.gz",
        quoting=csv.QUOTE_ALL,
        compression="gzip",
        dtype=dtype_dict,
        chunksize=chunksize,
    )


def load_eicu_hdf(
    name: str,
    location: Path = DATA_DIR / "eicu" / "hdf",
    key: str = "data",
    where: str | None = None,
) -> DataFrame:
    """Load a table from the eICU dataset in HDF format.

    Args:
        name: Name of the table to load (without file extension).
        location: Path to the directory containing the eICU HDF data (default is DATA_DIR / "eicu" / "hdf").
        key: The key within the HDF file to load (default is "data").
        where: A Numexpr expression to filter rows (optional).

    Returns:
        A pandas DataFrame containing the loaded data.
    """

    return typing.cast(
        DataFrame, read_hdf(location / f"{name}.h5", key=key, mode="r", where=where)
    )


def load_eicu_hdf_chunks(
    name: str,
    location: Path = DATA_DIR / "eicu" / "hdf",
    key: str = "data",
    chunksize: int = 10000,
    where: str | None = None,
) -> TableIterator:
    """Load a table from the eICU dataset in HDF format in chunks.

    Args:
        name: Name of the table to load (without file extension).
        location: Path to the directory containing the eICU HDF data (default is DATA_DIR / "eicu" / "hdf").
        key: The key within the HDF file to load (default is "data").
        chunksize: Number of rows per chunk.
        where: A Numexpr expression to filter rows (optional).

    Yields:
        An iterator of pandas DataFrames containing the loaded data chunks.
    """

    return read_hdf(
        location / f"{name}.h5",
        key=key,
        mode="r",
        where=where,
        iterator=True,
        chunksize=chunksize,
    )


def convert_eicu_csv_to_hdf(
    source: Path,
    dest: Path,
    tables: list[str],
    large_tables: list[str],
    dset_key: str = "data",
    chunksize: int = 10000,
    compression_level: int = 5,
    compression_algorithm: str = "blosc:lz4",
    skip_existing: bool = False,
):
    """Memory efficient convertion from CSV to HDF

    Args:
        source: Path to the source directory containing the CSV files.
        dest: Path to the destination directory where HDF files will be saved.
        tables: List of table names to convert.
        large_tables: List of large table names to convert chunk-wise (NOTE: Large tables require a full datatype schema in `EICU_DTYPES` otherwise conversion may fail).
        dset_key: The key under which data will be stored in the HDF file (default is "data").
        chunksize: Number of rows per chunk for large tables (default is 10000).
        compression_level: Level of compression for the HDF file (default is 5).
        compression_algorithm: Algorithm used for compression (default is "blosc:lz4").
        skip_existing: If True, skips conversion for tables that already exist in the destination directory (default is False).
    """

    # Create destination directory if it doesn't exist
    dest.mkdir(parents=True, exist_ok=True)

    for table in tables:
        out_path = dest / f"{table}.h5"
        if skip_existing and out_path.exists():
            print("Skipping table {}".format(table))
            continue

        print("Processing table {}".format(table))

        df = load_eicu_table(table, location=source)
        df.to_hdf(
            out_path,
            key=dset_key,
            mode="w",
            format="table",
            data_columns=["patientunitstayid"],
            complevel=compression_level,
            complib=compression_algorithm,
        )

        # Ensure dataframe is removed from memory before next one is loaded
        # Reduces memory footprint
        del df
        gc.collect()

    # Convert large tables in chunks
    for table in large_tables:
        out_path = dest / f"{table}.h5"
        if skip_existing and out_path.exists():
            print("Skipping table {}".format(table))
            continue

        print("Processing table {}".format(table))

        with pd.HDFStore(
            out_path,
            mode="w",
            complevel=compression_level,
            complib=compression_algorithm,
        ) as store:
            for chunk in load_eicu_table_chunks(
                table, location=source, chunksize=chunksize
            ):
                store.append(
                    dset_key, chunk, format="table", data_columns=["patientunitstayid"]
                )
