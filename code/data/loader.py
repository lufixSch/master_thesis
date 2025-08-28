from pathlib import Path
from pandas import DataFrame, read_csv

from ..const import DATA_DIR


def load_eicu_table(name: str, location: Path = DATA_DIR / "eicu" / "2.0") -> DataFrame:
    """Load a table from the eICU dataset.

    Args:
        name: Name of the table to load (without file extension).
        location: Path to the directory containing the eICU data (default is DATA_DIR / "eicu" / "2.0").

    Returns:
        A pandas DataFrame containing the loaded data.
    """

    return read_csv(location / f"{name}.csv.gz", compression="gzip")
