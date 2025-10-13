import gc
import typing
import numpy as np
from pandas import DataFrame, IndexSlice, Series
import parmap

from .tables import eICUTable


VITAL_PERIODIC_VARIABLES = [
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
]

# TODO: Link/Reference Source
VITAL_PERIODIC_RANGES = {
    "sao2": (40, 100),
    "heartrate": (30, 400),
    "respiration": (0, 60),
    "cvp": (0, 20),
    "systemicsystolic": (40, 300),
    "systemicdiastolic": (20, 150),
    "systemicmean": (30, 200),
}

VITAL_APERIODIC_VARIABLES = [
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
]

LAB_VARIABLES = [
    "PT - INR",
    "PT",
    "PTT",
    "BUN",
    "-lymphs",
    "chloride",
    "RBC",
    "bicarbonate",
    "calcium",
    "glucose",
    "AST (SGOT)",
    "ALT (SGPT)",
    "anion gap",
    "-polys",
    "total bilirubin",
    "alkaline phos.",
    "RDW",
    "creatinine",
    "Hgb",
    "potassium",
    "total protein",
    "-eos",
    "albumin",
    "WBC x 1000",
    "sodium",
    "MCV",
    "Hct",
    "MCH",
    "-basos",
    "MCHC",
    "-monos",
    "platelets x 1000",
    "uric acid",
    "urinary creatinine",
    "urinary sodium",
    "HCO3",
    "pH",
    "FiO2",
    "paCO2",
    "paO2",
    "Base Deficit",
    "LPM O2",
    "fibrinogen",
    "magnesium",
    "lactate",
    "CPK",
    "BNP",
    "troponin - I",
    "CPK-MB",
    "phosphate",
    "salicylate",
    "Acetaminophen",
    "ethanol",
    "direct bilirubin",
    "Total CO2",
    "WBC's in urine",
    "urinary specific gravity",
    "bedside glucose",
    "Base Excess",
    "TSH",
    "folate",
    "ammonia",
    "Vitamin B12",
    "-bands",
    "LDL",
    "total cholesterol",
    "HDL",
    "triglycerides",
    "O2 Sat (%)",
    "Methemoglobin",
    "Carboxyhemoglobin",
    "ionized calcium",
    "prealbumin",
    "Vancomycin - trough",
    "TIBC",
    "Fe/TIBC Ratio",
    "Fe",
    "lipase",
    "CRP",
    "ESR",
    "LDH",
    "Vancomycin - random",
    "Tacrolimus-FK506",
    "Digoxin",
    "protein S",
    "protein C",
    "CRP-hs",
    "Respiratory Rate",
    "WBC's in cerebrospinal fluid",
    "protein - CSF",
    "glucose - CSF",
    "free T4",
    "haptoglobin",
    "reticulocyte count",
    "Ferritin",
    "WBC's in synovial fluid",
    "serum osmolality",
    "urinary osmolality",
    "transferrin",
    "24 h urine urea nitrogen",
    "myoglobin",
    "cortisol",
    "amylase",
    "Phenytoin",
    "prolactin",
    "Phenobarbital",
    "Tobramycin - random",
    "24 h urine protein",
    "Theophylline",
    "Gentamicin - random",
    "Lidocaine",
    "Lithium",
    "T3",
    "Gentamicin - peak",
    "Cyclosporin",
    "Vent Rate",
    "Carbamazepine",
    "Tobramycin - trough",
    "Tobramycin - peak",
    "T4",
    "Gentamicin - trough",
    "RPR titer",
    "Legionella pneumophila Ab",
    "T3RU",
    "PEEP",
    "CPK-MB INDEX",
    "MPV",
    "Temperature",
    "TV",
    "ANF/ANA",
    "troponin - T",
    "Pressure Support",
    "WBC's in body fluid",
    "Peak Airway/Pressure",
    "Clostridium difficile toxin A+B",
    "PTT ratio",
    "Mode",
    "Oxyhemoglobin",
    "Spontaneous Rate",
    "Device",
    "WBC's in pleural fluid",
    "Vancomycin - peak",
    "Site",
    "Pressure Control",
    "serum ketones",
    "O2 Content",
    "cd 4",
    "WBC's in peritoneal fluid",
    "WBC's in pericardial fluid",
    "Amikacin - trough",
    "Amikacin - random",
    "NAPA",
    "Procainamide",
    "Amikacin - peak",
    "Vent Other",
    "HSV 1&2 IgG AB titer",
    "HIV 1&2 AB",
    "HSV 1&2 IgG AB",
]


def _patient_has_timeseries_variable(
    patient: int, all_variables: list[str], vital_table: eICUTable
) -> np.typing.NDArray:
    """Returns a boolean array where True means the coresponding variable exists for this patient"""

    try:
        df = vital_table.where(f"patientunitstayid={patient}")

        var_exists = np.array([False for _ in all_variables])
        for i, var in enumerate(all_variables):
            var_df = df[var].dropna()
            var_exists[i] = var_df.shape[0] > 0

        return var_exists
    except Exception as err:
        print(f"Filtering failed on Patient {patient}")
        print(err)
        raise err


def filter_timeseries_variables(
    patients: list[int],
    all_variables: list[str],
    vital_table: eICUTable,
    min_percent: float,
    n_cpu: int = 1,
) -> list[str]:
    """Filter variables from vital tables (VitalPeriodic and VitalAperiodic depending on the given table)"""

    patient_var_matrix = np.array(
        parmap.map(
            _patient_has_timeseries_variable,
            patients,
            all_variables,
            vital_table,
            pm_processes=n_cpu,
        )
    )

    var_freq = patient_var_matrix.sum(axis=0) / len(patients)
    var_selected = var_freq >= min_percent

    return np.array(all_variables)[var_selected].tolist()


def filter_variables(
    patients: list[int],
    vital_periodic_table: eICUTable,
    vital_aperiodic_table: eICUTable,
    lab_table: eICUTable,
    min_percent: float,
    n_cpu: int = 1,
) -> tuple[list[str], list[str], list[str]]:
    """Returns a tuple containing valid variables for the vitalPeriodic, vitalAperiodic and lab table given the constraints"""

    valid_periodic = filter_timeseries_variables(
        patients, VITAL_PERIODIC_VARIABLES, vital_periodic_table, min_percent, n_cpu
    )

    valid_aperiodic = filter_timeseries_variables(
        patients, VITAL_APERIODIC_VARIABLES, vital_aperiodic_table, min_percent, n_cpu
    )

    valid_lab = filter_timeseries_variables(
        patients, LAB_VARIABLES, lab_table, min_percent, n_cpu
    )

    return (sorted(valid_periodic), sorted(valid_aperiodic), sorted(valid_lab))


def _compute_timeseries_quantiles(
    patients: list[int], quantiles: list[float], vars: list[str], table: eICUTable
):
    """Compute quantiles for vitalPeriodic or vitalAperiodic"""

    res_quantiles: dict[str, list[float]] = {}

    for var in vars:
        df = table.load(["patientunitstayid", var])

        # Use query instead of df.loc[patients, :] to avoid KeyError if patient doesn't exist in table
        df = df.query("patientunitstayid in @patients")
        col = typing.cast(Series, df[var])

        res_quantiles[var] = [float(col.quantile(q)) for q in quantiles]

    return res_quantiles


def compute_quantiles(
    patients: list[int],
    quantiles: list[float],
    vital_periodic_vars: list[str],
    vital_aperiodic_vars: list[str],
    lab_vars: list[str],
    vital_periodic_table: eICUTable,
    vital_aperiodic_table: eICUTable,
    lab_table: eICUTable,
) -> tuple[dict[str, list[float]], dict[str, list[float]], dict[str, list[float]]]:
    """Compute the given quantiles for all variables"""

    quantiles_periodic = _compute_timeseries_quantiles(
        patients, quantiles, vital_periodic_vars, vital_periodic_table
    )
    gc.collect()

    quantiles_aperiodic = _compute_timeseries_quantiles(
        patients, quantiles, vital_aperiodic_vars, vital_aperiodic_table
    )
    gc.collect()

    quantiles_lab = _compute_timeseries_quantiles(
        patients, quantiles, lab_vars, lab_table
    )
    gc.collect()

    return (quantiles_periodic, quantiles_aperiodic, quantiles_lab)
