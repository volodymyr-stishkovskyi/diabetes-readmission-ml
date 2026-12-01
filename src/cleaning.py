"""Row/column cleaning of the raw encounters table, logged step by step for the report."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from src.features import map_icd9

UNKNOWN = "Unknown"
# Expired (11, 19, 20, 21) or discharged to hospice (13, 14): cannot be readmitted, or
# end-of-life care where preventing readmission is not the goal.
EXCLUDED_DISCHARGE: frozenset[int] = frozenset({11, 13, 14, 19, 20, 21})
UNKNOWN_CODE_DESCRIPTIONS: frozenset[str] = frozenset({"NULL", "Not Mapped", "Not Available", "Unknown/Invalid"})
CODE_COLUMNS: tuple[str, ...] = ("admission_type_id", "discharge_disposition_id", "admission_source_id")
DROP_COLUMNS: tuple[str, ...] = ("weight", "examide", "citoglipton")
FILL_UNKNOWN_COLUMNS: tuple[str, ...] = ("race", "payer_code", "medical_specialty")
DIAG_COLUMNS: tuple[str, ...] = ("diag_1", "diag_2", "diag_3")
CODE_LABEL_LENGTH = 32


@dataclass(frozen=True)
class CleaningStep:
    name: str
    reason: str
    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int


def code_labels(mapping: pd.Series) -> dict[int, str]:
    """id -> 'id: description' (readable one-hot names); placeholder codes -> 'Unknown'."""
    labels = {}
    for code, description in mapping.items():
        text = str(description).strip()
        labels[int(code)] = UNKNOWN if text in UNKNOWN_CODE_DESCRIPTIONS else f"{code}: {text[:CODE_LABEL_LENGTH]}"
    return labels


def _drop_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=list(DROP_COLUMNS))


def _drop_excluded_discharge(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE)]


def _drop_invalid_gender(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["gender"] != "Unknown/Invalid"]


def _fill_unknown(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(**{col: df[col].fillna(UNKNOWN) for col in FILL_UNKNOWN_COLUMNS})


def _group_diagnoses(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(**{f"{col}_group": map_icd9(df[col]) for col in DIAG_COLUMNS}).drop(columns=list(DIAG_COLUMNS))


def clean_encounters(
    raw: pd.DataFrame, id_maps: dict[str, pd.Series]
) -> tuple[pd.DataFrame, list[CleaningStep]]:
    """Apply every cleaning step to a copy of `raw`; return the result and a log of row/column counts."""

    def label_codes(df: pd.DataFrame) -> pd.DataFrame:
        return df.assign(**{col: df[col].map(code_labels(id_maps[col])).fillna(UNKNOWN) for col in CODE_COLUMNS})

    steps: list[tuple[str, str, Callable[[pd.DataFrame], pd.DataFrame]]] = [
        ("Drop weight, examide, citoglipton",
         "weight 96.9% missing; examide and citoglipton are constant ('No')", _drop_columns),
        ("Remove expired / hospice discharges",
         "codes 11,13,14,19,20,21: the patient cannot be readmitted or is in end-of-life care",
         _drop_excluded_discharge),
        ("Remove gender 'Unknown/Invalid'", "3 records with an invalid value", _drop_invalid_gender),
        ("Missing race / payer / specialty -> 'Unknown'",
         "missingness itself is informative and too large to drop rows", _fill_unknown),
        ("Admission / discharge / source ids -> labelled categories",
         "integer codes are nominal; NULL / Not Mapped / Not Available collapse into 'Unknown'", label_codes),
        ("ICD-9 diagnoses -> 9 clinical groups",
         "~700 codes per column are too sparse; grouping follows Strack et al. (2014)", _group_diagnoses),
    ]
    log: list[CleaningStep] = []
    df = raw
    for name, reason, step in steps:
        after = step(df)
        log.append(CleaningStep(name, reason, len(df), len(after), df.shape[1], after.shape[1]))
        df = after
    return df.reset_index(drop=True), log
