from __future__ import annotations

import pandas as pd

MISSING = "Missing"
OTHER = "Other"

# Strack et al. (2014), Table 2: inclusive ranges on the integer part; Diabetes is 250.xx only
ICD9_RANGES: tuple[tuple[str, int, int], ...] = (
    ("Circulatory", 390, 459),
    ("Circulatory", 785, 785),
    ("Respiratory", 460, 519),
    ("Respiratory", 786, 786),
    ("Digestive", 520, 579),
    ("Digestive", 787, 787),
    ("Injury", 800, 999),
    ("Musculoskeletal", 710, 739),
    ("Genitourinary", 580, 629),
    ("Genitourinary", 788, 788),
    ("Neoplasms", 140, 239),
)


def icd9_group(code: object) -> str:
    if code is None or pd.isna(code):
        return MISSING
    text = str(code).strip()
    if not text:
        return MISSING
    if text[0] in "VvEe":  # supplementary / external-cause codes, as in Strack et al.
        return OTHER
    value = float(text)
    if int(value) == 250:
        return "Diabetes"
    for group, low, high in ICD9_RANGES:
        if low <= int(value) <= high:
            return group
    return OTHER


def map_icd9(series: pd.Series) -> pd.Series:
    lookup = {code: icd9_group(code) for code in series.dropna().unique()}
    return series.map(lookup).fillna(MISSING)


DRUG_COLUMNS: tuple[str, ...] = (
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
    "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
    "troglitazone", "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
)
VISIT_COLUMNS: tuple[str, ...] = ("number_outpatient", "number_emergency", "number_inpatient")
DOSE_CHANGED = ("Up", "Down")


def age_band_to_years(band: pd.Series) -> pd.Series:
    bounds = band.str.extract(r"\[(\d+)-(\d+)\)").astype(int)
    return (bounds[0] + bounds[1]) / 2


def present_drugs(df: pd.DataFrame) -> list[str]:
    return [d for d in DRUG_COLUMNS if d in df.columns]


def frequent_drugs(df: pd.DataFrame, min_share: float = 0.01) -> list[str]:
    return [d for d in present_drugs(df) if (df[d] != "No").mean() >= min_share]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Counts use every drug column, so rare drugs not kept as columns still contribute."""
    drugs = df[present_drugs(df)]
    return df.assign(
        age_years=age_band_to_years(df["age"]),
        total_visits=df[list(VISIT_COLUMNS)].sum(axis=1),
        num_med_changes=drugs.isin(DOSE_CHANGED).sum(axis=1),
        num_meds_used=(drugs != "No").sum(axis=1),
    )
