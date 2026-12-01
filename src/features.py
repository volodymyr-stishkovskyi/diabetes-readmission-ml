"""Domain feature mappings."""
from __future__ import annotations

import pandas as pd

MISSING = "Missing"
OTHER = "Other"

# ICD-9 groups from Strack et al. (2014), Table 2. Ranges are inclusive on the
# integer part of the code; "Diabetes" is 250.xx only.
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
    """Map one ICD-9 code string (e.g. '250.83', '414', 'V57') to a clinical group.

    V codes (supplementary factors) and E codes (external causes) are not
    disease chapters, so they go to Other, as in Strack et al.
    """
    if code is None or pd.isna(code):
        return MISSING
    text = str(code).strip()
    if not text:
        return MISSING
    if text[0] in "VvEe":
        return OTHER
    value = float(text)
    if int(value) == 250:
        return "Diabetes"
    for group, low, high in ICD9_RANGES:
        if low <= int(value) <= high:
            return group
    return OTHER


def map_icd9(series: pd.Series) -> pd.Series:
    """Vectorised-enough mapping over a diag_* column (~700 unique codes, so map the uniques)."""
    lookup = {code: icd9_group(code) for code in series.dropna().unique()}
    return series.map(lookup).fillna(MISSING)
