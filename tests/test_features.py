import numpy as np
import pandas as pd
import pytest

from src.features import icd9_group, map_icd9


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("250", "Diabetes"),
        ("250.83", "Diabetes"),
        ("250.01", "Diabetes"),
        ("249", "Other"),  # secondary diabetes is not 250.xx
        ("414", "Circulatory"),
        ("390", "Circulatory"),
        ("459", "Circulatory"),
        ("785", "Circulatory"),
        ("786", "Respiratory"),
        ("787", "Digestive"),
        ("788", "Genitourinary"),
        ("486", "Respiratory"),
        ("571", "Digestive"),
        ("996", "Injury"),
        ("715", "Musculoskeletal"),
        ("599", "Genitourinary"),
        ("174", "Neoplasms"),
        ("780", "Other"),
        ("V57", "Other"),
        ("E909", "Other"),
        ("", "Missing"),
        (None, "Missing"),
        (np.nan, "Missing"),
    ],
)
def test_icd9_group_maps_strack_ranges(code: object, expected: str) -> None:
    assert icd9_group(code) == expected


def test_map_icd9_keeps_index_and_fills_missing() -> None:
    series = pd.Series(["250.4", np.nan, "V45"], index=[10, 11, 12])

    result = map_icd9(series)

    assert result.tolist() == ["Diabetes", "Missing", "Other"]
    assert result.index.tolist() == [10, 11, 12]
