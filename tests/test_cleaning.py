import numpy as np
import pandas as pd

from src.cleaning import UNKNOWN, clean_encounters, code_labels
from src.features import DRUG_COLUMNS, add_engineered_features, age_band_to_years, frequent_drugs

ID_MAPS = {
    "admission_type_id": pd.Series({1: "Emergency", 6: "NULL"}),
    "discharge_disposition_id": pd.Series({1: "Discharged to home", 11: "Expired", 13: "Hospice / home", 18: "NULL"}),
    "admission_source_id": pd.Series({7: "Emergency Room", 17: "NULL"}),
}


def make_raw(**overrides: list) -> pd.DataFrame:
    rows = 4
    base = {
        "encounter_id": range(rows),
        "patient_nbr": [1, 1, 2, 3],
        "race": ["Caucasian", np.nan, "AfricanAmerican", "Caucasian"],
        "gender": ["Female", "Male", "Female", "Male"],
        "age": ["[70-80)"] * rows,
        "weight": [np.nan] * rows,
        "admission_type_id": [1, 6, 1, 1],
        "discharge_disposition_id": [1, 18, 1, 1],
        "admission_source_id": [7, 17, 7, 7],
        "payer_code": [np.nan, "MC", "MC", "MC"],
        "medical_specialty": ["Cardiology", np.nan, np.nan, "Surgery"],
        "diag_1": ["250.83", "414", "V57", np.nan],
        "diag_2": ["414"] * rows,
        "diag_3": ["786"] * rows,
        **{drug: ["No"] * rows for drug in DRUG_COLUMNS},
        "readmitted": ["NO", "<30", ">30", "NO"],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_clean_removes_expired_hospice_and_invalid_gender() -> None:
    raw = make_raw(discharge_disposition_id=[1, 11, 13, 1], gender=["Female", "Male", "Male", "Unknown/Invalid"])

    cleaned, log = clean_encounters(raw, ID_MAPS)

    assert len(cleaned) == 1
    assert [step.rows_after for step in log] == [4, 2, 1, 1, 1, 1]


def test_clean_fills_unknown_and_labels_codes() -> None:
    cleaned, _ = clean_encounters(make_raw(), ID_MAPS)

    assert cleaned["race"].tolist()[1] == UNKNOWN
    assert cleaned["payer_code"].tolist()[0] == UNKNOWN
    assert cleaned["admission_type_id"].tolist() == ["1: Emergency", UNKNOWN, "1: Emergency", "1: Emergency"]
    assert cleaned["discharge_disposition_id"].tolist()[1] == UNKNOWN
    assert cleaned[["race", "payer_code", "medical_specialty"]].notna().all().all()


def test_clean_groups_diagnoses_and_drops_columns() -> None:
    cleaned, _ = clean_encounters(make_raw(), ID_MAPS)

    assert cleaned["diag_1_group"].tolist() == ["Diabetes", "Circulatory", "Other", "Missing"]
    assert {"weight", "examide", "citoglipton", "diag_1", "diag_2", "diag_3"}.isdisjoint(cleaned.columns)


def test_clean_does_not_mutate_input() -> None:
    raw = make_raw()
    snapshot = raw.copy()

    clean_encounters(raw, ID_MAPS)

    pd.testing.assert_frame_equal(raw, snapshot)


def test_code_labels_truncates_and_collapses_placeholders() -> None:
    labels = code_labels(pd.Series({1: "Discharged to home", 25: "Not Mapped", 9: "Not Available"}))

    assert labels == {1: "1: Discharged to home", 25: UNKNOWN, 9: UNKNOWN}


def test_age_band_to_years_uses_midpoint() -> None:
    assert age_band_to_years(pd.Series(["[0-10)", "[70-80)", "[90-100)"])).tolist() == [5, 75, 95]


def test_engineered_features_count_changes_and_use() -> None:
    raw = make_raw(
        number_outpatient=[0, 1, 2, 0], number_emergency=[0, 0, 1, 0], number_inpatient=[3, 0, 0, 0],
        insulin=["Up", "Steady", "No", "Down"], metformin=["Steady", "No", "No", "Up"],
    )

    result = add_engineered_features(raw)

    assert result["total_visits"].tolist() == [3, 1, 3, 0]
    assert result["num_med_changes"].tolist() == [1, 0, 0, 2]
    assert result["num_meds_used"].tolist() == [2, 1, 0, 2]
    assert "age_years" not in raw.columns


def test_frequent_drugs_applies_share_threshold() -> None:
    raw = make_raw(insulin=["Up", "Steady", "No", "No"], metformin=["No", "No", "No", "Steady"])

    assert frequent_drugs(raw, min_share=0.5) == ["insulin"]


def test_engineered_features_work_after_cleaning_dropped_constant_drugs() -> None:
    cleaned, _ = clean_encounters(make_raw(insulin=["Up", "No", "No", "No"]), ID_MAPS)

    result = add_engineered_features(
        cleaned.assign(number_outpatient=0, number_emergency=0, number_inpatient=0)
    )

    assert result["num_med_changes"].tolist() == [1, 0, 0, 0]
