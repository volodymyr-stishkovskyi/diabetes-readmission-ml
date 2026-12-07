from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RARE_CATEGORY_SHARE = 0.01

NUMERIC_FEATURES: tuple[str, ...] = (
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_diagnoses", "age_years", "num_med_changes", "num_meds_used",
)
SKEWED_FEATURES: tuple[str, ...] = ("number_outpatient", "number_emergency", "number_inpatient", "total_visits")
BASE_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "race", "gender", "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "payer_code", "medical_specialty", "diag_1_group", "diag_2_group", "diag_3_group",
    "max_glu_serum", "A1Cresult", "change", "diabetesMed",
)


@dataclass(frozen=True)
class FeatureSpec:
    numeric: tuple[str, ...]
    skewed: tuple[str, ...]
    categorical: tuple[str, ...]

    @property
    def all(self) -> list[str]:
        return [*self.numeric, *self.skewed, *self.categorical]


def make_feature_spec(drugs: list[str]) -> FeatureSpec:
    return FeatureSpec(NUMERIC_FEATURES, SKEWED_FEATURES, (*BASE_CATEGORICAL_FEATURES, *drugs))


def _one_hot() -> OneHotEncoder:
    return OneHotEncoder(
        min_frequency=RARE_CATEGORY_SHARE,
        handle_unknown="infrequent_if_exist",
        sparse_output=False,
    )


def build_preprocessor(spec: FeatureSpec, scale: bool) -> ColumnTransformer:
    """scale=True (LR, kNN): log1p + standardise, as coefficients and distances depend on scale.
    scale=False (trees): pass-through, since splits ignore monotone transforms."""
    if scale:
        numeric = StandardScaler()
        skewed = Pipeline([
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ])
    else:
        numeric = "passthrough"
        skewed = "passthrough"
    return ColumnTransformer(
        [
            ("num", numeric, list(spec.numeric)),
            ("skewed", skewed, list(spec.skewed)),
            ("cat", _one_hot(), list(spec.categorical)),
        ],
        verbose_feature_names_out=False,
    )
