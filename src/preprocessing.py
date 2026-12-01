"""Model-input pipeline: everything fitted here is learned on training folds only."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RARE_CATEGORY_SHARE = 0.01  # categories seen in < 1% of training rows are merged into one "infrequent" column

NUMERIC_FEATURES: tuple[str, ...] = (
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_diagnoses", "age_years", "num_med_changes", "num_meds_used",
)
# Utilisation counts with skew > 3: log1p for linear / distance models (outliers are kept)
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
    """Feature lists; `drugs` are the per-drug columns kept (see src.features.frequent_drugs)."""
    return FeatureSpec(NUMERIC_FEATURES, SKEWED_FEATURES, (*BASE_CATEGORICAL_FEATURES, *drugs))


def _one_hot() -> OneHotEncoder:
    return OneHotEncoder(
        min_frequency=RARE_CATEGORY_SHARE,
        handle_unknown="infrequent_if_exist",
        sparse_output=False,
    )


def build_preprocessor(spec: FeatureSpec, scale: bool) -> ColumnTransformer:
    """One-hot encode nominal features for every model.

    scale=True (logistic regression, kNN): log1p on skewed counts, then standardise all numeric
    features, because coefficients and distances depend on feature scale.
    scale=False (tree ensembles): numeric features pass through untouched; splits are
    invariant to monotone transforms, so log/scaling would change nothing.
    """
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
