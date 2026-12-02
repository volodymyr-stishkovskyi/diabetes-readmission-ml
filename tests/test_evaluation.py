import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.evaluation import (
    binary_metrics,
    bootstrap_ci,
    cost_curve,
    cost_optimal_threshold,
    cross_validate_model,
    paired_bootstrap,
    patient_bootstrap_indices,
)


def test_binary_metrics_at_threshold() -> None:
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.6, 0.4, 0.9])

    m = binary_metrics(y, proba, threshold=0.5)

    assert m["recall"] == 0.5
    assert m["precision"] == 0.5
    assert m["accuracy"] == 0.5
    assert m["roc_auc"] == 0.75


def test_patient_bootstrap_keeps_patients_whole() -> None:
    groups = np.array(["a", "a", "a", "b", "c", "c"])

    for idx in patient_bootstrap_indices(groups, n_boot=50, seed=0):
        sampled = pd.Series(groups[idx]).value_counts()
        # each draw of a patient brings all of its rows, so counts are multiples of its size
        assert sampled.get("a", 0) % 3 == 0
        assert sampled.get("c", 0) % 2 == 0
        assert len(idx) >= 3


def test_bootstrap_ci_brackets_point_estimate() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    proba = np.clip(y * 0.3 + rng.random(400) * 0.7, 0, 1)
    groups = np.arange(400) // 2

    point, low, high = bootstrap_ci(y, proba, groups, roc_auc_score, n_boot=200)

    assert low <= point <= high
    assert 0.5 < low


def test_paired_bootstrap_identical_models_has_no_difference() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    proba = rng.random(200)

    result = paired_bootstrap(y, proba, proba, np.arange(200), roc_auc_score, n_boot=100)

    assert result["difference"] == 0
    assert result["p_value"] == 1.0


def test_cross_validate_fills_every_oof_row() -> None:
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"x": rng.normal(size=100)})
    y = pd.Series((X["x"] + rng.normal(scale=0.5, size=100) > 0).astype(int))
    splits = [(np.arange(50, 100), np.arange(50)), (np.arange(50), np.arange(50, 100))]

    result = cross_validate_model(LogisticRegression(), X, y, splits)

    assert not np.isnan(result.oof_proba).any()
    assert len(result.folds) == 2
    assert {"roc_auc", "pr_auc", "fit_seconds"} <= set(result.folds.columns)


def test_cost_curve_counts_and_cost() -> None:
    y = np.array([1, 1, 0, 0, 0])
    proba = np.array([0.9, 0.2, 0.6, 0.1, 0.05])

    row = cost_curve(y, proba, np.array([0.5]), cost_fn=10, cost_fp=1).iloc[0]

    assert (row.tp, row.fp, row.fn, row.tn) == (1, 1, 1, 2)
    assert row.cost_per_patient == (10 * 1 + 1 * 1) / 5


def test_cost_optimal_threshold_lowers_threshold_when_misses_are_expensive() -> None:
    y = np.array([1, 1, 0, 0, 0, 0])
    proba = np.array([0.9, 0.3, 0.5, 0.4, 0.1, 0.05])
    grid = np.linspace(0, 1, 101)

    cheap_misses = cost_optimal_threshold(y, proba, grid, cost_fn=1, cost_fp=1)
    expensive_misses = cost_optimal_threshold(y, proba, grid, cost_fn=10, cost_fp=1)

    assert expensive_misses.threshold < cheap_misses.threshold
    assert expensive_misses.recall == 1.0
