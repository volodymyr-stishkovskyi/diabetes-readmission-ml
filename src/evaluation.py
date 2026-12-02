"""Cross-validation on fixed folds, threshold metrics and patient-level bootstrap."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

Metric = Callable[[np.ndarray, np.ndarray], float]
Split = tuple[np.ndarray, np.ndarray]
N_BOOTSTRAP = 1000
SEED = 42


@dataclass(frozen=True)
class CVResult:
    folds: pd.DataFrame  # one row per fold: metrics, fit / predict seconds
    oof_proba: np.ndarray  # out-of-fold predicted probability for every training row


def binary_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Ranking metrics (threshold-free) plus class-1 metrics at `threshold`."""
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "recall": recall_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "accuracy": accuracy_score(y_true, pred),
    }


def cross_validate_model(model: BaseEstimator, X: pd.DataFrame, y: pd.Series, splits: Sequence[Split]) -> CVResult:
    """Fit a fresh clone per fold; the whole pipeline (incl. encoding) is re-fitted on each training fold."""
    oof = np.full(len(y), np.nan)
    rows = []
    for fold, (train_idx, val_idx) in enumerate(splits):
        estimator = clone(model)
        start = perf_counter()
        estimator.fit(X.iloc[train_idx], y.iloc[train_idx])
        fit_seconds = perf_counter() - start
        start = perf_counter()
        proba = estimator.predict_proba(X.iloc[val_idx])[:, 1]
        predict_seconds = perf_counter() - start
        oof[val_idx] = proba
        rows.append({
            "fold": fold,
            **binary_metrics(y.iloc[val_idx].to_numpy(), proba),
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds,
            "n_val": len(val_idx),
        })
    return CVResult(pd.DataFrame(rows), oof)


def summarise_folds(folds: pd.DataFrame, metrics: Sequence[str]) -> dict[str, float]:
    """mean and std over folds, flattened as '<metric>_mean' / '<metric>_std'."""
    summary = {}
    for metric in metrics:
        summary[f"{metric}_mean"] = folds[metric].mean()
        summary[f"{metric}_std"] = folds[metric].std(ddof=1)
    return summary


def patient_bootstrap_indices(groups: Sequence, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> Iterator[np.ndarray]:
    """Yield row indices of bootstrap samples drawn by *patient*, keeping all of a patient's rows together.

    Rows of one patient are correlated, so resampling rows would understate the variance.
    """
    codes, uniques = pd.factorize(np.asarray(groups))
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes)
    starts = np.cumsum(counts) - counts
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        sampled = rng.integers(0, len(uniques), len(uniques))
        lengths = counts[sampled]
        # position of every row of every sampled patient inside `order`, without a Python loop
        offsets = np.repeat(starts[sampled] - (np.cumsum(lengths) - lengths), lengths)
        yield order[np.arange(lengths.sum()) + offsets]


def bootstrap_ci(
    y_true: np.ndarray, proba: np.ndarray, groups: Sequence, metric: Metric,
    n_boot: int = N_BOOTSTRAP, seed: int = SEED, alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Point estimate and percentile (1 - alpha) CI of `metric` under patient-level bootstrap."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    scores = [metric(y_true[idx], proba[idx]) for idx in patient_bootstrap_indices(groups, n_boot, seed)]
    low, high = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return metric(y_true, proba), float(low), float(high)


def paired_bootstrap(
    y_true: np.ndarray, proba_a: np.ndarray, proba_b: np.ndarray, groups: Sequence, metric: Metric,
    n_boot: int = N_BOOTSTRAP, seed: int = SEED, alpha: float = 0.05,
) -> dict[str, float]:
    """Difference metric(a) - metric(b) on the *same* resampled patients; two-sided bootstrap p-value."""
    y_true, proba_a, proba_b = map(np.asarray, (y_true, proba_a, proba_b))
    diffs = np.array([
        metric(y_true[idx], proba_a[idx]) - metric(y_true[idx], proba_b[idx])
        for idx in patient_bootstrap_indices(groups, n_boot, seed)
    ])
    low, high = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    p_value = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {
        "difference": metric(y_true, proba_a) - metric(y_true, proba_b),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value": float(p_value),
    }


def cost_curve(
    y_true: np.ndarray, proba: np.ndarray, thresholds: np.ndarray, cost_fn: float, cost_fp: float
) -> pd.DataFrame:
    """Confusion counts and expected misclassification cost per patient for every threshold.

    A patient is flagged when proba >= threshold. Correct decisions cost 0; the cost of the
    intervention itself is folded into cost_fp (an unnecessary follow-up for a patient who would
    not have returned).
    """
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    positives = y_true == 1
    rows = []
    for threshold in thresholds:
        flagged = proba >= threshold
        tp = int((flagged & positives).sum())
        fp = int((flagged & ~positives).sum())
        fn = int((~flagged & positives).sum())
        rows.append({
            "threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": len(y_true) - tp - fp - fn,
            "flagged_share": flagged.mean(),
            "recall": tp / positives.sum(),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "cost_per_patient": (cost_fn * fn + cost_fp * fp) / len(y_true),
        })
    return pd.DataFrame(rows)


def cost_optimal_threshold(
    y_true: np.ndarray, proba: np.ndarray, thresholds: np.ndarray, cost_fn: float, cost_fp: float
) -> pd.Series:
    """Row of `cost_curve` with the lowest expected cost (first one on ties)."""
    curve = cost_curve(y_true, proba, thresholds, cost_fn, cost_fp)
    return curve.loc[curve["cost_per_patient"].idxmin()]
