"""Bivariate analysis helpers: readmission rate per category, chi-square, single-feature AUC."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score

Z_95 = 1.959964


def wilson_interval(successes: np.ndarray, n: np.ndarray, z: float = Z_95) -> tuple[np.ndarray, np.ndarray]:
    """95% Wilson score interval for a binomial proportion (stable for small n and rates near 0)."""
    successes = np.asarray(successes, dtype=float)
    n = np.asarray(n, dtype=float)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return np.clip(centre - half, 0, 1), np.clip(centre + half, 0, 1)


def rate_by(df: pd.DataFrame, feature: str, target: str = "target") -> pd.DataFrame:
    """Readmission rate, count and 95% Wilson CI for every value of `feature`."""
    grouped = df.groupby(feature, observed=True, dropna=False)[target].agg(["sum", "count"])
    low, high = wilson_interval(grouped["sum"].to_numpy(), grouped["count"].to_numpy())
    return grouped.assign(
        rate=grouped["sum"] / grouped["count"], ci_low=low, ci_high=high
    ).rename(columns={"sum": "positives", "count": "n"})


def cramers_v(confusion: pd.DataFrame) -> float:
    """Effect size for a chi-square test; unlike the p-value it does not grow with n."""
    chi2 = chi2_contingency(confusion, correction=False)[0]
    n = confusion.to_numpy().sum()
    k = min(confusion.shape) - 1
    return float(np.sqrt(chi2 / (n * k)))


def chi_square_table(df: pd.DataFrame, features: list[str], target: str = "target") -> pd.DataFrame:
    """Chi-square test of independence and Cramer's V for each categorical feature vs target."""
    rows = []
    for feature in features:
        confusion = pd.crosstab(df[feature].fillna("Missing"), df[target])
        chi2, p_value, dof, _ = chi2_contingency(confusion, correction=False)
        rows.append(
            {
                "feature": feature,
                "categories": confusion.shape[0],
                "chi2": chi2,
                "dof": dof,
                "p_value": p_value,
                "cramers_v": cramers_v(confusion),
            }
        )
    return pd.DataFrame(rows).sort_values("cramers_v", ascending=False).reset_index(drop=True)


def single_feature_auc(df: pd.DataFrame, features: list[str], target: str = "target") -> pd.DataFrame:
    """ROC-AUC of each numeric feature used alone as a risk score.

    Direction-free (max(AUC, 1 - AUC)): 0.5 = no signal, 1.0 = perfect separation.
    """
    rows = []
    for feature in features:
        auc = roc_auc_score(df[target], df[feature])
        rows.append(
            {
                "feature": feature,
                "mean_readmitted": df.loc[df[target] == 1, feature].mean(),
                "mean_not_readmitted": df.loc[df[target] == 0, feature].mean(),
                "auc": max(auc, 1 - auc),
            }
        )
    return pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)
