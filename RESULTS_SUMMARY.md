# Results summary (material for the report)

All numbers come from `notebooks/diabetes_readmission.ipynb` (run with `random_state=42`) and the CSV files in
`results/`. Timings were measured on an 8-core Intel i9-9880H laptop and varied by up to 2.6x between runs (machine load);
the *ranking* of the models is stable. Quote ratios and orders of magnitude, not exact milliseconds.

## 1. Problem

- **Task:** supervised binary classification. For each inpatient encounter of a diabetic patient, predict at
  discharge whether the patient is readmitted within 30 days (`readmitted == "<30"` → 1; `"NO"`, `">30"` → 0).
- **Business case:** 30-day readmissions are a quality indicator and are financially penalised in the US by the
  Hospital Readmissions Reduction Program (HRRP). A risk score at discharge lets a hospital target follow-up calls,
  early clinic visits and medication reviews at the patients most likely to return.
- **Requirements:** rank patients by risk (ROC-AUC, PR-AUC); high recall at acceptable precision (FN costs more than
  FP); honest generalisation to *new patients* (grouped split); explainable; cheap to score.

## 2. Data before and after cleaning

| Stage | Encounters | Patients | Columns | Positive rate |
|---|---|---|---|---|
| Raw (UCI id 296) | 101,766 | 71,518 | 50 (47 features + 2 ids + label) | 11.16% |
| After cleaning | 99,340 | 69,987 | 47 | 11.39% |
| Train (80% of patients) | 79,567 | 55,989 | 34 inputs → 130 encoded features | 11.40% |
| Test (20% of patients) | 19,773 | 13,998 | same | 11.35% |

**What was removed or transformed, and why**

| Step | Rows removed | Reason |
|---|---|---|
| Drop `weight`, `examide`, `citoglipton` | 0 | `weight` 96.9% missing; the two drugs are constant |
| Remove discharge codes 11, 13, 14, 19, 20, 21 (expired / hospice) | 2,423 | expired patients cannot be readmitted (rate 0%); hospice is end-of-life care (rates 4.8%, 6.5%) |
| Remove `gender = Unknown/Invalid` | 3 | invalid value |
| Missing `race`, `payer_code`, `medical_specialty` → `Unknown` | 0 | 2.2%, 39.6%, 49.1% missing; missingness is informative, imputation would invent data |
| Admission / discharge / source ids → `id: description`; NULL / Not Mapped / Not Available → `Unknown` | 0 | integer codes are nominal, not numeric |
| ICD-9 `diag_1/2/3` (716 / 748 / 789 codes) → 9 groups (Strack et al., 2014) + Missing | 0 | 321–393 codes per column occur < 10 times; grouping matches Strack's shares (Circulatory 29.9% vs 30.6%) |
| `age` band → `age_years` (midpoint) | 0 | ordinal, one numeric column |
| New: `total_visits`, `num_meds_used`, `num_med_changes` | 0 | utilisation and treatment complexity; keeps the signal of 13 rare drugs |
| Rare categories (< 1% of training rows) → one `infrequent` column | 0 | learned inside each CV fold (no leakage) |
| Outliers kept; `log1p` + standardisation for LR / kNN only | 0 | real values, and they are the high-risk patients (see EDA) |

## 3. Key EDA findings

- **Imbalance:** 11.2% positive (8:1); a model that always says "no" is 88.6–88.8% accurate and useless.
- **Repeated patients:** 23.5% of patients have more than one encounter; they account for 46.2% of encounters
  (maximum 40 per patient) → split and cross-validate by `patient_nbr`.
- **Every attribute alone is weak:** best single numeric feature `number_inpatient` ROC-AUC 0.61; the other seven
  0.51–0.55. Largest Cramér's V 0.12 (discharge disposition), all other nominal attributes < 0.06; `gender` not
  associated (chi-square p = 0.54). With ~100k rows 16 of 17 nominal attributes are "significant" (p < 0.01), so effect
  size matters more than p-values.
- **Signals are real and clinically sensible:** readmission rate 8.4% with no prior inpatient stay vs 36.4% with 5+;
  9.3% after discharge home vs 27.7% after transfer to another rehabilitation facility; HbA1c result almost flat
  (9.7–11.4%).
- **Low redundancy:** largest Spearman correlation between numeric attributes ρ = 0.47 (`time_in_hospital` vs
  `num_medications`).
- **Outliers (IQR rule):** encounters beyond the fence of `number_inpatient` (6.9%) are readmitted 26.4% vs 10.3%;
  for `total_visits` 26.0% vs 10.7%. For `number_outpatient` / `number_emergency` Q1 = Q3 = 0, so IQR flags every
  patient with any visit, i.e. the rule is meaningless for zero-inflated counts.
- **Conclusion → multivariate model:** risk is the sum and interaction of many weak signals.

## 4. Models and metrics

Same 5 `StratifiedGroupKFold` folds for every model (CV on training patients); test = 20% of patients, used once;
95% CI from 1,000 patient-level bootstrap resamples (so the smallest reportable p-value is < 0.002). Metrics at threshold 0.5 unless stated.

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC [95% CI] | Test PR-AUC [95% CI] | Recall@0.5 | Precision@0.5 | Accuracy@0.5 | Train ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Dummy (prior) | 0.500 ± 0.000 | 0.114 ± 0.000 | 0.500 | 0.113 [0.108, 0.119] | 0.000 | 0.000 | 0.887 | 0.500 |
| Logistic Regression | 0.661 ± 0.005 | 0.203 ± 0.007 | 0.670 [0.657, 0.683] | 0.212 [0.194, 0.232] | 0.573 | 0.184 | 0.662 | 0.669 |
| Random Forest | 0.670 ± 0.004 | 0.222 ± 0.009 | 0.679 [0.665, 0.692] | 0.237 [0.214, 0.264] | 0.439 | 0.215 | 0.754 | 0.935 |
| **XGBoost (chosen)** | **0.673 ± 0.004** | **0.227 ± 0.011** | **0.680 [0.667, 0.693]** | **0.242 [0.218, 0.270]** | 0.573 | 0.188 | 0.670 | 0.728 |
| kNN, k = 1601 (rejected) | 0.647 ± 0.007 | 0.200 ± 0.010 | 0.657 [0.642, 0.671] | 0.213 [0.190, 0.240] | 0.000 | 0.000 | 0.887 | — |

Tuned settings (`RandomizedSearchCV`, PR-AUC, grouped folds): Random Forest 400 trees, max_depth 16,
min_samples_leaf 5, max_features 0.2; XGBoost 200 trees, learning_rate 0.05, max_depth 5, min_child_weight 10,
subsample 0.7, colsample_bytree 0.7, reg_lambda 5, `scale_pos_weight` = 7.77.

**Significance (paired bootstrap on test patients, 1,000 resamples):**

| Comparison | Δ PR-AUC [95% CI] | p | Δ ROC-AUC [95% CI] | p | CV folds won |
|---|---|---|---|---|---|
| XGBoost − Random Forest | +0.005 [−0.002, +0.012] | 0.14 | +0.002 [−0.003, +0.006] | 0.43 | 4/5 |
| XGBoost − Logistic Regression | +0.030 [+0.019, +0.043] | < 0.002 | +0.010 [+0.005, +0.014] | < 0.002 | 5/5 |
| Random Forest − Logistic Regression | +0.025 [+0.013, +0.037] | < 0.002 | +0.008 [+0.002, +0.015] | 0.018 | 5/5 |
| XGBoost − kNN | +0.029 [+0.019, +0.039] | < 0.002 | +0.024 [+0.016, +0.031] | < 0.002 | — |
| Logistic Regression − kNN | −0.001 [−0.013, +0.010] | 0.87 | +0.014 [+0.006, +0.021] | < 0.002 | — |

**Computational cost** (full training set; latency = scoring 1,000 patients, median of 5 repetitions; range over
four full runs):

| Model | Fit time | Latency / 1,000 patients | Relative to XGBoost | Model size |
|---|---|---|---|---|
| Logistic Regression | 3–5 s | 23–47 ms | 0.8–0.9x | 0.01 MB |
| Random Forest | 17–22 s | 150–390 ms | 5–7x | 133 MB |
| XGBoost | 3–5 s | 26–53 ms | 1x | 0.5 MB |
| kNN (k = 1601) | 3–4 s (just stores data) | 1.0–2.4 s | 30–46x | 83 MB (the training matrix) |

(Roughly 20–35 ms of every latency is the shared pre-processing step.)

**Why XGBoost:** best CV and test PR-AUC / ROC-AUC; significantly better than LR and kNN; statistically tied with
Random Forest, but ~260x smaller, ~4–7x faster to train, 5–7x faster to score and with a much smaller train/test gap
(0.73 vs 0.68 against 0.93 vs 0.68).

**Accuracy is misleading:** the dummy model has the highest accuracy (0.887) and zero recall.

**Over-fitting:** Random Forest train ROC-AUC 0.935 vs test 0.679 (deep trees memorise training encounters, but CV
and test agree, so generalisation is unaffected); XGBoost 0.728 vs 0.680; Logistic Regression 0.669 vs 0.670 (no gap =
high bias: a linear model cannot represent the interactions).

## 5. Naive vs grouped split

| Model | CV ROC-AUC grouped → naive | CV PR-AUC grouped → naive | Hold-out ROC-AUC grouped → naive |
|---|---|---|---|
| Logistic Regression | 0.6613 → 0.6623 (+0.001) | 0.2034 → 0.2044 (+0.001) | 0.6705 → 0.6688 (−0.002) |
| Random Forest | 0.6700 → 0.6711 (+0.001) | 0.2223 → 0.2251 (+0.003) | 0.6786 → 0.6725 (−0.006) |
| XGBoost | 0.6727 → 0.6725 (−0.000) | 0.2266 → 0.2263 (−0.000) | 0.6802 → 0.6790 (−0.001) |
| Random Forest, fully grown | 0.6579 → 0.6609 (+0.003) | 0.2073 → 0.2150 (+0.008) | 0.6663 → 0.6573 (−0.009) |

- In the naive hold-out, 41.6% of test encounters belong to a patient who is also in the training set.
- **Finding: leakage is small on this dataset.** CV inflation ≤ +0.003 ROC-AUC / +0.008 PR-AUC, largest for the
  fully grown forest (the model that memorises most). Hold-out differences use a different test set and are within
  the test CI (±0.013), i.e. noise.
- Why small: three quarters of patients have one encounter; no patient identifier among the features; a patient's
  encounters differ in the predictive features (prior visits grow, the label changes).
- The grouped protocol is still correct (free, answers "does it work for a new patient?", and the bias direction
  grows with model flexibility). This is a result where the expectation was tested and **not** confirmed — good material
  for the critical-evaluation section.

## 6. Cost-based threshold (XGBoost, chosen on out-of-fold training predictions)

Assumed FN:FP = 10:1 (illustration: ~$15,000 per readmission (Weiss and Jiang, 2021) × ~20% preventable by
follow-up ≈ $3,000 vs ~$300 per follow-up; an assumption, hence the sensitivity analysis).

| FN:FP | Threshold | Test recall | Test precision | Patients flagged | Cost saving vs best no-model policy |
|---|---|---|---|---|---|
| 2:1 | 0.760 | 7.8% | 42.6% | 2.1% | 2.5% |
| 5:1 | 0.585 | 37.3% | 24.2% | 17.4% | 14.0% |
| **10:1** | **0.415** | **77.4%** | **15.3%** | **57.5%** | **16.1%** |
| 20:1 | 0.265 | 97.7% | 12.1% | 91.9% | 3.1% |
| 50:1 | 0.135 | 100.0% | 11.4% | 99.8% | 0.0% |

- At 10:1 on test: TN 7,905, FP 9,624, FN 508, TP 1,736 (fig19). Default 0.5 would give recall 57.3% and cost 0.767 per patient (13.5% saving, vs 16.1% at 0.415).
- With `scale_pos_weight` = 7.77 the default 0.5 threshold already implies FN:FP ≈ 7.8:1, so most of the saving
  comes from the model itself; the threshold makes the ratio explicit.
- The saving is large only around 5:1–10:1 (14–16%); at 2:1 and 20:1 it is about 3%, at 50:1 it is gone; the operating point must be agreed with the
  hospital (costs and follow-up capacity: 57% of discharges flagged may be too many).
- **Calibration:** raw class-weighted scores average 0.45 against an observed rate of 0.11 (Brier 0.215). Isotonic
  regression fitted on OOF predictions → mean 0.114, Brier 0.095, ROC-AUC almost unchanged (0.680 → 0.679; isotonic adds ties). On calibrated
  probabilities the cost-optimal threshold is 0.090, matching decision theory c_FP / (c_FP + c_FN) = 1/11 = 0.091
  (Elkan, 2001).
- **SMOTE vs class weights** (same folds): SMOTE is worse — LR PR-AUC 0.203 → 0.196, XGBoost 0.227 → 0.213, ROC-AUC
  0.673 → 0.660; XGBoost + SMOTE recall@0.5 only 0.6%; training 1.8–2.6x slower (varies between runs). 99.7% of synthetic positives
  carry fractional one-hot values (impossible for real patients), a likely reason. Class weighting kept.

## 7. Top-10 features (permutation importance on test patients, drop in PR-AUC)

| Rank | Feature | PR-AUC drop | Gain rank |
|---|---|---|---|
| 1 | `number_inpatient` | 0.055 | 6 |
| 2 | `discharge_disposition_id` | 0.043 | 1 |
| 3 | `total_visits` | 0.011 | 20 |
| 4 | `payer_code` | 0.008 | 3 |
| 5 | `diag_1_group` | 0.007 | 4 |
| 6 | `diag_2_group` | 0.006 | 5 |
| 7 | `medical_specialty` | 0.004 | 2 |
| 8 | `age_years` | 0.003 | 28 |
| 9 | `admission_source_id` | 0.003 | 8 |
| 10 | `diag_3_group` | 0.003 | 7 |

SHAP direction: many prior inpatient stays / visits ↑ risk; discharge home ↓; transfer to rehabilitation facility (22)
or SNF (3) ↑; respiratory primary diagnosis ↓. Gain over-rates high-cardinality attributes (summed over many one-hot
columns, measured on training data), so permutation importance is used for interpretation. Associations, not causes.

## 8. Arguments against kNN (with numbers)

1. **No better than the simplest model:** best k = 1601, CV PR-AUC 0.200 / ROC-AUC 0.647 vs LR 0.203 / 0.661; test
   PR-AUC tie with LR (p = 0.87) but worse ROC-AUC (−0.014, p < 0.002); XGBoost better on both (p < 0.002).
2. **Improves only by ceasing to be local:** PR-AUC rises from 0.133 (k = 5) to a plateau ≈ 0.199–0.200 at
   k = 801–1601 (2% of the training set); ROC-AUC peaks at k = 801. The median distance to training patients is only
   2.2x the distance to the nearest one ("nearest" is not much nearer than "typical"; cf. Beyer et al., 1999).
3. **Distances mix incompatible scales:** 118 of 130 dimensions are binary one-hot; a different payer or specialty
   weighs as much as a 1.4-SD difference in prior admissions; kNN cannot learn feature weights.
4. **No imbalance handling:** no `class_weight`; recall at 0.5 = 0% for every k ≥ 101.
5. **Highest prediction cost:** 1.0–2.4 s per 1,000 patients vs 26–53 ms for XGBoost (30–46x), 83 MB model that grows with
   every patient; no explanation beyond "similar patients came back".
- The dimensionality argument is deliberately secondary (130 features is moderate).

## 9. Limitations and recommendations

**Limitations:** moderate discrimination (ROC-AUC ≈ 0.68; Kansagara et al. (2011) report
C-statistics of 0.55–0.65 for models built for hospital comparison, 0.56–0.72 early in a stay and 0.68–0.83 at discharge); post-discharge and social factors absent; data from 1999–2008, US
only; readmissions to other hospitals invisible (label noise); cost ratio assumed; fairness across race / sex / age /
payer not audited; feature effects are associations, not causes.

**Recommendations:** add post-discharge, social and laboratory data; temporal validation (train on early years, test
on later); try LightGBM / CatBoost with native categorical handling and a wider search; deploy as calibrated decision
support with the threshold set from real costs and capacity, monitored and re-calibrated over time; audit subgroup
performance before use.

## 10. Figures (`figures/`, PNG, 300 dpi)

| File | One-line description |
|---|---|
| `fig01_target_distribution.png` | Raw `readmitted` classes; only 11.2% are `<30` |
| `fig02_missing_values.png` | Missing share per attribute (weight 97%, specialty 49%, payer 40%) |
| `fig03_numeric_distributions.png` | Histograms and skewness of the 8 numeric attributes |
| `fig04_rate_by_age.png` | Readmission rate by age band with 95% Wilson CI |
| `fig05_rate_by_prior_inpatient.png` | Rate rises from 8.4% (0 prior stays) to 36.4% (5+) |
| `fig06_rate_by_discharge.png` | Rate by discharge destination; expired = 0%, rehab transfer 27.7% |
| `fig07_rate_by_primary_diagnosis.png` | Rate by ICD-9 group of the primary diagnosis |
| `fig08_rate_by_hba1c.png` | HbA1c result barely changes the raw rate |
| `fig09_correlation_matrix.png` | Spearman correlations of numeric attributes and the target (all weak) |
| `fig10_outliers_boxplots.png` | IQR outliers per numeric attribute (kept: real, high-risk) |
| `fig11_log1p_before_after.png` | Skewed visit counts before and after `log1p` |
| `fig12_category_reduction.png` | Categories before vs after grouping (ICD-9 ~750 → 10) |
| `fig13_cv_scores_by_fold.png` | ROC-AUC and PR-AUC of each model in each CV fold |
| `fig14_roc_pr_curves_test.png` | ROC and precision-recall curves on test patients |
| `fig15_naive_vs_grouped_split.png` | Hold-out ROC-AUC with grouped vs naive split |
| `fig16_knn_k_selection.png` | kNN quality and prediction cost as a function of k |
| `fig17_quality_vs_cost.png` | Test PR-AUC vs latency for every model |
| `fig18_cost_threshold.png` | Expected cost vs threshold (10:1) and sensitivity to the cost ratio |
| `fig19_confusion_matrix_test.png` | Confusion matrix on test patients at the cost-optimal threshold |
| `fig20_feature_importance.png` | Permutation importance (test) vs XGBoost gain importance |
| `fig21_shap_summary.png` | SHAP summary: direction and size of feature effects |
| `fig22_calibration.png` | Reliability curves: raw vs isotonic-calibrated XGBoost, raw LR |

## 11. References (UWE Harvard; same entries as the submitted report, plus imbalanced-learn)

- Beyer, K., Goldstein, J., Ramakrishnan, R. and Shaft, U. (1999) When is "nearest neighbor" meaningful? In: Beeri, C. and Buneman, P., eds. (1999) *Database Theory – ICDT'99*. Berlin: Springer, pp. 217–235. Available from: https://doi.org/10.1007/3-540-49257-7_15 [Accessed 11 October 2026].
- Breiman, L. (2001) Random forests. *Machine Learning*. 45 (1), pp. 5–32. Available from: https://doi.org/10.1023/A:1010933404324 [Accessed 12 December 2026].
- Centers for Medicare & Medicaid Services (2026) *Hospital Readmissions Reduction Program (HRRP)*. Available from: https://www.cms.gov/medicare/payment/prospective-payment-systems/acute-inpatient-pps/hospital-readmissions-reduction-program-hrrp [Accessed 12 November 2026].
- Chawla, N.V., Bowyer, K.W., Hall, L.O. and Kegelmeyer, W.P. (2002) SMOTE: synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*. 16, pp. 321–357. Available from: https://doi.org/10.1613/jair.953 [Accessed 20 November 2026].
- Chen, T. and Guestrin, C. (2016) XGBoost: a scalable tree boosting system. In: *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. New York: ACM, pp. 785–794. Available from: https://doi.org/10.1145/2939672.2939785 [Accessed 7 October 2026].
- Clore, J., Cios, K., DeShazo, J. and Strack, B. (2014) *Diabetes 130-US Hospitals for Years 1999–2008* [dataset]. UCI Machine Learning Repository. Available from: https://doi.org/10.24432/C5230J [Accessed 6 November 2026].
- Elkan, C. (2001) The foundations of cost-sensitive learning. In: Nebel, B., ed. (2001) *Proceedings of the 17th International Joint Conference on Artificial Intelligence*. San Francisco: Morgan Kaufmann, pp. 973–977. Available from: https://www.ijcai.org/proceedings/2001/133 [Accessed 18 November 2026].
- Kansagara, D., Englander, H., Salanitro, A., Kagen, D., Theobald, C., Freeman, M. and Kripalani, S. (2011) Risk prediction models for hospital readmission: a systematic review. *JAMA*. 306 (15), pp. 1688–1698. Available from: https://doi.org/10.1001/jama.2011.1515 [Accessed 23 October 2026].
- Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012) Leakage in data mining: formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*. 6 (4), pp. 1–21. Available from: https://doi.org/10.1145/2382577.2382579 [Accessed 5 October 2026].
- Lemaître, G., Nogueira, F. and Aridas, C.K. (2017) Imbalanced-learn: a Python toolbox to tackle the curse of imbalanced datasets in machine learning. *Journal of Machine Learning Research*, 18(17), pp. 1–5. Available from: https://jmlr.org/papers/v18/16-365.html [Accessed 6 December 2026].
- Lundberg, S.M. and Lee, S.-I. (2017) A unified approach to interpreting model predictions. In: Guyon, I. et al., eds. (2017) *Advances in Neural Information Processing Systems 30*. Red Hook, NY: Curran Associates, pp. 4765–4774. Available from: https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html [Accessed 11 November 2026].
- Niculescu-Mizil, A. and Caruana, R. (2005) Predicting good probabilities with supervised learning. In: De Raedt, L. and Wrobel, S., eds. (2005) *Proceedings of the 22nd International Conference on Machine Learning*. New York: ACM, pp. 625–632. Available from: https://doi.org/10.1145/1102351.1102430 [Accessed 6 October 2026].
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M. and Duchesnay, É. (2011) Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*. 12, pp. 2825–2830. Available from: https://jmlr.org/papers/v12/pedregosa11a.html [Accessed 9 October 2026].
- Roberts, D.R., Bahn, V., Ciuti, S., Boyce, M.S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J.J., Schröder, B., Thuiller, W., Warton, D.I., Wintle, B.A., Hartig, F. and Dormann, C.F. (2017) Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*. 40 (8), pp. 913–929. Available from: https://doi.org/10.1111/ecog.02881 [Accessed 17 November 2026].
- Saito, T. and Rehmsmeier, M. (2015) The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*. 10 (3), e0118432. Available from: https://doi.org/10.1371/journal.pone.0118432 [Accessed 3 December 2026].
- Strack, B., DeShazo, J.P., Gennings, C., Olmo, J.L., Ventura, S., Cios, K.J. and Clore, J.N. (2014) Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records. *BioMed Research International*. 2014, 781670. Available from: https://doi.org/10.1155/2014/781670 [Accessed 19 November 2026].
- Weiss, A.J. and Jiang, H.J. (2021) *Overview of Clinical Conditions With Frequent and Costly Hospital Readmissions by Payer, 2018*. HCUP Statistical Brief #278. Rockville, MD: Agency for Healthcare Research and Quality. Available from: https://hcup-us.ahrq.gov/reports/statbriefs/sb278-Conditions-Frequent-Readmissions-By-Payer-2018.jsp [Accessed 4 December 2026].
