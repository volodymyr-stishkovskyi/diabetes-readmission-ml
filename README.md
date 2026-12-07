# Predicting 30-day readmission of diabetic patients

Coursework for UFCED1-12-M *Machine Learning and Predictive Analytics*.
Supervised binary classification on the UCI **Diabetes 130-US Hospitals for Years 1999–2008** dataset
(Strack et al., 2014; UCI id 296, CC BY 4.0, DOI 10.24432/C5230J): will a patient be readmitted within 30 days of discharge?

## Requirements

- Python 3.12 (tested with 3.12.1 on macOS)
- ~2 GB free RAM; internet access on the first run (the dataset, 19 MB unzipped, is downloaded automatically)

## How to run

1. Create a virtual environment and install the pinned dependencies:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Run the notebook end to end (equivalent to *Kernel → Restart & Run All*):

   ```bash
   cd notebooks
   jupyter nbconvert --to notebook --execute --inplace diabetes_readmission.ipynb
   ```

   Or open it interactively with `jupyter notebook notebooks/diabetes_readmission.ipynb`.
   On the first run `src/data.py` downloads the dataset zip from the UCI repository into `data/raw/`.

   **Run modes.** The flag `RUN_HYPERPARAM_SEARCH` at the top of Section 5 controls the hyper-parameter search:

   | Flag | What happens | Run time (8-core i9-9880H, 16 GB) |
   |---|---|---|
   | `False` (default) | best parameters are loaded from `results/best_params.json` | ~15–30 min |
   | `True` | `RandomizedSearchCV` for Random Forest and XGBoost is re-run and the JSON is overwritten | ~55 min |

   Every random step uses `random_state=42`, so both modes give the same metrics (timings vary between machines).

   **Without running anything:** `notebooks/diabetes_readmission.html` is the fully executed notebook with every
   output and figure.

3. Run the unit tests:

   ```bash
   pytest
   ```

## Project layout

| Path | Content |
|---|---|
| `notebooks/diabetes_readmission.ipynb` | Main analysis, sections follow the assignment brief |
| `src/data.py` | Dataset download and loading |
| `src/features.py` | Domain mappings (ICD-9 diagnosis groups) and engineered features |
| `src/eda.py` | Bivariate statistics (rates with Wilson CI, chi-square, Cramér's V, single-feature AUC) |
| `src/cleaning.py` | Logged cleaning steps (removed records, `Unknown` categories, ICD-9 grouping) |
| `src/preprocessing.py` | `ColumnTransformer` used inside every model pipeline |
| `src/evaluation.py` | Cross-validation on fixed folds, metrics, patient-level bootstrap |
| `src/plots.py` | Shared figure style, 300 dpi export |
| `figures/` | All figures used in the report (PNG, 300 dpi) |
| `results/` | Tables used in the report (CSV); `metrics.csv` is the summary of all models |
| `RESULTS_SUMMARY.md` | Every number, figure and reference needed for the written report |
| `tests/` | Unit tests for `src/` |
