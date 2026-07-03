# 🏥 CodeAlpha_DiseasePrediction

Predicting disease risk across **three real medical datasets** (Heart Disease, Diabetes, Breast Cancer) with **four algorithms each** — built for the **CodeAlpha Machine Learning Internship (Task 4)**. Includes a live, in-browser risk calculator and a documented data-leakage fix.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-3.3-orange)
![Status](https://img.shields.io/badge/status-complete-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## 📌 Task Brief

> **Objective:** Predict the possibility of diseases based on patient data.
> **Approach:** Classification techniques — symptoms, age, blood test results, etc.
> **Algorithms:** SVM, Logistic Regression, Random Forest, XGBoost.
> **Datasets:** Heart disease, Diabetes, Breast Cancer (UCI ML Repository).

This repo runs **all three** example datasets (not just one) through **all four** requested
algorithms — and catches a genuine data-quality bug in the source data before trusting any result
from it.

## 🚨 The Catch: heart.csv Has a Duplication Bug

The supplied `heart.csv` (1025 rows) is a Kaggle re-upload of the UCI Cleveland Heart Disease
dataset with a well-documented issue: **70.5% of its rows are exact duplicates** of a 302-row core
dataset. Splitting it into train/test *before* deduplicating leaks copies of the same patient into
both sets — which is exactly why a naive pipeline on this file reports a suspicious **99.9-100%
test accuracy**.

This repo deduplicates to the real 302 unique patients **before** any train/test split. Honest
result: ~80% accuracy, ROC-AUC 0.87 — consistent with published Cleveland Heart Disease literature,
and a useful reminder that a too-good-to-be-true score is a bug to investigate, not a result to
celebrate.

## 🗂️ Repository Structure

```
CodeAlpha_DiseasePrediction/
├── disease_prediction_model.ipynb     # Main deliverable — full pipeline, executed with outputs
├── disease_prediction_pipeline.py     # EDA + 4-model comparison across all 3 diseases
├── build_calculator_models.py         # Trains the interpretable LR models behind the calculator
├── validate_calculator_js.js          # Proves the calculator's JS matches sklearn (Node.js, <1e-15)
├── disease_risk_calculator.html       # ⭐ Live demo — open directly in any browser, offline
├── cross_disease_summary.csv
├── requirements.txt
├── data/
│   ├── heart.csv                       # As provided (1025 rows, includes duplicates)
│   ├── heart_deduplicated.csv          # Cleaned version actually used for modeling (302 rows)
│   ├── diabetes.csv                    # Pima Indians Diabetes (fetched — see Data Sources)
│   └── breast_cancer.csv               # UCI Wisconsin (via scikit-learn)
├── models/                              # calculator_models.json (LR coefficients for the demo)
├── cache/                               # per-disease model comparison CSVs + result JSON
├── figures/                             # Heart disease charts
├── figures_diabetes/                    # Diabetes charts
└── figures_breast_cancer/               # Breast cancer charts
```

## 📊 Data Sources

| Disease | Source | Samples | Features |
|---|---|---|---|
| Heart Disease | Provided file (UCI Cleveland, deduplicated) | 302 | 13 |
| Diabetes | [Pima Indians Diabetes Database](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv) (NIDDK, via GitHub mirror) | 768 | 8 |
| Breast Cancer | UCI Wisconsin Diagnostic, via `sklearn.datasets.load_breast_cancer()` | 569 | 30 |

No Kaggle/NIST login was available from the build environment, so Diabetes was sourced from a
public GitHub mirror of the original NIDDK data, and Breast Cancer was loaded directly from
scikit-learn's bundled copy of the canonical UCI dataset — both real, both verifiable.

## 🤖 Results

| Disease | Best Model | Test ROC-AUC | Test Accuracy |
|---|---|---|---|
| Heart Disease | Logistic Regression | 0.871 | 80.3% |
| Diabetes | XGBoost | 0.834 | 76.0% |
| Breast Cancer | Logistic Regression | 0.995 | 98.3% |

Full per-model breakdown (all 4 algorithms × all 3 diseases) in `cache/*_model_comparison.csv` and
in the notebook.

**No single algorithm wins everywhere** — Logistic Regression takes Heart and Breast Cancer (mostly
linear, well-separated signal), XGBoost takes the noisier, less-linear Diabetes task. This is itself
the main empirical finding: algorithm choice should follow the data's structure, not a one-size-fits-all default.

## ⭐ Try It: Live Risk Calculator

Open **`disease_risk_calculator.html`** directly in any browser — no install, no server, fully
offline. Three tabs (Heart / Diabetes / Breast Cancer), each running a Logistic Regression model
as embedded JavaScript: `risk = sigmoid(Σ coefficient × value + intercept)`. Every prediction shows
its top contributing factors, since interpretability matters more than a marginal AUC gain for a
health risk tool.

**Validated to machine precision:** `validate_calculator_js.js` runs the exact JS logic in Node.js
against real patient rows scored by the trained scikit-learn models — matching to within `1e-15`.

Logistic Regression was deliberately chosen for the deployed calculator on all three diseases (even
Diabetes, where XGBoost scores slightly higher) because its coefficients are directly interpretable
— the notebook's full comparison still reports XGBoost as the better raw performer there.

**⚠️ This is an educational tool only — not a medical diagnosis.** Built for an ML internship
project on small public research datasets (302–768 patients). Never use it for real health
decisions; consult a healthcare professional.

## ▶️ How to Run

```bash
git clone https://github.com/<your-username>/CodeAlpha_DiseasePrediction.git
cd CodeAlpha_DiseasePrediction
pip install -r requirements.txt

# Full pipeline: dedup check, EDA, 4-model comparison, across all 3 diseases (~30-60s total)
python3 disease_prediction_pipeline.py

# Train the interpretable calculator models + export for the live demo
python3 build_calculator_models.py

# Validate the calculator's JS matches sklearn exactly (requires Node.js)
node validate_calculator_js.js

# or just open the notebook — it already has all outputs saved:
jupyter notebook disease_prediction_model.ipynb

# and try the live calculator — works fully offline:
open disease_risk_calculator.html
```

## 🧰 Tech Stack

Python · scikit-learn · XGBoost · pandas · NumPy · Matplotlib · Seaborn · Jupyter · vanilla JavaScript (demo)

## 🙋 About This Project

Built for **Task 4: Disease Prediction from Medical Data** of the [CodeAlpha](https://www.codealpha.tech) Machine Learning Internship.

## 📄 License

This project is released under the MIT License. The Heart Disease, Diabetes, and Breast Cancer
datasets originate from the UCI Machine Learning Repository / NIDDK and are used here for
educational purposes, consistent with their public research licensing.
