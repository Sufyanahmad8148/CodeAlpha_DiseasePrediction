"""
build_calculator_models.py
-----------------------------
Trains a Logistic Regression "calculator" model per disease, directly on RAW
(unscaled) feature values, so the coefficients can be embedded directly into
the live HTML calculator as a simple sigmoid(w.x + b) — no scaler parameters
to ship, no tree-traversal logic needed, and the coefficients are directly
interpretable (which matters for a health risk tool).

Breast Cancer uses only the 10 "mean_*" features (not all 30) to keep the
calculator's input form usable.

Evaluated on the SAME train/test split as the main pipeline for an honest,
comparable accuracy figure.
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

RANDOM_STATE = 42

CONFIGS = {
    "heart": {
        "path": "data/heart.csv", "target": "target", "dedup": True,
        "features": ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"],
    },
    "diabetes": {
        "path": "data/diabetes.csv", "target": "Outcome", "dedup": False,
        "features": ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age"],
    },
    "breast_cancer": {
        "path": "data/breast_cancer.csv", "target": "target", "dedup": False,
        "features": ["mean radius","mean texture","mean perimeter","mean area","mean smoothness",
                     "mean compactness","mean concavity","mean concave points","mean symmetry","mean fractal dimension"],
    },
}

calculators = {}

for key, cfg in CONFIGS.items():
    df = pd.read_csv(cfg["path"])
    if cfg["dedup"]:
        df = df.drop_duplicates().reset_index(drop=True)

    X = df[cfg["features"]]
    y = df[cfg["target"]]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    lr = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    y_proba = lr.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    print(f"{key}: calculator LR — test accuracy={acc:.4f}  AUC={auc:.4f}  (n_features={len(cfg['features'])})")

    ranges = {f: {"min": float(X[f].min()), "max": float(X[f].max()), "mean": float(X[f].mean())} for f in cfg["features"]}

    calculators[key] = {
        "features": cfg["features"],
        "coefficients": lr.coef_[0].tolist(),
        "intercept": float(lr.intercept_[0]),
        "ranges": ranges,
        "test_accuracy": acc,
        "test_auc": auc,
    }

with open("models/calculator_models.json", "w") as f:
    json.dump(calculators, f, indent=2)

print("\nSaved models/calculator_models.json")
