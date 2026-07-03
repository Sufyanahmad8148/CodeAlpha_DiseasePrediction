"""
disease_prediction_pipeline.py
---------------------------------
CodeAlpha Machine Learning Internship — Task 4: Disease Prediction from Medical Data

Trains and compares four classification algorithms (Logistic Regression, SVM, Random Forest,
XGBoost — exactly the algorithm list from the task brief) across THREE real disease datasets:
  1. Heart Disease   (provided by the user; UCI Heart Disease / Cleveland-derived, 1025 patients)
  2. Diabetes         (Pima Indians Diabetes Database, NIDDK, 768 patients)
  3. Breast Cancer    (UCI Wisconsin Diagnostic Breast Cancer, 569 patients, via scikit-learn)

Run: python3 disease_prediction_pipeline.py
"""
import warnings
warnings.filterwarnings("ignore")
import os, json, time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, confusion_matrix, classification_report
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", font_scale=1.0)
PALETTE = {"No Disease": "#2E86AB", "Disease": "#E0626E"}
COLORS = ["#2E86AB", "#E0626E", "#6A994E", "#F4A259"]

os.makedirs("cache", exist_ok=True)

# ===========================================================================
DATASETS = {
    "heart": {
        "path": "data/heart.csv",
        "target": "target",
        "positive_label": "Heart Disease",
        "negative_label": "No Disease",
        "fig_dir": "figures",
        "key_numeric": ["age", "trestbps", "chol", "thalach", "oldpeak"],
    },
    "diabetes": {
        "path": "data/diabetes.csv",
        "target": "Outcome",
        "positive_label": "Diabetes",
        "negative_label": "No Diabetes",
        "fig_dir": "figures_diabetes",
        "key_numeric": ["Glucose", "BMI", "Age", "Insulin", "BloodPressure"],
    },
    "breast_cancer": {
        "path": "data/breast_cancer.csv",
        "target": "target",
        "positive_label": "Benign",       # sklearn encodes 1=benign, 0=malignant
        "negative_label": "Malignant",
        "fig_dir": "figures_breast_cancer",
        "key_numeric": ["mean radius", "mean texture", "mean concavity", "mean area", "worst radius"],
    },
}

all_results = {}
dedup_log = {}

for disease_key, cfg in DATASETS.items():
    print("\n" + "=" * 70)
    print(f"DISEASE: {disease_key.upper()}")
    print("=" * 70)
    os.makedirs(cfg["fig_dir"], exist_ok=True)

    df = pd.read_csv(cfg["path"])

    # --- CRITICAL DATA-INTEGRITY CHECK: exact duplicate rows ---
    # The Kaggle "heart.csv" extract is a well-documented case: it's the original
    # ~303-row UCI Cleveland Heart Disease dataset, oversampled to 1025 rows with
    # ~70% being EXACT duplicate patient records. Splitting before deduplicating
    # leaks duplicate copies of the same patient into both train and test, which
    # is why naive pipelines on this file report (fake) ~100% accuracy.
    n_before = len(df)
    n_unique = len(df.drop_duplicates())
    dup_rate = 1 - n_unique / n_before
    dedup_log[disease_key] = {"n_before": n_before, "n_unique": n_unique, "dup_rate": dup_rate}
    print(f"Rows: {n_before}  |  Unique rows: {n_unique}  |  Duplicate rate: {dup_rate:.1%}")
    if dup_rate > 0.02:
        print(f"  -> Deduplicating before any train/test split to prevent data leakage.")
        df = df.drop_duplicates().reset_index(drop=True)

    target_col = cfg["target"]
    X = df.drop(columns=[target_col])
    y = df[target_col]
    feature_names = X.columns.tolist()
    print(f"Modeling on {df.shape[0]} rows  |  Positive rate: {y.mean():.1%}")

    # -----------------------------------------------------------------
    # EDA
    # -----------------------------------------------------------------
    label_map = {0: cfg["negative_label"], 1: cfg["positive_label"]}
    df["_label"] = y.map(label_map)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    counts = df["_label"].value_counts()
    pie_colors = [("#E0626E" if lbl == cfg["positive_label"] else "#2E86AB") for lbl in counts.index]
    axes[0, 0].pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90,
                   colors=pie_colors, wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[0, 0].set_title("Target Distribution", fontweight="bold")

    for i, col in enumerate(cfg["key_numeric"][:5]):
        ax = axes.flatten()[i + 1]
        sns.kdeplot(data=df, x=col, hue="_label", fill=True, alpha=0.4,
                    palette={cfg["positive_label"]: "#E0626E", cfg["negative_label"]: "#2E86AB"},
                    ax=ax, common_norm=False, legend=(i == 0))
        ax.set_title(col, fontweight="bold", fontsize=11)
    plt.suptitle(f"{disease_key.replace('_',' ').title()} — Exploratory Data Analysis", fontweight="bold", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{cfg['fig_dir']}/eda_overview.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(min(0.45 * len(feature_names) + 3, 14), min(0.45 * len(feature_names) + 3, 12)))
    corr = df[feature_names + [target_col]].corr()
    sns.heatmap(corr, cmap="RdBu_r", center=0, square=True, cbar_kws={"shrink": 0.8},
                xticklabels=(len(feature_names) <= 15), yticklabels=(len(feature_names) <= 15))
    plt.title(f"{disease_key.replace('_',' ').title()} — Feature Correlation Matrix", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{cfg['fig_dir']}/correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    df.drop(columns=["_label"], inplace=True)

    # -----------------------------------------------------------------
    # Train / test split + models
    # -----------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "SVM": SVC(probability=True, kernel="rbf", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.08,
                                  use_label_encoder=False, eval_metric="logloss", random_state=RANDOM_STATE),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results, fitted_pipelines, roc_data = [], {}, {}

    for name, clf in models.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr)

        results.append({
            "Model": name,
            "CV ROC-AUC (mean)": cv_auc.mean(), "CV ROC-AUC (std)": cv_auc.std(),
            "Test Accuracy": accuracy_score(y_test, y_pred),
            "Test Precision": precision_score(y_test, y_pred),
            "Test Recall": recall_score(y_test, y_pred),
            "Test F1-Score": f1_score(y_test, y_pred),
            "Test ROC-AUC": roc_auc_score(y_test, y_proba),
        })

    results_df = pd.DataFrame(results).sort_values("Test ROC-AUC", ascending=False).reset_index(drop=True)
    results_df.to_csv(f"cache/{disease_key}_model_comparison.csv", index=False)
    print(results_df.round(4).to_string(index=False))
    best_model_name = results_df.iloc[0]["Model"]
    best_pipe = fitted_pipelines[best_model_name]
    print(f"Best model: {best_model_name}")

    # -----------------------------------------------------------------
    # ROC curve comparison
    # -----------------------------------------------------------------
    plt.figure(figsize=(7, 6))
    for (name, (fpr, tpr)), c in zip(roc_data.items(), COLORS):
        auc_val = results_df.loc[results_df["Model"] == name, "Test ROC-AUC"].values[0]
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", color=c, linewidth=2.2)
    plt.plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="Random guess")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"{disease_key.replace('_',' ').title()} — ROC Curve Comparison", fontweight="bold", fontsize=12)
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{cfg['fig_dir']}/roc_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # -----------------------------------------------------------------
    # Metric comparison bar chart
    # -----------------------------------------------------------------
    plot_df = results_df.melt(id_vars="Model",
        value_vars=["Test Accuracy", "Test Precision", "Test Recall", "Test F1-Score", "Test ROC-AUC"],
        var_name="Metric", value_name="Score")
    plt.figure(figsize=(10.5, 5))
    sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", palette=COLORS)
    plt.ylim(0, 1)
    plt.title(f"{disease_key.replace('_',' ').title()} — Model Performance", fontweight="bold", fontsize=12)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(f"{cfg['fig_dir']}/metric_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # -----------------------------------------------------------------
    # Confusion matrix (best model)
    # -----------------------------------------------------------------
    y_pred_best = best_pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    plt.figure(figsize=(5, 4.3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=[cfg["negative_label"], cfg["positive_label"]],
                yticklabels=[cfg["negative_label"], cfg["positive_label"]])
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title(f"Confusion Matrix — {best_model_name}", fontweight="bold", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{cfg['fig_dir']}/confusion_matrix_best.png", dpi=150, bbox_inches="tight")
    plt.close()
    report = classification_report(y_test, y_pred_best, target_names=[cfg["negative_label"], cfg["positive_label"]])
    print(report)

    # -----------------------------------------------------------------
    # Feature importance (RF) + coefficients (LR)
    # -----------------------------------------------------------------
    rf_importances = pd.Series(
        fitted_pipelines["Random Forest"].named_steps["clf"].feature_importances_,
        index=feature_names, name="Importance"
    ).sort_values(ascending=False).head(12)

    lr_coefs = pd.Series(
        fitted_pipelines["Logistic Regression"].named_steps["clf"].coef_[0],
        index=feature_names, name="Coefficient"
    ).sort_values()
    lr_top = pd.concat([lr_coefs.head(6), lr_coefs.tail(6)])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(x=rf_importances.values, y=rf_importances.index, ax=axes[0], color="#2E86AB")
    axes[0].set_title("Random Forest — Top Feature Importances", fontweight="bold", fontsize=11)
    axes[0].set_ylabel("")
    colors_lr = ["#E0626E" if v > 0 else "#2E86AB" for v in lr_top.values]
    sns.barplot(x=lr_top.values, y=lr_top.index, ax=axes[1], palette=colors_lr)
    axes[1].set_title(f"Logistic Regression Coefficients\n(red = raises {cfg['positive_label']} odds)", fontweight="bold", fontsize=11)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("")
    plt.tight_layout()
    plt.savefig(f"{cfg['fig_dir']}/feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    all_results[disease_key] = {
        "results_df": results_df.to_dict(orient="records"),
        "best_model": best_model_name,
        "best_auc": float(results_df.iloc[0]["Test ROC-AUC"]),
        "n_samples": int(df.shape[0]),
        "n_features": int(len(feature_names)),
        "positive_rate": float(y.mean()),
    }

with open("cache/all_disease_results.json", "w") as f:
    json.dump(all_results, f, indent=2)
with open("cache/dedup_log.json", "w") as f:
    json.dump(dedup_log, f, indent=2)

print("\n" + "=" * 70)
print("CROSS-DISEASE SUMMARY")
print("=" * 70)
summary = pd.DataFrame([
    {"Disease": k.replace("_", " ").title(), "Best Model": v["best_model"],
     "Best Test ROC-AUC": round(v["best_auc"], 4), "Samples": v["n_samples"],
     "Features": v["n_features"], "Positive Rate": f"{v['positive_rate']:.1%}"}
    for k, v in all_results.items()
])
summary.to_csv("cross_disease_summary.csv", index=False)
print(summary.to_string(index=False))
print("\nPipeline complete.")
