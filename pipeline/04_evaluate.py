from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from path_utils import model_path, output_path, processed_path
from pipeline.common import gini_from_auc, ks_statistic


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained loan default models")
    parser.add_argument("--processed-file", type=str, default=str(processed_path("features_engineered.csv")))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    bundle_path = model_path("loan_default_bundle.pkl")
    if not bundle_path.exists():
        raise FileNotFoundError("Train the models first by running pipeline/03_train.py.")

    bundle = joblib.load(bundle_path)
    df = pd.read_csv(Path(args.processed_file))
    y = df["target"].astype(int)
    X = df.drop(columns=["target"])
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=args.random_state)

    scaler = bundle["scaler"]
    models = bundle["models"]

    X_test_proc = X_test.copy()
    X_test_scaled = scaler.transform(X_test_proc)

    inputs = {
        "logistic_regression": X_test_scaled,
        "decision_tree": X_test_proc,
        "xgboost": X_test_proc,
        "lightgbm": X_test_proc,
    }

    metrics = {}
    plt.figure(figsize=(9, 7))
    for name, model in models.items():
        proba = model.predict_proba(inputs[name])[:, 1]
        auc = float(roc_auc_score(y_test, proba))
        metrics[name] = {
            "auc": auc,
            "ks": float(ks_statistic(y_test.values, proba)),
            "gini": float(gini_from_auc(auc)),
        }
        fpr, tpr, _ = roc_curve(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} AUC={auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey")
    plt.legend()
    plt.title("ROC Curves")
    plt.tight_layout()
    plt.savefig(output_path("roc_curve_all_models.png"), dpi=180)
    plt.close()

    plt.figure(figsize=(9, 7))
    for name, model in models.items():
        proba = model.predict_proba(inputs[name])[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, proba)
        plt.plot(recall, precision, label=name)
    plt.legend()
    plt.title("Precision-Recall Curves")
    plt.tight_layout()
    plt.savefig(output_path("pr_curve.png"), dpi=180)
    plt.close()

    lightgbm_proba = models["lightgbm"].predict_proba(X_test_proc)[:, 1]
    threshold_pred = (lightgbm_proba >= args.threshold).astype(int)
    cm = confusion_matrix(y_test, threshold_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Paid", "Default"])
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix @ threshold={args.threshold:.2f}")
    plt.tight_layout()
    plt.savefig(output_path("confusion_matrix.png"), dpi=180)
    plt.close()

    ks_df = pd.DataFrame({"actual": y_test.values, "score": lightgbm_proba}).sort_values("score", ascending=False).reset_index(drop=True)
    ks_df["cum_defaults"] = ks_df["actual"].cumsum() / max(ks_df["actual"].sum(), 1)
    ks_df["cum_non_defaults"] = ((1 - ks_df["actual"]).cumsum()) / max((1 - ks_df["actual"]).sum(), 1)
    ks_value = float(np.max(np.abs(ks_df["cum_defaults"] - ks_df["cum_non_defaults"])))
    plt.figure(figsize=(9, 7))
    plt.plot(ks_df.index / len(ks_df), ks_df["cum_defaults"], label="Defaults captured")
    plt.plot(ks_df.index / len(ks_df), ks_df["cum_non_defaults"], label="Non-defaults captured")
    plt.plot(ks_df.index / len(ks_df), ks_df.index / len(ks_df), linestyle="--", color="grey", label="Random baseline")
    plt.title(f"KS Plot | KS={ks_value:.3f}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path("ks_plot.png"), dpi=180)
    plt.close()

    summary = {
        "threshold": args.threshold,
        "metrics": metrics,
        "ks_lightgbm": ks_value,
        "train_test_split": "recomputed with the same random_state for reproducibility",
    }
    output_path("evaluation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
