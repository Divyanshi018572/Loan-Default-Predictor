from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from sklearn import tree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from path_utils import model_path, output_path, processed_path
from pipeline.common import LoanDefaultPreprocessor, gini_from_auc, ks_statistic


def load_processed_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {path}. Run pipeline/02_preprocessing.py first."
        )
    return pd.read_csv(path)


def evaluate_predictions(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5):
    auc = roc_auc_score(y_true, proba)
    ap = average_precision_score(y_true, proba)
    pred = (proba >= threshold).astype(int)
    f1 = f1_score(y_true, pred, zero_division=0)
    ks = ks_statistic(y_true, proba)
    return {"auc": float(auc), "average_precision": float(ap), "f1": float(f1), "ks": float(ks), "gini": float(gini_from_auc(auc))}


def train_lightgbm(X_train, y_train, tune: bool, random_state: int, search_iterations: int):
    base_model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=64,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_samples=80,
        reg_alpha=0.1,
        reg_lambda=0.1,
        is_unbalance=True,
        force_row_wise=True,
        verbosity=-1,
        random_state=random_state,
        n_jobs=-1,
    )
    if not tune:
        base_model.fit(X_train, y_train)
        return base_model, {"best_params": base_model.get_params()}

    param_distributions = {
        "num_leaves": list(range(20, 151, 10)),
        "learning_rate": np.linspace(0.01, 0.1, 10),
        "n_estimators": [200, 300, 500, 700, 1000],
        "max_depth": [-1, 4, 5, 6, 8],
        "min_child_samples": [20, 40, 60, 80, 100, 150, 200],
        "subsample": np.linspace(0.7, 1.0, 4),
        "colsample_bytree": np.linspace(0.7, 1.0, 4),
        "reg_alpha": np.linspace(0.0, 1.0, 6),
        "reg_lambda": np.linspace(0.0, 1.0, 6),
    }
    search = RandomizedSearchCV(
        base_model,
        param_distributions=param_distributions,
        n_iter=search_iterations,
        scoring="roc_auc",
        cv=3,
        random_state=random_state,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, {"best_params": search.best_params_, "best_score": float(search.best_score_)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train loan default models")
    parser.add_argument("--processed-file", type=str, default=str(processed_path("features_engineered.csv")))
    parser.add_argument("--sample-size", type=int, default=500000)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--lgbm-search-iter", type=int, default=20)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    df = load_processed_dataset(Path(args.processed_file))
    if len(df) > args.sample_size:
        df = df.sample(n=args.sample_size, random_state=args.random_state)

    y = df["target"].astype(int)
    X = df.drop(columns=["target"])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=args.random_state)

    if model_path("preprocessor.pkl").exists():
        preprocessor = joblib.load(model_path("preprocessor.pkl"))
    else:
        preprocessor = LoanDefaultPreprocessor().fit(df)
        joblib.dump(preprocessor, model_path("preprocessor.pkl"))

    # Processed file already contains engineered numeric features ready for modeling.
    X_train_proc = X_train.copy()
    X_test_proc = X_test.copy()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_proc)
    X_test_scaled = scaler.transform(X_test_proc)

    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "decision_tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=args.random_state),
        "xgboost": XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=4,
            eval_metric="auc",
            random_state=args.random_state,
            n_jobs=-1,
        ),
    }

    fitted_models = {}
    metrics = {}

    models["logistic_regression"].fit(X_train_scaled, y_train)
    models["decision_tree"].fit(X_train_proc, y_train)
    models["xgboost"].fit(X_train_proc, y_train)

    lgbm_model, lgbm_tuning = train_lightgbm(
        X_train_proc,
        y_train,
        args.tune,
        args.random_state,
        args.lgbm_search_iter,
    )
    models["lightgbm"] = lgbm_model

    model_inputs = {
        "logistic_regression": X_test_scaled,
        "decision_tree": X_test_proc,
        "xgboost": X_test_proc,
        "lightgbm": X_test_proc,
    }

    for name, model in models.items():
        fitted_models[name] = model
        proba = model.predict_proba(model_inputs[name])[:, 1]
        metrics[name] = evaluate_predictions(y_test.values, proba)

    output_bundle = {
        "preprocessor": preprocessor,
        "scaler": scaler,
        "models": fitted_models,
        "feature_columns": X_train_proc.columns.tolist(),
        "metrics": metrics,
        "lightgbm_tuning": lgbm_tuning,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }

    joblib.dump(output_bundle, model_path("loan_default_bundle.pkl"))
    joblib.dump(fitted_models["lightgbm"], model_path("lgbm_model.pkl"))
    joblib.dump(fitted_models["decision_tree"], model_path("decision_tree_rules.pkl"))
    joblib.dump(fitted_models["xgboost"], model_path("xgb_model.pkl"))
    joblib.dump(fitted_models["logistic_regression"], model_path("logistic_model.pkl"))
    joblib.dump(scaler, model_path("scaler.pkl"))

    feature_importance = pd.DataFrame(
        {
            "feature": X_train_proc.columns.tolist(),
            "importance": fitted_models["lightgbm"].feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    feature_importance.to_csv(output_path("feature_importance.csv"), index=False)

    plt.figure(figsize=(10, 8))
    top_features = feature_importance.head(14).sort_values("importance")
    plt.barh(top_features["feature"], top_features["importance"], color="#17324d")
    plt.title("LightGBM Feature Importance (Top 14)")
    plt.tight_layout()
    plt.savefig(output_path("feature_importance.png"), dpi=180)
    plt.close()

    plt.figure(figsize=(20, 10))
    tree.plot_tree(
        fitted_models["decision_tree"],
        feature_names=X_train_proc.columns.tolist(),
        class_names=["Paid", "Default"],
        filled=True,
        max_depth=5,
        fontsize=8,
    )
    plt.tight_layout()
    plt.savefig(output_path("decision_tree_rules.png"), dpi=180)
    plt.close()

    best_model_by_auc = max(metrics, key=lambda name: metrics[name]["auc"])
    best_model_by_ks = max(metrics, key=lambda name: metrics[name]["ks"])

    summary = {
        "rows": int(len(df)),
        "metrics": metrics,
        "best_model": best_model_by_auc,
        "best_model_by_auc": best_model_by_auc,
        "best_model_by_ks": best_model_by_ks,
        "tuning_iterations": args.lgbm_search_iter if args.tune else 0,
        "lightgbm_tuning": lgbm_tuning,
    }
    output_path("training_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
