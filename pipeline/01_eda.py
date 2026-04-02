from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from path_utils import output_path, locate_raw_data
from pipeline.common import drop_high_missing_columns, engineer_target, parse_date, parse_percentage, parse_term


sns.set_theme(style="whitegrid")


def load_eda_frame(data_path: Path, sample_size: int) -> pd.DataFrame:
    df = pd.read_csv(data_path, low_memory=False, nrows=sample_size)
    df, _ = drop_high_missing_columns(df, threshold=0.30)
    df = engineer_target(df)
    df["grade"] = df["grade"].astype("string").str.strip().str.upper()
    df["term_num"] = parse_term(df["term"])
    df["int_rate_num"] = parse_percentage(df["int_rate"])
    df["revol_util_num"] = parse_percentage(df["revol_util"])
    df["issue_d_dt"] = parse_date(df["issue_d"])
    df["issue_year"] = df["issue_d_dt"].dt.year
    df["annual_inc_log"] = np.log1p(pd.to_numeric(df["annual_inc"], errors="coerce").clip(lower=0))
    return df


def save_bar(data: pd.DataFrame, x: str, y: str, title: str, filename: str, horizontal: bool = False):
    plt.figure(figsize=(10, 6))
    if horizontal:
        sns.barplot(data=data, x=x, y=y, color="#17324d")
    else:
        sns.barplot(data=data, x=x, y=y, color="#17324d")
        plt.xticks(rotation=45, ha="right")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path(filename), dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Loan default EDA")
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--sample-size", type=int, default=500000)
    args = parser.parse_args()

    data_path = locate_raw_data(args.data_path)
    df = load_eda_frame(data_path, args.sample_size)

    summary = {
        "rows_after_target_filter": int(len(df)),
        "default_rate": float(df["target"].mean()),
        "class_counts": df["target"].value_counts().to_dict(),
        "missing_columns_dropped_threshold": 0.30,
    }
    output_path("eda_summary.json").write_text(json.dumps(summary, indent=2))

    grade_rate = df.groupby("grade")["target"].mean().reset_index().sort_values("grade")
    save_bar(grade_rate, x="grade", y="target", title="Default Rate by Grade", filename="default_rate_by_grade.png")

    term_rate = df.groupby("term_num")["target"].mean().reset_index().sort_values("term_num")
    save_bar(term_rate, x="term_num", y="target", title="Default Rate by Term", filename="default_rate_by_term.png")

    purpose_rate = df.groupby("purpose")["target"].mean().reset_index().sort_values("target", ascending=False).head(10)
    plt.figure(figsize=(11, 7))
    sns.barplot(data=purpose_rate, x="target", y="purpose", color="#17324d")
    plt.title("Top 10 Loan Purposes by Default Rate")
    plt.tight_layout()
    plt.savefig(output_path("default_rate_by_purpose.png"), dpi=180)
    plt.close()

    home_rate = df.groupby("home_ownership")["target"].mean().reset_index().sort_values("target", ascending=False)
    plt.figure(figsize=(8, 5))
    sns.barplot(data=home_rate, x="home_ownership", y="target", color="#17324d")
    plt.title("Default Rate by Home Ownership")
    plt.tight_layout()
    plt.savefig(output_path("default_rate_by_home_ownership.png"), dpi=180)
    plt.close()

    verif_rate = df.groupby("verification_status")["target"].mean().reset_index().sort_values("target", ascending=False)
    plt.figure(figsize=(8, 5))
    sns.barplot(data=verif_rate, x="verification_status", y="target", color="#17324d")
    plt.title("Default Rate by Verification Status")
    plt.tight_layout()
    plt.savefig(output_path("default_rate_by_verification_status.png"), dpi=180)
    plt.close()

    issue_rate = df.groupby("issue_year")["target"].mean().reset_index().sort_values("issue_year")
    plt.figure(figsize=(11, 5))
    sns.lineplot(data=issue_rate, x="issue_year", y="target", marker="o", color="#17324d")
    plt.title("Default Rate by Issue Year")
    plt.tight_layout()
    plt.savefig(output_path("default_rate_by_issue_year.png"), dpi=180)
    plt.close()

    for column, filename in [("int_rate_num", "int_rate_distribution.png"), ("dti", "dti_distribution.png"), ("annual_inc", "annual_inc_distribution.png"), ("revol_util_num", "revol_util_distribution.png")]:
        plt.figure(figsize=(10, 5))
        sns.kdeplot(data=df, x=column, hue="target", common_norm=False, fill=True, alpha=0.25)
        plt.title(f"Distribution of {column} by Target")
        plt.tight_layout()
        plt.savefig(output_path(filename), dpi=180)
        plt.close()

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
