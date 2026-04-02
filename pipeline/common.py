from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


TARGET_KEEP = {"Fully Paid": 0}
TARGET_DEFAULT = {"Charged Off": 1, "Default": 1, "Late (31-120 days)": 1, "Late (16-30 days)": 1, "In Grace Period": 1}
TARGET_DROP_PREFIX = "Does not meet credit policy"

HOME_OWNERSHIP_KEEP = ["MORTGAGE", "OWN", "RENT"]

RAW_FEATURE_COLUMNS = [
    "loan_amnt",
    "funded_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "issue_d",
    "earliest_cr_line",
    "loan_status",
]


def normalize_string(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.upper()


def parse_percentage(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.replace("%", "", regex=False).str.strip()
    cleaned = cleaned.replace({"": pd.NA, "nan": pd.NA, "nan%": pd.NA, "NAN": pd.NA, "None": pd.NA})
    return pd.to_numeric(cleaned, errors="coerce")


def parse_term(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.replace("months", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def parse_emp_length(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.lower().str.strip()
    values = values.replace({"< 1 year": "0", "n/a": pd.NA, "nan": pd.NA, "none": pd.NA})
    values = values.str.replace("years", "", regex=False).str.replace("year", "", regex=False).str.replace("+", "", regex=False)
    return pd.to_numeric(values.str.strip(), errors="coerce")


def parse_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", infer_datetime_format=True)


def create_grade_mapping() -> Dict[str, int]:
    return {grade: score for grade, score in zip(list("ABCDEFG"), [7, 6, 5, 4, 3, 2, 1])}


def create_subgrade_mapping() -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    score = 35
    for grade in "ABCDEFG":
        for sub_grade in range(1, 6):
            mapping[f"{grade}{sub_grade}"] = score
            score -= 1
    return mapping


def engineer_target(df: pd.DataFrame) -> pd.DataFrame:
    if "loan_status" not in df.columns:
        raise KeyError("loan_status column is required to engineer the target variable.")

    status = df["loan_status"].astype("string").str.strip()
    keep_mask = status.isin(TARGET_KEEP) | status.isin(TARGET_DEFAULT)
    keep_mask &= ~status.str.startswith(TARGET_DROP_PREFIX, na=False)
    filtered = df.loc[keep_mask].copy()
    filtered["target"] = filtered["loan_status"].astype("string").map({**TARGET_KEEP, **TARGET_DEFAULT})
    filtered = filtered.dropna(subset=["target"])
    filtered["target"] = filtered["target"].astype(int)
    return filtered


def drop_high_missing_columns(df: pd.DataFrame, threshold: float = 0.30) -> Tuple[pd.DataFrame, List[str]]:
    missing_rate = df.isna().mean()
    drop_cols = missing_rate[missing_rate > threshold].index.tolist()
    if drop_cols:
        df = df.drop(columns=drop_cols)
    return df, drop_cols


def sample_frame(df: pd.DataFrame, sample_size: Optional[int], random_state: int = 42) -> pd.DataFrame:
    if sample_size is None or sample_size >= len(df):
        return df
    return df.sample(n=sample_size, random_state=random_state)


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace({0: np.nan})
    return numerator / denominator


@dataclass
class LoanDefaultPreprocessor(BaseEstimator, TransformerMixin):
    missing_threshold: float = 0.30
    grade_mean_rate_: Dict[int, float] = field(default_factory=dict)
    purpose_mapping_: Dict[str, int] = field(default_factory=dict)
    verification_mapping_: Dict[str, int] = field(default_factory=dict)
    feature_columns_: List[str] = field(default_factory=list)
    fill_values_: Dict[str, float] = field(default_factory=dict)
    home_ownership_columns_: List[str] = field(default_factory=lambda: ["home_ownership_MORTGAGE", "home_ownership_OWN", "home_ownership_RENT"])
    fitted_: bool = False

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        transformed = self._transform_frame(X, fit=True)
        numeric = transformed.select_dtypes(include=[np.number])
        self.fill_values_ = numeric.median(numeric_only=True).to_dict()
        self.feature_columns_ = transformed.columns.tolist()
        self.fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("LoanDefaultPreprocessor must be fitted before calling transform().")
        transformed = self._transform_frame(X, fit=False)
        for column in self.feature_columns_:
            if column not in transformed.columns:
                transformed[column] = 0.0
        transformed = transformed[self.feature_columns_]
        for column, value in self.fill_values_.items():
            if column in transformed.columns:
                transformed[column] = transformed[column].fillna(value)
        return transformed.replace([np.inf, -np.inf], np.nan).fillna(0)

    def _transform_frame(self, X: pd.DataFrame, fit: bool) -> pd.DataFrame:
        df = X.copy()
        for column in RAW_FEATURE_COLUMNS:
            if column not in df.columns:
                df[column] = pd.NA

        df = df[[column for column in RAW_FEATURE_COLUMNS if column in df.columns]].copy()

        missing_df, _ = drop_high_missing_columns(df.drop(columns=["loan_status"], errors="ignore"), threshold=self.missing_threshold)
        for column in missing_df.columns:
            if column not in df.columns:
                df[column] = pd.NA

        df["term"] = parse_term(df["term"])
        df["int_rate"] = parse_percentage(df["int_rate"])
        df["revol_util"] = parse_percentage(df["revol_util"])
        df["emp_length"] = parse_emp_length(df["emp_length"])
        df["issue_d"] = parse_date(df["issue_d"])
        df["earliest_cr_line"] = parse_date(df["earliest_cr_line"])
        df["grade_num"] = df["grade"].astype("string").str.strip().str.upper().map(create_grade_mapping())
        df["sub_grade_num"] = df["sub_grade"].astype("string").str.strip().str.upper().map(create_subgrade_mapping())
        df["fico_avg"] = pd.to_numeric(df[["fico_range_low", "fico_range_high"]].mean(axis=1), errors="coerce")
        df["issue_year"] = df["issue_d"].dt.year
        df["issue_month"] = df["issue_d"].dt.month
        df["credit_age_years"] = (df["issue_d"] - df["earliest_cr_line"]).dt.days / 365.25
        df["loan_to_income"] = safe_divide(pd.to_numeric(df["loan_amnt"], errors="coerce"), pd.to_numeric(df["annual_inc"], errors="coerce"))
        monthly_income = safe_divide(pd.to_numeric(df["annual_inc"], errors="coerce"), pd.Series(12, index=df.index))
        df["dti_installment"] = pd.to_numeric(df["dti"], errors="coerce") + safe_divide(pd.to_numeric(df["installment"], errors="coerce"), monthly_income)
        if fit:
            grade_rate = df.groupby("grade_num", dropna=True)["int_rate"].mean().dropna()
            self.grade_mean_rate_ = {int(key): float(value) for key, value in grade_rate.items()}
            purpose_values = sorted(df["purpose"].astype("string").dropna().unique().tolist())
            verification_values = sorted(df["verification_status"].astype("string").dropna().unique().tolist())
            self.purpose_mapping_ = {value: idx for idx, value in enumerate(purpose_values)}
            self.verification_mapping_ = {value: idx for idx, value in enumerate(verification_values)}

        df["int_rate_grade_mean"] = df["grade_num"].map(self.grade_mean_rate_)
        df["int_rate_grade_diff"] = df["int_rate"] - df["int_rate_grade_mean"]
        df["delinq_ratio"] = safe_divide(pd.to_numeric(df["delinq_2yrs"], errors="coerce"), pd.to_numeric(df["credit_age_years"], errors="coerce") + 1)
        df["annual_inc_log"] = np.log1p(pd.to_numeric(df["annual_inc"], errors="coerce").clip(lower=0))
        df["revol_bal_log"] = np.log1p(pd.to_numeric(df["revol_bal"], errors="coerce").clip(lower=0))
        df["loan_amnt_log"] = np.log1p(pd.to_numeric(df["loan_amnt"], errors="coerce").clip(lower=0))
        df["purpose_encoded"] = df["purpose"].astype("string").map(self.purpose_mapping_).fillna(-1).astype(int)
        df["verification_encoded"] = df["verification_status"].astype("string").map(self.verification_mapping_).fillna(-1).astype(int)

        home_ownership = df["home_ownership"].astype("string").str.strip().str.upper().replace({"ANY": "OTHER", "NONE": "OTHER", pd.NA: "OTHER"})
        for column in self.home_ownership_columns_:
            label = column.replace("home_ownership_", "")
            df[column] = (home_ownership == label).astype(int)

        feature_frame = df[
            [
                "loan_amnt",
                "funded_amnt",
                "term",
                "int_rate",
                "installment",
                "grade_num",
                "sub_grade_num",
                "emp_length",
                "annual_inc_log",
                "verification_encoded",
                "purpose_encoded",
                "dti",
                "delinq_2yrs",
                "fico_avg",
                "inq_last_6mths",
                "open_acc",
                "pub_rec",
                "revol_bal_log",
                "revol_util",
                "total_acc",
                "issue_year",
                "issue_month",
                "credit_age_years",
                "loan_to_income",
                "dti_installment",
                "int_rate_grade_diff",
                "delinq_ratio",
                "home_ownership_MORTGAGE",
                "home_ownership_OWN",
                "home_ownership_RENT",
            ]
        ].copy()

        numeric_cols = feature_frame.select_dtypes(include=[np.number]).columns
        feature_frame[numeric_cols] = feature_frame[numeric_cols].replace([np.inf, -np.inf], np.nan)
        if not fit:
            for column, value in self.fill_values_.items():
                if column in feature_frame.columns:
                    feature_frame[column] = feature_frame[column].fillna(value)
        return feature_frame


def get_model_feature_names(preprocessor: LoanDefaultPreprocessor) -> List[str]:
    return list(preprocessor.feature_columns_)


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    y_true = np.asarray(y_true)[order]
    positives = (y_true == 1).sum()
    negatives = (y_true == 0).sum()
    if positives == 0 or negatives == 0:
        return 0.0
    cum_pos = np.cumsum(y_true == 1) / positives
    cum_neg = np.cumsum(y_true == 0) / negatives
    return float(np.max(np.abs(cum_pos - cum_neg)))


def gini_from_auc(auc: float) -> float:
    return 2 * auc - 1


def ensure_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df.apply(pd.to_numeric, errors="coerce")
