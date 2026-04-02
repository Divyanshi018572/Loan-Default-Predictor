from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from path_utils import model_path, output_path, processed_path, locate_raw_data
from pipeline.common import LoanDefaultPreprocessor, drop_high_missing_columns, engineer_target


def main() -> None:
    parser = argparse.ArgumentParser(description="Loan default preprocessing")
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--sample-size", type=int, default=500000)
    parser.add_argument("--output-name", type=str, default="features_engineered.csv")
    args = parser.parse_args()

    data_path = locate_raw_data(args.data_path)
    df = pd.read_csv(data_path, low_memory=False, nrows=args.sample_size)
    df, dropped_columns = drop_high_missing_columns(df, threshold=0.30)
    df = engineer_target(df)
    preprocessor = LoanDefaultPreprocessor()
    preprocessor.fit(df)
    features = preprocessor.transform(df)

    processed_file = processed_path(args.output_name)
    features.assign(target=df["target"].values).to_csv(processed_file, index=False)
    joblib.dump(preprocessor, model_path("preprocessor.pkl"))

    summary = {
        "rows": int(len(df)),
        "dropped_columns": dropped_columns,
        "feature_columns": features.columns.tolist(),
        "output_file": str(processed_file),
    }
    output_path("preprocessing_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
