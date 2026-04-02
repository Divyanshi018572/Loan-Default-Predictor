---
title: Loan Default Predictor
emoji: 🏦
colorFrom: blue
colorTo: green
sdk: streamlit
app_file: app.py
pinned: false
short_description: Loan default scoring app with Streamlit.
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

# Loan Default Prediction

End-to-end fintech credit-scoring project built from Lending Club loan performance data.

## Executive Report

### Business Objective

Predict probability of loan default and support three-way underwriting actions:
- Auto Approve
- Manual Review
- Decline

### Latest Benchmark Snapshot

Run configuration:
- Processed rows: 482,578 (from 700K raw-row read)
- Train mode: tuned (`RandomizedSearchCV`, 20 iterations)
- Threshold for confusion-matrix/business simulation: 0.35

Model metrics (test split):

| Model | AUC | KS | Gini |
|:--|:--:|:--:|:--:|
| Logistic Regression | 0.7299 | 0.3392 | 0.4599 |
| Decision Tree | 0.7194 | 0.3200 | 0.4389 |
| XGBoost | 0.7398 | 0.3516 | 0.4795 |
| **LightGBM** | **0.7400** | **0.3521** | **0.4799** |

Current best model:
- Best by AUC: LightGBM
- Best by KS: LightGBM

### Interpretation

- The model currently shows good separation power (KS ~0.35), but not yet the target strong band (>0.40).
- For this dataset profile and sampled training size, performance is stable across gradient boosting families (XGBoost and LightGBM are very close).
- Model is production-demo ready for portfolio and interview workflows, with room for further uplift.

### Recommended Next Improvement Cycle

To push KS toward 0.40+:
- Train on larger slices via chunked preprocessing (memory-safe), then full-data final fit.
- Use time-based validation (`issue_year` split) in addition to random split for drift-robust tuning.
- Add monotonic/ratio features (for example utilization-to-income variants and grade-conditioned interactions).
- Perform model-specific threshold optimization by business objective (maximize defaults caught under approval constraints).
- Add calibration and reject-inference analysis for stronger lending-policy behavior.

## Dataset

Use the Kaggle dataset: [Lending Club Loan Data](https://www.kaggle.com/datasets/wordsforthewise/lending-club)

Download `accepted_2007_to_2018Q4.csv` and place it in `data/raw/`.

I could not fetch the Kaggle file directly from this environment, so the project is built to run once you download it locally.

## Live Demo

Open the deployed Space here: [Loan Default Predictor on Hugging Face](https://huggingface.co/spaces/Divya499/SupplyChain-XGB)

The live app includes the executive overview, model prediction workflow, insight dashboard, and visualization pages.

## Project Layout

```
app.py
path_utils.py
requirements.txt
README.md
.gitignore
data/
  raw/ (local only; ignored)
  processed/ (generated; ignored)
  README.md
docs/
  11_Loan_Default_Instructions.md
  README.md
pipeline/
  01_eda.py
  02_preprocessing.py
  03_train.py
  04_evaluate.py
models/ (generated; ignored)
outputs/ (generated; ignored)
```

## Setup

```bash
pip install -r requirements.txt
```

## Run the Pipeline

1. EDA

```bash
python pipeline/01_eda.py --sample-size 500000
```

2. Preprocessing

```bash
python pipeline/02_preprocessing.py --sample-size 500000
```

3. Training

```bash
python pipeline/03_train.py --sample-size 500000 --tune --lgbm-search-iter 20
```

4. Evaluation

```bash
python pipeline/04_evaluate.py
```

5. Streamlit app

```bash
streamlit run app.py
```

If default ports are occupied:

```bash
streamlit run app.py --server.port 8510
```

## Notes

- The project follows the instruction file's target engineering rules for `loan_status`.
- The preprocessing stage drops columns with more than 30% missing values.
- LightGBM is used as the primary production model.
- The app loads saved artifacts from `models/` and `outputs/`.

---

Built by [Divyanshi](https://github.com/Divyanshi018572) | [LinkedIn](https://www.linkedin.com/in/divyanshi018572/) | [GitHub](https://github.com/Divyanshi018572)
