# PROJECT INSTRUCTION FILE
## Loan Default Prediction
**Machine Learning Project  |  Classification  |  Fintech Domain**

| Dataset | Rows | Difficulty | Primary Metric |
|:---:|:---:|:---:|:---:|
| **Lending Club Loan Data (Kaggle)** | **2.2M loan records** | **Hard** | **AUC-ROC 0.78–0.85 + KS Statistic > 0.40** |

---

# 1. PROJECT OVERVIEW

Loan default prediction determines the probability that a borrower will fail to repay their loan. Unlike Credit Risk (Project #6) which scored applicants at application time, Lending Club data includes full loan lifecycle information — payment history, grades, employment, and purpose. This is a harder, richer problem with more feature engineering opportunities and a larger, messier dataset.

This project covers the complete fintech credit scoring pipeline: data reduction from 150+ columns to a clean feature set, advanced feature engineering from loan metadata, LightGBM as the production model, and a KS Statistic evaluation which is the standard banking model validation metric.

> **Real-World Use Case**
> P2P lending platforms like LendingClub, Faircent, and LenDenClub use default prediction to: (a) set interest rate bands per risk tier, (b) auto-approve or decline applications, and (c) price loans for investor portfolios. In traditional banking (SBI, HDFC), equivalent models are called "scorecards" and are submitted to regulators (RBI) for Basel III compliance. The KS Statistic is a regulatory-standard model validation metric in India and globally.

---

# 2. DATASET DETAILS

**Source:** Lending Club Loan Data
**Platform:** Kaggle — https://www.kaggle.com/datasets/wordsforthewise/lending-club
**Files:** Use `accepted_2007_to_2018Q4.csv` — the primary accepted loans file
**License:** Public / Open Use

| Property | Value |
|:--|:--|
| Total Rows | ~2.26 million loan records |
| Total Columns | 150+ raw columns |
| Target Column | loan_status — engineer to binary (Fully Paid=0, Charged Off=1) |
| Class Distribution | ~80% Fully Paid, ~20% Charged Off — moderate imbalance |
| Missing Values | Severe — many columns have 30–90% nulls (aggressive dropping required) |
| Date Range | 2007–2018 |
| Data Types | Mix of numeric, string, percentage strings, date strings |

> **Dataset size warning:** The CSV is ~1.5GB. During development, always sample 200K–500K rows using `df.sample()` before finalizing on full data. Many agents skip this and run out of memory or wait 30+ minutes on the full dataset.

---

## Key Features to Engineer and Keep

**Drop columns with > 30% missing values immediately** — this reduces ~150 to ~60 columns. Then apply the list below.

| Feature | Type | Engineering Needed | Notes |
|:--|:--|:--|:--|
| loan_amnt | Numeric | None | Requested loan amount |
| funded_amnt | Numeric | None | Actually funded amount |
| term | String | Strip " months", convert to int (36 or 60) | 36 vs 60 month loans |
| int_rate | String | Strip "%" and convert to float | Interest rate — strong predictor |
| installment | Numeric | None | Monthly payment |
| grade | Ordinal String | Map A=7, B=6, C=5, D=4, E=3, F=2, G=1 | LendingClub internal grade — very strong predictor |
| sub_grade | Ordinal String | Map A1=35...G5=1 (35 levels) | More granular than grade |
| emp_length | String | Strip "years"/"< 1 year"/"10+ years", convert to numeric | Employment stability |
| home_ownership | Categorical | One-hot encode (RENT/OWN/MORTGAGE/OTHER) | Housing stability |
| annual_inc | Numeric | Log-transform (right-skewed) | Annual income |
| verification_status | Categorical | Label encode | Income verified or not |
| purpose | Categorical | Label encode (debt_consolidation, credit_card, etc.) | Loan purpose — strong predictor |
| dti | Numeric | None | Debt-to-income ratio — key credit metric |
| delinq_2yrs | Numeric | None | Delinquencies in past 2 years |
| fico_range_low | Numeric | Use average of fico_range_low and fico_range_high | FICO credit score |
| fico_range_high | Numeric | Combine with above | FICO credit score |
| inq_last_6mths | Numeric | None | Recent credit inquiries |
| open_acc | Numeric | None | Open credit lines |
| pub_rec | Numeric | None | Public derogatory records |
| revol_bal | Numeric | Log-transform | Revolving balance |
| revol_util | String | Strip "%", convert to float | Credit utilization ratio — key metric |
| total_acc | Numeric | None | Total credit lines |
| issue_d | Date String | Convert to year + month features | Loan issue date |
| earliest_cr_line | Date String | Compute credit_age_years = issue_d - earliest_cr_line | Age of credit history |
| loan_status | String | **TARGET** — filter and binary encode | See target section below |

---

## Target Engineering (Critical Step)

The loan_status column has many values — filter and encode carefully:

| loan_status Value | Action | Encoded Value |
|:--|:--|:--|
| Fully Paid | Keep | 0 (good loan) |
| Charged Off | Keep | 1 (default) |
| Default | Keep | 1 (default) |
| Current | **DROP** — loan still active, outcome unknown | Remove |
| Late (31-120 days) | Keep (treat as default) | 1 |
| Late (16-30 days) | Keep (treat as default) | 1 |
| In Grace Period | Keep (treat as default) | 1 |
| Does not meet credit policy. Status:... | **DROP** — policy exception loans | Remove |

> After filtering, expect ~1.3–1.8M records with ~80% class 0 and ~20% class 1.

---

# 3. STEP-BY-STEP WORKFLOW

## Step 1 — Environment Setup
Install: `pandas numpy scikit-learn xgboost lightgbm imbalanced-learn matplotlib seaborn`

---

## Step 2 — Load & EDA (`01_eda.py`)

**Load with sampling for development:**
- Load with nrows=500000 during development — full file processing for final run only
- Apply target engineering immediately (filter loan_status, encode to binary)
- Drop columns with > 30% missing values
- Plot default rate by: grade (A–G), term (36 vs 60 months), purpose, home_ownership, verification_status
- Plot distributions: int_rate, dti, annual_inc, fico_range for defaulted vs paid
- Plot default rate by issue year — check for trend over 2007–2018 (financial crisis impact visible)
- Plot top 10 loan purposes and their default rates

**Key Insights to Document:**
- Grade G loans default at ~35% vs Grade A at ~5% — grade is the single most predictive raw feature
- 60-month term loans default at ~25% vs 36-month at ~14% — longer term = higher default risk
- High dti (> 30) shows markedly elevated default rates
- "Small business" purpose has the highest default rate among all loan purposes
- Post-2015 loans show improving default rates as LendingClub tightened underwriting
- FICO score and int_rate are highly correlated (r > 0.7) — consider dropping one or using ratio

---

## Step 3 — Feature Engineering & Preprocessing (`02_preprocessing.py`)

**String cleaning (must do before any modeling):**
- term: strip " months" → int
- int_rate: strip "%" → float
- revol_util: strip "%" → float (handle "nan%" carefully)
- emp_length: parse "10+ years"→10, "< 1 year"→0, "n/a"→NaN, "X years"→X as int

**Engineered features (these significantly improve AUC):**
- FICO_AVG = (fico_range_low + fico_range_high) / 2
- CREDIT_AGE_YEARS = (issue_year - earliest_cr_line_year) — age of credit history
- LOAN_TO_INCOME = loan_amnt / annual_inc — affordability ratio
- DTI_INSTALLMENT = dti + (installment / (annual_inc / 12)) — adjusted monthly burden
- INT_RATE_GRADE_DIFF = int_rate - mean_int_rate_per_grade — how much above/below grade average is this rate
- DELINQ_RATIO = delinq_2yrs / (credit_age_years + 1) — delinquency rate normalized by credit age

**Encoding:**
- grade: ordinal map A=7, B=6, C=5, D=4, E=3, F=2, G=1
- sub_grade: ordinal map A1=35 down to G5=1
- term: already int (36 or 60)
- home_ownership: pd.get_dummies, drop OTHER and ANY (rare)
- purpose: LabelEncoder (high cardinality — one-hot would create too many columns)
- verification_status: LabelEncoder

**Log transforms (reduce skew):**
- annual_inc: log1p transform
- revol_bal: log1p transform
- loan_amnt: log1p (optional — less skewed)

**Null handling:**
- Numeric: fill with median
- emp_length: fill with mode (most common is "10+ years")
- revol_util: fill with median (moderate null rate)

**Scaling:**
- Apply StandardScaler for Logistic Regression and KNN only
- LightGBM and XGBoost do not require scaling

**Split:**
- Given 2.2M rows — use random sample of 500K for development, full data for final model
- test_size=0.2, stratify=y, random_state=42

---

## Step 4 — Handle Class Imbalance

- 80/20 is moderate imbalance — manageable with class weighting alone
- Use class_weight='balanced' for Logistic Regression
- Use scale_pos_weight=4 (80/20 ratio) for XGBoost
- Use is_unbalance=True for LightGBM
- **Do NOT use SMOTE on this dataset** — 2.2M rows, SMOTE would be prohibitively slow and does not improve significantly over class weighting for 80/20 splits

---

## Step 5 — Model Building (`03_train.py`)

| Model | Expected AUC-ROC | Expected KS | Notes |
|:--|:--|:--|:--|
| Logistic Regression | 0.70 – 0.74 | 0.32 – 0.38 | Baseline — fast, interpretable |
| Decision Tree | 0.68 – 0.72 | 0.28 – 0.35 | Useful for rule extraction |
| XGBoost | 0.76 – 0.81 | 0.40 – 0.46 | Strong performer |
| **⭐ LightGBM** | **0.78 – 0.85** | **0.42 – 0.50** | **Best model — fastest on 2M+ rows, highest AUC** |

**Why LightGBM is the clear winner here:**
- Designed for large datasets (millions of rows) — processes 2.2M records in minutes vs XGBoost hours
- Leaf-wise tree growth outperforms level-wise on this type of financial tabular data
- Natively handles the mix of categorical and numeric features without extensive preprocessing
- is_unbalance=True parameter cleanly handles 80/20 class split
- Gradient boosting on grade and int_rate features together captures non-linear interactions that logistic regression misses entirely

**Decision Tree note:**
- Include Decision Tree specifically to extract human-readable loan approval rules
- Limit max_depth=5 for interpretability
- The resulting rules (e.g., "IF grade <= D AND dti > 25 AND term=60 → predicted default") are business-presentable

---

## Step 6 — Hyperparameter Tuning

Focus on LightGBM — use RandomizedSearchCV with cv=3, scoring='roc_auc':
- num_leaves: 20–150 (controls model complexity)
- learning_rate: 0.01–0.1
- n_estimators: 200–1000
- min_child_samples: 20–200 (prevents overfitting on rare subgroups)
- subsample: 0.7–1.0
- colsample_bytree: 0.7–1.0
- reg_alpha, reg_lambda: 0.0–1.0 (L1/L2 regularization)

---

## Step 7 — Evaluation (`04_evaluate.py`)

| Metric | Target | Why This Metric |
|:--|:--|:--|
| AUC-ROC | 0.78 – 0.85 | Standard ranking metric for credit models |
| KS Statistic | > 0.40 | **Banking-standard metric** — measures max separation between default and non-default score distributions |
| Precision-Recall AUC | > 0.55 | More honest than ROC for 80/20 imbalance |
| Recall (Default) | > 65% | Missing defaults is the costlier error |
| F1 (Default) | > 55% | Balance metric |
| Gini Coefficient | > 0.55 | Gini = 2×AUC - 1 — used in European banking regulation |

**KS Statistic Explained (document this in README):**
- Sort all predictions by probability score descending
- Compute cumulative % of true defaults captured (TPR) and cumulative % of non-defaults (FPR) at each score threshold
- KS = maximum gap between these two cumulative curves
- KS > 0.20 = acceptable, KS > 0.30 = good, KS > 0.40 = strong, KS > 0.50 = excellent
- This is the #1 metric used by Indian and global bank regulators for scorecard validation

---

# 4. FEATURE IMPORTANCE (Expected After LightGBM Training)

| Rank | Feature | Importance Level | Business Insight |
|:--|:--|:--|:--|
| 1 | grade / sub_grade | Very High | LendingClub's own risk assessment — most predictive single feature |
| 2 | int_rate | Very High | Interest rate encodes risk — high rate = high risk applicant |
| 3 | FICO_AVG (engineered) | Very High | External credit bureau score |
| 4 | dti | High | Debt-to-income — financial stress indicator |
| 5 | LOAN_TO_INCOME (engineered) | High | Affordability: large loan vs small income = higher default |
| 6 | term | High | 60-month loans default 2x more than 36-month |
| 7 | revol_util | High | Credit utilization > 80% signals financial stress |
| 8 | CREDIT_AGE_YEARS (engineered) | Medium-High | Longer credit history = more reliable borrower |
| 9 | annual_inc (log) | Medium-High | Higher income = lower default probability |
| 10 | purpose | Medium | Small business and credit card purposes have highest defaults |
| 11 | inq_last_6mths | Medium | Recent credit seeking = potential financial stress |
| 12 | INT_RATE_GRADE_DIFF (engineered) | Medium | Rate above grade average suggests manual override — risk signal |
| 13 | emp_length | Low-Medium | Longer employment = more stable income |
| 14 | home_ownership | Low-Medium | RENT slightly higher default than MORTGAGE |

---

# 5. PROJECT STRUCTURE

```
11_loan_default/
├── data/
│   ├── raw/accepted_2007_to_2018Q4.csv
│   └── processed/
│       ├── loans_cleaned.csv
│       └── features_engineered.csv
├── models/
│   ├── lgbm_model.pkl
│   └── decision_tree_rules.pkl
├── pipeline/
│   ├── 01_eda.py
│   ├── 02_preprocessing.py
│   ├── 03_train.py
│   └── 04_evaluate.py
├── outputs/
│   ├── default_rate_by_grade.png
│   ├── roc_curve_all_models.png
│   ├── pr_curve.png
│   ├── ks_plot.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── decision_tree_rules.png
├── app.py
├── path_utils.py
└── README.md
```

---

# 6. STREAMLIT APP SPECIFICATION (`app.py`)

## Layout
**Page title:** Loan Default Predictor — Fintech Credit Scoring Engine
**Theme:** Professional banking look — navy/white with subtle grid, no bright colors
**Sidebar:** Model selector (4 models), threshold slider (0.2–0.6), sample size note (trained on 500K records)

## Sections & Visualizations

### Section 1 — Project Overview
- What is loan default prediction vs credit risk scoring? Explain the distinction
- KS Statistic explainer: "The banking-standard metric you won't find in basic ML courses"
- Key numbers: 2.2M loans, 2007–2018, 80/20 default split
- Why LightGBM was chosen over XGBoost for this scale

### Section 2 — Live Loan Scoring Tool
- Input fields (loan application form layout):
  - Loan Amount (slider ₹50K–₹10L)
  - Term (radio: 36 months / 60 months)
  - Annual Income (number input)
  - DTI — Debt-to-Income Ratio (slider 0–60%)
  - Credit Grade (selectbox A through G)
  - FICO Score (slider 580–850)
  - Employment Length (slider 0–10+ years)
  - Loan Purpose (selectbox: debt consolidation, credit card, home improvement, etc.)
  - Home Ownership (selectbox: Rent / Own / Mortgage)
  - Revolving Utilization % (slider 0–100%)
  - Delinquencies in Past 2 Years (number input 0–10)
  - Interest Rate (auto-calculated based on grade + risk, or manually override)
- **Output Panel:**
  - Default Probability: large % display with color band
  - Risk Grade Assignment: AAA / AA / A / BBB / BB / B / CCC (internal scoring scale)
  - Approval Recommendation: Auto Approve / Manual Review / Decline
  - Suggested Interest Rate Band based on risk tier
  - Top 5 risk factors driving the score (horizontal bar chart)

**Insight this gives:** Demonstrates complete loan origination workflow — scoring, grading, rate suggestion, decision. This is what fintech hiring managers want to see.

### Section 3 — Portfolio-Level Risk Dashboard
- **Chart 1 — Default Rate by Loan Grade** (bar chart A→G):
  - Shows steep progression from A (~5%) to G (~35%)
  - Insight: "Grade is the most predictive raw feature because it encodes LendingClub's own proprietary risk assessment — models that include grade effectively inherit years of expert underwriting"
- **Chart 2 — Default Rate by Loan Purpose** (horizontal bar chart):
  - Small business and renewable energy loans default most
  - Debt consolidation defaults at moderate rate despite being most common purpose
  - Insight: "Purpose reveals borrower intent — consolidation borrowers often have existing debt problems; small business has highest volatility"
- **Chart 3 — Default Rate by Issue Year** (line chart 2007–2018):
  - Shows spike during 2007–2009 financial crisis, gradual improvement post-2012
  - Insight: "Macro-economic conditions dominate all individual borrower factors during crises — this is why banks stress-test models against recession scenarios"
- **Chart 4 — DTI vs Default Rate** (binned bar chart):
  - Shows near-linear relationship — each 5% DTI increase raises default rate by ~2%
  - Insight: "DTI is the most interpretable risk signal — directly measures monthly debt burden as a fraction of income"
- **Chart 5 — FICO Score Distribution: Defaulted vs Fully Paid** (overlapping histogram):
  - Clear separation — defaulters cluster at FICO 620–680, paid cluster at 700–780
  - Insight: "FICO 700 is the practical approval threshold visible in this data — below it, approval requires compensating factors"

### Section 4 — Model Performance Center
- **Chart 6 — ROC Curves for All 4 Models** (single chart):
  - LightGBM clearly best curve
  - Decision Tree has smallest AUC — but most interpretable
  - Insight: "Model selection is a trade-off between performance and explainability — in regulated industries, a less accurate but explainable model may be legally required"
- **Chart 7 — KS Plot (Lift Chart)**:
  - X-axis: % of population scored (sorted by model score descending)
  - Y-axis: cumulative % of defaults captured
  - Diagonal = random model baseline
  - LightGBM KS curve vs baseline
  - Mark the KS statistic (maximum gap) with an annotation
  - Insight: "KS=0.45 means: if we reject the top 30% riskiest applicants, we would prevent 75% of all defaults while only declining 30% of total applications — this is the business case for credit scoring"
- **Chart 8 — Precision-Recall Curve**:
  - More honest evaluation than ROC for 80/20 imbalance
  - Show all 4 models
- **Chart 9 — Confusion Matrix** (at selected threshold from sidebar):
  - Updates dynamically when threshold slider moves
  - Show: Defaults correctly caught (TP), False Alarms (FP), Missed Defaults (FN), Correct Approvals (TN)

### Section 5 — Decision Tree Rules Visualizer
- **Chart 10 — Decision Tree (max_depth=5) visualization** (using sklearn's plot_tree or export_text):
  - Shows human-readable loan rejection rules
  - Example rule path: "IF grade ≤ D AND dti > 28 AND term = 60 → DECLINE"
  - Insight: "Decision trees produce explainable rules that can be reviewed by compliance teams and submitted to regulators — no black-box criticism applies to rule-based decisions"
- Top 10 most common rule paths from Decision Tree displayed as text

### Section 6 — Feature Importance & Engineering Impact
- **Chart 11 — LightGBM Feature Importance** (top 14 features, horizontal bar):
  - Color engineered features differently (e.g., orange) vs raw features (blue)
  - Insight: "5 of the top 14 features are engineered — FICO_AVG, LOAN_TO_INCOME, CREDIT_AGE_YEARS, DTI_INSTALLMENT, and INT_RATE_GRADE_DIFF all outperform some raw features. Feature engineering added ~3% AUC over raw-only model"
- **Chart 12 — AUC With vs Without Engineered Features** (bar comparison):
  - Raw features only AUC vs engineered + raw AUC
  - Quantifies the value of feature engineering
  - Insight: "This chart proves to hiring managers that feature engineering was deliberate and measurable — not just added for complexity"

### Section 7 — Business Impact Simulator
- Input: Monthly application volume, average loan size, bank's loss-given-default %
- Output at current model threshold:
  - Defaults prevented per month
  - Revenue preserved (defaults prevented × avg loan × LGD)
  - Legitimate loans declined (false positives — revenue foregone)
  - Net financial impact = Revenue preserved - Revenue foregone
- Threshold slider: show how moving from 0.3 to 0.5 changes the trade-off
- Insight: "This converts a 0.82 AUC number into a monthly ₹X crore savings figure — the most impressive slide in any data science interview or portfolio review"

---

# 7. COMMON MISTAKES TO AVOID

- **Including Current/In Grace Period loans in training** — these have unknown outcomes and will corrupt the target variable
- **Not engineering the target variable correctly** — loan_status has 9 values; mapping wrongly biases the default rate
- **Training on 2.2M rows during development** — always sample 200K–500K first; full-data run only for final model
- **One-hot encoding purpose column** — 14 categories × 2.2M rows creates memory issues; use LabelEncoder instead
- **Not parsing string columns** (int_rate "13.56%", term " 36 months") — leaving as strings causes silent errors in LightGBM
- **Using XGBoost on full 2.2M data** — XGBoost is 3–5x slower than LightGBM at this scale; always use LightGBM for this dataset
- **Not documenting KS Statistic** — this is the differentiator metric that shows fintech domain knowledge; most ML portfolios only show AUC
- **Not engineering LOAN_TO_INCOME and CREDIT_AGE_YEARS** — the two most impactful engineered features; skipping them costs ~2% AUC
- **Keeping grade AND sub_grade as separate features without ordinal encoding** — they must be mapped to numeric ordinals; leaving as strings or one-hot destroying their ordinal information

---

# 8. EXPECTED RESULTS SUMMARY

| Metric | Logistic Reg. | Decision Tree | XGBoost | ⭐ LightGBM (Best) |
|:--|:--|:--|:--|:--|
| AUC-ROC | 0.70–0.74 | 0.68–0.72 | 0.76–0.81 | **0.78–0.85** |
| KS Statistic | 0.32–0.38 | 0.28–0.35 | 0.40–0.46 | **0.42–0.50** |
| PR-AUC | 0.42–0.48 | 0.38–0.44 | 0.52–0.58 | **0.55–0.62** |
| Recall (Default) | 58–65% | 55–62% | 64–72% | **66–75%** |
| F1 (Default) | 48–54% | 44–52% | 54–62% | **57–65%** |
| Training Time (500K) | ~10s | ~5s | ~8min | **~45s** |

---

# 9. DELIVERABLES CHECKLIST

- pipeline/ with 4 .py files (eda → preprocessing → train → evaluate)
- LightGBM model + Decision Tree both saved as .pkl
- ROC Curve + PR Curve (all 4 models)
- KS Plot with statistic annotated
- Feature Importance chart with engineered features highlighted
- Decision Tree rules visualization (max_depth=5)
- AUC comparison: raw features vs engineered features
- README.md: target engineering rationale, KS Statistic explanation, why LightGBM over XGBoost, feature engineering business justification
- Streamlit app with 7 sections including Business Impact Simulator

---
*Loan Default Prediction  |  ML Project Instruction File  |  Fintech Classification Project #11*
