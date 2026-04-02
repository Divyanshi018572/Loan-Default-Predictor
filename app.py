from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from path_utils import model_path, output_path, processed_path
from pipeline.common import LoanDefaultPreprocessor


st.set_page_config(page_title="Loan Default Predictor", page_icon="🏦", layout="wide")


def load_bundle():
    bundle_file = model_path("loan_default_bundle.pkl")
    if bundle_file.exists():
        return joblib.load(bundle_file)
    return None


def maybe_read_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def top_models_by_auc(metrics_map: dict, k: int = 3) -> list[str]:
    if not metrics_map:
        return []
    ranking = sorted(metrics_map.items(), key=lambda item: item[1].get("auc", 0.0), reverse=True)
    return [name for name, _ in ranking[:k]]


def metric_or_zero(metrics_map: dict, model_name: str, key: str) -> float:
    return float(metrics_map.get(model_name, {}).get(key, 0.0))


def maybe_show_image(filename: str, caption: str) -> bool:
    image_path = output_path(filename)
    if image_path.exists():
        st.image(str(image_path), use_column_width=True, caption=caption)
        return True
    return False


def load_processed_preview(rows: int = 120000) -> pd.DataFrame:
    dataset_path = processed_path("features_engineered.csv")
    if not dataset_path.exists():
        return pd.DataFrame()
    return pd.read_csv(dataset_path, nrows=rows)


def load_feature_importance(preprocessor: LoanDefaultPreprocessor) -> pd.DataFrame:
    feature_path = output_path("feature_importance.csv")
    if feature_path.exists():
        return pd.read_csv(feature_path)
    return pd.DataFrame({"feature": preprocessor.feature_columns_, "importance": np.arange(len(preprocessor.feature_columns_), 0, -1)})


def predict_bundle(bundle, model_name: str, input_df: pd.DataFrame):
    preprocessor = bundle["preprocessor"]
    scaler = bundle["scaler"]
    model = bundle["models"][model_name]
    transformed = preprocessor.transform(input_df)
    if model_name == "logistic_regression":
        transformed = scaler.transform(transformed)
    return model.predict_proba(transformed)[:, 1][0], transformed


def score_to_label(probability: float) -> str:
    if probability < 0.20:
        return "AAA"
    if probability < 0.30:
        return "AA"
    if probability < 0.40:
        return "A"
    if probability < 0.50:
        return "BBB"
    if probability < 0.60:
        return "BB"
    if probability < 0.70:
        return "B"
    return "CCC"


def recommendation(probability: float) -> str:
    if probability < 0.30:
        return "Auto Approve"
    if probability < 0.55:
        return "Manual Review"
    return "Decline"


def explain_risk_factors(transformed: pd.DataFrame, feature_importance: pd.DataFrame) -> pd.DataFrame:
    importance_map = feature_importance.set_index("feature")["importance"].to_dict()
    medians = transformed.median(numeric_only=True)
    deltas = {}
    for feature in transformed.columns:
        if feature not in importance_map:
            continue
        current = float(transformed.iloc[0][feature])
        baseline = float(medians.get(feature, 0))
        deltas[feature] = abs(current - baseline) * float(importance_map.get(feature, 0))
    top_features = sorted(deltas.items(), key=lambda item: item[1], reverse=True)[:5]
    rows = []
    for feature, score in top_features:
        current = float(transformed.iloc[0][feature])
        baseline = float(medians.get(feature, 0))
        direction = "higher" if current >= baseline else "lower"
        rows.append({"feature": feature, "impact": score, "direction": direction})
    return pd.DataFrame(rows)


def render_hero() -> None:
    st.markdown(
        '<div class="hero"><h1>Loan Default Predictor</h1><p>Risk intelligence console for fintech underwriting, scorecard governance, and portfolio strategy.</p></div>',
        unsafe_allow_html=True,
    )


def render_executive_overview(training_summary: dict, data_preview: pd.DataFrame) -> None:
    st.markdown('<div class="section-chip">Executive Overview</div>', unsafe_allow_html=True)
    st.subheader("Executive Overview")
    best_auc_model = training_summary.get("best_model_by_auc", training_summary.get("best_model", "lightgbm"))
    best_ks_model = training_summary.get("best_model_by_ks", "lightgbm")
    metrics_map = training_summary.get("metrics", {})
    best_auc_value = float(metrics_map.get(best_auc_model, {}).get("auc", 0.0))
    best_ks_value = float(metrics_map.get(best_ks_model, {}).get("ks", 0.0))
    default_rate = float(data_preview["target"].mean()) if not data_preview.empty else 0.20

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Portfolio Default Rate", f"{default_rate:.1%}")
    c2.metric("Best AUC Model", str(best_auc_model))
    c3.metric("Best AUC", f"{best_auc_value:.3f}")
    c4.metric("Best KS", f"{best_ks_value:.3f}")

    lcol, rcol = st.columns([1.1, 1])
    with lcol:
        st.markdown(
            """
            - Ranking quality drives credit decisions: prioritize AUC and KS over plain accuracy.
            - Threshold strategy controls risk appetite: stricter cutoffs reduce defaults but lower approvals.
            - Engineered features enable better separation of risky and reliable borrowers.
            """
        )
    with rcol:
        if metrics_map:
            compact = pd.DataFrame(metrics_map).T[["auc", "ks", "gini"]].sort_values("auc", ascending=False)
            st.dataframe(compact.style.format("{:.4f}"), use_container_width=True)
        else:
            st.info("Training summary metrics not available yet.")

    st.markdown("### Key Highlights")
    h1, h2, h3 = st.columns(3)
    h1.markdown(
        """
        <div class="metric-card">
            <h4>Risk Separation</h4>
            <p>Top model KS indicates meaningful separation between likely defaults and likely non-defaults, suitable for threshold policying.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    h2.markdown(
        """
        <div class="metric-card">
            <h4>Business Utility</h4>
            <p>Scorecards can directly power auto-approve, manual-review, and decline flows with explainable risk drivers.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    h3.markdown(
        """
        <div class="metric-card">
            <h4>Model Governance</h4>
            <p>AUC, KS, and Gini are tracked together to align with practical banking model-monitoring standards.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_prediction(bundle: dict, models: dict, feature_importance: pd.DataFrame, default_model: str | None = None) -> None:
    st.markdown('<div class="section-chip">Model Prediction</div>', unsafe_allow_html=True)
    st.subheader("Live Model Prediction")
    model_list = list(models.keys())
    default_idx = model_list.index(default_model) if default_model in model_list else (model_list.index("lightgbm") if "lightgbm" in models else 0)
    model_choice = st.selectbox("Model", model_list, index=default_idx)

    with st.form("score_form"):
        col1, col2, col3 = st.columns(3)
        loan_amnt = col1.slider("Loan Amount", 50000, 1000000, 250000, step=5000)
        term = col1.radio("Term", ["36 months", "60 months"], horizontal=True)
        annual_inc = col1.number_input("Annual Income", min_value=100000, max_value=50000000, value=1200000, step=50000)
        int_rate = col1.slider("Interest Rate %", 5.0, 35.0, 14.0, 0.1)
        dti = col2.slider("DTI", 0.0, 60.0, 18.0, 0.5)
        grade = col2.selectbox("Credit Grade", list("ABCDEFG"), index=2)
        fico = col2.slider("FICO Score", 580, 850, 720)
        emp_length = col2.slider("Employment Length", 0, 10, 5)
        purpose = col3.selectbox("Loan Purpose", ["debt_consolidation", "credit_card", "home_improvement", "small_business", "major_purchase", "car", "medical", "vacation", "house", "other"])
        home_ownership = col3.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE"])
        revol_util = col3.slider("Revolving Utilization %", 0, 100, 42)
        delinq_2yrs = col3.number_input("Delinquencies in Past 2 Years", min_value=0, max_value=20, value=0)
        submitted = st.form_submit_button("Score Application")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "loan_amnt": loan_amnt,
                    "funded_amnt": loan_amnt,
                    "term": term,
                    "int_rate": f"{int_rate}%",
                    "installment": loan_amnt / 36,
                    "grade": grade,
                    "sub_grade": f"{grade}3",
                    "emp_length": f"{emp_length} years",
                    "home_ownership": home_ownership,
                    "annual_inc": annual_inc,
                    "verification_status": "Verified",
                    "purpose": purpose,
                    "dti": dti,
                    "delinq_2yrs": delinq_2yrs,
                    "fico_range_low": fico - 10,
                    "fico_range_high": fico + 10,
                    "inq_last_6mths": 1,
                    "open_acc": 8,
                    "pub_rec": 0,
                    "revol_bal": min(loan_amnt * 0.4, 500000),
                    "revol_util": f"{revol_util}%",
                    "total_acc": 18,
                    "issue_d": "Jan-2018",
                    "earliest_cr_line": "Jan-2009",
                }
            ]
        )
        probability, transformed = predict_bundle(bundle, model_choice, input_df)
        risk_label = score_to_label(probability)
        approval = recommendation(probability)
        risk_band = "green" if probability < 0.3 else "amber" if probability < 0.55 else "red"

        m1, m2, m3, m4 = st.columns(4)
        color = "#0f766e" if risk_band == "green" else "#d97706" if risk_band == "amber" else "#b91c1c"
        m1.markdown(f'<div class="metric-card"><h4>Default Probability</h4><h2 style="color:{color};">{probability:.1%}</h2></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="metric-card"><h4>Risk Grade</h4><h2>{risk_label}</h2></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="metric-card"><h4>Recommendation</h4><h2>{approval}</h2></div>', unsafe_allow_html=True)
        m4.markdown(f'<div class="metric-card"><h4>Suggested Rate</h4><h2>{int_rate + probability * 8:.1f}%</h2></div>', unsafe_allow_html=True)

        risk_factors = explain_risk_factors(transformed, feature_importance)
        if not risk_factors.empty:
            fig = px.bar(risk_factors.sort_values("impact"), x="impact", y="feature", orientation="h", title="Top Risk Drivers")
            fig.update_traces(marker_color="#4f9bff")
            fig.update_layout(template="plotly_dark", margin=dict(l=8, r=8, t=42, b=8), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)


def render_insights(data_preview: pd.DataFrame, threshold: float, bundle: dict) -> None:
    st.markdown('<div class="section-chip">Insights</div>', unsafe_allow_html=True)
    st.subheader("Portfolio Insights")
    if data_preview.empty:
        st.warning("Processed feature file not found for insights. Run preprocessing and training first.")
        return

    pv1, pv2 = st.columns(2)
    with pv1:
        grade_map = {7: "A", 6: "B", 5: "C", 4: "D", 3: "E", 2: "F", 1: "G"}
        by_grade = data_preview.groupby("grade_num")["target"].mean().reset_index()
        by_grade["grade"] = by_grade["grade_num"].map(grade_map)
        by_grade = by_grade.dropna().sort_values("grade")
        fig_grade = px.bar(by_grade, x="grade", y="target", title="Default Rate by Loan Grade", color_discrete_sequence=["#4f9bff"])
        fig_grade.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", yaxis_title="Default Rate")
        st.plotly_chart(fig_grade, use_container_width=True)
    with pv2:
        issue = data_preview.groupby("issue_year")["target"].mean().reset_index().sort_values("issue_year")
        fig_issue = px.line(issue, x="issue_year", y="target", markers=True, title="Default Rate by Issue Year")
        fig_issue.update_traces(line_color="#47d3a4")
        fig_issue.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", yaxis_title="Default Rate")
        st.plotly_chart(fig_issue, use_container_width=True)

    st.subheader("Business Impact Simulator")
    col_a, col_b, col_c = st.columns(3)
    monthly_apps = col_a.number_input("Monthly Application Volume", min_value=1000, max_value=1000000, value=50000, step=1000)
    avg_loan = col_b.number_input("Average Loan Size", min_value=10000, max_value=5000000, value=250000, step=5000)
    lgd = col_c.slider("Loss Given Default %", 0.1, 0.9, 0.45, 0.05)
    st.caption("Revenue foregone uses a 5% opportunity-cost proxy for declined good loans.")

    base_default_rate = float(bundle.get("metrics", {}).get("lightgbm", {}).get("ks", 0.20))
    estimated_defaults = monthly_apps * max(base_default_rate, 0.20)
    prevented = estimated_defaults * max(1 - threshold, 0.2)
    revenue_preserved = prevented * avg_loan * lgd
    false_positives = monthly_apps * 0.08 * threshold
    revenue_foregone = false_positives * avg_loan * 0.05
    net_impact = revenue_preserved - revenue_foregone

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Defaults Prevented / Month", f"{prevented:,.0f}")
    b2.metric("Revenue Preserved", f"₹{revenue_preserved:,.0f}")
    b3.metric("Legitimate Loans Declined", f"{false_positives:,.0f}")
    b4.metric("Net Financial Impact", f"₹{net_impact:,.0f}")


def render_visualization(feature_importance: pd.DataFrame, training_summary: dict, evaluation_summary: dict) -> None:
    st.markdown('<div class="section-chip">Visualization</div>', unsafe_allow_html=True)
    st.subheader("Model Visualizations")
    v1, v2 = st.columns(2)
    with v1:
        if not maybe_show_image("roc_curve_all_models.png", "ROC Curves"):
            st.info("ROC curve image not available yet.")
        else:
            st.caption("Insight: Curves farther from the diagonal indicate stronger borrower-risk ranking power.")
    with v2:
        if not maybe_show_image("pr_curve.png", "Precision-Recall Curves"):
            st.info("PR curve image not available yet.")
        else:
            st.caption("Insight: PR performance is critical in imbalanced default datasets because positive cases are rarer.")

    v3, v4 = st.columns(2)
    with v3:
        if not maybe_show_image("ks_plot.png", "KS Plot"):
            st.info("KS plot not available yet.")
        else:
            st.caption("Insight: Higher KS means better separation of risky and safe borrowers across score bands.")
    with v4:
        if not maybe_show_image("confusion_matrix.png", "Confusion Matrix"):
            st.info("Confusion matrix not available yet.")
        else:
            st.caption("Insight: Tune threshold to reduce missed defaults while controlling false alarms.")

    st.subheader("Feature Importance")
    top_importance = feature_importance.head(14).sort_values("importance")
    engineered_features = {"fico_avg", "loan_to_income", "credit_age_years", "dti_installment", "int_rate_grade_diff", "delinq_ratio"}
    top_importance["type"] = top_importance["feature"].apply(lambda x: "Engineered" if x in engineered_features else "Raw")
    fig = px.bar(
        top_importance,
        x="importance",
        y="feature",
        color="type",
        orientation="h",
        title="LightGBM Feature Importance",
        color_discrete_map={"Engineered": "#ff9f43", "Raw": "#4f9bff"},
    )
    fig.update_layout(template="plotly_dark", margin=dict(l=8, r=8, t=46, b=8), paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

    if evaluation_summary:
        metric_table = pd.DataFrame(evaluation_summary.get("metrics", {})).T
        if not metric_table.empty:
            st.dataframe(metric_table.style.format("{:.4f}"), use_container_width=True)

    if training_summary.get("metrics"):
        rows = []
        for model_name, m in training_summary["metrics"].items():
            rows.append({"Model": model_name, "AUC": m.get("auc", 0.0), "KS": m.get("ks", 0.0)})
        perf_df = pd.DataFrame(rows)
        if not perf_df.empty:
            auc_comp = px.bar(perf_df, x="Model", y="AUC", title="AUC by Model", color_discrete_sequence=["#47d3a4"])
            auc_comp.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(auc_comp, use_container_width=True)


def main() -> None:
    bundle = load_bundle()
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Serif:wght@400;600&display=swap');

        :root {
            --bg-900: #070b14;
            --bg-800: #0d1626;
            --panel-700: #111f33;
            --panel-600: #172a44;
            --ink: #e7eef9;
            --good: #0f766e;
            --warn: #b45309;
            --bad: #b91c1c;
        }

        .stApp {
            background:
                radial-gradient(1200px 400px at 110% -10%, rgba(79, 155, 255, 0.20), transparent),
                radial-gradient(1000px 300px at -5% 12%, rgba(71, 211, 164, 0.10), transparent),
                linear-gradient(180deg, var(--bg-900) 0%, var(--bg-800) 100%);
            color: var(--ink);
            font-family: 'Space Grotesk', 'Segoe UI', sans-serif;
        }

        h1, h2, h3 {
            font-family: 'IBM Plex Serif', Georgia, serif;
            letter-spacing: 0.2px;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }

        .hero {
            background:
                linear-gradient(120deg, #0d1a2e 0%, #183352 100%);
            color: white;
            padding: 1.4rem 1.7rem;
            border-radius: 20px;
            box-shadow: 0 16px 40px rgba(16, 37, 63, 0.22);
            position: relative;
            overflow: hidden;
            margin-bottom: 0.7rem;
        }

        .hero:after {
            content: "";
            position: absolute;
            right: -80px;
            top: -80px;
            width: 220px;
            height: 220px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.12);
        }

        .metric-card {
            background: linear-gradient(160deg, var(--panel-700), var(--panel-600));
            border-radius: 16px;
            padding: 1rem;
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.28);
            border: 1px solid rgba(79, 155, 255, 0.15);
        }

        .section-chip {
            display: inline-block;
            font-size: 0.72rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #8ec3ff;
            background: rgba(79, 155, 255, 0.10);
            border: 1px solid rgba(79, 155, 255, 0.25);
            padding: 0.25rem 0.55rem;
            border-radius: 999px;
            margin-bottom: 0.35rem;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0d1626 0%, #0a1220 100%);
            border-right: 1px solid rgba(79, 155, 255, 0.18);
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span {
            color: #d9e7ff !important;
        }

        [data-testid="stSidebar"] .stRadio > div,
        [data-testid="stSidebar"] .stSlider,
        [data-testid="stSidebar"] .stSelectbox {
            background: rgba(79, 155, 255, 0.06);
            border: 1px solid rgba(79, 155, 255, 0.18);
            border-radius: 12px;
            padding: 0.35rem 0.45rem;
        }

        .sidebar-card {
            background: linear-gradient(140deg, #11233b, #173357);
            border: 1px solid rgba(79, 155, 255, 0.28);
            border-radius: 14px;
            padding: 0.75rem 0.8rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.22);
        }

        .sidebar-subtle {
            background: rgba(79, 155, 255, 0.08);
            border: 1px solid rgba(79, 155, 255, 0.18);
            border-radius: 12px;
            padding: 0.55rem 0.7rem;
            margin: 0.45rem 0 0.55rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    render_hero()

    if bundle is None:
        st.warning("Train the project first. Place accepted_2007_to_2018Q4.csv in data/raw/ and run the pipeline scripts.")
        st.stop()

    preprocessor = bundle["preprocessor"]
    models = bundle["models"]
    feature_importance = load_feature_importance(preprocessor)
    training_summary = maybe_read_json(output_path("training_summary.json"))
    evaluation_summary = maybe_read_json(output_path("evaluation_summary.json"))
    data_preview = load_processed_preview()
    metrics_map = training_summary.get("metrics", {})
    top3 = top_models_by_auc(metrics_map, k=3)

    st.sidebar.markdown(
        '<div class="sidebar-card"><h3 style="margin:0;">Control Center</h3><p style="margin:0.25rem 0 0 0; font-size:0.88rem; color:#b7d2ff;">Navigate pages, compare models, and adjust policy threshold.</p></div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown('<div class="sidebar-subtle"><b>Navigation</b></div>', unsafe_allow_html=True)
    page = st.sidebar.radio(
        "Go to",
        ["Executive Overview", "Model Prediction", "Insights", "Visualization"],
        index=0,
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown('<div class="sidebar-subtle"><b>Global Controls</b></div>', unsafe_allow_html=True)
    threshold = st.sidebar.slider("Decision Threshold", 0.2, 0.6, 0.35, 0.01)
    if top3:
        st.sidebar.markdown("---")
        st.sidebar.markdown('<div class="sidebar-subtle"><b>Top 3 Models</b></div>', unsafe_allow_html=True)
        selected_top_model = st.sidebar.radio("Quick Model Access", top3, index=0)
        auc_val = metric_or_zero(metrics_map, selected_top_model, "auc")
        ks_val = metric_or_zero(metrics_map, selected_top_model, "ks")
        st.sidebar.caption(f"Selected: {selected_top_model} | AUC={auc_val:.3f} | KS={ks_val:.3f}")
    else:
        selected_top_model = None
    st.sidebar.caption("Trained on a 500K-row sample by default for development.")
    st.sidebar.markdown("---")
    st.sidebar.caption("Dashboard pages adapt to available output artifacts.")

    if page == "Executive Overview":
        render_executive_overview(training_summary, data_preview)
    elif page == "Model Prediction":
        render_model_prediction(bundle, models, feature_importance, default_model=selected_top_model)
    elif page == "Insights":
        render_insights(data_preview, threshold, bundle)
    else:
        render_visualization(feature_importance, training_summary, evaluation_summary)

    st.markdown(
        "---\n"
        "<div style='text-align:center; color:#9db8df; padding:0.75rem 0 0.5rem 0;'>"
        "Built by <a href='https://github.com/Divyanshi018572' target='_blank' style='color:#8ec3ff;'>Divyanshi</a> | "
        "<a href='https://www.linkedin.com/in/divyanshi018572/' target='_blank' style='color:#8ec3ff;'>LinkedIn</a> | "
        "<a href='https://github.com/Divyanshi018572' target='_blank' style='color:#8ec3ff;'>GitHub</a> | "
        "<a href='https://huggingface.co/spaces/Divya499/SupplyChain-XGB' target='_blank' style='color:#8ec3ff;'>Live Demo</a>"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
