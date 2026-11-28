import json
import sys
from pathlib import Path

# Ensure repo root is on sys.path (needed for `streamlit run app/streamlit_app.py` & Cloud deploy)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import torch
from catboost import CatBoostClassifier

from src.explain import explain_single_applicant
from src.features import add_domain_features
from src.train_loannet import LoanNet

ARTIFACTS_DIR = ROOT / "artifacts"
SAMPLE_PATH = ROOT / "data" / "sample_applicants.csv"

st.set_page_config(
    page_title="Credit Default Risk & SHAP Engine",
    page_icon="🏦",
    layout="wide",
)


@st.cache_resource
def load_assets():
    """Load trained models, preprocessors, explainer, and configs once."""
    preprocessor = joblib.load(ARTIFACTS_DIR / "preprocessor.joblib")
    lgb_model = joblib.load(ARTIFACTS_DIR / "lgb_model.joblib")

    cat_model = CatBoostClassifier()
    cat_model.load_model(str(ARTIFACTS_DIR / "cat_model.cbm"))

    nn_scaler = joblib.load(ARTIFACTS_DIR / "nn_scaler.joblib")
    checkpoint = torch.load(ARTIFACTS_DIR / "loannet.pt", map_location="cpu", weights_only=True)
    loannet = LoanNet(in_dim=checkpoint["in_dim"])
    loannet.load_state_dict(checkpoint["state_dict"])
    loannet.eval()

    with open(ARTIFACTS_DIR / "ensemble_config.json") as f:
        weights = json.load(f)["weights"]

    with open(ARTIFACTS_DIR / "metrics.json") as f:
        metrics = json.load(f)

    explainer = shap.TreeExplainer(lgb_model)
    samples = pd.read_csv(SAMPLE_PATH)
    return preprocessor, lgb_model, cat_model, nn_scaler, loannet, weights, metrics, explainer, samples


def predict_applicant(df_row, preprocessor, lgb_model, cat_model, nn_scaler, loannet, weights):
    """Run all 3 models and compute weighted ensemble default probability."""
    X_feat = add_domain_features(df_row)

    X_gbdt = preprocessor.transform(X_feat)
    p_lgb = float(lgb_model.predict_proba(X_gbdt)[0, 1])
    p_cat = float(cat_model.predict_proba(X_gbdt)[0, 1])

    X_nn = nn_scaler.transform(X_feat)
    with torch.no_grad():
        logits = loannet(torch.tensor(X_nn, dtype=torch.float32))
        p_nn = float(torch.sigmoid(logits).item())

    p_blend = (
        weights["lightgbm"] * p_lgb
        + weights["catboost"] * p_cat
        + weights["loannet"] * p_nn
    )
    return p_lgb, p_cat, p_nn, p_blend


def get_risk_tier(prob: float):
    if prob < 0.15:
        return "LOW RISK", "🟢", "Approve (Standard Terms)"
    elif prob <= 0.35:
        return "MEDIUM RISK", "🟡", "Manual Underwriting Review"
    else:
        return "HIGH RISK", "🔴", "Decline / Require Collateral"


def plot_shap_bar(top_df: pd.DataFrame):
    """Horizontal SHAP contributor chart (Red = increases risk, Blue = reduces risk)."""
    df_plot = top_df.iloc[::-1].copy()
    colors = ["#d9534f" if v > 0 else "#2e86de" for v in df_plot["shap_value"]]
    labels = [
        f"{row['feature']} = {row['value']:.3f}"
        if isinstance(row["value"], (int, float, np.floating)) and not pd.isna(row["value"])
        else f"{row['feature']} = {row['value']}"
        for _, row in df_plot.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(labels, df_plot["shap_value"], color=colors)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel("SHAP Impact on Default Log-Odds (+ Increases Risk | - Reduces Risk)")
    ax.set_title("Top 8 Local Risk Drivers (SHAP TreeExplainer)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    return fig


def main():
    preprocessor, lgb_model, cat_model, nn_scaler, loannet, weights, metrics, explainer, samples = (
        load_assets()
    )

    st.title("🏦 Credit Default Risk & SHAP Explainability Engine")
    st.caption(
        "5-Fold Leak-Free Ensemble (LightGBM + CatBoost + PyTorch LoanNet) with Real-Time SHAP Underwriting Explanations"
    )

    # --- Sidebar: Preset Selector & Applicant Inputs ---
    st.sidebar.header("Applicant Profile")
    preset_labels = [
        f"Preset #{i + 1} ({'Safe Sample' if i < 10 else 'Default Sample'})"
        for i in range(len(samples))
    ]
    selected_idx = st.sidebar.selectbox(
        "Quick-Select Preset Applicant",
        options=range(len(samples)),
        format_func=lambda i: preset_labels[i],
    )
    row = samples.iloc[selected_idx].copy()

    st.sidebar.subheader("Financial & Credit Inputs")
    income = st.sidebar.number_input(
        "Annual Income (AMT_INCOME_TOTAL)", min_value=10000.0, max_value=5000000.0,
        value=float(row["AMT_INCOME_TOTAL"]), step=10000.0,
    )
    credit = st.sidebar.number_input(
        "Loan Amount (AMT_CREDIT)", min_value=10000.0, max_value=5000000.0,
        value=float(row["AMT_CREDIT"]), step=25000.0,
    )
    annuity = st.sidebar.number_input(
        "Loan Annuity / EMI (AMT_ANNUITY)", min_value=1000.0, max_value=300000.0,
        value=float(row["AMT_ANNUITY"]) if pd.notna(row["AMT_ANNUITY"]) else 25000.0, step=1000.0,
    )
    goods_price = st.sidebar.number_input(
        "Goods Price (AMT_GOODS_PRICE)", min_value=10000.0, max_value=5000000.0,
        value=float(row["AMT_GOODS_PRICE"]) if pd.notna(row["AMT_GOODS_PRICE"]) else credit, step=25000.0,
    )

    st.sidebar.subheader("External Credit Bureau Scores (0 to 1)")
    ext1 = st.sidebar.slider(
        "EXT_SOURCE_1", 0.0, 1.0,
        float(row["EXT_SOURCE_1"]) if pd.notna(row["EXT_SOURCE_1"]) else 0.5, 0.01,
    )
    ext2 = st.sidebar.slider(
        "EXT_SOURCE_2", 0.0, 1.0,
        float(row["EXT_SOURCE_2"]) if pd.notna(row["EXT_SOURCE_2"]) else 0.5, 0.01,
    )
    ext3 = st.sidebar.slider(
        "EXT_SOURCE_3", 0.0, 1.0,
        float(row["EXT_SOURCE_3"]) if pd.notna(row["EXT_SOURCE_3"]) else 0.5, 0.01,
    )

    st.sidebar.subheader("Demographics & Employment")
    age_years = st.sidebar.slider(
        "Age (Years)", 18, 75, int(round(abs(row["DAYS_BIRTH"]) / 365.25))
    )
    is_pensioner_anom = st.sidebar.checkbox(
        "Pensioner / Unemployed (DAYS_EMPLOYED anomaly)",
        value=(row["DAYS_EMPLOYED"] == 365243),
    )
    emp_years = st.sidebar.slider(
        "Years Employed", 0, 45,
        0 if row["DAYS_EMPLOYED"] == 365243 else min(45, int(round(abs(row["DAYS_EMPLOYED"]) / 365.25))),
        disabled=is_pensioner_anom,
    )

    # Categorical selectors (using unique values from presets + standard Home Credit options)
    def cat_select(label, col, fallback_options):
        opts = sorted(set(samples[col].dropna().astype(str).tolist() + fallback_options))
        curr = str(row[col]) if pd.notna(row[col]) else opts[0]
        return st.sidebar.selectbox(label, opts, index=opts.index(curr) if curr in opts else 0)

    contract = cat_select("Contract Type", "NAME_CONTRACT_TYPE", ["Cash loans", "Revolving loans"])
    gender = cat_select("Gender", "CODE_GENDER", ["M", "F"])
    own_car = cat_select("Owns Car", "FLAG_OWN_CAR", ["Y", "N"])
    own_realty = cat_select("Owns Realty", "FLAG_OWN_REALTY", ["Y", "N"])
    income_type = cat_select("Income Type", "NAME_INCOME_TYPE", ["Working", "Commercial associate", "Pensioner", "State servant"])
    education = cat_select("Education", "NAME_EDUCATION_TYPE", ["Secondary / secondary special", "Higher education", "Incomplete higher"])
    family = cat_select("Family Status", "NAME_FAMILY_STATUS", ["Married", "Single / not married", "Civil marriage", "Separated"])
    housing = cat_select("Housing Type", "NAME_HOUSING_TYPE", ["House / apartment", "With parents", "Municipal apartment", "Rented apartment"])

    # Build single-row raw DataFrame matching SELECTED_RAW_COLS
    applicant_df = pd.DataFrame(
        [
            {
                "AMT_INCOME_TOTAL": income,
                "AMT_CREDIT": credit,
                "AMT_ANNUITY": annuity,
                "AMT_GOODS_PRICE": goods_price,
                "EXT_SOURCE_1": ext1,
                "EXT_SOURCE_2": ext2,
                "EXT_SOURCE_3": ext3,
                "DAYS_BIRTH": -age_years * 365.25,
                "DAYS_EMPLOYED": 365243 if is_pensioner_anom else -emp_years * 365.25,
                "DAYS_ID_PUBLISH": float(row["DAYS_ID_PUBLISH"]) if pd.notna(row["DAYS_ID_PUBLISH"]) else -2000.0,
                "CNT_CHILDREN": float(row["CNT_CHILDREN"]) if pd.notna(row["CNT_CHILDREN"]) else 0.0,
                "CNT_FAM_MEMBERS": float(row["CNT_FAM_MEMBERS"]) if pd.notna(row["CNT_FAM_MEMBERS"]) else 2.0,
                "NAME_CONTRACT_TYPE": contract,
                "CODE_GENDER": gender,
                "FLAG_OWN_CAR": own_car,
                "FLAG_OWN_REALTY": own_realty,
                "NAME_INCOME_TYPE": income_type,
                "NAME_EDUCATION_TYPE": education,
                "NAME_FAMILY_STATUS": family,
                "NAME_HOUSING_TYPE": housing,
            }
        ]
    )

    # --- Run Prediction & SHAP ---
    p_lgb, p_cat, p_nn, p_blend = predict_applicant(
        applicant_df, preprocessor, lgb_model, cat_model, nn_scaler, loannet, weights
    )
    tier_label, tier_icon, action = get_risk_tier(p_blend)

    # --- Top KPI Row ---
    col1, col2, col3 = st.columns(3)
    col1.metric("Blended Default Probability", f"{p_blend * 100:.2f}%")
    col2.metric("Risk Tier", f"{tier_icon} {tier_label}")
    col3.metric("Recommended Decision", action)

    # --- Model Breakdown & SHAP Explanation ---
    left, right = st.columns([1, 1.4])

    with left:
        st.subheader("Individual Model Breakdown")
        model_df = pd.DataFrame(
            [
                {"Model": "LightGBM", "Default Prob (%)": f"{p_lgb * 100:.2f}%", "Blend Weight": f"{weights['lightgbm']:.2%}"},
                {"Model": "CatBoost", "Default Prob (%)": f"{p_cat * 100:.2f}%", "Blend Weight": f"{weights['catboost']:.2%}"},
                {"Model": "PyTorch LoanNet", "Default Prob (%)": f"{p_nn * 100:.2f}%", "Blend Weight": f"{weights['loannet']:.2%}"},
                {"Model": "Blended Ensemble", "Default Prob (%)": f"{p_blend * 100:.2f}%", "Blend Weight": "100.00%"},
            ]
        )
        st.dataframe(model_df, use_container_width=True, hide_index=True)

        with st.expander("View 5-Fold OOF Validation Metrics"):
            st.dataframe(pd.DataFrame(metrics).T, use_container_width=True)

    with right:
        st.subheader("Live SHAP Explanation (Why This Score?)")
        top8 = explain_single_applicant(
            applicant_df, top_k=8, preprocessor=preprocessor, explainer=explainer
        )
        fig = plot_shap_bar(top8)
        st.pyplot(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()