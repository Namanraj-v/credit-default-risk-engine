from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.features import ALL_FEATURES, add_domain_features

ARTIFACTS_DIR = Path("artifacts")
DATA_PATH = Path("data/raw/application_train.csv")


def _extract_positive_shap(shap_vals) -> np.ndarray:
    """Safely extract class-1 (default) SHAP values across SHAP/LightGBM versions."""
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1])
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def load_explainer():
    """Load saved preprocessor, LightGBM model, and initialize TreeExplainer."""
    preprocessor = joblib.load(ARTIFACTS_DIR / "preprocessor.joblib")
    lgb_model = joblib.load(ARTIFACTS_DIR / "lgb_model.joblib")
    explainer = shap.TreeExplainer(lgb_model)
    return preprocessor, explainer


def save_global_summary(
    sample_size: int = 1000,
    out_path: Path = ARTIFACTS_DIR / "shap_global_summary.png",
) -> Path:
    """Generate and save global SHAP summary beeswarm plot for README."""
    preprocessor, explainer = load_explainer()
    df = pd.read_csv(DATA_PATH, nrows=sample_size)
    X_feat = add_domain_features(df)
    X_proc = preprocessor.transform(X_feat)

    shap_vals = _extract_positive_shap(explainer.shap_values(X_proc))

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_proc, feature_names=ALL_FEATURES, max_display=12, show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def explain_single_applicant(
    df_row: pd.DataFrame,
    top_k: int = 8,
    preprocessor=None,
    explainer=None,
) -> pd.DataFrame:
    """
    Compute local SHAP contributions for a single applicant (1-row raw DataFrame).
    Returns top_k features sorted by absolute impact.
    """
    if preprocessor is None or explainer is None:
        preprocessor, explainer = load_explainer()

    X_feat = add_domain_features(df_row)
    X_proc = preprocessor.transform(X_feat)
    shap_vals = _extract_positive_shap(explainer.shap_values(X_proc))[0]

    # Build clean table with human-readable feature values and SHAP impacts
    contrib = pd.DataFrame(
        {
            "feature": ALL_FEATURES,
            "value": [X_feat.iloc[0][col] for col in ALL_FEATURES],
            "shap_value": shap_vals,
            "abs_shap": np.abs(shap_vals),
        }
    )
    top_contrib = (
        contrib.sort_values("abs_shap", ascending=False)
        .head(top_k)
        .drop(columns=["abs_shap"])
        .reset_index(drop=True)
    )
    return top_contrib


if __name__ == "__main__":
    out_img = save_global_summary(sample_size=1000)
    print(f"Saved global SHAP summary plot to {out_img}")

    sample_df = pd.read_csv("data/sample_applicants.csv").head(1)
    top8 = explain_single_applicant(sample_df, top_k=8)
    assert len(top8) == 8, "Expected 8 feature contributions!"
    print("\nTop 8 SHAP Drivers for Sample Applicant #1:")
    print(top8.to_string(index=False))
    print("\nStep 6 PASS!")