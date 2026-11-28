import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.features import SELECTED_RAW_COLS, TARGET_COL, add_domain_features
from src.preprocess import build_preprocessor

DATA_PATH = Path("data/raw/application_train.csv")
ARTIFACTS_DIR = Path("artifacts")
SAMPLE_APPLICANTS_PATH = Path("data/sample_applicants.csv")


def main():
    parser = argparse.ArgumentParser(description="Train 5-fold LightGBM & CatBoost models")
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="Optional row limit for fast local testing (e.g., 30000)",
    )
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data (nrows guarantees identical row order for train_loannet.py)
    print(f"Loading data from {DATA_PATH} (nrows={args.sample_rows})...")
    df = pd.read_csv(DATA_PATH, nrows=args.sample_rows)
    y = df[TARGET_COL].values
    X = add_domain_features(df)
    print(f"Dataset shape: {X.shape} | Default rate: {y.mean():.2%}")

    # Save 20 realistic sample applicants (10 safe + 10 default) for Streamlit presets later
    safe_sample = df[df[TARGET_COL] == 0][SELECTED_RAW_COLS].head(10)
    risk_sample = df[df[TARGET_COL] == 1][SELECTED_RAW_COLS].head(10)
    pd.concat([safe_sample, risk_sample], ignore_index=True).to_csv(
        SAMPLE_APPLICANTS_PATH, index=False
    )

    # 2. 5-Fold Stratified Cross-Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_lgb = np.zeros(len(df), dtype=np.float64)
    oof_cat = np.zeros(len(df), dtype=np.float64)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        # Fit preprocessor STRICTLY inside each fold (zero leakage!)
        prep = build_preprocessor(scale_numeric=False)
        X_tr = prep.fit_transform(X.iloc[train_idx])
        X_va = prep.transform(X.iloc[val_idx])
        y_tr, y_va = y[train_idx], y[val_idx]

        # LightGBM with balanced class weights (handles ~8% imbalance)
        lgb_model = LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )
        lgb_model.fit(X_tr, y_tr)
        oof_lgb[val_idx] = lgb_model.predict_proba(X_va)[:, 1]

        # CatBoost with balanced class weights
        cat_model = CatBoostClassifier(
            iterations=400,
            learning_rate=0.05,
            auto_class_weights="Balanced",
            verbose=0,
            random_seed=42,
        )
        cat_model.fit(X_tr, y_tr)
        oof_cat[val_idx] = cat_model.predict_proba(X_va)[:, 1]

        lgb_auc = roc_auc_score(y_va, oof_lgb[val_idx])
        cat_auc = roc_auc_score(y_va, oof_cat[val_idx])
        print(f"Fold {fold} | LGB AUC: {lgb_auc:.4f} | CatBoost AUC: {cat_auc:.4f}")

    # 3. Overall OOF Scores
    overall_lgb_auc = roc_auc_score(y, oof_lgb)
    overall_cat_auc = roc_auc_score(y, oof_cat)
    print(f"\nOverall OOF | LightGBM ROC-AUC: {overall_lgb_auc:.4f}")
    print(f"Overall OOF | CatBoost ROC-AUC: {overall_cat_auc:.4f}")

    # 4. Save OOF arrays & ground truth
    np.save(ARTIFACTS_DIR / "oof_lgb.npy", oof_lgb)
    np.save(ARTIFACTS_DIR / "oof_cat.npy", oof_cat)
    np.save(ARTIFACTS_DIR / "y_true.npy", y)

    # 5. Refit production models on 100% of loaded data & save
    print("\nRefitting final production preprocessor, LightGBM, and CatBoost...")
    final_prep = build_preprocessor(scale_numeric=False)
    X_full = final_prep.fit_transform(X)

    final_lgb = LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    final_lgb.fit(X_full, y)

    final_cat = CatBoostClassifier(
        iterations=400,
        learning_rate=0.05,
        auto_class_weights="Balanced",
        verbose=0,
        random_seed=42,
    )
    final_cat.fit(X_full, y)

    joblib.dump(final_prep, ARTIFACTS_DIR / "preprocessor.joblib")
    joblib.dump(final_lgb, ARTIFACTS_DIR / "lgb_model.joblib")
    final_cat.save_model(str(ARTIFACTS_DIR / "cat_model.cbm"))
    print("Saved all GBDT artifacts to artifacts/ and 20 presets to data/sample_applicants.csv!")


if __name__ == "__main__":
    main()