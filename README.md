# Credit Default Risk Classification & Explainability Engine

An end-to-end, leak-free machine learning pipeline and interactive underwriting calculator built on the Kaggle Home Credit Default Risk dataset (`307,511` applications, `8.07%` default rate). Combines **LightGBM**, **CatBoost**, and a **PyTorch deep tabular network (`LoanNet`)** evaluated via 5-fold stratified out-of-fold (OOF) cross-validation, SciPy weight optimization, and live **SHAP (`TreeExplainer`)** explanations.

**Live Demo:** _Add Streamlit Community Cloud URL here after deployment_

## Architecture
- `src/features.py`: Selects 20 core financial/demographic columns, fixes the `DAYS_EMPLOYED == 365243` pensioner/unemployed anomaly, and engineers 6 banking risk ratios (`CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `CREDIT_TERM`, `EXT_SOURCE_MEAN`, `AGE_YEARS`, `DAYS_EMPLOYED_ANOM`).
- `src/preprocess.py`: Unfitted `ColumnTransformer` (median imputation, `OrdinalEncoder` with `unknown_value=-1`, optional `StandardScaler` for `LoanNet`), fit strictly inside each CV fold to guarantee zero data leakage.
- `src/train_gbdt.py` & `src/train_loannet.py`: 5-fold `StratifiedKFold` OOF training with class balancing (`class_weight="balanced"` / `BCEWithLogitsLoss(pos_weight)`).
- `src/blend_evaluate.py`: SciPy (`SLSQP`) constrained weight optimization on OOF predictions + ROC-AUC, PR-AUC, Gini, and KS-Statistic reporting.
- `src/explain.py` & `app/streamlit_app.py`: Real-time underwriting risk calculator with top-8 local SHAP contributor charts.

## 5-Fold OOF Evaluation Results (307,511 Rows)

| Model | ROC-AUC | PR-AUC | Gini (`2*AUC - 1`) | KS-Statistic | Optimal Blend Weight |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LightGBM | 0.7629 | 0.2458 | 0.5258 | 0.3928 | 0.55 |
| CatBoost | 0.7624 | 0.2453 | 0.5248 | 0.3900 | 0.45 |
| PyTorch LoanNet (MLP) | 0.7497 | 0.2303 | 0.4994 | 0.3723 | 0.00 |
| **Blended Ensemble** | **0.7641** | **0.2474** | **0.5282** | **0.3933** | **1.00** |

## Visuals
[artifacts/roc_pr_curves.png]
[artifacts/shap_global_summary.png]

## Quickstart (Local Run)
```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train_gbdt && python -m src.train_loannet --epochs 15 && python -m src.blend_evaluate && python -m src.explain
streamlit run app/streamlit_app.py