from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """
    Build an unfitted, leak-free ColumnTransformer.
    - scale_numeric=False -> for tree models (LightGBM, CatBoost)
    - scale_numeric=True  -> for PyTorch LoanNet (adds StandardScaler)
    """
    # 1. Numeric pipeline: median impute (+ optional StandardScaler for NN)
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=num_steps)

    # 2. Categorical pipeline: fill missing text -> convert categories to integers
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    # 3. Combine both pipelines in exact order: NUMERIC first, then CATEGORICAL
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor