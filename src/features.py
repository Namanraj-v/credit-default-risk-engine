import numpy as np
import pandas as pd

TARGET_COL = "TARGET"

RAW_NUMERIC_COLS = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "DAYS_ID_PUBLISH",
    "CNT_CHILDREN",
    "CNT_FAM_MEMBERS",
]

RAW_CATEGORICAL_COLS = [
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
]

SELECTED_RAW_COLS = RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS

ENGINEERED_COLS = [
    "DAYS_EMPLOYED_ANOM",
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "CREDIT_TERM",
    "EXT_SOURCE_MEAN",
    "AGE_YEARS",
]

NUMERIC_FEATURES = RAW_NUMERIC_COLS + ENGINEERED_COLS
CATEGORICAL_FEATURES = RAW_CATEGORICAL_COLS
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select core raw columns and create 6 domain financial features."""
    # Always copy() so we don't accidentally mutate the caller's DataFrame
    out = df[SELECTED_RAW_COLS].copy()

    out["DAYS_EMPLOYED_ANOM"] = (out["DAYS_EMPLOYED"] == 365243).astype(int)
    out["DAYS_EMPLOYED"] = out["DAYS_EMPLOYED"].replace(365243, np.nan)
    out["CREDIT_INCOME_RATIO"] = out["AMT_CREDIT"] / (out["AMT_INCOME_TOTAL"] + 1)
    out["ANNUITY_INCOME_RATIO"] = out["AMT_ANNUITY"] / (out["AMT_INCOME_TOTAL"] + 1)
    out["CREDIT_TERM"] = out["AMT_ANNUITY"] / (out["AMT_CREDIT"] + 1)
    out["EXT_SOURCE_MEAN"] = out[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)
    out["AGE_YEARS"] = out["DAYS_BIRTH"].abs() / 365.25
    return out