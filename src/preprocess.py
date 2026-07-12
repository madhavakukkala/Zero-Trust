"""
Preprocessing pipeline.

Numeric columns  -> median imputation + standard scaling.
Categorical cols -> most-frequent imputation + one-hot encoding.

The :class:`sklearn.compose.ColumnTransformer` is returned unfitted so the
caller controls the train/test split and avoids data leakage.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def get_column_types(X: pd.DataFrame):
    """Return (numeric_columns, categorical_columns)."""
    cat_cols = X.select_dtypes(include="object").columns.tolist()
    num_cols = X.select_dtypes(exclude="object").columns.tolist()
    return num_cols, cat_cols


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Construct (unfitted) preprocessing ColumnTransformer for ``X``."""
    num_cols, cat_cols = get_column_types(X)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20,
                                     sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    # Keep numpy output: some boosters (LightGBM) reject one-hot feature names
    # that contain special characters (e.g. "P_emaildomain_gmail.com"). Feature
    # names remain available via ``preprocessor.get_feature_names_out()``.
    return preprocessor
