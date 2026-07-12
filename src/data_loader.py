"""
Data loading utilities for the IEEE-CIS Fraud Detection dataset.

Responsibilities
----------------
1. Merge the transaction table with the identity table on ``TransactionID``.
2. Reduce memory footprint by down-casting numeric dtypes.
3. Optionally take a stratified sample so the pipeline runs quickly on a laptop.
4. Drop columns with an excessive share of missing values.

The functions here return plain pandas objects so they can be reused from the
training script, notebooks, or the API.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def reduce_mem_usage(df: pd.DataFrame) -> pd.DataFrame:
    """Down-cast numeric columns to the smallest safe dtype to save RAM."""
    for col in df.columns:
        col_type = df[col].dtype
        if col_type == "object":
            continue
        c_min, c_max = df[col].min(), df[col].max()
        if str(col_type).startswith("int"):
            if c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                df[col] = df[col].astype(np.int32)
        else:  # float
            df[col] = df[col].astype(np.float32)
    return df


def load_raw(sample_rows: int | None = config.SAMPLE_ROWS,
             random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    """
    Load and merge the training transaction + identity tables.

    Parameters
    ----------
    sample_rows : int or None
        If given, a stratified sample (by ``isFraud``) of this many rows is
        returned. ``None`` loads the full dataset.
    """
    print(f"[data] reading {config.TRAIN_TRANSACTION.name} ...")
    tr = pd.read_csv(config.TRAIN_TRANSACTION)

    if sample_rows is not None and sample_rows < len(tr):
        frac = sample_rows / len(tr)
        tr = (
            tr.groupby(config.TARGET, group_keys=False)
              .apply(lambda g: g.sample(frac=frac, random_state=random_state))
              .reset_index(drop=True)
        )
        print(f"[data] stratified sample -> {len(tr):,} rows")

    print(f"[data] reading {config.TRAIN_IDENTITY.name} ...")
    idn = pd.read_csv(config.TRAIN_IDENTITY)

    df = tr.merge(idn, on=config.JOIN_KEY, how="left")
    df = reduce_mem_usage(df)
    print(f"[data] merged shape: {df.shape}")
    return df


def split_features_target(df: pd.DataFrame,
                          missing_threshold: float = config.MISSING_THRESHOLD):
    """
    Separate features / target and drop columns that are mostly missing.

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series
    dropped : list[str]  columns removed for exceeding the missing threshold
    """
    y = df[config.TARGET].astype(int)
    X = df.drop(columns=[config.TARGET, config.ID_COL], errors="ignore")

    missing = X.isnull().mean()
    dropped = missing[missing > missing_threshold].index.tolist()
    X = X.drop(columns=dropped)

    print(f"[data] dropped {len(dropped)} cols >{missing_threshold:.0%} missing")
    print(f"[data] final feature matrix: {X.shape}")
    return X, y, dropped


if __name__ == "__main__":
    frame = load_raw()
    X, y, dropped = split_features_target(frame)
    print("Fraud rate:", round(y.mean(), 4))
