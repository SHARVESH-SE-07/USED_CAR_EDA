"""Reusable used-car cleaning and feature-engineering pipeline."""
from __future__ import annotations

from datetime import datetime
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _normalise_labels(series: pd.Series) -> pd.Series:
    """Trim whitespace, standardise case, and convert null-like text to missing."""
    values = series.astype("string").str.strip().str.replace(r"\\s+", " ", regex=True)
    return values.str.lower().replace(
        {"": pd.NA, "nan": pd.NA, "none": pd.NA, "null": pd.NA, "<na>": pd.NA}
    )


def clean_used_cars(data: pd.DataFrame, current_year: int | None = None):
    """
    Clean a raw used-car dataframe and return (clean_df, cleaning_log).

    Exact duplicates and rows without a valid price target are removed.
    Invalid numeric values become missing so they can be imputed using
    statistics learned from the training split only.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.empty:
        raise ValueError("data is empty; provide at least one used-car record")
    if "price" not in {
        re.sub(r"[^a-z0-9_]+", "_", str(c).strip().lower()).strip("_")
        for c in data.columns
    }:
        raise ValueError("Required target column 'price' was not found")

    year_now = datetime.now().year if current_year is None else int(current_year)
    df = data.copy()
    log = []

    def record(step: str, before: int) -> None:
        log.append(
            {
                "step": step,
                "rows_before": int(before),
                "rows_after": int(len(df)),
                "rows_removed": int(before - len(df)),
            }
        )

    before = len(df)
    df.columns = [
        re.sub(r"[^a-z0-9_]+", "_", str(col).strip().lower()).strip("_")
        for col in df.columns
    ]
    if len(set(df.columns)) != len(df.columns):
        raise ValueError("Column names are duplicated after standardisation")
    record("Standardise column names", before)

    before = len(df)
    df = df.drop_duplicates().copy()
    record("Remove exact duplicate rows", before)

    before = len(df)
    for col in df.select_dtypes(include=["object", "string", "category"]).columns:
        df[col] = _normalise_labels(df[col])
    record("Normalise categorical labels and whitespace", before)

    before = len(df)
    for col in ("price", "year", "odometer"):
        if col in df.columns:
            values = df[col].astype("string").str.replace(r"[$,]", "", regex=True)
            df[col] = pd.to_numeric(values, errors="coerce")

    df.loc[df["price"] <= 0, "price"] = np.nan
    if "year" in df.columns:
        df.loc[(df["year"] < 1900) | (df["year"] > year_now + 1), "year"] = np.nan
    if "odometer" in df.columns:
        df.loc[df["odometer"] < 0, "odometer"] = np.nan
    record("Convert numeric types and mark invalid values missing", before)

    before = len(df)
    df = df.dropna(subset=["price"]).copy()
    record("Drop rows with missing/invalid target price", before)

    date_col = next(
        (col for col in ("posting_date", "date", "listed_date", "created_at") if col in df.columns),
        None,
    )
    if date_col:
        before = len(df)
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce", utc=True)
        record("Parse listing date", before)

    if "year" in df.columns:
        df["vehicle_age"] = (year_now - df["year"]).clip(lower=0)
        df["age_group"] = pd.cut(
            df["vehicle_age"],
            bins=[-1, 3, 7, 12, np.inf],
            labels=["0-3 years", "4-7 years", "8-12 years", "13+ years"],
        )
    if {"odometer", "vehicle_age"}.issubset(df.columns):
        df["mileage_per_year"] = (
            df["odometer"] / df["vehicle_age"].replace(0, np.nan)
        )
    if "model" in df.columns:
        df["model_text_length"] = df["model"].fillna("").astype(str).str.len()
    if date_col:
        df["listing_month"] = df[date_col].dt.month
        df["listing_year"] = df[date_col].dt.year
        df["listing_weekday"] = df[date_col].dt.dayofweek
    record("Create engineered features", len(df))

    for col in (
        "url", "image_url", "description", "posting_date", "date",
        "listed_date", "created_at",
    ):
        if col in df.columns:
            df = df.drop(columns=col)

    return df.reset_index(drop=True), pd.DataFrame(log)


def _make_one_hot_encoder() -> OneHotEncoder:
    """Create an encoder compatible with both newer and older scikit-learn."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(train_df: pd.DataFrame, target: str = "price"):
    """
    Fit preprocessing on training features only.

    All-empty training columns are excluded because no meaningful imputation
    value can be learned for them. Returns the fitted transformer and the
    numeric/categorical input-column lists.
    """
    if not isinstance(train_df, pd.DataFrame) or train_df.empty:
        raise ValueError("train_df must be a non-empty pandas DataFrame")

    X = train_df.drop(columns=[target], errors="ignore").copy()
    # Exclude columns that contain no training observations; the fitted schema
    # will consistently ignore these columns in later validation/test frames.
    X = X.dropna(axis=1, how="all")
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    if not numeric and not categorical:
        raise ValueError("No usable predictor columns remain after removing empty columns")

    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_one_hot_encoder()),
        ]
    )

    transformers = []
    if numeric:
        transformers.append(("numeric", numeric_pipe, numeric))
    if categorical:
        transformers.append(("categorical", categorical_pipe, categorical))

    transformer = ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    transformer.fit(X)
    return transformer, numeric, categorical


def transform_features(
    transformer, frame: pd.DataFrame, target: str = "price"
) -> pd.DataFrame:
    """Transform a frame with an already-fitted training transformer."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")

    X = frame.drop(columns=[target], errors="ignore").copy()
    values = transformer.transform(X)
    names = transformer.get_feature_names_out()
    return pd.DataFrame(values, columns=names, index=frame.index)


def fit_iqr_bounds(
    train_df: pd.DataFrame, target: str = "price", factor: float = 1.5
) -> dict:
    """Learn IQR clipping limits from training predictors only."""
    if factor < 0:
        raise ValueError("factor must be non-negative")

    bounds = {}
    for col in train_df.select_dtypes(include=["number"]).columns:
        if col == target:
            continue
        q1, q3 = train_df[col].quantile([0.25, 0.75])
        spread = q3 - q1
        if pd.notna(spread) and spread > 0:
            bounds[col] = (float(q1 - factor * spread), float(q3 + factor * spread))
    return bounds


def apply_iqr_bounds(frame: pd.DataFrame, bounds: dict) -> tuple[pd.DataFrame, dict]:
    """Cap numeric predictor outliers using limits learned from training data."""
    out = frame.copy()
    report = {}

    for col, (low, high) in bounds.items():
        if col in out.columns:
            numeric_values = pd.to_numeric(out[col], errors="coerce")
            mask = numeric_values.notna() & (
                (numeric_values < low) | (numeric_values > high)
            )
            report[col] = int(mask.sum())
            out[col] = numeric_values.clip(lower=low, upper=high)

    return out, report
