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
    """Trim whitespace and normalise case while preserving readable labels."""
    s = series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    return s.str.lower().replace({"": pd.NA, "nan": pd.NA, "none": pd.NA, "null": pd.NA})

def clean_used_cars(data: pd.DataFrame, current_year: int | None = None):
    """
    Clean a raw used-car dataframe and return (clean_df, cleaning_log).
    Exact duplicates and records with unusable target prices are removed.
    Invalid numeric values become missing; remaining values are imputed later
    by a train-fitted sklearn preprocessing pipeline.
    """
    year_now = current_year or datetime.now().year
    df = data.copy()
    log = []
    def record(step, before):
        log.append({"step": step, "rows_before": int(before), "rows_after": int(len(df)),
                    "rows_removed": int(before-len(df))})
    before = len(df)
    df.columns = [re.sub(r"[^a-z0-9_]+", "_", str(c).strip().lower()).strip("_") for c in df.columns]
    record("Standardise column names", before)

    before = len(df)
    df = df.drop_duplicates().copy()
    record("Remove exact duplicate rows", before)

    # Standardise common text categories. Missing labels remain missing for explicit imputation.
    before = len(df)
    for col in df.select_dtypes(include=["object", "string", "category"]).columns:
        df[col] = _normalise_labels(df[col])
    record("Normalise categorical labels and whitespace", before)

    # Convert common numeric columns safely; malformed strings become NaN.
    for col in ("price", "year", "odometer"):
        if col in df.columns:
            cleaned = df[col].astype("string").str.replace(r"[$,]", "", regex=True)
            df[col] = pd.to_numeric(cleaned, errors="coerce")

    # Invalid values are missing, not silently treated as valid observations.
    if "price" in df.columns:
        df.loc[df["price"] <= 0, "price"] = np.nan
    if "year" in df.columns:
        df.loc[(df["year"] < 1900) | (df["year"] > year_now + 1), "year"] = np.nan
    if "odometer" in df.columns:
        df.loc[df["odometer"] < 0, "odometer"] = np.nan
    record("Convert numeric types and mark invalid values missing", len(df))

    # Price is the intended modelling target; records without it cannot train/evaluate a price model.
    if "price" in df.columns:
        before = len(df)
        df = df.dropna(subset=["price"]).copy()
        record("Drop rows with missing/invalid target price", before)

    # Convert date-like columns when present.
    date_col = next((c for c in ("posting_date", "date", "listed_date", "created_at") if c in df.columns), None)
    if date_col:
        before = len(df)
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce", utc=True)
        record("Parse listing date", before)

    # At least four engineered features, when their source columns exist.
    if "year" in df.columns:
        df["vehicle_age"] = (year_now - df["year"]).clip(lower=0)
        df["age_group"] = pd.cut(df["vehicle_age"], [-1, 3, 7, 12, np.inf],
                                 labels=["0-3 years", "4-7 years", "8-12 years", "13+ years"])
    if {"odometer", "vehicle_age"}.issubset(df.columns):
        df["mileage_per_year"] = df["odometer"] / df["vehicle_age"].replace(0, np.nan)
    if "model" in df.columns:
        df["model_text_length"] = df["model"].fillna("").astype(str).str.len()
    if date_col:
        df["listing_month"] = df[date_col].dt.month
        df["listing_year"] = df[date_col].dt.year
        df["listing_weekday"] = df[date_col].dt.dayofweek

    record("Create engineered features", len(df))

    # Drop raw free-text/identifier columns that are not useful for a general tabular model.
    for col in ("url", "image_url", "description", "posting_date", "date", "listed_date", "created_at"):
        if col in df.columns:
            df = df.drop(columns=col)

    # Keep a reproducible row log and reset index.
    df = df.reset_index(drop=True)
    return df, pd.DataFrame(log)

def build_preprocessor(train_df: pd.DataFrame, target: str = "price"):
    """
    Fit preprocessing on training features only. Returns fitted transformer and
    ordered feature-column lists. Test data must only call transform().
    """
    X = train_df.drop(columns=[target], errors="ignore").copy()
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                 ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    transformer = ColumnTransformer(
        [("numeric", numeric_pipe, numeric), ("categorical", categorical_pipe, categorical)],
        remainder="drop", verbose_feature_names_out=False
    )
    transformer.fit(X)
    return transformer, numeric, categorical

def transform_features(transformer, frame: pd.DataFrame, target: str = "price") -> pd.DataFrame:
    """Transform a frame using an already-fitted TRAIN transformer."""
    X = frame.drop(columns=[target], errors="ignore").copy()
    values = transformer.transform(X)
    names = transformer.get_feature_names_out()
    return pd.DataFrame(values, columns=names, index=frame.index)


def fit_iqr_bounds(train_df: pd.DataFrame, target: str = "price", factor: float = 1.5):
    """Learn IQR clipping limits from training predictors only."""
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
    """Cap potential numeric predictor outliers using training-only IQR limits."""
    out = frame.copy()
    report = {}
    for col, (low, high) in bounds.items():
        if col in out.columns:
            mask = out[col].notna() & ((out[col] < low) | (out[col] > high))
            report[col] = int(mask.sum())
            out[col] = out[col].clip(lower=low, upper=high)
    return out, report
