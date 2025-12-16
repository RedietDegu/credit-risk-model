import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans

# Default feature groups based on the provided data dictionary.
DEFAULT_CATEGORICAL: List[str] = [
    "CurrencyCode",
    "CountryCode",
    "ProviderId",
    "ProductId",
    "ProductCategory",
    "ChannelId",
    "PricingStrategy",
]

DEFAULT_NUMERIC: List[str] = [
    "total_amount",
    "avg_amount",
    "tx_count",
    "std_amount",
    "total_value",
    "avg_value",
    "avg_tx_hour",
    "avg_tx_weekday",
    "last_tx_ts",
]


@dataclass
class PreprocessingArtifacts:
    """Container for the prepared preprocessing objects and feature lists."""

    preprocessor: ColumnTransformer
    categorical_features: List[str]
    numerical_features: List[str]


@dataclass
class RFMConfig:
    recency_reference_col: str = "TransactionStartTime"
    frequency_id_col: str = "TransactionId"
    monetary_col: str = "Value"
    customer_col: str = "CustomerId"
    n_clusters: int = 3
    random_state: int = 42


# ----------------------------
# Basic feature builders
# ----------------------------
def add_datetime_features(
    df: pd.DataFrame, time_col: str = "TransactionStartTime"
) -> pd.DataFrame:
    """Add convenient datetime-derived columns."""
    df = df.copy()
    dt = pd.to_datetime(df[time_col], errors="coerce")
    df["tx_hour"] = dt.dt.hour
    df["tx_day"] = dt.dt.day
    df["tx_month"] = dt.dt.month
    df["tx_year"] = dt.dt.year
    df["tx_weekday"] = dt.dt.weekday
    return df


def build_customer_aggregates(
    df: pd.DataFrame, customer_col: str = "CustomerId"
) -> pd.DataFrame:
    """Aggregate transaction-level data to a customer-level table."""
    agg = df.groupby(customer_col).agg(
        total_amount=("Amount", "sum"),
        avg_amount=("Amount", "mean"),
        tx_count=("TransactionId", "count"),
        std_amount=("Amount", "std"),
        total_value=("Value", "sum"),
        avg_value=("Value", "mean"),
        avg_tx_hour=("tx_hour", "mean"),
        avg_tx_weekday=("tx_weekday", "mean"),
        last_tx_time=("TransactionStartTime", "max"),
    ).reset_index()

    agg["std_amount"] = agg["std_amount"].fillna(0.0)
    return agg


def _mode_or_nan(s: pd.Series):
    """Return the statistical mode, or NaN if the series is empty."""
    s = s.dropna()
    return s.mode().iloc[0] if not s.empty else np.nan


def build_model_table(
    raw_df: pd.DataFrame,
    customer_col: str = "CustomerId",
    categorical_cols: List[str] | None = None,
) -> pd.DataFrame:
    """
    Convert raw transaction data into a customer-level feature table suitable for modeling.

    - Adds datetime features
    - Builds numeric aggregates
    - Adds modal categorical values per customer
    - Normalizes last transaction time into a numeric timestamp
    """
    df = raw_df.copy()
    df = add_datetime_features(df, "TransactionStartTime")

    agg_numeric = build_customer_aggregates(df, customer_col)

    cat_cols = categorical_cols or DEFAULT_CATEGORICAL
    available_cat_cols = [c for c in cat_cols if c in df.columns]

    if available_cat_cols:
        cat_modes = (
            df.groupby(customer_col)[available_cat_cols]
            .agg(_mode_or_nan)
            .reset_index()
        )
        model_df = agg_numeric.merge(cat_modes, on=customer_col, how="left")
    else:
        model_df = agg_numeric

    model_df["last_tx_time"] = pd.to_datetime(
        model_df["last_tx_time"], errors="coerce"
    )
    model_df["last_tx_ts"] = model_df["last_tx_time"].astype("int64") // 10**9
    model_df.loc[model_df["last_tx_time"].isna(), "last_tx_ts"] = np.nan
    model_df = model_df.drop(columns=["last_tx_time"])

    return model_df


# ----------------------------
# Modeling helpers
# ----------------------------
def build_preprocessor(
    categorical_cols: List[str] | None = None,
    numeric_cols: List[str] | None = None,
) -> PreprocessingArtifacts:
    """Create a ColumnTransformer that handles categorical and numeric features."""
    cat_cols = categorical_cols or DEFAULT_CATEGORICAL
    num_cols = numeric_cols or DEFAULT_NUMERIC

    cat_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    num_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", cat_transformer, cat_cols),
            ("numeric", num_transformer, num_cols),
        ],
        remainder="drop",
    )

    return PreprocessingArtifacts(
        preprocessor=preprocessor,
        categorical_features=cat_cols,
        numerical_features=num_cols,
    )


def add_kmeans_clusters(
    df: pd.DataFrame,
    feature_cols: List[str] | None = None,
    n_clusters: int = 5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, KMeans]:
    """
    Fit KMeans on the provided numeric columns and append cluster labels.

    Returns a copy of the DataFrame with a new 'cluster' column and the fitted model.
    """
    if feature_cols is None:
        feature_cols = DEFAULT_NUMERIC

    km = KMeans(n_clusters=n_clusters, n_init="auto", random_state=random_state)
    df_copy = df.copy()
    df_copy["cluster"] = km.fit_predict(df_copy[feature_cols])
    return df_copy, km


# ----------------------------
# RFM helpers for proxy target
# ----------------------------
def compute_rfm(df: pd.DataFrame, config: RFMConfig) -> pd.DataFrame:
    """
    Compute Recency, Frequency, Monetary at customer level.

    Recency is days since most recent transaction in the data.
    """
    customer = config.customer_col
    dt = pd.to_datetime(df[config.recency_reference_col], errors="coerce")
    ref_time = dt.max()

    grouped = df.assign(_dt=dt).groupby(customer).agg(
        last_tx=("_dt", "max"),
        frequency=(config.frequency_id_col, "count"),
        monetary=(config.monetary_col, "sum"),
    )

    grouped["recency_days"] = (ref_time - grouped["last_tx"]).dt.days
    grouped["monetary"] = grouped["monetary"].fillna(0)
    grouped["frequency"] = grouped["frequency"].fillna(0)

    return (
        grouped[["recency_days", "frequency", "monetary"]]
        .reset_index()
        .rename(columns={customer: "CustomerId"})
    )


def assign_high_risk_by_rfm_kmeans(
    rfm_df: pd.DataFrame, config: RFMConfig
) -> pd.DataFrame:
    """
    Segment customers with KMeans over RFM features and flag the riskiest cluster.

    Heuristic: cluster with highest recency and lowest frequency/monetary is high risk.
    """
    feature_cols = ["recency_days", "frequency", "monetary"]
    df = rfm_df.copy()
    df[feature_cols] = df[feature_cols].fillna(0)

    km = KMeans(
        n_clusters=config.n_clusters,
        n_init="auto",
        random_state=config.random_state,
    )
    df["cluster"] = km.fit_predict(df[feature_cols])

    cluster_stats = (
        df.groupby("cluster")[feature_cols]
        .mean()
        .assign(
            risk_score=lambda t: t["recency_days"] - t["frequency"] - t["monetary"]
        )
    )

    high_risk_cluster = cluster_stats["risk_score"].idxmax()
    df["is_high_risk"] = (df["cluster"] == high_risk_cluster).astype(int)

    return df[["CustomerId", "is_high_risk"]]


# ----------------------------
# Backward-compat wrappers
# ----------------------------
def build_preprocess_pipeline(
    X: pd.DataFrame,
    categorical_cols: List[str] | None = None,
    numeric_cols: List[str] | None = None,
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """
    Backwards-compatible helper that filters to existing columns then builds preprocessor.
    """
    cat_candidates = categorical_cols or DEFAULT_CATEGORICAL
    num_candidates = numeric_cols or DEFAULT_NUMERIC

    cat_cols = [c for c in cat_candidates if c in X.columns]
    num_cols = [c for c in num_candidates if c in X.columns]

    artifacts = build_preprocessor(cat_cols, num_cols)
    return artifacts.preprocessor, artifacts.categorical_features, artifacts.numerical_features
