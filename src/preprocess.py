import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# Column names for NSL-KDD dataset (41 features + label + difficulty level)
FEATURE_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate"
]

ALL_COLUMNS = FEATURE_COLUMNS + ["label", "difficulty_level"]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]
NUMERICAL_COLS = [col for col in FEATURE_COLUMNS if col not in CATEGORICAL_COLS]


def load_raw_data(filepath):
    """Loads raw NSL-KDD file into a pandas DataFrame."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
    
    df = pd.read_csv(filepath, names=ALL_COLUMNS)
    # Drop difficulty_level as it is an evaluation metadata field, not a traffic feature
    if "difficulty_level" in df.columns:
        df = df.drop(columns=["difficulty_level"])
    return df


def binary_encode_labels(df):
    """Maps 'normal' to 0 and all attack classes to 1 (anomaly)."""
    # normal traffic = 0, any attack = 1
    y = (df["label"].str.strip().str.lower() != "normal").astype(int)
    X = df[FEATURE_COLUMNS].copy()
    return X, y


def build_preprocessor():
    """Builds a scikit-learn ColumnTransformer for numerical and categorical features."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS)
        ]
    )
    return preprocessor


def get_feature_names(preprocessor):
    """Extracts transformed feature names after fitting."""
    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_feature_names = cat_encoder.get_feature_names_out(CATEGORICAL_COLS)
    all_names = NUMERICAL_COLS + list(cat_feature_names)
    return all_names

