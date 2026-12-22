"""
Feature engineering + preprocessing pipeline, shared by training and serving.

Keeping `add_features` here (an importable module, not the training script) is
deliberate: a pipeline pickled with joblib stores this function BY REFERENCE
(`src.features.add_features`). A fresh process can only unpickle it if that
import path still resolves — move it into train.py (`__main__`) and loading
breaks. That is the Chapter 11 section-3 gotcha.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Raw columns the model accepts (what a caller sends).
RAW_COLUMNS = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
TARGET = "survived"

# Columns AFTER add_features runs.
NUMERIC = ["pclass", "age", "sibsp", "parch", "fare", "family_size", "is_alone"]
CATEGORICAL = ["sex", "embarked"]

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "titanic.csv"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive family_size and is_alone from the raw columns."""
    df = df.copy()
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["is_alone"] = (df["family_size"] == 1).astype(int)
    return df


def _feature_names_out(_transformer, input_features):
    return np.array(list(input_features) + ["family_size", "is_alone"])


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        # add_indicator=True appends a "was it missing?" flag column.
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # handle_unknown="ignore" => unseen categories at serve time don't crash.
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", categorical, CATEGORICAL),
    ])


def build_pipeline(model) -> Pipeline:
    """Raw rows in, predictions out — imputers/encoders learn inside the fold."""
    return Pipeline([
        ("add", FunctionTransformer(add_features,
                                    feature_names_out=_feature_names_out)),
        ("prep", build_preprocessor()),
        ("model", model),
    ])


def load_data(path: Path | str | None = None):
    df = pd.read_csv(path or DATA_PATH)
    return df[RAW_COLUMNS], df[TARGET]
