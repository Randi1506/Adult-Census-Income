from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COL_CANDIDATES = ("income", "class")

DEFAULT_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]


@dataclass
class PreprocessingConfig:
    dataset_dir: Path = Path("dataset") / "raw"
    train_filename: str = "adult.data"
    test_filename: str = "adult.test"
    target_col: str | None = None
    drop_cols: Tuple[str, ...] = ("fnlwgt",)
    drop_train_duplicates: bool = True
    drop_test_duplicates: bool = False


def load_datasets(config: PreprocessingConfig | None = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cfg = config or PreprocessingConfig()
    train_path = cfg.dataset_dir / cfg.train_filename
    test_path = cfg.dataset_dir / cfg.test_filename

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"File dataset tidak ditemukan di '{cfg.dataset_dir}'. "
            f"Periksa nama file train ('{cfg.train_filename}') dan test ('{cfg.test_filename}')."
        )

    if cfg.train_filename.endswith(".csv"):
        train_df = pd.read_csv(train_path)
    else:
        train_df = pd.read_csv(
            train_path,
            names=DEFAULT_COLUMNS,
            sep=r",\s*",
            engine="python",
        )

    if cfg.test_filename.endswith(".csv"):
        test_df = pd.read_csv(test_path)
    else:
        # Baris pertama pada adult.test bawaan UCI berupa komentar '|1x3 Cross validator'
        test_df = pd.read_csv(
            test_path,
            names=DEFAULT_COLUMNS,
            sep=r",\s*",
            engine="python",
            skiprows=1,
        )

    return train_df, test_df


def detect_target_column(df: pd.DataFrame, configured_target: str | None = None) -> str:
    if configured_target and configured_target in df.columns:
        return configured_target
    for col in TARGET_COL_CANDIDATES:
        if col in df.columns:
            return col
    raise ValueError(f"Kolom target tidak ditemukan. Kolom tersedia: {list(df.columns)}")


def clean_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    obj_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        cleaned[col] = (
            cleaned[col]
            .astype(str)
            .str.strip()
            .replace({"?": np.nan, "": np.nan, "nan": np.nan})
        )
    return cleaned


def encode_target(series: pd.Series) -> np.ndarray:
    normalized = (
        series.astype(str)
        .str.strip()
        .str.rstrip(".")
    )
    mapping = {"<=50K": 0, ">50K": 1}
    if not set(normalized.dropna().unique()).issubset(set(mapping.keys())):
        raise ValueError(f"Nilai target tidak dikenali: {normalized.unique()}")
    return normalized.map(mapping).astype(int).to_numpy()


def prepare_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: PreprocessingConfig | None = None,
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, str]:
    cfg = config or PreprocessingConfig()
    target_col = detect_target_column(train_df, cfg.target_col)

    train_clean = clean_string_columns(train_df)
    test_clean = clean_string_columns(test_df)

    if cfg.drop_train_duplicates:
        train_clean = train_clean.drop_duplicates().reset_index(drop=True)
    if cfg.drop_test_duplicates:
        test_clean = test_clean.drop_duplicates().reset_index(drop=True)

    train_clean = train_clean.dropna(subset=[target_col]).reset_index(drop=True)
    test_clean = test_clean.dropna(subset=[target_col]).reset_index(drop=True)

    y_train = encode_target(train_clean[target_col])
    y_test = encode_target(test_clean[target_col])

    cols_to_drop = [c for c in (target_col, *cfg.drop_cols) if c in train_clean.columns]
    X_train = train_clean.drop(columns=cols_to_drop)
    X_test = test_clean.drop(columns=[c for c in cols_to_drop if c in test_clean.columns])

    return X_train, y_train, X_test, y_test, target_col


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )
    return preprocessor


def fit_transform_data(
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    config: PreprocessingConfig | None = None,
):
    cfg = config or PreprocessingConfig()
    if train_df is None or test_df is None:
        train_df, test_df = load_datasets(cfg)

    X_train, y_train, X_test, y_test, target_col = prepare_splits(
        train_df=train_df,
        test_df=test_df,
        config=cfg,
    )
    preprocessor = build_preprocessor(X_train)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()
    return {
        "X_train": X_train_processed,
        "y_train": y_train,
        "X_test": X_test_processed,
        "y_test": y_test,
        "X_train_raw": X_train,
        "X_test_raw": X_test,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "target_col": target_col,
    }


if __name__ == "__main__":
    data = fit_transform_data()
    print("Target:", data["target_col"])
    print("X_train shape:", data["X_train"].shape)
    print("X_test shape :", data["X_test"].shape)
    print("y_train class counts:", np.bincount(data["y_train"]))
    print("y_test class counts :", np.bincount(data["y_test"]))