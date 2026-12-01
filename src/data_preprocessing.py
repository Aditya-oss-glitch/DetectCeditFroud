"""Load the CSV and build leakage-safe train, validation, and test splits.

Important order of operations
-----------------------------
1. Read the real CSV.
2. Remove exact duplicate rows before splitting, so the same transaction
   cannot appear in both the training set and the test set.
3. Split into train and test with stratification.
4. Split the training set again into a fit set and a validation set.
5. Learn imputation and scaling from training rows only.
6. Apply SMOTE, if it is used, to the training rows only.

The test set is not used to fit those transformations or to choose a model.
"""

from dataclasses import dataclass

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    DATA_PATH,
    DATASET_INSTRUCTIONS,
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    PUBLISHED_FRAUD_COUNT,
    PUBLISHED_ROW_COUNT,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    VALIDATION_SIZE,
)


@dataclass
class DatasetSplits:
    """Containers for the three subsets used by training.

    fit + validation = training set.
    The test set stays untouched until the final model is chosen.
    """

    raw_rows: int
    duplicates_removed: int
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_fit: pd.DataFrame
    X_val: pd.DataFrame
    y_fit: pd.Series
    y_val: pd.Series


def load_dataset(path=DATA_PATH) -> pd.DataFrame:
    """Load the European cardholder CSV and check that it has the expected columns."""
    if not path.exists():
        raise FileNotFoundError(DATASET_INSTRUCTIONS)

    if path.stat().st_size < 1_000_000:
        raise ValueError(
            "data/creditcard.csv is too small to be the public ULB/Kaggle file.\n\n"
            + DATASET_INSTRUCTIONS
        )

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        header = handle.readline().strip()
    if "Time" not in header or "Class" not in header or header.startswith("<"):
        raise ValueError(
            "data/creditcard.csv does not look like the credit-card transactions file.\n\n"
            + DATASET_INSTRUCTIONS
        )

    frame = pd.read_csv(path, low_memory=False)
    frame.columns = [str(column).strip().strip('"') for column in frame.columns]

    missing_columns = [column for column in EXPECTED_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(
            "The CSV is missing required columns: "
            + ", ".join(missing_columns)
            + "\n\n"
            + DATASET_INSTRUCTIONS
        )

    frame = frame.loc[:, EXPECTED_COLUMNS].copy()
    for column in EXPECTED_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise")

    classes = set(frame[TARGET_COLUMN].dropna().astype(int).unique())
    if not classes.issubset({0, 1}):
        raise ValueError(
            f"The Class column must contain only 0 and 1. Found: {sorted(classes)}"
        )

    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(int)
    return frame


def dataset_overview(frame: pd.DataFrame) -> dict:
    """Summarize the raw file. This does not modify the data or train a model."""
    fraud = int((frame[TARGET_COLUMN] == 1).sum())
    legitimate = int((frame[TARGET_COLUMN] == 0).sum())
    total = int(len(frame))
    missing_by_column = {
        column: int(count) for column, count in frame.isna().sum().items()
    }
    return {
        "rows": total,
        "columns": int(frame.shape[1]),
        "missing_by_column": missing_by_column,
        "missing_total": int(sum(missing_by_column.values())),
        "duplicate_rows": int(frame.duplicated().sum()),
        "legitimate": legitimate,
        "fraud": fraud,
        "fraud_percentage": (fraud / total * 100) if total else 0.0,
        "matches_published_ulb_kaggle": (
            total == PUBLISHED_ROW_COUNT and fraud == PUBLISHED_FRAUD_COUNT
        ),
        "published_rows": PUBLISHED_ROW_COUNT,
        "published_fraud": PUBLISHED_FRAUD_COUNT,
    }


def amount_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare the Amount column for legitimate and fraudulent transactions."""
    summary = frame.groupby(TARGET_COLUMN)["Amount"].agg(
        ["count", "mean", "median", "std", "min", "max"]
    )
    summary.index = summary.index.map({0: "Legitimate", 1: "Fraudulent"})
    summary.index.name = "Transaction type"
    return summary


def class_counts(labels: pd.Series) -> dict:
    """Count the two classes in one split."""
    labels = labels.astype(int)
    return {
        "rows": int(len(labels)),
        "legitimate": int((labels == 0).sum()),
        "fraud": int((labels == 1).sum()),
    }


def make_preprocessor() -> Pipeline:
    """Build a preprocessor that must be fit on training rows only.

    Median imputation has no effect when the CSV has no missing values.
    It is still inside the pipeline so a future file with gaps cannot
    silently learn a median from the test set.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def _require_both_classes(name: str, labels: pd.Series) -> None:
    if labels.nunique() < 2:
        raise ValueError(
            f"The {name} split contains only one class, so a fraud classifier "
            "cannot be trained or evaluated. Check that the CSV is the real "
            "credit-card file and that it was not filtered down to one class."
        )


def build_splits(frame: pd.DataFrame) -> DatasetSplits:
    """Drop duplicate rows, then create stratified train, validation, and test sets.

    Stratify keeps the fraud rate approximately the same in every subset.
    That matters because a random split could put almost no frauds in the
    test set and make the score meaningless.
    """
    raw_rows = int(len(frame))
    duplicates_removed = int(frame.duplicated().sum())
    cleaned = frame.drop_duplicates().reset_index(drop=True)

    features = cleaned.loc[:, FEATURE_COLUMNS].copy()
    target = cleaned[TARGET_COLUMN].astype(int).copy()
    _require_both_classes("full dataset", target)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    for name, labels in (
        ("training", y_train),
        ("validation", y_val),
        ("test", y_test),
    ):
        _require_both_classes(name, labels)

    return DatasetSplits(
        raw_rows=raw_rows,
        duplicates_removed=duplicates_removed,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        X_fit=X_fit,
        X_val=X_val,
        y_fit=y_fit,
        y_val=y_val,
    )
