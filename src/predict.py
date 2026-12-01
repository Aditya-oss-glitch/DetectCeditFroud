"""Load the saved pipeline and score new transactions.

The pipeline contains the imputer and scaler that were fit on the training
data. Callers must pass the original feature values from the CSV, not values
they have already standardized themselves.
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Allow `python src/predict.py` as well as `python -m src.predict`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_PATH, MODEL_PATH, TARGET_COLUMN
from src.evaluate import has_probability


def load_bundle(path=MODEL_PATH) -> dict:
    """Load the model file written by training."""
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {path}.\n"
            "Train it from the project folder with:\n\n"
            "    python main.py"
        )
    bundle = joblib.load(path)
    required = {"pipeline", "feature_columns", "model_name"}
    missing = required.difference(bundle)
    if missing:
        raise ValueError(
            "The model file is incomplete. Missing keys: " + ", ".join(sorted(missing))
            + ". Retrain with `python main.py`."
        )
    return bundle


def predict_transaction(features: dict, bundle=None) -> dict:
    """Predict one transaction from original feature values.

    `features` maps feature names such as Time, V1, and Amount to numbers.
    The Class label is ignored if it is present, so it cannot leak into the score.
    """
    if bundle is None:
        bundle = load_bundle()

    columns = list(bundle["feature_columns"])
    missing = [column for column in columns if column not in features]
    if missing:
        raise ValueError(
            "These feature values are missing: " + ", ".join(missing)
        )

    values = {}
    for column in columns:
        try:
            number = float(features[column])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{column} must be a number.") from error
        if number != number or number in (float("inf"), float("-inf")):
            raise ValueError(f"{column} must be a finite number.")
        values[column] = number

    row = pd.DataFrame([values], columns=columns)
    pipeline = bundle["pipeline"]
    prediction = int(pipeline.predict(row)[0])

    probability = None
    if has_probability(pipeline):
        probability = float(pipeline.predict_proba(row)[0, 1])

    return {
        "prediction": prediction,
        "label": "Fraudulent" if prediction == 1 else "Legitimate",
        "fraud_probability": probability,
        "model_name": bundle["model_name"],
    }


def predict_batch(frame: pd.DataFrame, bundle=None) -> pd.DataFrame:
    """Score a DataFrame of transactions using vectorized pipeline inference.

    Only `feature_columns` from the bundle are passed to the model, so any
    existing `Class` column cannot leak into predictions.
    """
    if bundle is None:
        bundle = load_bundle()

    cleaned = frame.copy()
    cleaned.columns = [str(column).strip().strip('"') for column in cleaned.columns]
    columns = list(bundle["feature_columns"])
    missing = [column for column in columns if column not in cleaned.columns]
    if missing:
        raise ValueError("These feature columns are missing: " + ", ".join(missing))

    features = cleaned.loc[:, columns].apply(pd.to_numeric, errors="raise")
    arr = features.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("Feature columns must contain finite numbers without NaN or Inf.")

    pipeline = bundle["pipeline"]
    preds = pipeline.predict(features).astype(int)
    probs = (
        pipeline.predict_proba(features)[:, 1].astype(float)
        if has_probability(pipeline)
        else [None] * len(features)
    )

    result = cleaned.copy()
    result["predicted_class"] = preds
    result["predicted_label"] = ["Fraudulent" if p == 1 else "Legitimate" for p in preds]
    result["fraud_probability"] = probs
    return result


def _print_result(true_label, result: dict) -> None:
    true_name = "Fraudulent" if int(true_label) == 1 else "Legitimate"
    probability = result["fraud_probability"]
    probability_text = "n/a" if probability is None else f"{probability:.4f}"
    print(
        f"True label: {true_name} | Prediction: {result['label']} | "
        f"Fraud probability: {probability_text}",
        flush=True,
    )


def predict_demo(bundle=None) -> None:
    """Score one real legitimate row and one real fraudulent row from the CSV."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    if bundle is None:
        bundle = load_bundle()

    frame = pd.read_csv(DATA_PATH)
    frame.columns = [str(column).strip().strip('"') for column in frame.columns]
    for class_value, title in ((0, "Legitimate example"), (1, "Fraudulent example")):
        subset = frame.loc[frame[TARGET_COLUMN] == class_value]
        if subset.empty:
            raise ValueError(f"No rows with Class={class_value} were found.")
        row = subset.iloc[0]
        result = predict_transaction(row.to_dict(), bundle)
        print(title, flush=True)
        _print_result(row[TARGET_COLUMN], result)


def predict_csv(csv_path: Path, bundle=None) -> None:
    """Score every row of a CSV that uses the original feature columns."""
    if bundle is None:
        bundle = load_bundle()
    frame = pd.read_csv(csv_path)
    frame.columns = [str(column).strip().strip('"') for column in frame.columns]
    for index, row in frame.iterrows():
        result = predict_transaction(row.to_dict(), bundle)
        probability = result["fraud_probability"]
        probability_text = "n/a" if probability is None else f"{probability:.4f}"
        print(
            f"Row {index}: {result['label']} | fraud probability: {probability_text}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score credit-card transactions with the saved model."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        help="CSV of raw transactions. A Class column, if present, is ignored.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Score one real legitimate row and one real fraudulent row.",
    )
    args = parser.parse_args()

    if args.demo:
        predict_demo()
    elif args.csv:
        predict_csv(args.csv)
    else:
        parser.print_help()
        print(
            "\nExample:\n    python -m src.predict --demo",
            flush=True,
        )


if __name__ == "__main__":
    main()
