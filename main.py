"""Run exploratory analysis and model training.

Examples
--------
    python main.py
    python main.py --step eda
    python main.py --step train
    python main.py --step evaluate
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import METRICS_PATH, MODEL_PATH
from src.data_preprocessing import build_splits, load_dataset
from src.eda import run_eda
from src.evaluate import (
    load_metrics,
    plot_confusion_matrix,
    plot_pr_curve,
    plot_roc_curve,
    positive_scores,
    print_comparison,
    save_metrics,
    score_predictions,
)
from src.predict import load_bundle
from src.train import run_training
from src.config import OUTPUT_DIR


def run_evaluation() -> None:
    """Score the saved model again on the same held-out test split."""
    frame = load_dataset()
    splits = build_splits(frame)
    bundle = load_bundle()
    pipeline = bundle["pipeline"]
    predictions = pipeline.predict(splits.X_test)
    scores = positive_scores(pipeline, splits.X_test)
    metrics = score_predictions(bundle["model_name"], splits.y_test, predictions, scores)
    print_comparison([metrics], "Test evaluation of the saved model")
    print(metrics["classification_report"])
    plot_confusion_matrix(
        splits.y_test,
        predictions,
        OUTPUT_DIR / "confusion_matrix.png",
        f"Test-set Confusion Matrix - {bundle['model_name']}",
    )
    if scores is not None:
        plot_roc_curve(splits.y_test, scores, OUTPUT_DIR / "roc_curve.png", bundle["model_name"])
        plot_pr_curve(splits.y_test, scores, OUTPUT_DIR / "pr_curve.png", bundle["model_name"])
    if METRICS_PATH.exists():
        payload = load_metrics(METRICS_PATH)
        payload["test_metrics"] = metrics
        save_metrics(payload, METRICS_PATH)
    print(f"Model file: {MODEL_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Credit card fraud detection")
    parser.add_argument(
        "--step",
        choices=["eda", "train", "evaluate", "all"],
        default="all",
        help="eda explores the CSV, train fits the models, evaluate reloads the saved model.",
    )
    args = parser.parse_args()
    try:
        if args.step in ("eda", "all"):
            run_eda()
        if args.step in ("train", "all"):
            run_training()
        if args.step == "evaluate":
            run_evaluation()
    except FileNotFoundError as error:
        print(error)
        sys.exit(1)


if __name__ == "__main__":
    main()
