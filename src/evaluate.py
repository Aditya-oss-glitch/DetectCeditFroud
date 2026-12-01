"""Metrics and charts for fraud classification.

Accuracy is reported, but it is not the metric used to choose the model.
A classifier that calls every transaction legitimate can score above 99%
accuracy and still miss every fraud.
"""

import json
import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

from src.config import OUTPUT_DIR


COMPARISON_COLUMNS = [
    "model",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
]


def to_jsonable(value):
    """Convert NumPy values so metrics can be stored in JSON."""
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def final_estimator(model):
    """Return the classifier inside a pipeline, or the model itself."""
    if hasattr(model, "named_steps"):
        return list(model.named_steps.values())[-1]
    return model


def has_probability(model) -> bool:
    """True only when the classifier can return class probabilities."""
    return hasattr(final_estimator(model), "predict_proba")


def positive_scores(model, features):
    """Return a score for the fraud class when the model can produce one.

    predict_proba values are probabilities. decision_function values are
    ranking scores. Both can be used for ROC-AUC, but only probabilities
    should be shown to a user as a fraud probability.
    """
    estimator = final_estimator(model)
    if hasattr(estimator, "predict_proba"):
        probabilities = model.predict_proba(features)
        return np.asarray(probabilities)[:, 1]
    if hasattr(estimator, "decision_function"):
        return np.asarray(model.decision_function(features)).ravel()
    return None


def score_predictions(name, y_true, y_pred, scores) -> dict:
    """Calculate the metrics requested for one model."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": None,
        "pr_auc": None,
        "confusion_matrix": matrix.astype(int).tolist(),
        "true_negative": int(matrix[0, 0]),
        "false_positive": int(matrix[0, 1]),
        "false_negative": int(matrix[1, 0]),
        "true_positive": int(matrix[1, 1]),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Legitimate", "Fraudulent"],
            digits=4,
            zero_division=0,
        ),
    }

    if scores is not None and len(np.unique(y_true)) == 2:
        scores = np.asarray(scores, dtype=float).ravel()
        metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
        metrics["pr_auc"] = float(average_precision_score(y_true, scores))
    return metrics


def selection_key(metrics: dict):
    """Rank models for selection. Higher is better.

    F1 is first because it requires both precision and recall.
    Precision-recall AUC is the tie breaker recommended for this dataset.
    Accuracy is intentionally excluded.
    """
    return (
        metrics["f1"],
        metrics["pr_auc"] if metrics["pr_auc"] is not None else -1.0,
        metrics["recall"],
        metrics["precision"],
    )


def explain_accuracy_trap(rows: list) -> str:
    """Write a result sentence from the measured validation scores."""
    by_accuracy = max(rows, key=lambda row: row["accuracy"])
    by_f1 = max(rows, key=selection_key)
    return (
        f"{by_accuracy['model']} has the highest validation accuracy "
        f"({by_accuracy['accuracy']:.4f}). Its fraud recall is "
        f"{by_accuracy['recall']:.4f} and its fraud precision is "
        f"{by_accuracy['precision']:.4f}. "
        f"{by_f1['model']} has the best selection score, with F1 "
        f"{by_f1['f1']:.4f}, recall {by_f1['recall']:.4f}, and precision "
        f"{by_f1['precision']:.4f}. "
        "Accuracy is a weak guide here because predicting 'legitimate' for "
        "almost every row is correct for more than 99% of transactions and "
        "still misses the frauds. Recall measures the share of real frauds "
        "that were caught. Precision measures how many of the fraud alerts "
        "were real frauds."
    )


def comparison_frame(rows: list) -> pd.DataFrame:
    """Build the model comparison table."""
    frame = pd.DataFrame(rows)
    ordered = [column for column in COMPARISON_COLUMNS if column in frame.columns]
    return frame.loc[:, ordered].copy()


def print_comparison(rows: list, title: str) -> None:
    """Print a readable comparison table."""
    frame = comparison_frame(rows)
    print(f"\n{title}", flush=True)
    print(
        frame.to_string(
            index=False,
            formatters={
                column: (lambda value: "n/a" if pd.isna(value) else f"{value:.4f}")
                for column in frame.columns
                if column != "model"
            },
        ),
        flush=True,
    )


def _prepare_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["figure.facecolor"] = "white"


def _save(figure, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_model_comparison(rows: list, path, title: str) -> None:
    """Grouped bar chart of the validation metrics."""
    _prepare_style()
    frame = comparison_frame(rows).rename(
        columns={
            "model": "Model",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1-score",
            "roc_auc": "ROC-AUC",
        }
    )
    value_columns = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    long_frame = frame.melt(
        id_vars="Model",
        value_vars=value_columns,
        var_name="Metric",
        value_name="Score",
    )
    figure, axis = plt.subplots(figsize=(12, 5.8))
    sns.barplot(data=long_frame, x="Model", y="Score", hue="Metric", ax=axis)
    axis.set_title(title)
    axis.set_xlabel("Model")
    axis.set_ylabel("Score")
    axis.set_ylim(0, 1.05)
    axis.tick_params(axis="x", rotation=15)
    axis.legend(title="Metric", loc="lower right")
    _save(figure, path)


def plot_imbalance_comparison(rows: list, path) -> None:
    """Compare logistic regression with and without imbalance handling."""
    _prepare_style()
    frame = pd.DataFrame(rows)
    long_frame = frame.melt(
        id_vars="model",
        value_vars=["precision", "recall", "f1"],
        var_name="Metric",
        value_name="Score",
    )
    long_frame["Metric"] = long_frame["Metric"].map(
        {"precision": "Precision", "recall": "Recall", "f1": "F1-score"}
    )
    figure, axis = plt.subplots(figsize=(9, 5))
    sns.barplot(data=long_frame, x="model", y="Score", hue="Metric", ax=axis)
    axis.set_title("Logistic Regression with and without Imbalance Handling")
    axis.set_xlabel("Training strategy (validation set)")
    axis.set_ylabel("Score")
    axis.set_ylim(0, 1.05)
    axis.tick_params(axis="x", rotation=10)
    axis.legend(title="Metric")
    _save(figure, path)


def plot_confusion_matrix(y_true, y_pred, path, title: str) -> None:
    """Save the test-set confusion matrix."""
    _prepare_style()
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Legitimate", "Fraudulent"],
        yticklabels=["Legitimate", "Fraudulent"],
        ax=axis,
    )
    axis.set_title(title)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    _save(figure, path)


def plot_roc_curve(y_true, scores, path, model_name: str) -> None:
    """Save the ROC curve for the final model."""
    _prepare_style()
    figure, axis = plt.subplots(figsize=(6.5, 5.2))
    RocCurveDisplay.from_predictions(y_true, scores, name=model_name, ax=axis)
    axis.set_title(f"ROC Curve - {model_name}")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    _save(figure, path)


def plot_pr_curve(y_true, scores, path, model_name: str) -> None:
    """Save the precision-recall curve for the final model."""
    _prepare_style()
    figure, axis = plt.subplots(figsize=(6.5, 5.2))
    PrecisionRecallDisplay.from_predictions(y_true, scores, name=model_name, ax=axis)
    axis.set_title(f"Precision-Recall Curve - {model_name}")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    _save(figure, path)


def plot_roc_overlay(y_true, score_map: dict, path) -> None:
    """Compare ROC curves of the candidate models on the validation set."""
    _prepare_style()
    figure, axis = plt.subplots(figsize=(7.2, 5.6))
    for name, scores in score_map.items():
        if scores is None:
            continue
        RocCurveDisplay.from_predictions(y_true, scores, name=name, ax=axis)
    axis.set_title("Validation ROC Curves")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.legend(loc="lower right", fontsize=8)
    _save(figure, path)


def save_metrics(metrics: dict, path) -> None:
    """Write the full metrics dictionary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(metrics), indent=2), encoding="utf-8")


def load_metrics(path) -> dict:
    """Read metrics written by training."""
    if not path.exists():
        raise FileNotFoundError(
            f"Metrics file not found at {path}. Run `python main.py` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))
