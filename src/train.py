"""Train five classifiers, compare them, tune the best one, and save it.

Model choice uses the validation split and cross-validation on the training
set. The test set is scored once, after that choice is finished.
"""

import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from src.config import (
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    OUTPUT_DIR,
    RANDOM_STATE,
)
from src.data_preprocessing import (
    build_splits,
    class_counts,
    dataset_overview,
    load_dataset,
    make_preprocessor,
)
from src.evaluate import (
    comparison_frame,
    explain_accuracy_trap,
    has_probability,
    plot_confusion_matrix,
    plot_imbalance_comparison,
    plot_model_comparison,
    plot_pr_curve,
    plot_roc_curve,
    plot_roc_overlay,
    positive_scores,
    print_comparison,
    save_metrics,
    score_predictions,
    selection_key,
)
from src.predict import load_bundle, predict_transaction

MODEL_NAMES = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "Support Vector Machine",
    "AdaBoost",
]

PARAM_DISTRIBUTIONS = {
    "Logistic Regression": {
        "model__C": [0.01, 0.1, 1.0, 10.0],
        "model__class_weight": [None, "balanced"],
    },
    "Decision Tree": {
        "model__max_depth": [4, 8, 12, 16],
        "model__min_samples_leaf": [1, 5, 20],
        "model__class_weight": [None, "balanced"],
    },
    "Random Forest": {
        "model__n_estimators": [40, 80],
        "model__max_depth": [8, 14, 20],
        "model__min_samples_leaf": [1, 4],
        "model__max_features": ["sqrt", "log2"],
    },
    "Support Vector Machine": {
        "model__C": [0.1, 1.0, 10.0],
    },
    "AdaBoost": {
        "model__n_estimators": [25, 40, 60],
        "model__learning_rate": [0.5, 1.0],
    },
}

SEARCH_ITERATIONS = {
    "Logistic Regression": 8,
    "Decision Tree": 8,
    "Random Forest": 4,
    "Support Vector Machine": 3,
    "AdaBoost": 4,
}

PARAMETER_NOTES = {
    "Logistic Regression": {
        "C": "Inverse of regularization strength. Smaller C constrains the model more.",
        "class_weight": "balanced penalizes missed frauds more. None treats both classes equally.",
    },
    "Decision Tree": {
        "max_depth": "Maximum number of sequential rules. Smaller trees generalize more.",
        "min_samples_leaf": "Minimum rows in a final leaf. Larger values reduce memorization.",
        "class_weight": "balanced makes fraud mistakes more costly during tree splits.",
    },
    "Random Forest": {
        "n_estimators": "Number of trees whose votes are averaged.",
        "max_depth": "Depth limit for each tree.",
        "min_samples_leaf": "Minimum rows required to form a leaf.",
        "max_features": "How many features a split is allowed to consider.",
    },
    "Support Vector Machine": {
        "C": "Penalty for points on the wrong side of the margin. Larger C fits the training rows more closely.",
    },
    "AdaBoost": {
        "n_estimators": "Number of shallow trees added one after another.",
        "learning_rate": "How much each new tree contributes to the vote.",
    },
}


def log(message: str) -> None:
    print(message, flush=True)


def make_estimator(name: str, n_jobs: int = 1):
    """Create one model with a fixed random state and a modest size."""
    if name == "Logistic Regression":
        return LogisticRegression(
            C=1.0,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=1000,
            random_state=RANDOM_STATE,
        )
    if name == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=50,
            max_depth=12,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=n_jobs,
            random_state=RANDOM_STATE,
        )
    if name == "Support Vector Machine":
        # Linear SVC is used because a kernel SVM on ~280,000 rows is too slow
        # for a student machine. dual=False is the recommended setting when
        # there are many more rows than features.
        return LinearSVC(
            C=1.0,
            class_weight="balanced",
            dual=False,
            max_iter=2000,
            tol=1e-3,
            random_state=RANDOM_STATE,
        )
    if name == "AdaBoost":
        return AdaBoostClassifier(
            n_estimators=40,
            learning_rate=0.8,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown model: {name}")


def fit_estimator(name: str, model, features, labels):
    """Fit a model. AdaBoost has no class_weight argument, so rows are weighted."""
    if name == "AdaBoost":
        weights = compute_sample_weight(class_weight="balanced", y=labels)
        model.fit(features, labels, sample_weight=weights)
    else:
        model.fit(features, labels)
    return model


def evaluate_fitted(name: str, model, features, labels) -> dict:
    predictions = model.predict(features)
    scores = positive_scores(model, features)
    return score_predictions(name, labels, predictions, scores)


def compare_logistic_imbalance(X_fit, y_fit, X_val, y_val) -> list:
    """Compare no weighting, class weights, and SMOTE on logistic regression.

    SMOTE is fit on the training portion only. The validation rows are not
    oversampled.
    """
    results = []
    plain = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE)
    plain.fit(X_fit, y_fit)
    results.append(evaluate_fitted("No rebalancing", plain, X_val, y_val))

    weighted = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    weighted.fit(X_fit, y_fit)
    results.append(evaluate_fitted("Class weights", weighted, X_val, y_val))

    log("Applying SMOTE to the training portion only...")
    resampled_X, resampled_y = SMOTE(random_state=RANDOM_STATE).fit_resample(X_fit, y_fit)
    log(f"SMOTE training rows: {len(resampled_y)} (fraud={int((resampled_y == 1).sum())})")
    smote_model = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        random_state=RANDOM_STATE,
    )
    smote_model.fit(resampled_X, resampled_y)
    results.append(evaluate_fitted("SMOTE (train only)", smote_model, X_val, y_val))
    return results


def readable_params(params: dict) -> dict:
    return {key.split("__", 1)[-1]: value for key, value in params.items()}


def tune_model(name: str, X_train, y_train):
    """Randomized search on the training set. The test set is not passed in."""
    pipeline = Pipeline(
        steps=[
            ("imputer", make_preprocessor().named_steps["imputer"]),
            ("scaler", make_preprocessor().named_steps["scaler"]),
            ("model", make_estimator(name, n_jobs=1)),
        ]
    )
    distribution = PARAM_DISTRIBUTIONS[name]
    combinations = 1
    for values in distribution.values():
        combinations *= len(values)
    iterations = min(SEARCH_ITERATIONS[name], combinations)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=distribution,
        n_iter=iterations,
        scoring="f1",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        refit=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        error_score="raise",
    )
    fit_params = {}
    if name == "AdaBoost":
        fit_params["model__sample_weight"] = compute_sample_weight(
            class_weight="balanced",
            y=y_train,
        )
    search.fit(X_train, y_train, **fit_params)
    return search


def imbalance_sentence(rows: list) -> str:
    best = max(rows, key=selection_key)
    return (
        f"On the validation split, logistic regression with '{best['model']}' "
        f"had the highest F1-score ({best['f1']:.4f}). "
        "SMOTE, when used, was applied only to training rows."
    )


def run_training() -> dict:
    """Run the full comparison, tuning, test evaluation, and model save."""
    started = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    log("Loading dataset...")
    frame = load_dataset()
    overview = dataset_overview(frame)
    splits = build_splits(frame)
    log(
        f"Raw rows: {overview['rows']} | duplicates removed: {splits.duplicates_removed} | "
        f"fraud: {overview['fraud']} | legitimate: {overview['legitimate']}"
    )
    log(f"Training counts: {class_counts(splits.y_train)}")
    log(f"Validation counts: {class_counts(splits.y_val)}")
    log(f"Test counts (held out): {class_counts(splits.y_test)}")

    # The scaler used for model comparison is fit on the fit split only.
    preprocessor = make_preprocessor()
    X_fit = preprocessor.fit_transform(splits.X_fit)
    X_val = preprocessor.transform(splits.X_val)

    validation_rows = []
    validation_scores = {}
    for name in MODEL_NAMES:
        log(f"Training {name}...")
        model_started = time.perf_counter()
        model = fit_estimator(name, make_estimator(name, n_jobs=-1), X_fit, splits.y_fit)
        metrics = evaluate_fitted(name, model, X_val, splits.y_val)
        validation_rows.append(metrics)
        validation_scores[name] = positive_scores(model, X_val)
        log(
            f"  validation F1={metrics['f1']:.4f} recall={metrics['recall']:.4f} "
            f"precision={metrics['precision']:.4f} "
            f"({time.perf_counter() - model_started:.1f}s)"
        )

    print_comparison(validation_rows, "Validation comparison (used for model selection)")
    accuracy_note = explain_accuracy_trap(validation_rows)
    log("\n" + accuracy_note)

    best_name = max(validation_rows, key=selection_key)["model"]
    log(f"\nSelected for tuning: {best_name}")

    log("\nComparing logistic regression imbalance strategies...")
    imbalance_rows = compare_logistic_imbalance(X_fit, splits.y_fit, X_val, splits.y_val)
    print_comparison(imbalance_rows, "Imbalance comparison (validation, logistic regression)")
    imbalance_note = imbalance_sentence(imbalance_rows)
    log(imbalance_note)

    plot_model_comparison(
        validation_rows,
        OUTPUT_DIR / "model_comparison.png",
        f"Validation comparison (selected: {best_name})",
    )
    plot_imbalance_comparison(imbalance_rows, OUTPUT_DIR / "imbalance_comparison.png")
    plot_roc_overlay(splits.y_val, validation_scores, OUTPUT_DIR / "roc_validation_comparison.png")

    log("\nTuning on the training set with RandomizedSearchCV (test set excluded)...")
    tune_started = time.perf_counter()
    search = tune_model(best_name, splits.X_train, splits.y_train)
    pipeline = search.best_estimator_
    chosen_params = readable_params(search.best_params_)
    log(f"Best parameters: {chosen_params}")
    log(f"Best cross-validated F1: {search.best_score_:.4f}")
    log(f"Tuning time: {time.perf_counter() - tune_started:.1f}s")

    estimator = pipeline.named_steps["model"]
    if best_name == "AdaBoost":
        strategy = "balanced sample weights"
    else:
        strategy = f"class_weight={getattr(estimator, 'class_weight', None)}"

    bundle = {
        "pipeline": pipeline,
        "feature_columns": list(FEATURE_COLUMNS),
        "model_name": best_name,
        "best_params": chosen_params,
        "imbalance_strategy": strategy,
        "random_state": RANDOM_STATE,
    }
    import joblib

    joblib.dump(bundle, MODEL_PATH, compress=3)
    log(f"Saved model to {MODEL_PATH}")

    # One prediction through the public helper must match the pipeline.
    check_row = splits.X_test.iloc[0].to_dict()
    single = predict_transaction(check_row, load_bundle(MODEL_PATH))
    batch = int(pipeline.predict(splits.X_test.iloc[[0]])[0])
    if single["prediction"] != batch:
        raise RuntimeError("Saved pipeline and predict_transaction disagree.")

    log("Scoring the held-out test set once...")
    test_predictions = pipeline.predict(splits.X_test)
    test_scores = positive_scores(pipeline, splits.X_test)
    test_metrics = score_predictions(best_name, splits.y_test, test_predictions, test_scores)
    print_comparison([test_metrics], "Final test result (not used for selection)")
    log(test_metrics["classification_report"])

    if test_scores is None:
        raise RuntimeError(f"{best_name} did not produce scores for ROC and PR curves.")

    plot_confusion_matrix(
        splits.y_test,
        test_predictions,
        OUTPUT_DIR / "confusion_matrix.png",
        f"Test-set Confusion Matrix - {best_name}",
    )
    plot_roc_curve(
        splits.y_test,
        test_scores,
        OUTPUT_DIR / "roc_curve.png",
        best_name,
    )
    plot_pr_curve(
        splits.y_test,
        test_scores,
        OUTPUT_DIR / "pr_curve.png",
        best_name,
    )
    (OUTPUT_DIR / "classification_report.txt").write_text(
        test_metrics["classification_report"],
        encoding="utf-8",
    )
    comparison_frame(validation_rows).to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    comparison_frame(imbalance_rows).to_csv(OUTPUT_DIR / "imbalance_comparison.csv", index=False)

    library_versions = _versions()
    payload = {
        "dataset": overview,
        "duplicates_removed": splits.duplicates_removed,
        "split_counts": {
            "train": class_counts(splits.y_train),
            "validation": class_counts(splits.y_val),
            "test": class_counts(splits.y_test),
        },
        "validation_comparison": validation_rows,
        "imbalance_comparison": imbalance_rows,
        "accuracy_explanation": accuracy_note,
        "imbalance_explanation": imbalance_note,
        "selected_model": best_name,
        "selection_rule": "Highest validation F1, then PR-AUC, then recall, then precision.",
        "imbalance_strategy": strategy,
        "tuning": {
            "method": "RandomizedSearchCV",
            "scoring": "f1",
            "cv": "StratifiedKFold with 3 shuffled folds on the training set only",
            "n_iter": min(SEARCH_ITERATIONS[best_name], _combination_count(best_name)),
            "best_params": chosen_params,
            "best_cv_f1": float(search.best_score_),
            "parameter_notes": PARAMETER_NOTES[best_name],
        },
        "test_metrics": test_metrics,
        "probability_available": has_probability(pipeline),
        "runtime_seconds": time.perf_counter() - started,
        "versions": library_versions,
        "random_state": RANDOM_STATE,
    }
    save_metrics(payload, METRICS_PATH)
    log(f"Saved metrics to {METRICS_PATH}")
    log(f"Finished in {payload['runtime_seconds']:.1f}s")
    return payload


def _combination_count(name: str) -> int:
    total = 1
    for values in PARAM_DISTRIBUTIONS[name].values():
        total *= len(values)
    return total


def _versions() -> dict:
    import sys
    import imblearn
    import joblib
    import matplotlib
    import seaborn
    import sklearn

    return {
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "imbalanced-learn": imblearn.__version__,
        "matplotlib": matplotlib.__version__,
        "seaborn": seaborn.__version__,
        "joblib": joblib.__version__,
    }


if __name__ == "__main__":
    run_training()
