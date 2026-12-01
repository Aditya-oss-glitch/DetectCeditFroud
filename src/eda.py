"""Exploratory charts and a text summary of the raw credit-card CSV.

These plots describe the dataset. They are not used to add or remove model
features, so they do not decide what the classifier is allowed to see.
"""

import json
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import EXPECTED_COLUMNS, OUTPUT_DIR, TARGET_COLUMN
from src.data_preprocessing import amount_summary, dataset_overview, load_dataset

CLASS_COLORS = {"Legitimate": "#2E7D32", "Fraudulent": "#C62828"}


def _prepare_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["figure.facecolor"] = "white"


def _save(figure, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _with_class_names(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET_COLUMN].map({0: "Legitimate", 1: "Fraudulent"})


def plot_class_distribution(frame: pd.DataFrame, path) -> None:
    """Bar chart of legitimate vs fraudulent transactions."""
    labels = _with_class_names(frame)
    counts = labels.value_counts().reindex(["Legitimate", "Fraudulent"])
    total = int(counts.sum())

    figure, axis = plt.subplots(figsize=(7.5, 5))
    bars = axis.bar(
        counts.index,
        counts.values,
        color=[CLASS_COLORS[name] for name in counts.index],
    )
    for bar, count in zip(bars, counts.values):
        percent = count / total * 100 if total else 0
        axis.annotate(
            f"{int(count):,}\n({percent:.3f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
        )
    axis.set_title("Legitimate vs Fraudulent Transactions")
    axis.set_xlabel("Transaction class")
    axis.set_ylabel("Number of transactions")
    axis.set_ylim(0, counts.max() * 1.18)
    figure.tight_layout()
    _save(figure, path)


def plot_amount_distribution(frame: pd.DataFrame, path) -> None:
    """Show how transaction amounts differ between the two classes."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for class_name, class_value in (("Legitimate", 0), ("Fraudulent", 1)):
        values = frame.loc[frame[TARGET_COLUMN] == class_value, "Amount"]
        axes[0].hist(
            values,
            bins=60,
            alpha=0.65,
            label=class_name,
            color=CLASS_COLORS[class_name],
        )
    axes[0].set_yscale("log")
    axes[0].set_title("Amount Histogram")
    axes[0].set_xlabel("Transaction amount")
    axes[0].set_ylabel("Number of transactions (log scale)")
    axes[0].legend(title="Transaction class")

    plot_frame = pd.DataFrame(
        {
            "Transaction class": _with_class_names(frame),
            "Transaction amount": frame["Amount"],
        }
    )
    sns.boxplot(
        data=plot_frame,
        x="Transaction class",
        y="Transaction amount",
        hue="Transaction class",
        order=["Legitimate", "Fraudulent"],
        palette=CLASS_COLORS,
        legend=False,
        ax=axes[1],
        showfliers=False,
    )
    axes[1].set_title("Amount by Class (outliers hidden)")
    axes[1].set_xlabel("Transaction class")
    axes[1].set_ylabel("Transaction amount")

    figure.suptitle("Transaction Amount Distribution", fontsize=14)
    figure.tight_layout()
    _save(figure, path)


def plot_time_distribution(frame: pd.DataFrame, path) -> None:
    """Compare when legitimate and fraudulent transactions occur.

    Density is used so the rare fraud class is still visible.
    """
    figure, axis = plt.subplots(figsize=(9, 4.8))
    for class_name, class_value in (("Legitimate", 0), ("Fraudulent", 1)):
        values = frame.loc[frame[TARGET_COLUMN] == class_value, "Time"]
        axis.hist(
            values,
            bins=48,
            density=True,
            histtype="step",
            linewidth=2,
            label=class_name,
            color=CLASS_COLORS[class_name],
        )
    axis.set_title("Transaction Time Distribution by Class")
    axis.set_xlabel("Seconds since the first transaction")
    axis.set_ylabel("Density")
    axis.legend(title="Transaction class")
    figure.tight_layout()
    _save(figure, path)


def plot_correlation(frame: pd.DataFrame, path) -> None:
    """Save the correlation heatmap requested by the project structure."""
    correlation = frame.loc[:, EXPECTED_COLUMNS].corr(numeric_only=True)
    figure, axis = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        square=True,
        ax=axis,
        cbar_kws={"label": "Pearson correlation"},
    )
    axis.set_title("Feature Correlation Heatmap")
    axis.set_xlabel("Feature")
    axis.set_ylabel("Feature")
    figure.tight_layout()
    _save(figure, path)


def write_text_report(frame: pd.DataFrame, overview: dict, path) -> None:
    """Write the tables a beginner can open without rerunning the code."""
    lines = [
        "CREDIT CARD FRAUD DETECTION - DATA EXPLORATION",
        "",
        f"Dataset shape: {overview['rows']} rows x {overview['columns']} columns",
        "",
        "First five rows:",
        frame.head().to_string(index=False),
        "",
        "Statistical summary:",
        frame.describe().T.to_string(),
        "",
        f"Missing values (total): {overview['missing_total']}",
        "Missing values by column:",
        json.dumps(overview["missing_by_column"], indent=2),
        "",
        f"Exact duplicate rows: {overview['duplicate_rows']}",
        "",
        "Class distribution:",
        f"  Legitimate (0): {overview['legitimate']}",
        f"  Fraudulent (1): {overview['fraud']}",
        f"  Fraud percentage: {overview['fraud_percentage']:.6f}%",
        "",
        "Amount by class:",
        amount_summary(frame).to_string(),
        "",
        "Published ULB/Kaggle counts: "
        f"{overview['published_rows']} transactions, "
        f"{overview['published_fraud']} frauds.",
        "Loaded file matches those published counts: "
        f"{overview['matches_published_ulb_kaggle']}",
        "",
        "Fraud analysis notes:",
        "- Fraud is rare, so a model can look accurate by predicting legitimate every time.",
        "- V1-V28 are principal components. Time and Amount are the original fields.",
        "- The correlation heatmap includes Class so we can see linear association.",
        "- No feature is added or removed from the model because of this chart.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_eda() -> dict:
    """Create every exploratory output and return the dataset summary."""
    _prepare_style()
    print("Loading dataset for exploratory analysis...", flush=True)
    frame = load_dataset()
    overview = dataset_overview(frame)

    print(f"Shape: {overview['rows']} rows, {overview['columns']} columns", flush=True)
    print("First five rows:", flush=True)
    print(frame.head().to_string(index=False), flush=True)
    print("\nStatistical summary:", flush=True)
    print(frame.describe().T.to_string(), flush=True)
    print(f"\nMissing values: {overview['missing_total']}", flush=True)
    print(f"Duplicate rows: {overview['duplicate_rows']}", flush=True)
    print(
        f"Legitimate: {overview['legitimate']} | "
        f"Fraudulent: {overview['fraud']} | "
        f"Fraud percentage: {overview['fraud_percentage']:.6f}%",
        flush=True,
    )
    print("\nAmount by class:", flush=True)
    print(amount_summary(frame).to_string(), flush=True)
    if overview["matches_published_ulb_kaggle"]:
        print(
            "Row count and fraud count match the published ULB/Kaggle dataset.",
            flush=True,
        )
    else:
        print(
            "WARNING: this file does not match the published ULB/Kaggle counts "
            f"({overview['published_rows']} rows, {overview['published_fraud']} frauds). "
            "The program will still use the file you provided, but do not describe "
            "it as that dataset if the counts differ.",
            flush=True,
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_class_distribution(frame, OUTPUT_DIR / "class_distribution.png")
    plot_amount_distribution(frame, OUTPUT_DIR / "amount_distribution.png")
    plot_time_distribution(frame, OUTPUT_DIR / "time_distribution.png")
    plot_correlation(frame, OUTPUT_DIR / "correlation_matrix.png")
    write_text_report(frame, overview, OUTPUT_DIR / "eda_report.txt")
    (OUTPUT_DIR / "dataset_summary.json").write_text(
        json.dumps(overview, indent=2),
        encoding="utf-8",
    )
    amount_summary(frame).to_csv(OUTPUT_DIR / "fraud_amount_summary.csv")
    print(f"Saved exploratory outputs to {OUTPUT_DIR}", flush=True)
    return overview


if __name__ == "__main__":
    run_eda()
