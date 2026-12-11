"""Train and evaluate a TF-IDF + Logistic Regression baseline on AG News subsets."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def load_splits(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load train and test CSVs and return ordered class names by label id."""
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    label_pairs = (
        train_df[["label", "label_name"]]
        .drop_duplicates()
        .sort_values("label")
    )
    label_names = label_pairs["label_name"].tolist()
    return train_df, test_df, label_names


def build_baseline_pipeline(seed: int) -> Pipeline:
    """Create a TF-IDF + Logistic Regression classification pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=20000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )


def plot_confusion_matrix(
    cm: np.ndarray,
    label_names: list[str],
    accuracy: float,
    macro_f1: float,
    out_path: Path,
) -> None:
    """Save an annotated confusion matrix heatmap to disk."""
    row_totals = cm.sum(axis=1, keepdims=True)
    row_pcts = (
        np.divide(
            cm,
            row_totals,
            out=np.zeros_like(cm, dtype=float),
            where=row_totals != 0,
        )
        * 100.0
    )
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({row_pcts[i, j]:.1f}%)"

    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
        cbar_kws={"label": "Number of Test Articles"},
        linewidths=0.6,
        linecolor="#e2e8f0",
        ax=ax,
    )
    ax.set_title(
        f"Baseline Confusion Matrix (TF-IDF + Logistic Regression)\n"
        f"Accuracy: {accuracy:.2%} | Macro-F1: {macro_f1:.4f}",
        fontsize=12.5,
        pad=14,
    )
    ax.set_xlabel("Predicted Category", fontsize=11)
    ax.set_ylabel("True Category", fontsize=11)
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df, label_names = load_splits(DATA_DIR)

    X_train, y_train = train_df["text"], train_df["label"]
    X_test, y_test = test_df["text"], test_df["label"]

    model = build_baseline_pipeline(SEED)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=list(range(len(label_names)))
    )

    print("=" * 60)
    print("Baseline Results: TF-IDF + Logistic Regression (seed=42)")
    print("=" * 60)
    print(f"Overall Accuracy : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro-F1 Score   : {macro_f1:.4f}")

    metrics_df = pd.DataFrame(
        {
            "Category": label_names,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "Support": support,
        }
    )
    print("\nPer-Class Metrics:")
    print(metrics_df.round(4).to_string(index=False))

    print("\nFull Classification Report:")
    print(classification_report(y_test, y_pred, target_names=label_names, digits=4))

    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(label_names))))
    cm_path = OUTPUTS_DIR / "baseline_cm.png"
    plot_confusion_matrix(cm, label_names, accuracy, macro_f1, cm_path)
    print(f"Saved confusion matrix to: {cm_path}")


if __name__ == "__main__":
    main()
