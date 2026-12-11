"""Download AG News, create balanced train/test subsets, run EDA, and save charts."""

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from datasets import load_dataset

DATASET_NAME = "fancyzhx/ag_news"
SEED = 42
TRAIN_ROWS = 4000
TEST_ROWS = 1000

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def sample_balanced_subset(
    df: pd.DataFrame, total_rows: int, label_names: list[str], seed: int
) -> pd.DataFrame:
    """Sample an equal number of rows per class and shuffle deterministically."""
    num_classes = len(label_names)
    if total_rows % num_classes != 0:
        raise ValueError(
            f"total_rows ({total_rows}) must be divisible by num_classes ({num_classes})."
        )

    per_class = total_rows // num_classes
    parts = [
        df[df["label"] == label_id].sample(n=per_class, random_state=seed + label_id)
        for label_id in range(num_classes)
    ]
    subset = pd.concat(parts, ignore_index=True)
    subset = subset.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    subset["label_name"] = subset["label"].map(dict(enumerate(label_names)))
    return subset[["text", "label", "label_name"]]


def add_length_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with word_count and char_length columns for analysis."""
    enriched = df.copy()
    enriched["word_count"] = enriched["text"].str.split().str.len()
    enriched["char_length"] = enriched["text"].str.len()
    return enriched


def print_split_summary(split_name: str, df_with_lengths: pd.DataFrame) -> None:
    """Print class counts and text length statistics for a dataset split."""
    print(f"\n{'=' * 60}")
    print(f"{split_name} Split Summary (total rows: {len(df_with_lengths)})")
    print("=" * 60)

    class_counts = (
        df_with_lengths.groupby(["label", "label_name"])
        .size()
        .reset_index(name="count")
    )
    print("\nClass Counts:")
    print(class_counts.to_string(index=False))

    print("\nText Length Stats (Words & Characters):")
    stats = df_with_lengths[["word_count", "char_length"]].describe(
        percentiles=[0.25, 0.5, 0.75, 0.95]
    )
    print(stats.round(2).to_string())

    per_class_words = (
        df_with_lengths.groupby("label_name")["word_count"]
        .agg(["count", "mean", "median", "min", "max"])
        .round(2)
    )
    print("\nWord Count by Class:")
    print(per_class_words.to_string())


def plot_class_distribution(
    train_df: pd.DataFrame, test_df: pd.DataFrame, label_names: list[str], out_path: Path
) -> None:
    """Save a grouped bar chart showing balanced class counts for train and test."""
    train_label = f"Train (n={len(train_df):,})"
    test_label = f"Test (n={len(test_df):,})"
    combined = pd.concat(
        [
            train_df.assign(split=train_label),
            test_df.assign(split=test_label),
        ],
        ignore_index=True,
    )
    counts = (
        combined.groupby(["label_name", "split"])
        .size()
        .reset_index(name="count")
    )

    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    sns.barplot(
        data=counts,
        x="label_name",
        y="count",
        hue="split",
        order=label_names,
        hue_order=[train_label, test_label],
        palette={train_label: "#2563eb", test_label: "#10b981"},
        ax=ax,
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=3, fontsize=10, fontweight="bold")

    ax.set_title("AG News Subset: Class Distribution (Train vs. Test)", fontsize=13, pad=28)
    ax.set_xlabel("News Category", fontsize=11)
    ax.set_ylabel("Number of Articles", fontsize=11)
    ax.set_ylim(0, counts["count"].max() * 1.15)
    ax.legend(
        title=None,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_text_length_distribution(
    train_df: pd.DataFrame, test_df: pd.DataFrame, label_names: list[str], out_path: Path
) -> None:
    """Save a two-panel chart of word count distribution and word counts by class."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    sns.histplot(
        data=train_df,
        x="word_count",
        stat="density",
        bins=35,
        kde=True,
        color="#2563eb",
        alpha=0.35,
        label="Train",
        ax=axes[0],
    )
    sns.histplot(
        data=test_df,
        x="word_count",
        stat="density",
        bins=35,
        kde=True,
        color="#10b981",
        alpha=0.30,
        label="Test",
        ax=axes[0],
    )
    train_median = train_df["word_count"].median()
    train_mean = train_df["word_count"].mean()
    axes[0].axvline(
        train_median,
        color="#1e3a8a",
        linestyle="--",
        linewidth=1.6,
        label=f"Train median ({train_median:.0f} words)",
    )
    axes[0].axvline(
        train_mean,
        color="#dc2626",
        linestyle=":",
        linewidth=1.6,
        label=f"Train mean ({train_mean:.1f} words)",
    )
    axes[0].set_title("Article Word Count Distribution (Train vs. Test)", fontsize=12)
    axes[0].set_xlabel("Word Count per Article", fontsize=10.5)
    axes[0].set_ylabel("Density", fontsize=10.5)
    axes[0].legend(frameon=True, fontsize=9)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    sns.boxplot(
        data=train_df,
        x="label_name",
        y="word_count",
        order=label_names,
        hue="label_name",
        palette="Set2",
        legend=False,
        showfliers=True,
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.4},
        ax=axes[1],
    )
    axes[1].set_title("Train Word Count by News Category", fontsize=12)
    axes[1].set_xlabel("News Category", fontsize=10.5)
    axes[1].set_ylabel("Word Count per Article", fontsize=10.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("AG News Subset: Text Length Analysis", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading / loading dataset '{DATASET_NAME}'...")
    dataset = load_dataset(DATASET_NAME)
    label_names: list[str] = dataset["train"].features["label"].names

    full_train_df = dataset["train"].to_pandas()
    full_test_df = dataset["test"].to_pandas()

    train_subset = sample_balanced_subset(full_train_df, TRAIN_ROWS, label_names, SEED)
    test_subset = sample_balanced_subset(full_test_df, TEST_ROWS, label_names, SEED)

    train_csv_path = DATA_DIR / "train.csv"
    test_csv_path = DATA_DIR / "test.csv"
    train_subset.to_csv(train_csv_path, index=False)
    test_subset.to_csv(test_csv_path, index=False)
    print(f"Saved {len(train_subset)} rows to {train_csv_path}")
    print(f"Saved {len(test_subset)} rows to {test_csv_path}")

    train_enriched = add_length_columns(train_subset)
    test_enriched = add_length_columns(test_subset)

    print_split_summary("Train", train_enriched)
    print_split_summary("Test", test_enriched)

    sns.set_theme(style="whitegrid")
    class_chart_path = OUTPUTS_DIR / "class_distribution.png"
    length_chart_path = OUTPUTS_DIR / "text_length_distribution.png"

    plot_class_distribution(train_enriched, test_enriched, label_names, class_chart_path)
    plot_text_length_distribution(train_enriched, test_enriched, label_names, length_chart_path)

    print(f"\nSaved charts:")
    print(f"  - {class_chart_path}")
    print(f"  - {length_chart_path}")


if __name__ == "__main__":
    main()
