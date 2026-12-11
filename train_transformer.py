"""Controlled transformer experiments on AG News (CPU) and model comparison."""

import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

if hasattr(os, "add_dll_directory"):
    scripts_dir = os.path.join(sys.prefix, "Scripts")
    if os.path.isdir(scripts_dir):
        os.add_dll_directory(scripts_dir)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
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
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

MODEL_NAME = "google/bert_uncased_L-2_H-128_A-2"
BATCH_SIZE = 16
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODEL_OUT_DIR = OUTPUTS_DIR / "transformer_model"
CM_OUT_PATH = OUTPUTS_DIR / "transformer_cm.png"


@dataclass
class RunResult:
    """Metrics and artifacts from a single training/evaluation run."""

    name: str
    accuracy: float
    macro_f1: float
    y_true: np.ndarray
    y_pred: np.ndarray
    elapsed_secs: float
    model: AutoModelForSequenceClassification | None = None
    tokenizer: AutoTokenizer | None = None


def set_all_seeds(seed: int) -> None:
    """Set random seeds for reproducible sampling and PyTorch CPU training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_balanced_subset(
    df: pd.DataFrame, total_rows: int, num_classes: int, seed: int
) -> pd.DataFrame:
    """Sample an equal number of rows per class and shuffle deterministically."""
    if total_rows == len(df):
        return df.copy().reset_index(drop=True)
    if total_rows % num_classes != 0:
        raise ValueError(
            f"total_rows ({total_rows}) must be divisible by num_classes ({num_classes})."
        )
    per_class = total_rows // num_classes
    parts = [
        df[df["label"] == label_id].sample(n=per_class, random_state=seed + label_id)
        for label_id in range(num_classes)
    ]
    return (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )


class TokenizedTextDataset(Dataset):
    """Lightweight PyTorch Dataset holding pre-tokenized inputs and labels."""

    def __init__(self, encodings: dict[str, list[list[int]]], labels: list[int]) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, list[int] | int]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def evaluate_model(
    model: AutoModelForSequenceClassification,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return (y_true, y_pred)."""
    model.eval()
    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            inputs = {k: v.to(device) for k, v in batch.items()}
            logits = model(**inputs).logits
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.numpy())

    return np.concatenate(all_labels), np.concatenate(all_preds)


def run_tfidf_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> RunResult:
    """Evaluate the TF-IDF + Logistic Regression baseline on full train/test."""
    t0 = time.perf_counter()
    pipe = Pipeline(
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
            ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )
    pipe.fit(train_df["text"], train_df["label"])
    y_pred = pipe.predict(test_df["text"])
    y_true = test_df["label"].to_numpy()
    return RunResult(
        name="TF-IDF Baseline",
        accuracy=accuracy_score(y_true, y_pred),
        macro_f1=f1_score(y_true, y_pred, average="macro"),
        y_true=y_true,
        y_pred=y_pred,
        elapsed_secs=time.perf_counter() - t0,
    )


def run_bert_tiny_experiment(
    name: str,
    train_full: pd.DataFrame,
    test_full: pd.DataFrame,
    label_names: list[str],
    train_rows: int,
    test_rows: int,
    max_length: int,
    epochs: int,
    seed: int,
) -> RunResult:
    """Fine-tune BERT-Tiny for a specific (train_rows, max_length, epochs) setting."""
    t0 = time.perf_counter()
    set_all_seeds(seed)

    id2label = dict(enumerate(label_names))
    label2id = {label: idx for idx, label in id2label.items()}

    train_df = sample_balanced_subset(train_full, train_rows, len(label_names), seed)
    test_df = sample_balanced_subset(test_full, test_rows, len(label_names), seed)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
    )

    train_enc = tokenizer(
        train_df["text"].tolist(), truncation=True, max_length=max_length
    )
    test_enc = tokenizer(
        test_df["text"].tolist(), truncation=True, max_length=max_length
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TokenizedTextDataset(train_enc, train_df["label"].tolist()),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        generator=train_gen,
    )
    test_loader = DataLoader(
        TokenizedTextDataset(test_enc, test_df["label"].tolist()),
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        collate_fn=collator,
    )

    device = torch.device("cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    print(
        f"\n--- {name}: train={len(train_df)}, test={len(test_df)}, "
        f"max_length={max_length}, epochs={epochs}, seed={seed} ---"
    )
    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            inputs = {k: v.to(device) for k, v in batch.items()}
            loss = model(**inputs).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()

        y_true_ep, y_pred_ep = evaluate_model(model, test_loader, device)
        ep_acc = accuracy_score(y_true_ep, y_pred_ep)
        ep_f1 = f1_score(y_true_ep, y_pred_ep, average="macro")
        print(
            f"Epoch {epoch}/{epochs} | train_loss: {running_loss / len(train_loader):.4f} | "
            f"test_acc: {ep_acc:.4f} | test_macro_f1: {ep_f1:.4f} | "
            f"time: {time.perf_counter() - ep_start:.1f}s"
        )

    y_true, y_pred = evaluate_model(model, test_loader, device)
    return RunResult(
        name=name,
        accuracy=accuracy_score(y_true, y_pred),
        macro_f1=f1_score(y_true, y_pred, average="macro"),
        y_true=y_true,
        y_pred=y_pred,
        elapsed_secs=time.perf_counter() - t0,
        model=model,
        tokenizer=tokenizer,
    )


def plot_confusion_matrix(
    cm: np.ndarray,
    label_names: list[str],
    title_label: str,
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
    annot = np.array(
        [
            [f"{cm[i, j]}\n({row_pcts[i, j]:.1f}%)" for j in range(cm.shape[1])]
            for i in range(cm.shape[0])
        ]
    )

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
        f"Transformer Confusion Matrix ({title_label})\n"
        f"Accuracy: {accuracy:.2%} | Macro-F1: {macro_f1:.4f}",
        fontsize=12.5,
        pad=14,
    )
    ax.set_xlabel("Predicted Category", fontsize=11)
    ax.set_ylabel("True Category", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_full = pd.read_csv(DATA_DIR / "train.csv")
    test_full = pd.read_csv(DATA_DIR / "test.csv")
    label_names = (
        train_full[["label", "label_name"]]
        .drop_duplicates()
        .sort_values("label")["label_name"]
        .tolist()
    )

    tfidf_res = run_tfidf_baseline(train_full, test_full)
    small_res = run_bert_tiny_experiment(
        name="BERT-Tiny (1.2k, len 64)",
        train_full=train_full,
        test_full=test_full,
        label_names=label_names,
        train_rows=1200,
        test_rows=400,
        max_length=64,
        epochs=2,
        seed=SEED,
    )
    full_res = run_bert_tiny_experiment(
        name="BERT-Tiny (4k, len 128)",
        train_full=train_full,
        test_full=test_full,
        label_names=label_names,
        train_rows=4000,
        test_rows=1000,
        max_length=128,
        epochs=3,
        seed=SEED,
    )

    best_transformer = (
        full_res if full_res.macro_f1 >= small_res.macro_f1 else small_res
    )
    assert best_transformer.model is not None and best_transformer.tokenizer is not None
    best_transformer.model.save_pretrained(MODEL_OUT_DIR)
    best_transformer.tokenizer.save_pretrained(MODEL_OUT_DIR)

    cm = confusion_matrix(
        best_transformer.y_true,
        best_transformer.y_pred,
        labels=list(range(len(label_names))),
    )
    plot_confusion_matrix(
        cm,
        label_names,
        best_transformer.name,
        best_transformer.accuracy,
        best_transformer.macro_f1,
        CM_OUT_PATH,
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        best_transformer.y_true,
        best_transformer.y_pred,
        labels=list(range(len(label_names))),
        zero_division=0,
    )
    print("\n" + "=" * 68)
    print(f"Best Transformer Model: {best_transformer.name}")
    print("=" * 68)
    metrics_df = pd.DataFrame(
        {
            "Category": label_names,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "Support": support,
        }
    )
    print(metrics_df.round(4).to_string(index=False))
    print("\nFull Classification Report:")
    print(
        classification_report(
            best_transformer.y_true,
            best_transformer.y_pred,
            target_names=label_names,
            digits=4,
        )
    )

    comparison_df = pd.DataFrame(
        [
            {
                "Model": res.name,
                "Accuracy": f"{res.accuracy:.4f} ({res.accuracy * 100:.2f}%)",
                "Macro-F1": f"{res.macro_f1:.4f}",
                "Runtime (s)": f"{res.elapsed_secs:.1f}",
            }
            for res in (tfidf_res, small_res, full_res)
        ]
    )
    print("=" * 68)
    print("Model Comparison Table")
    print("=" * 68)
    print(comparison_df.to_string(index=False))
    print(f"\nSaved better transformer model ({best_transformer.name}) to: {MODEL_OUT_DIR}")
    print(f"Saved confusion matrix to: {CM_OUT_PATH}")


if __name__ == "__main__":
    main()
