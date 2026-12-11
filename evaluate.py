import os
import re
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

LABELS = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
MODEL_DIR = os.path.join("outputs", "transformer_model")
TEST_CSV = os.path.join("data", "test.csv")
OUT_CHART = os.path.join("outputs", "robustness.png")

def detect_columns(df):
    text_col = "text" if "text" in df.columns else df.columns[0]
    label_col = "label" if "label" in df.columns else df.columns[1]
    return text_col, label_col

def inject_typos(text, rate=0.08):
    chars = list(str(text))
    for i in range(len(chars)):
        if chars[i].isalpha() and random.random() < rate:
            chars[i] = random.choice("abcdefghijklmnopqrstuvwxyz")
    return "".join(chars)

def predict_texts(texts, tokenizer, model, batch_size=32, max_length=128):
    model.eval()
    preds = []
    probs_all = []
    for start in range(0, len(texts), batch_size):
        batch = [str(t) for t in texts[start:start + batch_size]]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        with torch.no_grad():
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).numpy()
            batch_preds = probs.argmax(axis=-1)
        preds.extend(batch_preds.tolist())
        probs_all.extend(probs.tolist())
    return np.array(preds), np.array(probs_all)

def top_words_for_text(text, tokenizer, model, pred_class, top_k=5):
    tokens = tokenizer.tokenize(str(text))[:60]
    if not tokens:
        return []
    base_prob = float(predict_texts([text], tokenizer, model)[1][0][pred_class])
    scores = []
    for idx, tok in enumerate(tokens):
        masked_tokens = tokens[:idx] + tokens[idx + 1:]
        masked_text = tokenizer.convert_tokens_to_string(masked_tokens)
        new_prob = float(predict_texts([masked_text], tokenizer, model)[1][0][pred_class])
        scores.append((tok, round(base_prob - new_prob, 3)))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]

def main():
    df_test = pd.read_csv(TEST_CSV)
    text_col, label_col = detect_columns(df_test)
    texts = df_test[text_col].astype(str).tolist()
    y_true = df_test[label_col].astype(int).tolist()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

    clean_preds, clean_probs = predict_texts(texts, tokenizer, model)
    clean_acc = accuracy_score(y_true, clean_preds)
    clean_f1 = f1_score(y_true, clean_preds, average="macro")

    noisy_texts = [inject_typos(t, rate=0.08) for t in texts]
    noisy_preds, _ = predict_texts(noisy_texts, tokenizer, model)
    noisy_acc = accuracy_score(y_true, noisy_preds)
    noisy_f1 = f1_score(y_true, noisy_preds, average="macro")

    print(f"Clean Test  -> Accuracy: {clean_acc:.4f}, Macro-F1: {clean_f1:.4f}")
    print(f"Typo Test   -> Accuracy: {noisy_acc:.4f}, Macro-F1: {noisy_f1:.4f}")
    print("\nClean Classification Report:")
    print(classification_report(y_true, clean_preds, target_names=[LABELS[i] for i in range(4)], digits=4))

    plt.figure(figsize=(6, 4))
    plt.bar(["Clean Test", "With Typos (8%)"], [clean_acc * 100, noisy_acc * 100])
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    plt.title("Model Robustness: Clean vs. Noisy Text")
    for idx, val in enumerate([clean_acc * 100, noisy_acc * 100]):
        plt.text(idx, val + 1.5, f"{val:.1f}%", ha="center")
    plt.tight_layout()
    plt.savefig(OUT_CHART, dpi=150)
    plt.close()
    print(f"Saved chart to {OUT_CHART}")

    ood_samples = [
        ("Apple just dropped a new AI chip and its stock jumped 6% before market open", "Business / Sci-Tech blend"),
        ("Bro that buzzer beater three at the end was unreal!!", "Casual / Slang Sports"),
        ("Central bank hints at rate cut while cloud startups struggle to raise funding", "Finance + Tech"),
        ("UN envoy meets foreign ministers in Geneva over border trade truce", "World / Business blend"),
        ("My phone updated overnight and now the battery drains crazy fast", "Casual Tech"),
        ("League fined the coach after his postgame rant about the refs", "Sports"),
        ("Shipping delays in the Red Sea are pushing retail prices higher", "World / Business"),
        ("Open-source coding models are getting scary good at debugging", "Slang Sci-Tech"),
        ("City council approved a new transit bond after heated debate", "Local / Policy"),
        ("Quarterback tweaked his ankle in practice, status still up in the air", "Sports slang"),
        ("Chipmaker supplier warns Q3 margins could shrink on weak PC demand", "Business / Sci-Tech"),
        ("Space telescope captured a wild new nebula photo today", "Sci-Tech")
    ]
    ood_texts = [s[0] for s in ood_samples]
    ood_preds, ood_probs = predict_texts(ood_texts, tokenizer, model)
    print("\nOut-of-Domain Predictions:")
    for (sent, note), p, pr in zip(ood_samples, ood_preds, ood_probs):
        print(f"  [{LABELS[p]} ({pr[p]*100:.1f}%)] ({note}) -> {sent}")

    errors = [i for i, (yt, yp) in enumerate(zip(y_true, clean_preds)) if yt != yp]
    print(f"\nSample Failure Cases ({min(5, len(errors))} of {len(errors)} errors):")
    for idx in errors[:5]:
        top_w = top_words_for_text(texts[idx], tokenizer, model, clean_preds[idx])
        print(f"\nRow {idx} | True: {LABELS[y_true[idx]]} | Pred: {LABELS[clean_preds[idx]]}")
        print(f"Text: {texts[idx][:180]}")
        print(f"Top influence tokens (drop in pred prob if removed): {top_w}")

if __name__ == "__main__":
    main()
