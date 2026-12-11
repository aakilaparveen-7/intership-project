import random
import gradio as gr
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABELS = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
MODEL_DIR = "outputs/transformer_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

def inject_typos(text: str, typo_rate: float = 0.08) -> str:
    if not text or typo_rate <= 0:
        return text
    chars = list(text)
    for i in range(len(chars)):
        if chars[i].isalpha() and random.random() < typo_rate:
            chars[i] = random.choice("abcdefghijklmnopqrstuvwxyz")
    return "".join(chars)

def predict_with_explanation(text: str, add_typos: bool = False, typo_rate: float = 0.08):
    if not text or not text.strip():
        return "Please enter a news headline or snippet.", {}, ""
    processed_text = inject_typos(text, typo_rate) if add_typos else text
    enc = tokenizer([processed_text], padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1).numpy()[0]

    pred_idx = int(np.argmax(probs))
    pred_label = LABELS[pred_idx]
    prob_dict = {LABELS[i]: float(probs[i]) for i in range(4)}

    tokens = tokenizer.tokenize(processed_text)[:40]
    base_p = float(probs[pred_idx])
    influences = []
    for idx, tok in enumerate(tokens):
        sub_tokens = tokens[:idx] + tokens[idx + 1:]
        sub_text = tokenizer.convert_tokens_to_string(sub_tokens)
        sub_enc = tokenizer([sub_text], padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            sub_p = float(torch.softmax(model(**sub_enc).logits, dim=-1).numpy()[0][pred_idx])
        influences.append((tok, round(base_p - sub_p, 3)))

    influences.sort(key=lambda x: x[1], reverse=True)
    top_str = ", ".join([f"{w} ({delta:+.3f})" for w, delta in influences[:5]])
    status = f"Analyzed text: {processed_text}\nTop token impacts on '{pred_label}': {top_str}"
    return f"{pred_label} ({probs[pred_idx]*100:.1f}%)", prob_dict, status

examples = [
    ["Apple unveils new AI chip as tech stocks rally before market open", False, 0.08],
    ["Bro that buzzer beater three at the end was unreal!!", True, 0.12],
    ["Central bank signals rate hold amid global inflation concerns", False, 0.08],
    ["Space telescope captures detailed infrared view of distant galaxy", False, 0.08],
]

demo = gr.Interface(
    fn=predict_with_explanation,
    inputs=[
        gr.Textbox(lines=3, label="News Headline / Snippet", placeholder="Type or paste a headline here..."),
        gr.Checkbox(label="Inject random typos (stress-test robustness)"),
        gr.Slider(minimum=0.02, maximum=0.25, step=0.02, value=0.08, label="Typo rate"),
    ],
    outputs=[
        gr.Textbox(label="Predicted Category"),
        gr.Label(num_top_classes=4, label="Class Probabilities"),
        gr.Textbox(lines=3, label="Processed Text & Token Influence"),
    ],
    examples=examples,
    title="Verbatim — News Topic Classifier & Stress Tester",
    description="Fine-tuned BERT-Tiny classifier on AG News with typo stress-testing and token-drop influence.",
)

if __name__ == "__main__":
    demo.launch()
