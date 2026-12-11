# Verbatim

News topic classifier on AG News (**World**, **Sports**, **Business**, **Sci/Tech**) comparing TF-IDF + Logistic Regression against a fine-tuned BERT-Tiny model on CPU.

## Files
- `eda.py` - Data exploration
- `src/train_transformer.py` - BERT-Tiny training (`outputs/transformer_model/`)
- `src/evaluate.py` - Typo robustness, failure examples, and `outputs/robustness.png`
- `app.py` - Gradio web app (`http://127.0.0.1:7860`)

## Run
.\.venv\Scripts\python.exe src\evaluate.py
.\.venv\Scripts\python.exe app.py
