"""Agent 2 (optional): fine-tune an AI4Bharat encoder for department + urgency and compare to the baseline.

    pip install transformers torch datasets accelerate
    python -m triage.finetune_transformer --model ai4bharat/IndicBERTv2-MLM-only

Notes
- Use IndicBERTv2-MLM-only (or ai4bharat/indic-bert). IndicBERT-v3 is trained with a different (MNTP) objective;
  do not drop it into a standard BERT classification head without handling that.
- Needs internet access to Hugging Face. NOT run in the development sandbox, so treat as untested until you run it.
- Writes reports/transformer_metrics.json, which evaluate.py and the dashboard pick up automatically.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments)

from schemas.schema import DEPARTMENTS, URGENCY_LEVELS

ROOT = Path(__file__).resolve().parent.parent


class DS(torch.utils.data.Dataset):
    def __init__(self, enc, labels):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[i])
        return item


def run_task(task, labels, model_name, train, evals, epochs, lr):
    tok = AutoTokenizer.from_pretrained(model_name)
    l2i = {l: i for i, l in enumerate(labels)}
    enc = lambda d: tok(d.text.tolist(), truncation=True, padding=True, max_length=128)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(labels))
    args = TrainingArguments(output_dir=str(ROOT / "models" / f"tf_{task}"), num_train_epochs=epochs,
                             learning_rate=lr, per_device_train_batch_size=16, save_strategy="no",
                             logging_steps=20, report_to=[])
    Trainer(model=model, args=args, train_dataset=DS(enc(train), [l2i[x] for x in train[task]])).train()
    model.eval()
    out = {}
    for split, d in evals.items():
        e = enc(d)
        with torch.no_grad():
            logits = model(**{k: torch.tensor(v) for k, v in e.items()}).logits
        pred = logits.argmax(-1).numpy()
        true = np.array([l2i[x] for x in d[task]])
        out[split] = {"n": int(len(d)), "accuracy": round(accuracy_score(true, pred), 4),
                      "macro_f1": round(f1_score(true, pred, average="macro"), 4)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ai4bharat/IndicBERTv2-MLM-only")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-5)
    a = ap.parse_args()
    df = pd.read_csv(ROOT / "data" / "petitions.csv")
    ch = pd.read_csv(ROOT / "data" / "challenge_set.csv")
    train, evals = df[df.split == "train"], {"test": df[df.split == "test"], "challenge": ch}
    res = {"model": a.model,
           "department": run_task("department", DEPARTMENTS, a.model, train, evals, a.epochs, a.lr),
           "urgency": run_task("urgency", URGENCY_LEVELS, a.model, train, evals, a.epochs, a.lr)}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "transformer_metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
