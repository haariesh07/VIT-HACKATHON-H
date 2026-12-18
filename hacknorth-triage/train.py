"""Train the main classifier on the train split and save it.   python train.py"""
from pathlib import Path

import pandas as pd

from triage.classifier import TriageModel

ROOT = Path(__file__).parent
df = pd.read_csv(ROOT / "data" / "petitions.csv")
train, test = df[df.split == "train"], df[df.split == "test"]
model = TriageModel(use_char=True).fit(train.text, train.department, train.urgency)
(ROOT / "models").mkdir(exist_ok=True)
model.save(ROOT / "models" / "triage.joblib")
pred = model.predict(test.text)
print(f"trained on {len(train)} petitions | test dept acc {(pred.department.values == test.department.values).mean():.3f}"
      f" | test urgency acc {(pred.urgency.values == test.urgency.values).mean():.3f}")
