"""Agent 2: department + urgency classifiers, urgency reasons and one-line summaries.

Model: TF-IDF (word 1-2grams + char 2-5grams) -> Logistic Regression. Fast, runs on a laptop,
works across scripts. Reasons come from the model's own top-weighted words (explainable).
A fine-tuned IndicBERT comparison lives in triage/finetune_transformer.py.
"""
import re

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from schemas.schema import AREAS
from triage.lang import detect_language

# Keeps Indic combining marks inside tokens (the default \w+ pattern splits Tamil/Hindi/Telugu words)
TOKEN_PATTERN = r"[^\s.,;:!?\"'()।/\-]+"
OPENER_RE = re.compile(
    r"^(sir/madam|respected officer|complaint|sir|madam|ஐயா|வணக்கம்|महोदय|नमस्कार|అయ్యా|నమస్కారం)\s*[,:]\s*", re.I)
AREA_PATTERNS = {a: re.compile(r"\b" + re.escape(a).replace("\\ ", r"[\s.]*") + r"\b", re.I) for a in AREAS}
AREA_WORDS = {w.lower() for a in AREAS for w in a.split()}
REVIEW_THRESHOLD = 0.45          # below this department confidence -> "needs human review"


def detect_area(text: str):
    for name, pat in AREA_PATTERNS.items():
        if pat.search(text):
            return name
    return None


def one_line_summary(text: str, dept: str, area) -> str:
    core = OPENER_RE.sub("", text.strip())
    core = re.split(r"(?<=[.!?।])\s+", core)[0]
    if len(core) > 110:
        core = core[:107].rstrip() + "…"
    return f"{dept.title()} · {area or 'location not stated'} — {core}"


class TriageModel:
    def __init__(self, use_char: bool = True, C: float = 20.0):
        self.use_char, self.C = use_char, C

    # ----- features -----
    def _features(self, texts, fit=False):
        if fit:
            self.word = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), sublinear_tf=True)
            Xw = self.word.fit_transform(texts)
            self.n_word = Xw.shape[1]
            self.vocab = self.word.get_feature_names_out()
            if self.use_char:
                self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
                Xc = self.char.fit_transform(texts)
        else:
            Xw = self.word.transform(texts)
            if self.use_char:
                Xc = self.char.transform(texts)
        X = sp.hstack([Xw, Xc]).tocsr() if self.use_char else Xw
        return Xw, X

    def fit(self, texts, dept, urg):
        texts = list(texts)
        _, X = self._features(texts, fit=True)
        mk = lambda: LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced")
        self.dept_clf, self.urg_clf = mk().fit(X, list(dept)), mk().fit(X, list(urg))
        return self

    # ----- inference -----
    def _top_tokens(self, Xw_row, clf, label, k=3):
        coef = clf.coef_[list(clf.classes_).index(label)][: self.n_word]
        contrib = Xw_row.multiply(coef).tocoo()
        pairs = [(self.vocab[j], v) for j, v in zip(contrib.col, contrib.data) if v > 0]
        pairs = [(t, v) for t, v in pairs if t not in AREA_WORDS]
        return [t for t, _ in sorted(pairs, key=lambda p: -p[1])[:k]]

    def predict(self, texts) -> pd.DataFrame:
        texts = list(texts)
        Xw, X = self._features(texts)
        dp, up = self.dept_clf.predict_proba(X), self.urg_clf.predict_proba(X)
        rows = []
        for i, text in enumerate(texts):
            order = np.argsort(-dp[i])
            dept, alt = self.dept_clf.classes_[order[0]], self.dept_clf.classes_[order[1]]
            urg = self.urg_clf.classes_[int(np.argmax(up[i]))]
            tokens = self._top_tokens(Xw[i], self.urg_clf, urg)
            reason = (f"{urg.title()} urgency - signals: " + ", ".join(tokens)) if tokens \
                else f"{urg.title()} urgency - no strong signal words"
            area = detect_area(text)
            dept_conf = float(dp[i][order[0]])
            rows.append({
                "language": detect_language(text), "department": dept, "dept_conf": dept_conf,
                "dept_alt": alt, "dept_margin": float(dp[i][order[0]] - dp[i][order[1]]),
                "urgency": urg, "urg_conf": float(up[i].max()), "urgency_reason": reason,
                "signal_tokens": tokens, "detected_area": area,
                "one_line_summary": one_line_summary(text, dept, area),
                "confidence": min(dept_conf, float(up[i].max())),
                "needs_review": dept_conf < REVIEW_THRESHOLD,
            })
        return pd.DataFrame(rows)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
