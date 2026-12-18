"""Agent 3: metrics, error analysis and duplicate-detection evaluation.   python evaluate.py
Writes everything the dashboard's Error analysis / Metrics tabs read into reports/."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from schemas.schema import DEPARTMENTS, URGENCY_LEVELS
from triage.classifier import TriageModel
from triage.duplicates import DuplicateIndex, Embedder
from triage.lang import detect_language

ROOT = Path(__file__).parent
REP = ROOT / "reports"
REP.mkdir(exist_ok=True)


def score(true, pred):
    return {"n": int(len(true)), "accuracy": round(accuracy_score(true, pred), 4),
            "macro_f1": round(f1_score(true, pred, average="macro"), 4)}


def failure_note(r):
    notes = []
    if r["split"] == "challenge":
        notes.append("unseen phrasing (hand-written challenge set)")
    if str(r["issue_id"]).startswith("amb"):
        notes.append("ambiguous by design: spans two departments")
    if r["language"] == "mixed":
        notes.append("code-mixed text: romanised words missing from training vocabulary")
    if r["dept_conf"] < 0.45:
        notes.append("low model confidence")
    if r["dept_pred"] != r["dept_true"]:
        notes.append(f"runner-up was {r['dept_alt']}")
    return "; ".join(notes) or "needs manual review"


def main():
    df = pd.read_csv(ROOT / "data" / "petitions.csv")
    ch = pd.read_csv(ROOT / "data" / "challenge_set.csv")
    train, test = df[df.split == "train"], df[df.split == "test"]
    main_model = TriageModel.load(ROOT / "models" / "triage.joblib")
    baseline = TriageModel(use_char=False).fit(train.text, train.department, train.urgency)
    models = {"Baseline: word TF-IDF + LR": baseline, "Main: word+char TF-IDF + LR": main_model}

    report = {"dataset": {"total": len(df), "train": len(train), "test": len(test), "challenge": len(ch),
                          "clusters": int(df.cluster_id.nunique())}, "models": {}}
    preds_main = {}
    for name, m in models.items():
        report["models"][name] = {}
        for split, d in (("test", test), ("challenge", ch)):
            p = m.predict(d.text)
            if m is main_model:
                preds_main[split] = p
            report["models"][name][split] = {"department": score(d.department.values, p.department.values),
                                             "urgency": score(d.urgency.values, p.urgency.values)}

    # ---- per-language accuracy (main model, test + challenge pooled) ----
    both = pd.concat([test.assign(split="test"), ch], ignore_index=True)
    pb = pd.concat([preds_main["test"], preds_main["challenge"]], ignore_index=True)
    both = both.assign(dept_pred=pb.department, urg_pred=pb.urgency, dept_conf=pb.dept_conf, dept_alt=pb.dept_alt)
    per_lang = both.groupby("language").apply(lambda g: pd.Series({
        "n": len(g), "dept_acc": round((g.department == g.dept_pred).mean(), 3),
        "urgency_acc": round((g.urgency == g.urg_pred).mean(), 3)}), include_groups=False).reset_index()
    per_lang.to_csv(REP / "per_language.csv", index=False)

    # ---- confusion matrices ----
    for col, pcol, labels, fn in (("department", "dept_pred", DEPARTMENTS, "confusion_department.csv"),
                                  ("urgency", "urg_pred", URGENCY_LEVELS, "confusion_urgency.csv")):
        cm = confusion_matrix(both[col], both[pcol], labels=labels)
        pd.DataFrame(cm, index=[f"true {l}" for l in labels], columns=[f"pred {l}" for l in labels]).to_csv(REP / fn)

    # ---- failure gallery ----
    f = both[(both.department != both.dept_pred) | (both.urgency != both.urg_pred)].copy()
    f = f.rename(columns={"department": "dept_true", "urgency": "urg_true"})
    f["note"] = f.apply(failure_note, axis=1)
    f[["petition_id", "split", "language", "text", "dept_true", "dept_pred", "dept_conf", "urg_true",
       "urg_pred", "note"]].round(3).to_csv(REP / "failures.csv", index=False)

    # ---- language detection ----
    all_txt = pd.concat([df[["text", "language"]], ch[["text", "language"]]])
    det = all_txt.text.map(detect_language)
    report["language_detection_accuracy"] = round(float((det == all_txt.language).mean()), 4)

    # ---- duplicate detection (pair level, all petitions) ----
    emb = Embedder("auto")
    idx = DuplicateIndex(emb).build(df.petition_id, df.text, df.area)
    S = idx.sim_matrix()
    i, j = np.triu_indices(len(df), 1)
    sims = S[i, j]
    truth = (df.cluster_id.values[i] == df.cluster_id.values[j])
    cross = (df.language.values[i] != df.language.values[j])
    best = None
    for t in np.arange(0.2, 0.99, 0.01):
        pred = sims >= t
        tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        if best is None or f1 >= best["f1"]:
            best = {"threshold": round(float(t), 2), "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}
    pred = sims >= best["threshold"]
    best.update({"backend": emb.backend, "true_pairs": int(truth.sum()),
                 "recall_same_language": round(float((pred & truth & ~cross).sum() / max((truth & ~cross).sum(), 1)), 3),
                 "recall_cross_language": round(float((pred & truth & cross).sum() / max((truth & cross).sum(), 1)), 3)})
    report["duplicates"] = best
    (ROOT / "models" / "dup_config.json").write_text(json.dumps(best, indent=2))
    miss = np.where(~pred & truth)[0][:60]
    pd.DataFrame({"id_a": df.petition_id.values[i[miss]], "id_b": df.petition_id.values[j[miss]],
                  "lang_a": df.language.values[i[miss]], "lang_b": df.language.values[j[miss]],
                  "similarity": sims[miss].round(3), "text_a": df.text.values[i[miss]],
                  "text_b": df.text.values[j[miss]]}).to_csv(REP / "duplicates_missed.csv", index=False)

    tp = REP / "transformer_metrics.json"
    if tp.exists():
        report["transformer"] = json.loads(tp.read_text())
    (REP / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\nPer-language:\n", per_lang.to_string(index=False))
    print(f"\n{len(f)} failures written to reports/failures.csv")


if __name__ == "__main__":
    main()
