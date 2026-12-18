"""Agent 1: seeded synthetic grievance generator (zero personal data).
Run:  python -m data.generate_data
"""
import argparse
import datetime as dt
import random
import zlib
from pathlib import Path

import pandas as pd

from data.issue_bank import ISSUE_BY_ID, ISSUES, OPENERS, POLITE_SUFFIX, URGENT_SUFFIX
from schemas.schema import ALL_COLUMNS, AREAS, LANGUAGES, STATUSES, STREETS, validate

OUT = Path(__file__).parent
LANG_WEIGHTS = [0.42, 0.16, 0.12, 0.12, 0.18]          # en, ta, hi, te, mixed
# (department, area) pairs that get extra complaints so the heat map has real hotspots
HOT = {("water", "Velachery"): 6, ("sanitation", "Adyar"): 5, ("roads", "Tambaram"): 5,
       ("electricity", "Porur"): 4, ("health", "Perambur"): 4, ("police", "T Nagar"): 4}

# Hand-written, never used in training templates: measures generalisation honestly.
CHALLENGE = [
    ("Water from the tap has been brownish for a week and my kids have stomach pain.", "en", "water", "high"),
    ("The canal behind our colony is full of plastic and stinks, please clean it.", "en", "sanitation", "medium"),
    ("A tree fell on the main road in Guindy blocking buses and the road is closed.", "en", "roads", "high"),
    ("Government hospital in Tambaram is asking patients to buy medicines outside.", "en", "health", "medium"),
    ("Someone is selling banned gutka near the school gate in Perambur and nobody acts.", "en", "police", "medium"),
    ("Electricity meter reading has been wrong for 3 months and our bill doubled.", "en", "electricity", "low"),
    ("The footpath in Mylapore is broken and elderly people keep slipping.", "en", "roads", "medium"),
    ("Nobody answers the 108 ambulance number and my father has chest pain.", "en", "health", "high"),
    ("எங்கள் தெருவில் மழைநீர் தேங்கி சாக்கடை கலந்து நிற்கிறது.", "ta", "sanitation", "medium"),
    ("நேற்று இரவு முதல் எங்கள் பகுதியில் மின்சாரம் இல்லை, முதியவர்கள் சிரமப்படுகிறார்கள்.", "ta", "electricity", "medium"),
    ("हमारे मोहल्ले में नल से पानी बहुत कम आ रहा है, सुबह सिर्फ दस मिनट।", "hi", "water", "medium"),
    ("बाइक सवार लोग रात में महिलाओं के गले से चेन खींचकर भाग जाते हैं।", "hi", "police", "high"),
    ("మా వీధిలో రోడ్డు మధ్యలో పెద్ద గొయ్యి ఉంది, బైక్‌లు పడిపోతున్నాయి.", "te", "roads", "high"),
    ("ప్రభుత్వ ఆసుపత్రిలో రాత్రి సమయంలో నర్సులు ఉండటం లేదు.", "te", "health", "medium"),
    ("Anna Nagar la oru transformer burst aagiduchu, whole street la current illa.", "mixed", "electricity", "high"),
    ("Guindy bus stop kitta kuppai kottitu poraanga, smell thaanga mudiyala.", "mixed", "sanitation", "medium"),
    ("Sholinganallur la night la romba loud ah DJ music podraanga, thoonga mudiyala.", "mixed", "police", "low"),
]


def make_row(rng, issue, lang, area, variant, created):
    key = "en2" if (lang == "en" and variant) else lang
    tpl = issue.texts.get(key)
    if tpl is None:                                   # language not available for this issue
        lang, tpl = "en", issue.texts["en2" if variant else "en"]
    n = rng.randint(1, 7) if issue.uses_n else None
    street = STREETS[zlib.crc32(f"{issue.id}|{area}".encode()) % len(STREETS)]
    body = tpl.format(area=area, street=street, n=n)
    urgency = issue.urgency(n)
    parts = [rng.choice(OPENERS[lang]) + body]
    if urgency == "high" and rng.random() < 0.3:
        parts.append(rng.choice(URGENT_SUFFIX[lang]))
    elif rng.random() < 0.35:
        parts.append(rng.choice(POLITE_SUFFIX[lang]))
    cue = issue.cue.format(n=n)
    return {
        "text": " ".join(parts).strip(), "language": lang, "department": issue.dept,
        "urgency": urgency, "urgency_reason": f"{urgency.title()}: {cue}",
        "one_line_summary": f"{issue.dept.title()} · {area} — {cue}",
        "issue_id": issue.id, "area": area, "lat": AREAS[area][0], "lon": AREAS[area][1],
        "created_at": created,
    }


def generate(seed=42, n_base=240, n_dup=40, ref=None):
    rng = random.Random(seed)
    ref = ref or dt.datetime.now().replace(minute=0, second=0, microsecond=0)
    areas = list(AREAS)
    rows = []
    ago = lambda: ref - dt.timedelta(days=rng.randint(0, 30), hours=rng.randint(0, 23))

    weights = [0.6 if i.ambiguous else 1.0 for i in ISSUES]
    for _ in range(n_base):
        issue = rng.choices(ISSUES, weights)[0]
        area = rng.choices(areas, [1 + (1.5 if (issue.dept, a) in HOT else 0) for a in areas])[0]
        rows.append(make_row(rng, issue, rng.choices(LANGUAGES, LANG_WEIGHTS)[0], area, 0, ago()))

    for (dept, area), k in HOT.items():               # hotspot injections: big repeat clusters
        issue = rng.choice([i for i in ISSUES if i.dept == dept and not i.ambiguous and i.urgency(5) != "low"])
        for _ in range(k):
            rows.append(make_row(rng, issue, rng.choices(LANGUAGES, LANG_WEIGHTS)[0], area, 0, ago()))

    for src in rng.sample(list(rows), n_dup):         # intentional duplicate pairs (some cross-language)
        lang = src["language"] if rng.random() < 0.7 else rng.choice(LANGUAGES)
        created = min(ref, src["created_at"] + dt.timedelta(days=rng.randint(1, 8)))
        rows.append(make_row(rng, ISSUE_BY_ID[src["issue_id"]], lang, src["area"], 1, created))

    df = pd.DataFrame(rows).sort_values("created_at").reset_index(drop=True)
    df["petition_id"] = [f"P{i + 1:04d}" for i in range(len(df))]
    key = df["issue_id"] + "|" + df["area"]           # same issue + same area = same real-world problem
    df["cluster_id"] = key.map({k: f"CL{i + 1:03d}" for i, k in enumerate(key.drop_duplicates())})
    first = df.groupby("cluster_id")["petition_id"].transform("first")
    df["duplicate_of_id"] = first.where(df["petition_id"] != first, "")

    clusters = sorted(df["cluster_id"].unique())      # split by cluster so duplicates never leak into test
    rng.shuffle(clusters)
    test, count = set(), 0
    for c in clusters:
        if count >= 0.25 * len(df):
            break
        test.add(c)
        count += int((df["cluster_id"] == c).sum())
    df["split"] = df["cluster_id"].map(lambda c: "test" if c in test else "train")

    df["status"] = [rng.choices(STATUSES, [.12, .20, .20, .28, .20])[0] for _ in range(len(df))]
    df["assigned_to"] = [
        f"{d.title()} Dept - Team {rng.choice('ABC')}" if s not in ("Submitted", "Triaged") else ""
        for d, s in zip(df["department"], df["status"])]
    df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%Y-%m-%d %H:%M")
    return df[ALL_COLUMNS]


def challenge_frame():
    rows = []
    for i, (text, lang, dept, urg) in enumerate(CHALLENGE, 1):
        rows.append({c: "" for c in ALL_COLUMNS} | {
            "petition_id": f"CH{i:02d}", "text": text, "language": lang, "department": dept,
            "urgency": urg, "split": "challenge", "issue_id": "challenge"})
    return pd.DataFrame(rows)[ALL_COLUMNS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    df = generate(seed=a.seed)
    validate(df)
    df.to_csv(OUT / "petitions.csv", index=False)
    ch = challenge_frame()
    validate(ch)
    ch.to_csv(OUT / "challenge_set.csv", index=False)
    print(f"{len(df)} petitions -> {OUT/'petitions.csv'}")
    print(df["split"].value_counts().to_dict(), "| clusters:", df["cluster_id"].nunique())
    print(df["department"].value_counts().to_dict())
    print(df["urgency"].value_counts().to_dict(), df["language"].value_counts().to_dict())
    print(f"challenge set: {len(ch)} hand-written petitions")
