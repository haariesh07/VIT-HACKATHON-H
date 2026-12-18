"""Script-based language detection (EN / TA / HI / TE / code-mixed). No model download needed."""
import re

ROMAN_MARKERS = {  # romanised Tamil / Hindi function words that signal code-mixing
    "la", "illa", "irukku", "iruku", "pannunga", "panraanga", "romba", "aagi", "aaguthu", "aagala",
    "varudhu", "varala", "nala", "pakkathula", "pakkathula", "podunga", "venum", "ah", "um", "ku",
    "apram", "kitta", "poraanga", "vandi", "makkal", "thaanga", "mudiyala", "podraanga", "aayiduchu",
    "nadathunga", "pannala", "thirumba", "athigam", "oru", "kuppai", "kottitu", "aagiduchu",
    "irukkanum", "vaikkanum", "odudhu", "kedakku", "hai", "nahi", "nahin", "kya", "bahut", "mein",
    "raha", "rahi", "hain", "kripya", "karo",
}


def detect_language(text: str) -> str:
    counts = {"ta": 0, "hi": 0, "te": 0, "latin": 0}
    for ch in text:
        o = ord(ch)
        if 0x0B80 <= o <= 0x0BFF:
            counts["ta"] += 1
        elif 0x0900 <= o <= 0x097F:
            counts["hi"] += 1
        elif 0x0C00 <= o <= 0x0C7F:
            counts["te"] += 1
        elif ch.isascii() and ch.isalpha():
            counts["latin"] += 1
    letters = sum(counts.values())
    if letters == 0:
        return "en"
    native = max(("ta", "hi", "te"), key=counts.get)
    if counts[native] / letters >= 0.5:
        return native
    if counts[native] > 0 and counts["latin"] > 0:
        return "mixed"
    hits = sum(t in ROMAN_MARKERS for t in re.findall(r"[a-z]+", text.lower()))
    return "mixed" if hits >= 2 else "en"
