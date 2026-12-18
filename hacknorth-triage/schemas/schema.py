"""Shared contract. Every module reads/writes data in exactly this shape."""

DEPARTMENTS = ["water", "roads", "electricity", "sanitation", "health", "police"]
URGENCY_LEVELS = ["low", "medium", "high"]
URGENCY_SCORE = {"low": 1, "medium": 2, "high": 3}
LANGUAGES = ["en", "ta", "hi", "te", "mixed"]
LANG_LABEL = {"en": "EN", "ta": "TA", "hi": "HI", "te": "TE", "mixed": "Mixed"}
STATUSES = ["Submitted", "Triaged", "Assigned", "In progress", "Resolved"]

# Required by the problem statement
CORE_COLUMNS = [
    "petition_id", "text", "language", "department", "urgency",
    "urgency_reason", "one_line_summary", "duplicate_of_id", "split",
]
# Needed for the heat map, role views and status tracker
EXTRA_COLUMNS = [
    "issue_id", "area", "lat", "lon", "created_at", "status", "assigned_to", "cluster_id",
]
ALL_COLUMNS = CORE_COLUMNS + EXTRA_COLUMNS

# Chennai areas used for the synthetic data and the maps (approximate centroids)
AREAS = {
    "Adyar": (13.0012, 80.2565), "T Nagar": (13.0418, 80.2341),
    "Velachery": (12.9815, 80.2180), "Tambaram": (12.9249, 80.1000),
    "Anna Nagar": (13.0850, 80.2101), "Guindy": (13.0067, 80.2206),
    "Perambur": (13.1186, 80.2330), "Mylapore": (13.0368, 80.2676),
    "Porur": (13.0358, 80.1567), "Chromepet": (12.9516, 80.1462),
    "Sholinganallur": (12.9010, 80.2279), "Kodambakkam": (13.0521, 80.2255),
}
CITY_CENTRE = (13.0827, 80.2707)
STREETS = ["Gandhi Road", "Main Road", "Bazaar Street", "Temple Street", "School Road", "Lake View Road"]


def validate(df):
    """Raise ValueError if a dataframe breaks the contract."""
    missing = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if not df["department"].isin(DEPARTMENTS).all():
        raise ValueError("Unknown department value")
    if not df["urgency"].isin(URGENCY_LEVELS).all():
        raise ValueError("Unknown urgency value")
    if not df["language"].isin(LANGUAGES).all():
        raise ValueError("Unknown language value")
    return True
