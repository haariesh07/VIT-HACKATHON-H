"""Persistent storage for petitions registered through the app (SQLite, standard library only).

The seed data in data/petitions.csv stays read-only; every petition submitted through the Clerk or Citizen
form is written to the `petitions` table below, so it survives reruns, new browser sessions and restarts.

Location: data/hacknorth.db by default, or the path in the HACKNORTH_DB environment variable.
No credentials are needed (SQLite is a local file). The file holds personal details (name, mobile number),
so it is git-ignored and created with owner-only permissions.
"""
import json
import logging
import os
import re
import sqlite3
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "hacknorth.db"
DUPLICATE_WINDOW = timedelta(hours=24)       # same mobile + same description inside this window = same petition
BASE_STATUS = "Triaged"

SCHEMA = """
CREATE TABLE IF NOT EXISTS petitions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    petition_id      TEXT UNIQUE,                         -- N0001, N0002 ... (derived from id, never reused)
    submission_token TEXT NOT NULL UNIQUE,                -- idempotency key: one form render = one petition
    full_name        TEXT NOT NULL,
    mobile           TEXT NOT NULL
        CHECK (length(mobile) = 10 AND mobile GLOB '[6-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]'),
    locality         TEXT NOT NULL,
    description      TEXT NOT NULL,
    area             TEXT,
    lat              REAL,
    lon              REAL,
    created_at       TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'Triaged',
    assigned_to      TEXT NOT NULL DEFAULT '',
    language         TEXT,
    department       TEXT,
    dept_conf        REAL,
    urgency          TEXT,
    urgency_reason   TEXT,
    signal_tokens    TEXT,                                 -- JSON list
    one_line_summary TEXT,
    confidence       REAL,
    needs_review     INTEGER NOT NULL DEFAULT 0,
    cluster_id       TEXT
);
CREATE INDEX IF NOT EXISTS idx_petitions_mobile ON petitions (mobile, created_at);
"""


class PetitionStoreError(Exception):
    """Raised with a user-presentable message when a petition could not be read or saved."""


def db_path() -> Path:
    return Path(os.environ.get("HACKNORTH_DB") or DEFAULT_DB)


def _connect() -> sqlite3.Connection:
    path = db_path()
    new_file = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=15, isolation_level=None)   # explicit BEGIN/COMMIT below
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=15000")
    conn.executescript(SCHEMA)                                       # IF NOT EXISTS: never touches existing rows
    if new_file:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return conn


# ----------------------------------------------------------------------------- validation
_NAME_EXTRA = set(" .'-")


def clean_mobile(raw: str):
    """Return the 10-digit Indian mobile number (as text) or None. Accepts +91 / 91 / 0 prefixes, spaces, dashes."""
    s = re.sub(r"[\s\-().]", "", (raw or "").strip())
    if s.startswith("+91"):
        s = s[3:]
    elif len(s) == 12 and s.startswith("91"):
        s = s[2:]
    elif len(s) == 11 and s.startswith("0"):
        s = s[1:]
    return s if re.fullmatch(r"[6-9]\d{9}", s) else None


def _name_ok(name: str) -> bool:
    # letters and combining marks of any script (Tamil, Hindi, Telugu...) plus space . ' -
    return any(unicodedata.category(c)[0] == "L" for c in name) and all(
        unicodedata.category(c)[0] in "LM" or c in _NAME_EXTRA for c in name)


def validate_petition(full_name, mobile, locality, description):
    """Return (errors, cleaned). `errors` maps field -> message; `cleaned` is only meaningful when errors is empty."""
    errors, name = {}, " ".join((full_name or "").split())
    loc, desc = " ".join((locality or "").split()), (description or "").strip()
    if not name:
        errors["full_name"] = "Full Name is required."
    elif len(name) < 2 or not _name_ok(name):
        errors["full_name"] = "Enter a valid Full Name (letters, spaces, . ' - only)."
    elif len(name) > 100:
        errors["full_name"] = "Full Name is too long (100 characters maximum)."
    num = clean_mobile(mobile)
    if not (mobile or "").strip():
        errors["mobile"] = "Mobile Number is required."
    elif num is None:
        errors["mobile"] = "Enter a valid 10-digit Indian mobile number (starts with 6, 7, 8 or 9)."
    if not loc:
        errors["locality"] = "Locality is required."
    elif len(loc) < 2 or len(loc) > 100:
        errors["locality"] = "Locality must be between 2 and 100 characters."
    if not desc:
        errors["description"] = "Description of the Problem is required."
    elif len(desc) < 10:
        errors["description"] = "Please describe the problem in a little more detail (at least 10 characters)."
    elif len(desc) > 3000:
        errors["description"] = "Description is too long (3000 characters maximum)."
    return errors, {"full_name": name, "mobile": num, "locality": loc, "description": desc}


# ----------------------------------------------------------------------------- reads
def count() -> int:
    """Number of petitions actually stored in the database."""
    try:
        conn = _connect()
        try:
            return conn.execute("SELECT COUNT(*) FROM petitions").fetchone()[0]
        finally:
            conn.close()
    except (sqlite3.Error, OSError) as e:
        log.exception("petition count failed")
        raise PetitionStoreError("The petition database could not be read.") from e


LIVE_COLUMNS = ["petition_id", "text", "area", "lat", "lon", "created_at", "status", "assigned_to", "split",
                "language", "department", "dept_conf", "urgency", "urgency_reason", "signal_tokens",
                "one_line_summary", "confidence", "needs_review", "cluster_id"]


def load_live() -> pd.DataFrame:
    """Stored petitions in the shape app.current_df() expects. Name and mobile number are NOT included."""
    try:
        conn = _connect()
        try:
            rows = conn.execute(
                "SELECT petition_id, description AS text, area, lat, lon, created_at, status, assigned_to, "
                "language, department, dept_conf, urgency, urgency_reason, signal_tokens, one_line_summary, "
                "confidence, needs_review, cluster_id FROM petitions ORDER BY id").fetchall()
        finally:
            conn.close()
    except (sqlite3.Error, OSError) as e:
        log.exception("loading petitions failed")
        raise PetitionStoreError("The petition database could not be read.") from e
    df = pd.DataFrame([dict(r) for r in rows], columns=[c for c in LIVE_COLUMNS if c != "split"])
    df["split"] = "live"
    df["created_at"] = pd.to_datetime(df["created_at"])
    df["signal_tokens"] = df["signal_tokens"].map(lambda s: json.loads(s) if s else [])
    df["needs_review"] = df["needs_review"].astype(bool)
    return df[LIVE_COLUMNS]


# ----------------------------------------------------------------------------- write
def add_petition(token: str, person: dict, triage: dict):
    """Insert one petition in a single transaction. Returns (petition_id, cluster_id, created).

    `created` is False (and nothing is inserted) when this form render was already saved (same token, e.g. a
    double click) or when the same mobile number already filed the same description in the last 24 hours.
    `triage["cluster_id"]` may be None, meaning "start a new cluster". Raises PetitionStoreError on any failure."""
    now = datetime.now()
    try:
        conn = _connect()
    except (sqlite3.Error, OSError) as e:
        log.exception("could not open petition database")
        raise PetitionStoreError("The petition database could not be opened, so nothing was saved.") from e
    try:
        conn.execute("BEGIN IMMEDIATE")                       # take the write lock: serialises concurrent sessions
        try:
            row = conn.execute("SELECT petition_id, cluster_id FROM petitions WHERE submission_token = ?",
                               (token,)).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT petition_id, cluster_id FROM petitions WHERE mobile = ? AND description = ? "
                    "AND created_at >= ?", (person["mobile"], person["description"],
                                            (now - DUPLICATE_WINDOW).isoformat(sep=" ", timespec="seconds"))
                ).fetchone()
            if row is not None:
                conn.execute("ROLLBACK")
                return row["petition_id"], row["cluster_id"], False
            cur = conn.execute(
                "INSERT INTO petitions (submission_token, full_name, mobile, locality, description, area, lat, lon, "
                "created_at, status, assigned_to, language, department, dept_conf, urgency, urgency_reason, "
                "signal_tokens, one_line_summary, confidence, needs_review) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (token, person["full_name"], person["mobile"], person["locality"], person["description"],
                 triage["area"], triage["lat"], triage["lon"], now.isoformat(sep=" ", timespec="seconds"),
                 BASE_STATUS, "", triage["language"], triage["department"], triage["dept_conf"], triage["urgency"],
                 triage["urgency_reason"], json.dumps(list(triage["signal_tokens"])), triage["one_line_summary"],
                 triage["confidence"], int(bool(triage["needs_review"]))))
            rid = cur.lastrowid
            pid = f"N{rid:04d}"
            cluster = triage.get("cluster_id") or f"K{900 + rid:03d}"
            conn.execute("UPDATE petitions SET petition_id = ?, cluster_id = ? WHERE id = ?", (pid, cluster, rid))
            conn.execute("COMMIT")
            return pid, cluster, True
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    except sqlite3.Error as e:
        log.exception("petition insert failed")
        raise PetitionStoreError("The petition could not be saved because of a database problem. "
                                 "Nothing was recorded; please try again.") from e
    finally:
        conn.close()
