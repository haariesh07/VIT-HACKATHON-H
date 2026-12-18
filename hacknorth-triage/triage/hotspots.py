"""Heat-map metrics, cluster table and sort options shared by the Clerk, Supervisor and Citizen views."""
import numpy as np
import pandas as pd

from schemas.schema import AREAS, DEPARTMENTS, URGENCY_LEVELS

METRICS = {"Petitions": "count", "Repeat complaints": "repeat",
           "Avg urgency (1-3)": "urgency", "Oldest open (days)": "age"}

# label -> (column, ascending)
SORTS = {
    "Most repeat complaints": ("repeat_count", False),
    "Highest urgency": ("max_urgency", False),
    "Most recent activity": ("last_seen", False),
    "Oldest unresolved": ("oldest_open_days", False),
    "Fastest growing (last 7 days)": ("growth_7d", False),
    "Lowest model confidence": ("min_conf", True),
}


def _age_days(df, today):
    return (today - df["created_at"]).dt.total_seconds() / 86400


def grid(df, metric, today, departments=DEPARTMENTS):
    """department x area matrix of the chosen heat metric."""
    cols = list(AREAS)
    zero = pd.DataFrame(0.0, index=departments, columns=cols)
    if df.empty:
        return zero
    d = df.assign(age=_age_days(df, today))
    if metric == "count":
        val = d.groupby(["department", "area"]).size()
    elif metric == "repeat":
        d = d[d["is_repeat"]]
        val = d.groupby(["department", "area"]).size()
    elif metric == "urgency":
        val = d.groupby(["department", "area"])["urg_score"].mean()
    else:
        d = d[d["is_open"]]
        val = d.groupby(["department", "area"])["age"].max()
    if val.empty:
        return zero
    return val.unstack(fill_value=0).reindex(index=departments, columns=cols, fill_value=0).astype(float)


def point_weights(df, metric, today):
    """Per-petition weight for the geographic heat layer."""
    if metric == "count":
        return pd.Series(1.0, index=df.index)
    if metric == "repeat":
        return df["is_repeat"].astype(float)
    if metric == "urgency":
        return df["urg_score"].astype(float)
    return _age_days(df, today).where(df["is_open"], 0.0).clip(lower=0) / 5.0


def cluster_table(df, today):
    if df.empty:
        return pd.DataFrame()
    d = df.assign(
        age=_age_days(df, today),
        recent=lambda x: x["age"] <= 7,
        open_age=lambda x: x["age"].where(x["is_open"]),
    )
    g = d.groupby("cluster_id")
    out = g.agg(
        department=("department", lambda s: s.mode().iat[0]), area=("area", "first"),
        size=("petition_id", "count"), max_urgency=("urg_score", "max"), avg_urgency=("urg_score", "mean"),
        first_seen=("created_at", "min"), last_seen=("created_at", "max"),
        open_count=("is_open", "sum"), growth_7d=("recent", "sum"),
        oldest_open_days=("open_age", "max"), min_conf=("confidence", "min"),
        languages=("language", lambda s: ",".join(sorted(set(s)))),
        summary=("one_line_summary", "first"),
    ).reset_index()
    out["repeat_count"] = out["size"] - 1
    out["oldest_open_days"] = out["oldest_open_days"].fillna(0).round(1)
    out["urgency"] = out["max_urgency"].map(lambda v: URGENCY_LEVELS[int(v) - 1])
    return out


def sort_clusters(table, label, reverse=False):
    col, asc = SORTS[label]
    asc = (not asc) if reverse else asc
    return table.sort_values([col, "size"], ascending=[asc, False]).reset_index(drop=True)
