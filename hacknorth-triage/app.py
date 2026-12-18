"""Agent 4: Clerk Desk - Streamlit demo.   streamlit run app.py
Three role views over the same data: Clerk, Department supervisor, Citizen."""
import json
import re
import sys
import uuid
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.express as px
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from schemas.schema import AREAS, CITY_CENTRE, DEPARTMENTS, LANG_LABEL, STATUSES, URGENCY_LEVELS, URGENCY_SCORE  # noqa: E402
from triage import hotspots as hs  # noqa: E402
from triage import petition_store as store  # noqa: E402
from triage.classifier import TriageModel, detect_area  # noqa: E402
from triage.duplicates import DuplicateIndex, Embedder  # noqa: E402

st.set_page_config(page_title="Clerk Desk - Petition Triage", page_icon="📬", layout="wide")
TODAY = pd.Timestamp.now()
URG_ICON = {"high": "🔴 high", "medium": "🟠 medium", "low": "🟢 low"}
WINDOWS = {"All time": None, "Last 7 days": 7, "Last 14 days": 14, "Last 30 days": 30}
# Satellite basemap for the heat map: Esri World Imagery raster tiles (underneath the deck.gl layers).
SAT_ATTRIBUTION = "Imagery: Esri, Maxar, Earthstar Geographics, and the GIS User Community"
_SATELLITE_STYLE = {
    "version": 8,
    "sources": {"esri-world-imagery": {
        "type": "raster", "tileSize": 256, "maxzoom": 19, "attribution": SAT_ATTRIBUTION,
        "tiles": ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"]}},
    "layers": [{"id": "satellite", "type": "raster", "source": "esri-world-imagery"}],
}
# Streamlit's pydeck frontend only accepts a string for map_style, so the style is passed as a data: URL.
SATELLITE_STYLE = "data:application/json;charset=utf-8," + quote(json.dumps(_SATELLITE_STYLE, separators=(",", ":")))


# ----------------------------------------------------------------------------- data / models
@st.cache_resource(show_spinner="Loading models and building the duplicate index...")
def load_system():
    path = ROOT / "models" / "triage.joblib"
    data_path = ROOT / "data" / "petitions.csv"
    if not data_path.exists():
        return None
    raw = pd.read_csv(data_path, parse_dates=["created_at"])
    try:                                   # a model pickled by another scikit-learn version may not load
        model = TriageModel.load(path)
        pred = model.predict(raw.text)
    except Exception:                      # -> retrain locally with the installed version (takes seconds)
        train = raw[raw.split == "train"]
        model = TriageModel(use_char=True).fit(train.text, train.department, train.urgency)
        path.parent.mkdir(exist_ok=True)
        model.save(path)
        pred = model.predict(raw.text)
    cfg_path = ROOT / "models" / "dup_config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    emb = Embedder("auto")
    thr = cfg.get("threshold") if cfg.get("backend") == emb.backend else None
    idx = DuplicateIndex(emb, thr).build(raw.petition_id, raw.text, raw.area)
    labels = idx.clusters()
    view = raw[["petition_id", "text", "area", "lat", "lon", "created_at", "status", "assigned_to", "split"]].copy()
    for c in ("language", "department", "dept_conf", "urgency", "urgency_reason", "signal_tokens",
              "one_line_summary", "confidence", "needs_review"):
        view[c] = pred[c].values
    view["true_department"], view["true_urgency"] = raw.department.values, raw.urgency.values
    view["cluster_id"] = [f"K{l + 1:03d}" for l in labels]
    return {"model": model, "idx": idx, "view": view, "backend": emb.backend}


SYSTEM = load_system()
if SYSTEM is None:
    st.error("No trained model found. Run:  python -m data.generate_data")
    st.stop()

ss = st.session_state
ss.setdefault("overrides", {})
ss.setdefault("override_log", [])
if "idx" not in ss:
    ss.idx = SYSTEM["idx"].clone()


def live_df():
    """Petitions registered through the app, read from the database (never from session memory)."""
    try:
        ss.db_error = None
        return store.load_live()
    except store.PetitionStoreError as e:
        ss.db_error = str(e)
        return pd.DataFrame(columns=store.LIVE_COLUMNS)


def sync_index():
    """Add petitions stored by earlier runs / other sessions to this session's duplicate index."""
    known = set(ss.idx.ids)
    for r in live_df().itertuples():
        if r.petition_id not in known:
            ss.idx.add(r.petition_id, r.text, r.area)


def total_petitions():
    """Seeded petitions + petitions stored in the database (a real count, not a hardcoded number)."""
    try:
        return len(SYSTEM["view"]) + store.count()
    except store.PetitionStoreError:
        return len(SYSTEM["view"])


def current_df():
    df = SYSTEM["view"]
    live = live_df()
    if len(live):
        df = pd.concat([df, live], ignore_index=True)
    df = df.copy()
    for pid, o in ss.overrides.items():
        m = df.petition_id == pid
        for k, v in o.items():
            df.loc[m, k] = v
    df = df.sort_values("created_at").reset_index(drop=True)
    df["is_repeat"] = df.duplicated("cluster_id")
    df["urg_score"] = df["urgency"].map(URGENCY_SCORE)
    df["is_open"] = df["status"] != "Resolved"
    df["cluster_size"] = df.groupby("cluster_id")["petition_id"].transform("count")
    return df


def register_petition(person, area_choice, token):
    """Triage a new petition, link it to an existing cluster if it is a repeat, and save it to the database.

    `person` is the validated form data (full_name, mobile, locality, description). Raises
    store.PetitionStoreError if the petition could not be saved; nothing is added in that case."""
    text = person["description"]
    sync_index()
    df = current_df()
    pred = SYSTEM["model"].predict([text]).iloc[0]
    area = (detect_area(text) or detect_area(person["locality"])) if area_choice == "Auto-detect" else area_choice
    area = area or "Unspecified"
    matches = ss.idx.query(text, k=5, area=area)
    cmap = dict(zip(df.petition_id, df.cluster_id))
    is_dup = bool(matches) and matches[0][1] >= ss.idx.threshold and matches[0][0] in cmap
    lat, lon = AREAS.get(area, CITY_CENTRE)
    pid, cluster, created = store.add_petition(token, person, {
        "area": area, "lat": lat, "lon": lon, "language": pred.language, "department": pred.department,
        "dept_conf": float(pred.dept_conf), "urgency": pred.urgency, "urgency_reason": pred.urgency_reason,
        "signal_tokens": pred.signal_tokens, "one_line_summary": pred.one_line_summary,
        "confidence": float(pred.confidence), "needs_review": pred.needs_review,
        "cluster_id": cmap[matches[0][0]] if is_dup else None})
    if not created:                          # the same petition was already saved: nothing new was added
        return {"pid": pid, "already": True}
    ss.idx.add(pid, text, area)
    return {"pid": pid, "already": False, "pred": pred, "area": area, "cluster": cluster, "is_dup": is_dup,
            "matches": [(i, s) for i, s in matches if s >= max(ss.idx.threshold * 0.7, 0.05)]}


def petition_form(prefix, submit_label, on_saved, text_key="", default_text=""):
    """Registration form shared by the Clerk and Citizen views: all four fields are mandatory, the petition is
    saved to the database first, and the success message is only shown on the rerun that follows a real save."""
    nonce = ss.setdefault(f"{prefix}_nonce", 0)
    if f"{prefix}_token" not in ss:
        ss[f"{prefix}_token"] = uuid.uuid4().hex     # one token per rendered form: repeated clicks cannot add twice
    flash = ss.pop(f"{prefix}_flash", None)
    if flash:
        if flash["already"]:
            st.info(f"This petition is already registered as **{flash['pid']}**. No new petition was created.")
        else:
            on_saved(flash)
    st.caption(f"Petitions registered so far: **{total_petitions()}**")
    with st.form(f"{prefix}_form_{nonce}"):
        name = st.text_input("Full Name", placeholder="e.g. Meenakshi Sundaram", max_chars=100,
                             key=f"{prefix}_name_{nonce}")
        mobile = st.text_input("Mobile Number", placeholder="10-digit mobile number, e.g. 9876543210",
                               max_chars=16, key=f"{prefix}_mobile_{nonce}")
        locality = st.text_input("Locality", placeholder="Your area, village, town or locality",
                                 max_chars=100, key=f"{prefix}_locality_{nonce}")
        area = st.selectbox("Where is the problem?" if prefix == "cz" else "Area",
                            ["Auto-detect"] + list(AREAS), key=f"{prefix}_area_{nonce}")
        text = st.text_area("Description of the Problem", value=default_text, height=120, max_chars=3000,
                            placeholder="Describe the problem in detail, in any language: what is wrong, "
                                        "where, and since when.", key=f"{prefix}_text_{nonce}{text_key}")
        submitted = st.form_submit_button(submit_label, type="primary", key=f"{prefix}_go")
    if not submitted:
        return
    errors, person = store.validate_petition(name, mobile, locality, text)
    if errors:
        for msg in errors.values():
            st.error(msg)
        return
    try:
        res = register_petition(person, area, ss[f"{prefix}_token"])
    except store.PetitionStoreError as e:
        st.error(str(e))
        return
    ss[f"{prefix}_flash"] = res
    ss[f"{prefix}_nonce"] += 1                    # fresh (empty) widgets and a fresh token for the next petition
    del ss[f"{prefix}_token"]
    st.rerun()


def highlight(text, tokens):
    for t in sorted(tokens, key=len, reverse=True):
        text = re.sub(re.escape(t), lambda m: f":orange[**{m.group(0)}**]", text, flags=re.I)
    return text


def apply_override(pid, **changes):
    ss.overrides.setdefault(pid, {}).update(changes)
    ss.override_log.append({"time": pd.Timestamp.now().strftime("%H:%M:%S"), "petition_id": pid, **changes})


# ----------------------------------------------------------------------------- hotspot component
def render_hotspots(df, prefix, scope_dept=None, public=False, default_metric="Petitions"):
    st.subheader("Complaint hotspots")
    c1, c2, c3, c4 = st.columns([2, 1.3, 1.5, 1])
    metric_label = c1.selectbox("Heat by", list(hs.METRICS), index=list(hs.METRICS).index(default_metric),
                                key=f"{prefix}_metric")
    view = c2.radio("View", ["Grid", "Map"], horizontal=True, key=f"{prefix}_view")
    window = c3.selectbox("Time window", list(WINDOWS), key=f"{prefix}_win")
    open_only = c4.checkbox("Open only", key=f"{prefix}_open")
    f1, f2 = st.columns(2)
    if scope_dept:
        depts = [scope_dept]
    else:
        depts = f1.multiselect("Departments", DEPARTMENTS, default=DEPARTMENTS, key=f"{prefix}_depts")
    urgs = URGENCY_LEVELS if public else f2.multiselect("Urgency", URGENCY_LEVELS, default=URGENCY_LEVELS,
                                                        key=f"{prefix}_urg")
    f = df[df.department.isin(depts) & df.urgency.isin(urgs)]
    if WINDOWS[window]:
        f = f[f.created_at >= TODAY - pd.Timedelta(days=WINDOWS[window])]
    if open_only:
        f = f[f.is_open]
    metric = hs.METRICS[metric_label]

    if view == "Grid":
        mat = hs.grid(f, metric, TODAY, departments=depts)
        fmt = ".1f" if metric == "urgency" else ".0f"
        fig = px.imshow(mat, text_auto=fmt, aspect="auto", color_continuous_scale="YlOrRd",
                        labels={"color": metric_label, "x": "Area", "y": "Department"})
        fig.update_layout(height=max(160, 70 * len(depts) + 120), margin=dict(l=0, r=0, t=10, b=0))
        fig.update_xaxes(side="top")
        st.plotly_chart(fig, width="stretch", key=f"{prefix}_grid")
    else:
        pts = f.assign(w=hs.point_weights(f, metric, TODAY))
        pts = pts[pts.w > 0]
        rng = np.random.default_rng(0)
        pts = pts.assign(lat=pts.lat + rng.normal(0, 0.004, len(pts)), lon=pts.lon + rng.normal(0, 0.004, len(pts)))
        labels = pd.DataFrame([{"area": a, "lat": lat, "lon": lon} for a, (lat, lon) in AREAS.items()])
        layers = [
            pdk.Layer("HeatmapLayer", data=pts[["lat", "lon", "w"]], get_position="[lon, lat]", get_weight="w",
                      radiusPixels=70, aggregation="SUM"),
            # labels were dark grey for the light basemap; white with a dark outline stays readable on satellite imagery
            pdk.Layer("TextLayer", data=labels, get_position="[lon, lat]", get_text="area", get_size=13,
                      get_color=[255, 255, 255, 255], outline_width=3, outline_color=[0, 0, 0, 230],
                      font_settings={"sdf": True}),
        ]
        st.pydeck_chart(pdk.Deck(layers=layers, map_style=SATELLITE_STYLE, initial_view_state=pdk.ViewState(
            latitude=CITY_CENTRE[0] - 0.03, longitude=CITY_CENTRE[1] - 0.08, zoom=9.6)), key=f"{prefix}_map")
        st.caption(SAT_ATTRIBUTION)
    if public:
        st.caption("Counts only - petition text is never shown on the public view.")
        return

    st.markdown("**Repeat-complaint clusters**")
    d1, d2, d3, d4 = st.columns([1.4, 1.4, 2, 1])
    sd = d1.selectbox("Drill into department", ["All"] + depts, key=f"{prefix}_sd")
    sa = d2.selectbox("Drill into area", ["All"] + list(AREAS), key=f"{prefix}_sa")
    sort_label = d3.selectbox("Sort clusters by", list(hs.SORTS), key=f"{prefix}_sort")
    rev = d4.checkbox("Reverse", key=f"{prefix}_rev")
    g = f if sd == "All" else f[f.department == sd]
    g = g if sa == "All" else g[g.area == sa]
    table = hs.cluster_table(g, TODAY)
    if table.empty:
        st.info("No clusters match these filters.")
        return
    table = hs.sort_clusters(table, sort_label, rev)
    show = table.assign(urgency=table.urgency.map(URG_ICON), min_conf=table.min_conf.round(2),
                        last_seen=table.last_seen.dt.strftime("%d %b %H:%M"))
    st.dataframe(show[["cluster_id", "department", "area", "size", "repeat_count", "urgency", "growth_7d",
                       "oldest_open_days", "last_seen", "min_conf", "languages", "summary"]],
                 hide_index=True, width="stretch",
                 column_config={"size": "petitions", "repeat_count": "repeats", "growth_7d": "new (7d)",
                                "oldest_open_days": "oldest open (d)", "min_conf": "min conf"})


# ----------------------------------------------------------------------------- clerk
def clerk_inbox(df):
    c = st.columns(5)
    urg = c[0].multiselect("Urgency", URGENCY_LEVELS, default=URGENCY_LEVELS, key="ib_urg")
    dep = c[1].multiselect("Department", DEPARTMENTS, default=DEPARTMENTS, key="ib_dep")
    lang = c[2].multiselect("Language", list(LANG_LABEL), default=list(LANG_LABEL), format_func=LANG_LABEL.get, key="ib_lang")
    flt = c[3].selectbox("Show", ["All", "Repeat complaints only", "Needs human review", "Open only"], key="ib_flt")
    sort = c[4].selectbox("Sort by", ["Urgency (high first)", "Newest", "Largest cluster", "Lowest confidence"], key="ib_sort")
    f = df[df.urgency.isin(urg) & df.department.isin(dep) & df.language.isin(lang)]
    if flt == "Repeat complaints only":
        f = f[f.is_repeat]
    elif flt == "Needs human review":
        f = f[f.needs_review]
    elif flt == "Open only":
        f = f[f.is_open]
    sorters = {"Urgency (high first)": (["urg_score", "created_at"], [False, False]),
               "Newest": (["created_at"], [False]), "Largest cluster": (["cluster_size", "urg_score"], [False, False]),
               "Lowest confidence": (["confidence"], [True])}
    cols, asc = sorters[sort]
    f = f.sort_values(cols, ascending=asc).reset_index(drop=True)
    st.caption(f"{len(f)} petitions · {int(f.needs_review.sum())} flagged for human review")
    tbl = pd.DataFrame({
        "ID": f.petition_id, "Urgency": f.urgency.map(URG_ICON), "Dept": f.department,
        "Lang": f.language.map(LANG_LABEL), "Area": f.area, "Status": f.status,
        "Repeat": f.cluster_size.map(lambda n: f"x{n}" if n > 1 else ""),
        "Conf": f.confidence.round(2), "Summary": f.one_line_summary})
    ev = st.dataframe(tbl, hide_index=True, width="stretch", height=300, on_select="rerun",
                      selection_mode="single-row", key="inbox_table")
    if f.empty:
        return
    rows = ev.selection.rows
    r = f.iloc[rows[0] if rows else 0]
    st.divider()
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"#### {r.petition_id} · {LANG_LABEL[r.language]} · {r.area}")
        st.markdown(highlight(r.text, list(r.signal_tokens) if isinstance(r.signal_tokens, (list, np.ndarray)) else []))
        st.caption("Highlighted words drove the urgency call.")
        a, b, c3 = st.columns(3)
        a.metric("Department", r.department.title(), f"conf {r.dept_conf:.2f}", delta_color="off")
        b.metric("Urgency", r.urgency.title())
        c3.metric("Status", r.status)
        st.write(f"**Reason:** {r.urgency_reason}")
        st.write(f"**Summary:** {r.one_line_summary}")
        if r.needs_review:
            st.warning("Low confidence: needs human review.")
        o1, o2, o3 = st.columns([2, 2, 1])
        nd = o1.selectbox("Department", DEPARTMENTS, index=DEPARTMENTS.index(r.department), key=f"od_{r.petition_id}")
        nu = o2.selectbox("Urgency", URGENCY_LEVELS, index=URGENCY_LEVELS.index(r.urgency), key=f"ou_{r.petition_id}")
        o3.write("")
        if o3.button("Apply override", key=f"ob_{r.petition_id}"):
            apply_override(r.petition_id, department=nd, urgency=nu, needs_review=False)
            st.rerun()
    with right:
        st.markdown("#### Related petitions")
        by_id = df.set_index("petition_id")
        rel = [(i, s) for i, s in ss.idx.query(r.text, k=5, exclude_id=r.petition_id, area=r.area) if s > 0.15]
        if not rel:
            st.write("No similar earlier petitions.")
        for pid, s in rel:
            m = by_id.loc[pid]
            tag = "🔁 likely repeat" if s >= ss.idx.threshold else "similar"
            st.markdown(f"**{pid}** · {tag} · {s:.0%}  \n{m.one_line_summary}")
    if ss.override_log:
        with st.expander(f"Override log ({len(ss.override_log)})"):
            st.dataframe(pd.DataFrame(ss.override_log), hide_index=True, width="stretch")


def show_triage_result(res, clerk=True):
    p = res["pred"]
    st.success(f"Registered as **{res['pid']}** ({LANG_LABEL[p.language]}, area: {res['area']})")
    a, b, c = st.columns(3)
    a.metric("Department", p.department.title(), f"conf {p.dept_conf:.2f}", delta_color="off")
    b.metric("Urgency", p.urgency.title())
    c.metric("Cluster", res["cluster"])
    st.write(f"**Reason:** {p.urgency_reason}")
    st.write(f"**Summary:** {p.one_line_summary}")
    if res["is_dup"]:
        st.info("🔁 Repeat complaint: linked to an existing issue.")
    for pid, s in res["matches"][:3]:
        st.write(f"- similar to **{pid}** ({s:.0%})")


def clerk_live():
    st.write("Paste a petition in English, Tamil, Hindi, Telugu or code-mixed text (e.g. Tanglish).")
    examples = {
        "(pick an example)": "",
        "Tamil - water": "Velachery பகுதியில் 5 நாட்களாக குடிநீர் வரவில்லை, குழந்தைகள் சிரமப்படுகிறார்கள்.",
        "Tanglish - electricity": "Porur la transformer la sparking aagi periya sound varudhu, urgent ah paarunga.",
        "Hindi - police": "T Nagar में रात को चेन स्नैचिंग की घटनाएं हो रही हैं, कृपया तुरंत कार्रवाई करें।",
        "English - roads": "A deep pothole near Tambaram bus stand has caused two accidents this week.",
    }
    pick = st.selectbox("Quick examples", list(examples), key="lv_ex")
    petition_form("lv", "Triage petition", show_triage_result, text_key=f"_{pick}", default_text=examples[pick])


def render_reports():
    rep = ROOT / "reports"
    if not (rep / "metrics.json").exists():
        st.info("Run `python evaluate.py` to generate the error-analysis reports.")
        return None
    return json.loads((rep / "metrics.json").read_text()), rep


def clerk_errors():
    got = render_reports()
    if not got:
        return
    _, rep = got
    st.subheader("Where the model fails")
    a, b = st.columns(2)
    cm = pd.read_csv(rep / "confusion_department.csv", index_col=0)
    a.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title="Department confusion (test + challenge)"),
                   width="stretch", key="cm_dep")
    cu = pd.read_csv(rep / "confusion_urgency.csv", index_col=0)
    b.plotly_chart(px.imshow(cu, text_auto=True, color_continuous_scale="Blues", title="Urgency confusion"),
                   width="stretch", key="cm_urg")
    st.markdown("**Accuracy by language** (test + challenge pooled)")
    st.dataframe(pd.read_csv(rep / "per_language.csv"), hide_index=True, width="stretch")
    fails = pd.read_csv(rep / "failures.csv")
    st.markdown(f"**Failure gallery** - {len(fails)} misclassified petitions")
    c1, c2 = st.columns(2)
    lang = c1.multiselect("Language", sorted(fails.language.unique()), default=sorted(fails.language.unique()), key="fl_lang")
    split = c2.multiselect("Split", sorted(fails.split.unique()), default=sorted(fails.split.unique()), key="fl_split")
    for _, r in fails[fails.language.isin(lang) & fails.split.isin(split)].head(12).iterrows():
        with st.expander(f"{r.petition_id} · {LANG_LABEL[r.language]} · true {r.dept_true}/{r.urg_true} → "
                         f"predicted {r.dept_pred}/{r.urg_pred}"):
            st.write(r.text)
            st.caption(f"Why it likely failed: {r.note} (department confidence {r.dept_conf:.2f})")
    miss = rep / "duplicates_missed.csv"
    if miss.exists():
        with st.expander("Duplicate pairs the detector missed"):
            st.dataframe(pd.read_csv(miss), hide_index=True, width="stretch")


def clerk_metrics():
    got = render_reports()
    if not got:
        return
    m, _ = got
    d = m["dataset"]
    st.write(f"Dataset: **{d['total']}** synthetic petitions ({d['train']} train / {d['test']} held-out test, split by "
             f"cluster so repeats never leak) + **{d['challenge']}** hand-written challenge petitions · {d['clusters']} real-world issues.")
    rows = []
    for name, sp in m["models"].items():
        for split, v in sp.items():
            rows.append({"Model": name, "Split": split, "Dept acc": v["department"]["accuracy"],
                         "Dept macro-F1": v["department"]["macro_f1"], "Urgency acc": v["urgency"]["accuracy"],
                         "Urgency macro-F1": v["urgency"]["macro_f1"], "n": v["department"]["n"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if "transformer" in m:
        st.write("Fine-tuned transformer", m["transformer"]["model"])
        st.json({k: m["transformer"][k] for k in ("department", "urgency")})
    dup = m["duplicates"]
    st.markdown(f"**Duplicate detection** (backend: `{dup['backend']}`, threshold {dup['threshold']})")
    c = st.columns(5)
    for col, (k, lab) in zip(c, [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
                                 ("recall_same_language", "Recall, same language"),
                                 ("recall_cross_language", "Recall, cross-language")]):
        col.metric(lab, f"{dup[k]:.2f}")
    if dup["backend"] == "tfidf":
        st.warning("Running the offline TF-IDF fallback, which cannot match across languages. "
                   "Install `sentence-transformers` and re-run `python evaluate.py` to use multilingual-e5.")
    st.caption(f"Language detection accuracy: {m['language_detection_accuracy']:.1%}")


def clerk_view(df):
    t = st.tabs(["Inbox", "Live triage", "Hotspots", "Error analysis", "Metrics"])
    with t[0]:
        clerk_inbox(df)
    with t[1]:
        clerk_live()
    with t[2]:
        render_hotspots(df, "ck")
    with t[3]:
        clerk_errors()
    with t[4]:
        clerk_metrics()


# ----------------------------------------------------------------------------- supervisor
def supervisor_view(df):
    dept = st.sidebar.selectbox("Your department", DEPARTMENTS, format_func=str.title)
    d = df[df.department == dept]
    open_d = d[d.is_open]
    overdue = open_d[(TODAY - open_d.created_at).dt.days > 7]
    k = st.columns(4)
    k[0].metric("Open petitions", len(open_d))
    k[1].metric("Overdue (> 7 days)", len(overdue))
    k[2].metric("High urgency open", int((open_d.urgency == "high").sum()))
    k[3].metric("Resolved", int((~d.is_open).sum()))
    t = st.tabs(["Escalations", "Queue", "Hotspots"])
    with t[0]:
        ct = hs.cluster_table(open_d, TODAY)
        if ct.empty:
            st.info("Nothing open.")
        else:
            esc = ct[(ct.repeat_count >= 3) | (ct.max_urgency == 3)]
            esc = hs.sort_clusters(esc, "Most repeat complaints") if len(esc) else esc
            st.write("Clusters with 3+ repeat complaints or a high-urgency case still open:")
            if esc.empty:
                st.success("No escalations.")
            else:
                st.dataframe(esc.assign(urgency=esc.urgency.map(URG_ICON))[
                    ["cluster_id", "area", "size", "repeat_count", "urgency", "oldest_open_days", "summary"]],
                    hide_index=True, width="stretch")
    with t[1]:
        st.write("Change a status directly in the table. Changes appear in the citizen tracker.")
        q = open_d.sort_values(["urg_score", "created_at"], ascending=[False, True])[
            ["petition_id", "urgency", "area", "one_line_summary", "status"]].reset_index(drop=True)
        edited = st.data_editor(
            q, hide_index=True, width="stretch", key=f"queue_{dept}",
            disabled=["petition_id", "urgency", "area", "one_line_summary"],
            column_config={"status": st.column_config.SelectboxColumn("status", options=STATUSES, required=True)})
        changed = edited[edited.status != q.status]
        if len(changed):
            for _, r in changed.iterrows():
                apply_override(r.petition_id, status=r.status,
                               assigned_to=f"{dept.title()} Dept - Team A" if r.status in ("Assigned", "In progress") else "")
            st.rerun()
        st.markdown("**Wrongly routed?** Reassign it to another department:")
        c = st.columns([2, 2, 1])
        pid = c[0].selectbox("Petition", q.petition_id, key="rs_pid") if len(q) else None
        to = c[1].selectbox("Move to", [x for x in DEPARTMENTS if x != dept], key="rs_to")
        c[2].write("")
        if pid and c[2].button("Reassign", key="rs_btn"):
            apply_override(pid, department=to)
            st.rerun()
    with t[2]:
        render_hotspots(df, "sv", scope_dept=dept, default_metric="Oldest open (days)")


# ----------------------------------------------------------------------------- citizen
def citizen_view(df):
    t = st.tabs(["Submit a petition", "Track my petition", "Issues in my area"])
    with t[0]:
        st.write("Describe the problem in any language. Your petition is routed automatically.")

        def saved(res):
            ss.last_pid = res["pid"]
            st.success(f"Thank you. Your petition ID is **{res['pid']}**. It has been sent to the "
                       f"**{res['pred'].department.title()}** department.")
            if res["is_dup"]:
                st.info("Others have reported this too. Your complaint has been linked to the existing issue.")

        petition_form("cz", "Submit", saved)
    with t[1]:
        pid = st.text_input("Petition ID", value=ss.get("last_pid", ""), key="cz_pid").strip().upper()
        if pid:
            row = df[df.petition_id == pid]
            if row.empty:
                st.warning("No petition found with that ID.")
            else:
                r = row.iloc[0]
                cur = STATUSES.index(r.status)
                st.write(f"**{r.petition_id}** · {r.department.title()} department · {r.area}")
                st.progress((cur + 1) / len(STATUSES), text=f"Status: {r.status}")
                st.write("  →  ".join(f"**{s}**" if i == cur else (f"✅ {s}" if i < cur else s)
                                      for i, s in enumerate(STATUSES)))
                st.markdown("**Message preview (SMS / WhatsApp)**")
                st.code(f"Petition {r.petition_id}: now '{r.status}' with the {r.department.title()} Dept. "
                        f"Reply HELP for support.", language=None)
    with t[2]:
        render_hotspots(df, "cz", public=True)


# ----------------------------------------------------------------------------- main
st.sidebar.title("📬 Clerk Desk")
role = st.sidebar.radio("Viewing as", ["Clerk", "Supervisor", "Citizen"], key="role")
st.sidebar.caption(f"Duplicate backend: `{SYSTEM['backend']}`")
st.sidebar.metric("Total petitions", total_petitions())
sync_index()
data = current_df()
if ss.get("db_error"):
    st.sidebar.error(f"{ss.db_error} Only the seeded petitions are shown.")
st.title(f"{role} view")
{"Clerk": clerk_view, "Supervisor": supervisor_view, "Citizen": citizen_view}[role](data)
