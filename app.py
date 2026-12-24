import os
import httpx
import streamlit as st

st.set_page_config(page_title="SafeSignal AI", page_icon="🚦", layout="centered")
base = os.getenv("API_URL", "http://127.0.0.1:8765")


def call(path, body=None, **params):
    try:
        response = httpx.request("GET" if body is None else "POST", base + path,
                                 params=params, json=body, timeout=35)
        if response.is_success:
            return response.json()
        st.error(response.json()["detail"])
    except httpx.HTTPError:
        st.error("API unavailable. Check the server and reload history before retrying.")
    st.stop()


def navigate(key=None):
    st.session_state.current = key
    st.rerun()


config = call("/health")
key = st.session_state.get("current")
with st.sidebar:
    st.header("SafeSignal AI")
    st.caption("TRAFFIC OPERATIONS")
    actor = st.text_input("Operator ID", placeholder="Enter your initials").strip()
    if st.button("New report", icon=":material/add:", width="stretch"):
        st.session_state.report = ""
        navigate()
    if st.button("Incident history", icon=":material/history:", width="stretch"):
        navigate("history")
    st.divider()
    st.write("Model", config["model"])
    st.write("Playbook", config["version"])

st.caption("INCIDENT DESK   /   OPERATOR REVIEW")
st.warning("Simulation only · Research data · " +
           ("Approved playbook" if config["approved_book"] else "Unapproved demo playbook") +
           " · No dispatch or sharing")

if key == "history":
    st.title("Incident history")
    q = st.text_input("Search report or location")
    cols = st.columns([2, 2, 2, 1])
    filters = {}
    for col, (field, options) in zip(cols, dict(status=["Pending", "Approved", "Rejected"],
            category=config["categories"], severity=config["levels"]).items()):
        choice = col.selectbox(field.title(), ["All"] + options)
        if choice != "All":
            filters[field] = choice
    page = cols[3].number_input("Page", 1, step=1)
    rows = call("/incidents", q=q, offset=(page - 1)*50, **filters)
    if not rows:
        st.info("No reports on this page.")
    for row in rows:
        with st.container(border=True):
            left, right = st.columns([5, 1])
            left.write(f"#{row['id']}  ·  {row['category']}  /  {row['severity']}  ·  {row['status']}")
            left.text(row["report"][:160])
            left.caption(row["created"] + " UTC")
            if right.button("Open", key=str(row["id"])):
                navigate(row["id"])
    st.stop()

if not actor:
    st.info("Enter an operator ID in the sidebar to create or review a report.")
if not key:
    st.title("New incident")
    st.write("Enter the report as received. Keep uncertain details in the original wording.")
    if st.button("Use sample report"):
        st.session_state.report = "Two-car collision on the eastbound highway; one lane blocked; possible injury."
    report = st.text_area("Incident report", key="report", height=175, max_chars=5000,
                          placeholder="What happened, where, and what impact was reported?")
    st.caption("Analysis saves a pending record. Use fictional reports only.")
    if st.button("Analyze report", type="primary", disabled=not actor or len(report.strip()) < 5):
        item = call("/incidents/predict", dict(actor=actor, report=report))
        st.session_state.current = item["id"]
        call(f"/incidents/{item['id']}/checklist", dict(actor=actor))
        st.rerun()
    st.stop()

path = f"/incidents/{key}"
item = call(path)
p, d = item["prediction"], item["draft"]
st.title(f"Incident #{key}")
st.caption(item["created"] + " UTC  /  " + item["status"] + "  /  " + p["model"])
with st.container(border=True):
    st.text(item["report"])
    if p["model"].startswith("traffic-"):
        st.caption("Severity estimates traffic disruption in US crash reports. Injury risk requires separate review.")
    for col, field in zip(st.columns(2), ("category", "severity")):
        col.metric("Suggested " + field, p[field])
        col.caption(f"Model confidence {p[field + '_score']:.1%} · uncalibrated")
    if p["model"].startswith("traffic-impact-"):
        st.caption("Severity uses decision thresholds. The score comes from the base model before decision adjustments.")
    if p["flags"]:
        st.warning(" · ".join(p["flags"]))
    for field, value in p["facts"].items():
        st.text(field.title() + " — " + (value or "Not extracted"))

if d:
    st.caption(f"Draft from {d['source']} · {d['version']} · " +
               ("Approved playbook" if d["approved_book"] else "Demo playbook"))
    for quote in d["evidence"]:
        st.text("Suggested evidence — " + quote)
if item["review"]:
    st.subheader("Recorded decision")
    r = item["review"]
    st.text(f"{r['decision']} by {r['actor']} · {r['category']} / {r['severity']} · {r['location']}")
    st.text("\n".join(r["steps"]))
    st.text(r["notes"])
    with st.expander("Original draft"):
        st.text("\n".join(d["steps"]))
else:
    st.subheader("Review suggestions")
    a, b = st.columns(2)
    types, levels = config["categories"], config["levels"]
    category = a.selectbox("Category", types, index=types.index(d["category"] if d else p["category"]), key=f"cat{key}")
    severity = b.selectbox("Severity", levels, index=levels.index(p["severity"]), key=f"sev{key}")
    location = st.text_input("Location", item["location"], key=f"loc{key}")
    if not d or d["category"] != category:
        if st.button("Draft checklist for selected category", disabled=not actor):
            call(path + "/checklist", dict(actor=actor), category=category)
            st.rerun()
    else:
        token = d["created_token"]
        steps = st.text_area("Suggested checklist · one step per line", "\n".join(d["steps"]),
                             height=220, key=token)
        notes = st.text_input("Review notes", max_chars=2000, key="notes"+token)
        confirm = st.checkbox("I reviewed the report, labels and checklist.", key="confirm"+token)
        a, b, _ = st.columns([2, 2, 3])
        approve = a.button("Approve review", type="primary", disabled=not actor or not confirm)
        reject = b.button("Reject", disabled=not actor or not confirm)
        if approve or reject:
            call("/incidents", dict(incident_id=key, actor=actor, draft_token=token,
                 location=location, category=category, severity=severity, notes=notes,
                 steps=[s.strip() for s in steps.splitlines() if s.strip()],
                 decision="Approved" if approve else "Rejected"))
            st.rerun()
with st.expander("Audit history"):
    st.dataframe(item["events"], hide_index=True)
