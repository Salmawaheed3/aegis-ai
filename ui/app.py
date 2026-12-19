"""Aegis AI: Streamlit UI (Presentation layer).

A thin client: it talks to the FastAPI backend over HTTP only, holds no business logic,
and gets the same RBAC, policy and audit treatment as any other API client.

Run:  streamlit run ui/app.py      (with the API running on http://localhost:8000)
"""
from __future__ import annotations

import os
import time
from datetime import datetime

import httpx
import pandas as pd
import streamlit as st

API = os.getenv("AEGIS_API_URL", "http://127.0.0.1:8000")
USERS = {
    "Sara (Analyst)": {"key": "analyst-key", "role": "analyst", "clearance": "internal"},
    "Omar (Sales Manager)": {"key": "manager-key", "role": "manager", "clearance": "confidential"},
    "Platform Admin": {"key": "admin-key", "role": "admin", "clearance": "confidential"},
}
EXAMPLES = {
    "Management report + publish (needs approval)":
        "Analyze the 2026 sales performance using the available company documents, identify key trends, "
        "and prepare a management report with recommendations, then publish it to management.",
    "Analysis only (no approval)":
        "Analyze sales trends by region and product for 2026 and explain what drives them.",
    "Factual question":
        "What is the strategic growth product in 2026 and how are sales teams incentivized to sell it?",
    "Why did Dammam decline?":
        "Why did Dammam sales decline in Q3 2026 and what is expected next?",
}
STATUS_STYLE = {
    "queued": ("⏳", "gray"), "running": ("⚙️", "blue"), "pending_approval": ("🛑", "orange"),
    "completed": ("✅", "green"), "rejected": ("⛔", "red"), "failed": ("❌", "red"),
}
CLASS_COLOR = {"public": "green", "internal": "blue", "confidential": "red"}
ACTIVE = {"queued", "running"}

st.set_page_config(page_title="Aegis AI", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 1.6rem;}
  div[data-testid="stMetricValue"] {font-size: 1.35rem;}
  [data-testid="stToolbar"], [data-testid="stStatusWidget"], [data-testid="stDecoration"] {display: none;}
  [data-stale="true"] {opacity: 1 !important; transition: none !important;}  /* no grey-out during auto-refresh */
  .aegis-label {font-size: .8rem; color: #6b7280; text-transform: uppercase; letter-spacing: .04em;}
</style>""", unsafe_allow_html=True)


# ---------------- API client ----------------
def api(method: str, path: str, **kwargs):
    headers = {"X-API-Key": st.session_state.user["key"]}
    try:
        r = httpx.request(method, f"{API}{path}", headers=headers, timeout=60, **kwargs)
    except httpx.HTTPError:
        return None, "API unreachable. Start it with: uvicorn app.main:app --port 8000"
    if r.status_code >= 400:
        try:
            return None, r.json().get("detail", r.text)
        except ValueError:
            return None, r.text
    return r.json(), None


def badge(status: str) -> str:
    icon, color = STATUS_STYLE.get(status, ("•", "gray"))
    return f":{color}[{icon} **{status.replace('_', ' ')}**]"


def fmt_time(ts: str | None) -> str:
    if not ts:
        return ""
    try:
        return datetime.fromisoformat(ts).astimezone().strftime("%H:%M:%S")
    except ValueError:
        return ts


# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown("## 🛡️ Aegis AI")
    st.caption("Offline enterprise multi-agent platform")
    name = st.selectbox("Signed in as", list(USERS), key="user_name")
    st.session_state.user = USERS[name]
    u = st.session_state.user
    st.markdown(f"Role **{u['role']}** · clearance :{CLASS_COLOR[u['clearance']]}[**{u['clearance']}**]")

    st.divider()
    health, err = api("GET", "/health")
    if err:
        st.error(err)
        st.caption("Retrying in 5 seconds…")
        time.sleep(5)
        st.rerun()   # never freeze: transient errors (busy CPU, restart) recover automatically
    model = health["model"]
    st.markdown("<div class='aegis-label'>System</div>", unsafe_allow_html=True)
    st.markdown(f"{'🟢' if health['status'] == 'ok' else '🟠'} API **{health['status']}** · v{health['version']}")
    st.markdown(f"{'🟢' if model.get('reachable') else '🔴'} Model runtime: **{model.get('provider')}**")
    for m, ok in model.get("required_models", {}).items():
        st.markdown(f"{'🟢' if ok else '🔴'} `{m}`")
    st.markdown(f"📚 Indexed chunks: **{health['indexed_chunks']}**")
    st.markdown(f"🤖 Agents: {', '.join(health['agents'])}")
    if not model.get("ready"):
        st.warning("Models not ready. Run `ollama pull` for the missing models.")
    if health["indexed_chunks"] == 0:
        st.warning("No documents indexed. Run `python -m scripts.ingest`.")
    st.divider()
    st.caption("All inference runs locally. AI outputs are recommendations; final decisions stay with authorized staff.")


# ---------------- request detail ----------------
def render_request(req: dict, key_prefix: str) -> None:
    res = req.get("result") or {}
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    c1.markdown(f"**{req['id']}** · {badge(req['status'])}")
    c2.markdown(f"<div class='aegis-label'>Submitted</div>{fmt_time(req['created_at'])}", unsafe_allow_html=True)
    c3.markdown(f"<div class='aegis-label'>Updated</div>{fmt_time(req['updated_at'])}", unsafe_allow_html=True)
    c4.markdown(f"<div class='aegis-label'>Validation</div>{res.get('validation_status') or '—'}", unsafe_allow_html=True)
    st.markdown(f"> {req['query']}")

    if req["status"] in ACTIVE:
        elapsed = (datetime.now().astimezone() - datetime.fromisoformat(req["created_at"])).seconds
        with st.status(f"Agents working… {elapsed}s elapsed (CPU inference can take a few minutes)", state="running"):
            st.write("validate → plan → route → execute agents → aggregate → validate output")
        st.session_state.poll = True
        return
    if req["status"] == "failed" and not res:
        st.error(req.get("error") or "Workflow failed")
        return

    # Workflow pipeline
    approval = res.get("approval_status", "not_required")
    steps = ["Validated", "Planned", "Agents executed", "Output validated"]
    steps += [{"pending": "🛑 Awaiting approval", "approved": "Approved", "rejected": "⛔ Rejected"}.get(approval, "")] if approval != "not_required" else []
    steps += ["Action executed"] if res.get("action_result") else []
    steps += ["Finalized"] if req["status"] in ("completed", "rejected", "failed") else []
    st.markdown("  →  ".join(f"`{s}`" for s in steps if s))

    tab_out, tab_plan, tab_src, tab_warn = st.tabs(
        ["📄 Output", f"🧭 Plan & agents ({len(res.get('plan', []))})",
         f"📚 Sources ({len(res.get('sources', []))})", f"⚠️ Warnings ({len(res.get('warnings', []))})"])

    with tab_out:
        out = res.get("output", {})
        if approval == "pending":
            st.warning("Draft is awaiting human approval. The protected action is blocked until a reviewer decides.")
        elif approval == "rejected":
            st.error("Rejected by reviewer. The protected action was not executed.")
        if res.get("action_result"):
            st.success(f"Protected action **{res['action_result']['action']}** executed after approval.")
        if out.get("type") == "answer":
            st.markdown(f"**Uncertainty:** `{out.get('uncertainty')}`")
        st.markdown(out.get("content", "_No output_"))
        st.caption(res.get("label", ""))
        if out.get("content"):
            st.download_button("Download as Markdown", out["content"], file_name=f"{req['id']}.md",
                               key=f"{key_prefix}-dl-{req['id']}")

    with tab_plan:
        st.caption(f"Planner: **{res.get('planner_source', '—')}**  (model = LLM plan validated by the platform; "
                   "fallback = rule-based plan after invalid model output)")
        agents = res.get("agents", {})
        for t in res.get("plan", []):
            a = agents.get(t["id"], {})
            with st.container(border=True):
                cc1, cc2, cc3, cc4 = st.columns([3, 1, 1, 1])
                cc1.markdown(f"**{t['id']} · {t['agent']}**" + (f"  ← depends on {', '.join(t['depends_on'])}" if t["depends_on"] else ""))
                cc2.markdown(badge(a.get("status", "—")) if a else "—")
                cc3.metric("Confidence*", f"{a.get('confidence', 0):.2f}")
                cc4.metric("Duration", f"{a.get('duration_s', 0):.0f}s")
                st.caption(t["instruction"])
                if a.get("error"):
                    st.error(a["error"])
        st.caption("*Advisory heuristic, not a calibrated probability.")

    with tab_src:
        sources = res.get("sources", [])
        if not sources:
            st.info("No sources.")
        for s in sources:
            cls = s.get("classification") or s.get("type", "dataset")
            color = CLASS_COLOR.get(cls, "gray")
            loc = f" · {s['section']}" if s.get("section") else ""
            score = f" · relevance {s['score']:.2f}" if s.get("score") is not None else ""
            st.markdown(f":{color}[**[{cls}]**] **{s.get('title')}** ({s.get('doc_id')}){loc}{score}")

    with tab_warn:
        if not res.get("warnings"):
            st.success("No warnings.")
        for w in res.get("warnings", []):
            st.warning(w)


# ---------------- main tabs ----------------
st.markdown("### Aegis AI · Enterprise Agent Workspace")
can_approve = u["role"] in ("manager", "admin")
can_audit = can_approve
tab_names = ["✍️ New request", "📋 Requests"] + (["🛑 Approvals", "🧾 Audit"] if can_approve else []) + ["🤖 Agents"]
tabs = dict(zip(tab_names, st.tabs(tab_names)))
st.session_state.setdefault("poll", False)
st.session_state.poll = False

with tabs["✍️ New request"]:
    left, right = st.columns([3, 2])
    with left:
        ex = st.selectbox("Start from an example", ["—"] + list(EXAMPLES))
        query = st.text_area("Your request", value=EXAMPLES.get(ex, ""), height=130,
                             placeholder="e.g. Analyze Q3 sales and prepare a management report…")
        if st.button("Submit to agents", type="primary", disabled=not query.strip()):
            data, err = api("POST", "/requests", json={"query": query})
            if err:
                st.error(f"Rejected: {err}")
            else:
                st.session_state.last_request = data["request_id"]
                st.toast(f"Submitted {data['request_id']}")
    with right:
        with st.container(border=True):
            st.markdown("**How it works**")
            st.markdown(
                "1. The **planner** splits your request into tasks.\n"
                "2. **Agents** run with only the tools and data your clearance allows.\n"
                "3. Outputs are **validated** (citations, numbers).\n"
                "4. Words like *publish / send / share* trigger a **human approval** gate.\n"
                "5. Every step is written to a tamper-evident **audit log**.")

    if st.session_state.get("last_request"):
        st.divider()
        req, err = api("GET", f"/requests/{st.session_state.last_request}")
        if err:
            st.error(err)
        else:
            render_request(req, "new")

with tabs["📋 Requests"]:
    reqs, err = api("GET", "/requests")
    if err:
        st.error(err)
    elif not reqs:
        st.info("No requests yet.")
    else:
        st.caption("Analysts see their own requests; managers and admins see all.")
        df = pd.DataFrame([{"id": r["id"], "status": r["status"], "user": r["user_id"],
                            "query": r["query"][:90], "created": fmt_time(r["created_at"])} for r in reqs])
        st.dataframe(df, hide_index=True, width="stretch")
        sel = st.selectbox("Open request", [r["id"] for r in reqs], key="open_req")
        st.divider()
        render_request(next(r for r in reqs if r["id"] == sel), "list")

if can_approve:
    with tabs["🛑 Approvals"]:
        pending, err = api("GET", "/approvals")
        if err:
            st.error(err)
        elif not pending:
            st.success("No pending approvals.")
        for a in pending or []:
            req, _ = api("GET", f"/requests/{a['request_id']}")
            with st.container(border=True):
                st.markdown(f"**{a['action']}** for request **{a['request_id']}** · requested by `{req['user_id'] if req else '?'}` "
                            f"· {fmt_time(a['created_at'])}")
                st.caption(f"Action version `{a['action_version']}`: the decision is bound to exactly this content.")
                if req:
                    st.markdown(f"> {req['query']}")
                    res = req.get("result") or {}
                    for w in res.get("warnings", []):
                        st.warning(w)
                with st.expander("Review draft and evidence", expanded=True):
                    st.markdown(a["payload"]["content"])
                    st.markdown("**Evidence**")
                    for s in a["payload"].get("sources", []):
                        cls = s.get("classification") or s.get("type", "dataset")
                        st.markdown(f"- :{CLASS_COLOR.get(cls, 'gray')}[[{cls}]] {s.get('title')} ({s.get('doc_id')})")
                comment = st.text_input("Reviewer comment", key=f"c-{a['id']}")
                b1, b2, _ = st.columns([1, 1, 4])
                for col, decision, kind in ((b1, "approved", "primary"), (b2, "rejected", "secondary")):
                    if col.button("Approve" if decision == "approved" else "Reject", key=f"{decision}-{a['id']}", type=kind):
                        data, err = api("POST", f"/approvals/{a['request_id']}", json={"decision": decision, "comment": comment or None})
                        if err:
                            st.error(err)
                        else:
                            st.toast(f"{decision.capitalize()}: workflow resuming")
                            time.sleep(1)
                            st.rerun()

    with tabs["🧾 Audit"]:
        c1, c2 = st.columns([3, 1])
        reqs, _ = api("GET", "/requests")
        ids = [r["id"] for r in reqs or []]
        sel = c1.selectbox("Request", ids, key="audit_req") if ids else None
        if c2.button("Verify hash chain", width="stretch"):
            v, err = api("GET", "/audit/verify")
            if err:
                st.error(err)
            elif v["valid"]:
                st.success(f"Audit chain intact: {v['events_checked']} events verified.")
            else:
                st.error(f"Audit chain BROKEN at event #{v['broken_at_seq']}")
        if sel:
            events, err = api("GET", f"/audit/{sel}")
            if err:
                st.error(err)
            else:
                comps = sorted({e["component"] for e in events})
                chosen = st.multiselect("Components", comps, default=comps)
                rows = [{"#": e["seq"], "time": fmt_time(e["ts"]), "actor": e["actor"], "component": e["component"],
                         "event": e["event_type"],
                         "details": ", ".join(f"{k}={v}" for k, v in e["data"].items() if k not in ("tasks",))[:160],
                         "hash": e["hash"][:12]} for e in events if e["component"] in chosen]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=460)
                calls = [e["data"] for e in events if e["event_type"] == "model_call"]
                if calls:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Model calls", len(calls))
                    m2.metric("Total model time", f"{sum(c.get('latency_s') or 0 for c in calls):.0f}s")
                    m3.metric("Output tokens", sum(c.get("output_tokens") or 0 for c in calls))

with tabs["🤖 Agents"]:
    agents, err = api("GET", "/agents")
    if err:
        st.error(err)
    else:
        st.caption("Agents are discovered from manifest files. Adding an agent needs no orchestrator change.")
        cols = st.columns(2)
        for i, m in enumerate(agents):
            with cols[i % 2].container(border=True):
                st.markdown(f"**{m['name']}** `v{m['version']}`")
                st.caption(m["description"])
                st.markdown(f"**Tools:** {', '.join(m['allowed_tools']) or 'none'}  \n"
                            f"**Data scope:** :{CLASS_COLOR.get(m['data_scope'], 'gray')}[{m['data_scope']}]  \n"
                            f"**Task types:** {', '.join(m['task_types'])}  \n"
                            f"**Limits:** timeout {m['timeout_s']}s · retries {m['max_retries']}")

# Live refresh while a workflow is running
if st.session_state.poll:
    time.sleep(3)
    st.rerun()
