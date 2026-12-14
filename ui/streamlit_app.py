import time
import html
import re
import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"
ACTIVE_STATUSES = {
    "planning",
    "researching",
    "extracting_and_embedding",
    "verifying",
    "synthesizing",
    "completing",
}

STATUS_LABELS = {
    "planning": "Breaking research objective into subtasks...",
    "researching": "Searching Tavily Web, arXiv, and Semantic Scholar...",
    "extracting_and_embedding": "Extracting factual claims and computing 384-d pgvector embeddings...",
    "verifying": "Running DeBERTa-v3 NLI cross-verification & contradiction detection...",
    "synthesizing": "Writing detailed report with inline citations...",
    "completing": "Finalizing research report...",
}

st.set_page_config(page_title="Autonomous AI Research Assistant", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
.stApp { color: light-dark(#000000,#FFFFFF) !important; background: radial-gradient(circle at 96% 88px,light-dark(rgba(253,186,116,.24),rgba(129,140,248,.2)) 0 32px,transparent 145px),linear-gradient(135deg,light-dark(#F8FAFC,#0B1020),light-dark(#FFFDF7,#111827) 72%,light-dark(#FFF7ED,#15172B)) !important; font-family:'DM Sans',sans-serif; }
.stApp::before { content:""; position:fixed; top:32px; right:34px; width:150px; height:150px; pointer-events:none; z-index:0; opacity:.55; background:repeating-conic-gradient(from 0deg,light-dark(rgba(245,158,11,.14),rgba(199,210,254,.20)) 0deg 4deg,transparent 4deg 15deg); mask-image:radial-gradient(circle,transparent 0 36px,#000 48px,transparent 76px); animation:sky-twinkle 4s ease-in-out infinite alternate; }
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background:transparent !important; color:light-dark(#000000,#FFFFFF) !important; }
[data-testid="stSidebar"] { background:light-dark(#EFF6FF,#161F36) !important; border-right:1px solid light-dark(#DBEAFE,#1E293B); }
[data-testid="stSidebar"] *, [data-testid="stMain"] * { color:inherit; }
h1,h2,h3,h4,p,label,[data-testid="stCaptionContainer"],[data-testid="stMarkdownContainer"] { color:light-dark(#000000,#FFFFFF) !important; font-family:'DM Sans',sans-serif; }
h1,h2,h3,h4 { font-family:'Manrope',sans-serif; letter-spacing:-.03em; }
a, [data-testid="stMarkdownContainer"] a { color:light-dark(#000000,#FFFFFF) !important; text-decoration-thickness:1px; text-underline-offset:2px; }
code { color:light-dark(#000000,#FFFFFF) !important; background:light-dark(#FFF7ED,#0B1020) !important; border:1px solid light-dark(#FED7AA,#334155); border-radius:6px; }
[data-testid="stMetric"] { background:light-dark(rgba(255,255,255,.92),#161F36) !important; color:light-dark(#000000,#FFFFFF) !important; border:1px solid light-dark(#E2E8F0,#1E293B); padding:16px; border-radius:14px; box-shadow:0 8px 24px rgba(15,23,42,.08); }
[data-testid="stTabs"] button { font-weight:600; transition:color .2s ease,background .2s ease; }
[data-testid="stTabs"] button[data-baseweb="tab"] { color:light-dark(#000000,#FFFFFF) !important; opacity:1; border-radius:9px 9px 0 0; }
[data-testid="stTabs"] button[data-baseweb="tab"]:hover { background:light-dark(#FFF7ED,#1E293B); }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:linear-gradient(90deg,#F97316,#F59E0B) !important; border-radius:999px; transition:all .25s ease; animation:tab-glow 2.8s ease-in-out infinite; }
@keyframes tab-glow { 0%,100% { opacity:.8; } 50% { opacity:1; } }
@keyframes sky-twinkle { from { opacity:.25; } to { opacity:.62; } }
div.stButton > button[kind="primary"], [data-testid="stDownloadButton"] button[kind="primary"] { background:linear-gradient(115deg,#F97316,#EA580C) !important; color:light-dark(#000000,#FFFFFF) !important; border:0 !important; border-radius:10px; font-weight:700; box-shadow:0 5px 14px rgba(234,88,12,.2); transition:transform .18s ease,box-shadow .18s ease; }
div.stButton > button[kind="primary"]:hover, [data-testid="stDownloadButton"] button[kind="primary"]:hover { transform:translateY(-2px); box-shadow:0 8px 20px rgba(234,88,12,.28); }
div.stButton > button, [data-testid="stDownloadButton"] button { border-radius:10px; color:light-dark(#000000,#FFFFFF); }
input,textarea,[data-baseweb="select"] > div { background-color:light-dark(#FFFFFF,#111827) !important; color:light-dark(#000000,#FFFFFF) !important; border-color:light-dark(#CBD5E1,#334155) !important; border-radius:10px !important; }
html body .stApp [data-testid="stAlert"] { background:light-dark(#FFF7ED,#172554) !important; color:light-dark(#000000,#FFFFFF) !important; border:1px solid light-dark(#FED7AA,#334155) !important; border-left:4px solid light-dark(#F59E0B,#818CF8) !important; border-radius:12px !important; }
html body .stApp [data-testid="stAlert"] * { background-color:light-dark(#FFF7ED,#172554) !important; background-image:none !important; color:light-dark(#000000,#FFFFFF) !important; }
header[data-testid="stHeader"] { background:light-dark(rgba(255,253,247,.82),rgba(11,16,32,.86)) !important; }
header[data-testid="stHeader"] *,[data-testid="stToolbar"] *,[data-testid="stAppDeployButton"] * { color:light-dark(#000000,#FFFFFF) !important; }
[data-testid="stToolbar"] svg,[data-testid="stAppDeployButton"] svg { fill:light-dark(#000000,#FFFFFF) !important; }
[data-testid="stMainMenuButton"] { position:relative !important; display:flex !important; align-items:center !important; justify-content:center !important; background:transparent !important; color:light-dark(#000000,#FFFFFF) !important; }
[data-testid="stMainMenuButton"] > * { visibility:hidden !important; }
[data-testid="stMainMenuButton"]::after { content:"\\22EE"; position:absolute; inset:0; display:flex; align-items:center; justify-content:center; visibility:visible !important; color:light-dark(#000000,#FFFFFF) !important; font:700 24px/1 Arial,sans-serif; }
.objective-card { background:linear-gradient(115deg,light-dark(#EFF6FF,#161F36),light-dark(#FFFFFF,#1B2340) 65%,light-dark(#FFFBEB,#1B2340)) !important; color:light-dark(#000000,#FFFFFF) !important; border:1px solid light-dark(#DBEAFE,#334155); border-left:5px solid light-dark(#F59E0B,#818CF8); border-radius:14px; padding:18px 22px; margin:12px 0 20px; box-shadow:0 10px 26px rgba(15,23,42,.08); }
.objective-card strong,.objective-card p { color:light-dark(#000000,#FFFFFF) !important; }
.objective-card strong { display:block; margin-bottom:8px; }
.objective-card p { margin:0; }
.sky-scene { position:fixed; top:66px; right:110px; width:300px; height:76px; overflow:hidden; pointer-events:none; z-index:0; opacity:.58; }
.sky-cloud { position:absolute; width:100px; height:28px; right:24px; top:18px; border-radius:30px; background:light-dark(rgba(255,255,255,.78),transparent); filter:blur(1px); box-shadow:14px -12px 0 -3px light-dark(rgba(255,255,255,.72),transparent),37px -5px 0 -1px light-dark(rgba(255,255,255,.72),transparent); animation:cloud-drift 18s ease-in-out infinite alternate; }
.sky-bird { transform-box:fill-box; transform-origin:center; animation:bird-glide 7s ease-in-out infinite alternate; }
.sky-bird path { stroke:light-dark(#64748B,transparent); stroke-width:2.4; fill:none; stroke-linecap:round; transform-box:fill-box; transform-origin:center; animation:wing-flap 1.8s ease-in-out infinite alternate; }
.moon { position:absolute; top:13px; right:68px; width:42px; height:42px; border-radius:50%; background:light-dark(transparent,#E0E7FF); box-shadow:0 0 20px 5px light-dark(transparent,rgba(165,180,252,.3)); }
.moon::after { content:""; position:absolute; top:-5px; right:-9px; width:40px; height:40px; border-radius:50%; background:light-dark(transparent,#111827); }
.night-star { position:absolute; width:3px; height:3px; border-radius:50%; background:light-dark(transparent,#E0E7FF); box-shadow:0 0 8px light-dark(transparent,rgba(224,231,255,.8)); animation:sky-twinkle 2.8s ease-in-out infinite alternate; }
.night-star:nth-child(3) { top:17px; left:46px; }
.night-star:nth-child(4) { top:48px; left:122px; animation-delay:-1s; }
.night-star:nth-child(5) { top:12px; left:185px; animation-delay:-1.8s; }
.night-star:nth-child(6) { top:54px; left:245px; animation-delay:-.6s; }
.night-star:nth-child(7) { top:34px; left:210px; width:2px; height:2px; animation-delay:-2s; }
@media (prefers-reduced-motion:reduce) { *,*::before,*::after { animation-duration:.01ms !important; animation-iteration-count:1 !important; scroll-behavior:auto !important; transition-duration:.01ms !important; } }
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="sky-scene" aria-hidden="true"><span class="sky-cloud"></span><span class="moon"></span><i class="night-star"></i><i class="night-star"></i><i class="night-star"></i><i class="night-star"></i><i class="night-star"></i><svg width="270" height="70" viewBox="0 0 270 70"><g class="sky-bird"><path d="M12 24 Q20 14 28 24 Q36 14 44 24"/></g><g class="sky-bird"><path d="M72 40 Q79 31 86 40 Q93 31 100 40"/></g><g class="sky-bird"><path d="M150 20 Q156 13 162 20 Q168 13 174 20"/></g></svg></div>', unsafe_allow_html=True)
st.title("Autonomous Research Assistant")
st.caption("A focused workspace for evidence based research, verification, and reporting.")

if "job_id" not in st.session_state:
    st.session_state.job_id = None
if "research_objective" not in st.session_state:
    st.session_state.research_objective = ""


def plain_text(markdown: str) -> str:
    text = re.sub(r"```(?:\w+)?\s*([\s\S]*?)```", r"\1", markdown)
    text = re.sub(r"!\[([^]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*+]\s+", "- ", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*>\s?", "", text, flags=re.MULTILINE)
    return re.sub(r"[*_`~]", "", text)


def report_html(markdown: str, design: str) -> str:
    themes = {
        "Professional": ("#172033", "#315bea", "Inter, Arial, sans-serif", "#f5f7fb"),
        "Academic": ("#222222", "#6b4f2a", "Georgia, serif", "#fffdf8"),
        "Minimal": ("#30343b", "#64748b", "Arial, sans-serif", "#ffffff"),
    }
    ink, accent, font, background = themes[design]
    blocks = []
    for line in markdown.splitlines():
        safe = html.escape(line)
        heading = re.match(r"^(#{1,6})\s+(.*)", line)
        if heading:
            level = len(heading.group(1))
            blocks.append(f"<h{level}>{html.escape(heading.group(2))}</h{level}>")
        elif re.match(r"^\s*[-*+]\s+", line):
            bullet = re.sub(r"^\s*[-*+]\s+", "", safe)
            blocks.append(f"<p class='bullet'>- {bullet}</p>")
        elif line.strip():
            blocks.append(f"<p>{safe}</p>")
    return f"<!doctype html><html><head><meta charset='utf-8'><title>Research report</title><style>body{{font-family:{font};color:{ink};background:{background};max-width:900px;margin:48px auto;padding:0 32px;line-height:1.75;font-size:16px}}h1,h2,h3{{color:{accent};line-height:1.3;margin-top:2em}}h1{{border-bottom:2px solid {accent};padding-bottom:.4em}}p{{margin:.8em 0}}.bullet{{padding-left:1.2em}}</style></head><body>{''.join(blocks)}</body></html>"


def call_api(method: str, path: str, **kwargs):
    try:
        resp = requests.request(method, f"{API_BASE}{path}", **kwargs)
        if not resp.ok:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            st.error(f"Backend error ({resp.status_code}): {detail}")
            return None
        return resp.json()
    except requests.ConnectionError:
        st.error("Cannot reach FastAPI backend at http://127.0.0.1:8000. Start it with: uvicorn app.main:app --reload")
        return None
    except requests.RequestException as exc:
        st.error(f"Request failed: {exc}")
        return None


def open_recent_job(job_id: str, objective: str) -> None:
    st.session_state.job_id = job_id
    st.session_state.research_objective = objective


def delete_recent_job(job_id: str) -> None:
    result = call_api("DELETE", f"/research/{job_id}", timeout=15)
    if result:
        if st.session_state.job_id == job_id:
            st.session_state.job_id = None
            st.session_state.research_objective = ""
        st.session_state.delete_notice = "Research job deleted."


with st.sidebar:
    st.header("System Status")
    health = call_api("GET", "/health", timeout=5)
    if health:
        db = health.get("database", {})
        apis = health.get("apis", {})
        st.write(f"PostgreSQL: {'Connected' if db.get('connected') else 'Disconnected'}")
        st.write(f"pgvector: {'Enabled' if db.get('pgvector_enabled') else 'Missing'}")
        st.write(f"Gemini API Key: {'Configured' if apis.get('google_gemini') else 'Missing in .env'}")
        st.write(f"Tavily API Key: {'Configured' if apis.get('tavily') else 'Missing in .env'}")
        st.caption(f"Model: `{health.get('gemini_model')}`")

    st.divider()
    st.header("Start new research")
    objective = st.text_area(
        "Research Objective",
        placeholder="e.g., Compare lithium-ion vs solid-state batteries for EVs in 2026",
        key="research_objective",
        height=120,
    )
    if st.button("Start Research", type="primary") and objective.strip():
        res = call_api("POST", "/research/start", json={"objective": objective}, timeout=15)
        if res:
            st.session_state.job_id = res["job_id"]
            st.rerun()

    st.divider()
    recent = call_api("GET", "/research", timeout=5)
    if recent and recent.get("jobs"):
        st.header("Recent research")
        for recent_job in recent["jobs"]:
            job_id = recent_job["id"]
            is_running = recent_job["status"] in ACTIVE_STATUSES
            open_col, delete_col = st.columns([6, 1], gap="small")
            objective_label = recent_job["objective"]
            if len(objective_label) > 34:
                objective_label = objective_label[:31].rstrip() + "..."
            open_col.button(
                f"{objective_label} | {recent_job['status']}",
                key=f"open_recent_{job_id}",
                on_click=open_recent_job,
                args=(job_id, recent_job["objective"]),
                type="primary" if job_id == st.session_state.job_id else "secondary",
                use_container_width=True,
            )
            delete_col.button(
                "X",
                key=f"delete_recent_{job_id}",
                help="Delete this research job",
                on_click=delete_recent_job,
                args=(job_id,),
                disabled=is_running,
                use_container_width=True,
            )
        if st.session_state.get("delete_notice"):
            st.success(st.session_state.delete_notice)
            st.session_state.delete_notice = ""
    else:
        st.header("Recent research")
        st.caption("No recent research yet.")

if st.session_state.job_id:
    data = call_api("GET", f"/research/{st.session_state.job_id}", timeout=15)
    if data:
        job = data["job"]
        status = job["status"]
        st.subheader(f"Job `{job['id']}` | Status: `{status}`")
        st.caption(f"Status: {status.replace('_', ' ').title()}")
        st.markdown(f"<section class='objective-card'><strong>Research objective</strong><p>{html.escape(job['objective'])}</p></section>", unsafe_allow_html=True)

        if job.get("error_message"):
            st.error(f"Job failed: {job['error_message']}")

        # Live background progress view (prevents HTTP timeouts!)
        if status in ACTIVE_STATUSES:
            st.info(STATUS_LABELS.get(status, f"Running step: {status}..."))
            m1, m2, m3 = st.columns(3)
            m1.metric("Sources Collected", len(data.get("sources", [])))
            m2.metric("Claims Extracted", len(data.get("claims", [])))
            m3.metric("Pairs Cross-Verified", len(data.get("verifications", [])))
            time.sleep(2.5)
            st.rerun()

        # Checkpoint 1: Human Approval for Subtasks
        if status == "awaiting_plan_approval":
            st.info("Checkpoint 1: Review, edit, or toggle subtasks before searching multiple sources.")
            edited_subtasks = []
            for i, stask in enumerate(data["subtasks"]):
                col1, col2 = st.columns([1, 5])
                keep = col1.checkbox("Include", value=stask["approved"], key=f"keep_{job['id']}_{i}")
                query = col2.text_input(stask["title"], value=stask["search_query"], key=f"q_{job['id']}_{i}")
                edited_subtasks.append({"title": stask["title"], "search_query": query, "approved": keep})

            col_a, col_b = st.columns(2)
            if col_a.button("Approve Plan & Run Research", type="primary"):
                res = call_api(
                    "POST",
                    f"/research/{job['id']}/approve",
                    json={"action": "approve", "subtasks": edited_subtasks},
                    timeout=15,
                )
                if res:
                    st.rerun()

            feedback = col_b.text_input("Feedback to regenerate subtasks:", key=f"plan_fb_{job['id']}")
            if col_b.button("Regenerate Plan") and feedback.strip():
                res = call_api(
                    "POST",
                    f"/research/{job['id']}/approve",
                    json={"action": "replan", "feedback": feedback},
                    timeout=15,
                )
                if res:
                    st.rerun()

        # Results Tabs
        if data["sources"] or data["verifications"] or job.get("report_markdown"):
            tab_report, tab_verify, tab_sources, tab_claims = st.tabs(
                ["Report", "Cross-Verification & Contradictions", "Sources", "Extracted Claims"]
            )

            with tab_report:
                if job.get("report_markdown"):
                    st.markdown(job["report_markdown"])
                    st.markdown("#### Export full report")
                    export_style = st.selectbox("Document design", ["Professional", "Academic", "Minimal"], key=f"export_design_{job['id']}")
                    export_format = st.selectbox("File format", ["Markdown (.md)", "Formatted document (.html)", "Plain text (.txt)"], key=f"export_format_{job['id']}")
                    if export_format.startswith("Markdown"):
                        export_data = job["report_markdown"]
                        export_name, mime = f"research_report_{job['id']}.md", "text/markdown"
                    elif export_format.startswith("Formatted"):
                        export_data = report_html(job["report_markdown"], export_style)
                        export_name, mime = f"research_report_{job['id']}.html", "text/html"
                    else:
                        export_data = plain_text(job["report_markdown"])
                        export_name, mime = f"research_report_{job['id']}.txt", "text/plain"
                    st.download_button(
                        "Download full report",
                        export_data,
                        file_name=export_name,
                        mime=mime,
                        type="primary",
                    )
                else:
                    st.write("Report not synthesized yet.")

            with tab_verify:
                verifications = data.get("verifications", [])
                contradictions = [v for v in verifications if v["verdict"] == "contradictory"]
                corroborated = [v for v in verifications if v["verdict"] == "corroborated"]
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Pairs Checked", len(verifications))
                c2.metric("Corroborated Claims", len(corroborated))
                c3.metric("Contradictions Flagged", len(contradictions))

                if contradictions:
                    st.subheader("Contradictory Findings (DeBERTa-v3 NLI)")
                    for c in contradictions:
                        st.warning(
                            f"**Contradiction Score:** {c['contradiction_score']:.2f}\n\n"
                            f"- **Source A:** {c['claim_a']} ([link]({c['source_a_url']}))\n"
                            f"- **Source B:** {c['claim_b']} ([link]({c['source_b_url']}))\n"
                            f"- **Conflict Analysis:** {c['explanation']}"
                        )

                if corroborated:
                    st.subheader("Corroborated Findings")
                    for c in corroborated:
                        st.success(
                            f"**Entailment Score:** {c['entailment_score']:.2f}\n\n"
                            f"- **Source A:** {c['claim_a']} ([link]({c['source_a_url']}))\n"
                            f"- **Source B:** {c['claim_b']} ([link]({c['source_b_url']}))"
                        )

            with tab_sources:
                for idx, src in enumerate(data.get("sources", []), start=1):
                    st.markdown(
                        f"**[{idx}] [{src['title']}]({src['url']})** | "
                        f"`{src['source_type']}` | Credibility: `{src['credibility_score']:.2f}`"
                    )

            with tab_claims:
                for cl in data.get("claims", []):
                    st.markdown(f"- **[{cl['topic_tag']}]** {cl['claim_text']} *({cl['source_title']})*")

        # Checkpoint 2: Human Approval for Final Report
        if status == "awaiting_report_approval":
            st.divider()
            st.info("Checkpoint 2: Review the draft report and contradictions before finalizing.")
            col1, col2 = st.columns(2)
            if col1.button("Approve Final Report", type="primary"):
                res = call_api("POST", f"/research/{job['id']}/approve", json={"action": "approve"}, timeout=15)
                if res:
                    st.rerun()
            rev_feedback = col2.text_input("Revision instructions:", key=f"rep_fb_{job['id']}")
            if col2.button("Request Report Revision") and rev_feedback.strip():
                res = call_api(
                    "POST",
                    f"/research/{job['id']}/approve",
                    json={"action": "revise", "feedback": rev_feedback},
                    timeout=15,
                )
                if res:
                    st.rerun()


