# Streamlit page for the Data Analyst Agent
# run:  streamlit run app.py
import html as html_lib
import json
import os
import re

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from groq import Groq

from agent_graph import build_graph, ask_graph
from data_analyst_agent import DataAnalystAgent
from report_html import build_html_report, CHART_MARK

# ---- keys and the free demo (for a public page, e.g. Hugging Face Spaces) ----
OWNER_KEY = os.getenv("GROQ_API_KEY")  # your key: a Space secret / Codespaces secret, never in the code
FREE_QUESTIONS = int(os.getenv("FREE_QUESTIONS_PER_VISITOR", "5"))  # model calls a visitor gets on your key
DEMO_FILE = "demo/answers.json"  # ready answers made once with  python make_demo.py <data file>
SAMPLE_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

st.set_page_config(page_title="Data Analyst Agent", page_icon="📊", layout="wide")

# Arabic and English in the same page: each paragraph picks its own direction
st.markdown("""
<style>
.stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
    unicode-bidi: plaintext; text-align: start;
}
</style>
""", unsafe_allow_html=True)


def rtl(md: str):
    """Arabic answers read right-to-left (list bullets on the right too); English stays left-to-right"""
    # direction follows the text itself, so Auto mode and mixed answers both display correctly
    arabic = len(re.findall(r"[\u0600-\u06FF]", md))
    latin = len(re.findall(r"[A-Za-z]", md))
    direction = "rtl" if arabic > latin * 0.5 else "ltr"
    st.markdown(f'<div dir="{direction}">\n\n{md}\n\n</div>', unsafe_allow_html=True)


# ================== الحالة ==================
st.session_state.setdefault("user_key", None)  # the visitor's own Groq key: only in this session's memory
st.session_state.setdefault("used", 0)         # model calls this visitor made on YOUR key


def key_works(key: str) -> bool:
    """one free call (list models) to check a pasted key before using it"""
    try:
        Groq(api_key=key).models.list()
        return True
    except Exception:
        return False


def own_key() -> bool:
    return bool(st.session_state.user_key)


def free_left() -> int:
    return 10**6 if own_key() else (FREE_QUESTIONS - st.session_state.used if OWNER_KEY else 0)


def spend() -> bool:
    """call before every model call; False = no key or the free questions are used up"""
    if free_left() <= 0:
        st.warning("Add your own Groq key in the sidebar to ask more questions." if OWNER_KEY
                   else "Add your Groq key in the sidebar to ask questions.")
        return False
    if not own_key():
        st.session_state.used += 1
    return True


def get_agent():
    if "agent" not in st.session_state:
        # without any key the page still opens (data preview, example answers); asking is blocked by spend()
        st.session_state.agent = DataAnalystAgent(api_key=st.session_state.user_key or OWNER_KEY or "no-key")
        st.session_state.memory_status = st.session_state.agent.enable_memory()
    return st.session_state.agent


agent = get_agent()

with st.sidebar:
    label = "  ·  yours ✓" if own_key() else (f"  ·  {max(free_left(), 0)} free questions left" if OWNER_KEY else "")
    with st.expander("🔑 Groq API key" + label, expanded=not OWNER_KEY and not own_key()):
        if own_key():
            st.caption("Using your key: unlimited questions.")
            if st.button("Remove my key", width="stretch"):
                st.session_state.user_key = None
                agent.use_api_key(OWNER_KEY or "no-key")
                st.rerun()
        else:
            if OWNER_KEY:
                st.caption(f"Free demo: **{max(free_left(), 0)} of {FREE_QUESTIONS}** questions left. "
                           "Paste your own key for unlimited questions.")
            pasted = st.text_input("Your Groq API key", type="password", placeholder="gsk_...",
                                   label_visibility="collapsed")
            if st.button("Use my key", width="stretch", disabled=not pasted):
                if key_works(pasted.strip()):
                    st.session_state.user_key = pasted.strip()
                    agent.use_api_key(st.session_state.user_key)
                    st.rerun()
                else:
                    st.error("This key did not work. Check it at console.groq.com/keys.")
        st.caption("🔒 Your key stays only in this browser session: it is never saved, logged or sent "
                   "anywhere except Groq, and the analysis code never sees it. "
                   "Tip: create a separate key and delete it when you are done. "
                   "Free key: [console.groq.com/keys](https://console.groq.com/keys)")
if "graph" not in st.session_state:  # the LangGraph flow, built once; it uses the same agent
    st.session_state.graph = build_graph(agent)
graph = st.session_state.graph
# developer view (graph drawing, path of each answer): hidden from users.
# turn it on with  AGENT_DEV=1 streamlit run app.py   or by opening the page with ?dev=1
DEV = os.getenv("AGENT_DEV") == "1" or st.query_params.get("dev") == "1"
st.session_state.setdefault("qa", [])   # question/answer pairs for the Ask tab, newest first
st.session_state.setdefault("report", None)
st.session_state.setdefault("data_key", None)


def load(source, file_type, key):
    """loads only when the file changes, so Streamlit reruns don't reset the analysis"""
    if st.session_state.data_key == key:
        return
    msg = agent.load_data(source, file_type)
    if agent.df is None:
        st.sidebar.error(msg)
        return
    st.session_state.data_key = key
    st.session_state.qa = []
    st.session_state.report = None


def show_graph(graph, path=()):
    """draws the LangGraph flow; the nodes the last question went through are highlighted"""
    chart = graph.get_graph().draw_mermaid()
    chart += "\nclassDef ran fill:#c7f0d8,stroke:#1a7f45,stroke-width:2px;\n"
    chart += "".join(f"class {n} ran;\n" for n in set(path))
    components.html(f"""
        <pre class="mermaid">{html_lib.escape(chart)}</pre>
        <script type="module">
          import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.esm.min.mjs";
          mermaid.initialize({{ startOnLoad: true }});
        </script>""", height=620, scrolling=True)
    if path:
        st.caption("Last question went: " + " → ".join(path))


def pick_key(step):
    # keyed by the question, so checkboxes stay right when a re-asked question replaces its old step
    return "pick_" + str(abs(hash(step["question"])))


# ================== السايدبار: الداتا + سجل التحليل ==================
with st.sidebar:
    language = st.radio("Answer language", ["Arabic", "English", "Auto"], horizontal=True, key="language",
                        help="Arabic: explanations and reports in Arabic. English: everything in English. "
                             "Auto: answers in the language you type your question in. "
                             "Column names and values always stay as they are in the data.")
    agent.language = language

    st.header("1. Data")
    uploaded = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])
    if uploaded is not None:
        ftype = "csv" if uploaded.name.lower().endswith(".csv") else "excel"
        load(uploaded.getvalue(), ftype, f"upload:{uploaded.name}:{uploaded.size}")
    elif not os.path.exists(DEMO_FILE) and st.button("Use sample data (Telco churn)"):
        load(SAMPLE_URL, "csv", SAMPLE_URL)  # only until demo/ exists; then the example button replaces it
    if uploaded is None and os.path.exists(DEMO_FILE) and st.button(
            "👀 Try it on sample data (free)",
            help="Loads a sample file with real answers made earlier. You can then ask your own questions."):
        with open(DEMO_FILE, encoding="utf-8") as f:
            demo = json.load(f)
        load(demo["data"], "csv", "demo")
        st.session_state.qa = [{"q": it["q"], "r": it["r"], "demo": True} for it in demo["items"]]

    if agent.df is not None:
        st.caption(f"{agent.df.shape[0]:,} rows × {agent.df.shape[1]} columns"
                   + ("  ·  cleaned ✓" if agent.cleaning else ""))
        if agent.cleaning is None:
            if st.button("🧹 Clean data", type="primary", width="stretch",
                         help="Fixes the issues below once, so every question uses the same clean data.") and spend():
                with st.spinner("Writing and running the cleaning code..."):
                    c = agent.clean_data()
                if c["status"] == "OK":
                    st.session_state.qa = []
                    st.session_state.report = None
                    st.rerun()
                else:
                    st.error(f"Cleaning failed: {c.get('error', '')[-300:]}")
        elif st.button("↩️ Undo cleaning", width="stretch"):
            agent.undo_cleaning()
            st.session_state.qa = []
            st.session_state.report = None
            st.rerun()
        if agent.notes:
            with st.expander(f"⚠️ Data issues found ({len(agent.notes)})"):
                for n in agent.notes:
                    st.markdown(f"- {n}")

        st.header("2. Analysis log")
        if not agent.steps:
            st.caption("Every answer you get is added here.")
        for i, s in enumerate(agent.steps):
            icon = {"OK": "✅", "LOW": "⚠️"}.get(s["status"], "❌")
            st.checkbox(f"{icon} {s['question'][:70]}", value=s["status"] == "OK", key=pick_key(s))
        if DEV:
            with st.expander("🔀 Agent graph (developer)"):
                last_path = st.session_state.qa[0]["r"].get("path", []) if st.session_state.qa else []
                show_graph(graph, last_path)
        if agent.steps and st.button("Clear log"):
            agent.steps = []
            st.session_state.qa = []
            st.session_state.report = None
            st.rerun()

st.title("📊 Data Analyst Agent")

if agent.df is None:
    st.info("Upload a CSV or Excel file in the sidebar, or use the sample data, to start.")
    st.stop()

with st.expander("Preview data" + (" (clean)" if agent.cleaning else ""), expanded=False):
    st.dataframe(agent.df.head(20), width="stretch")

if agent.cleaning:
    c = agent.cleaning
    with st.expander(f"🧹 Cleaning summary: {c['rows_before']} → {c['rows_after']} rows, "
                     f"{len(c['log'])} fixes", expanded=False):
        st.markdown("**What was fixed**")
        if c["log"]:
            st.dataframe(pd.DataFrame(c["log"]), width="stretch", hide_index=True)
        st.markdown("**Before / after** (only columns that changed, computed from the data)")
        st.dataframe(c["summary"], width="stretch", hide_index=True)
        st.download_button("Download clean data (.csv)", agent.df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="clean_data.csv", mime="text/csv")
        with st.popover("Cleaning code"):
            st.code(c["code"], language="python")

tab_ask, tab_report = st.tabs(["💬 Ask a question", "📄 Report"])


# ================== تاب الأسئلة ==================
# the note next to 👍 / 👎: tells the user whether the agent will remember this answer
MEMORY_NOTES = {
    "auto": "🧠 Remembered: this answer passed the automatic checks and will guide similar questions. "
            "👍 to prefer it, 👎 to forget it.",
    "approved": "✅ Approved by you: this method is used first for similar questions.",
    "forgotten": "🚫 Forgotten: this answer will not be reused.",
    "not_saved": "Not remembered: it did not pass the automatic checks. 👍 to save it anyway.",
}


def show_answer(r, q=None, key=None):
    if r.get("status") == "ERROR":  # the model call failed (e.g. Groq rate limit): not an answer
        st.error(r["explanation"])
        if r.get("daily_limit") and not own_key():
            st.info("The free demo used up today's Groq limit. Paste your own key in the sidebar to continue.")
        return
    if r["type"] != "analysis":
        rtl(r["explanation"])
        return
    if r["status"] == "FAILED":
        st.error(r["explanation"])
    else:
        rtl(r["explanation"])
        if r.get("chart") and os.path.exists(r["chart"]):
            st.image(r["chart"], width=600)
    label = "Code and raw result"
    if DEV and r.get("path"):
        label += "  ·  " + " → ".join(r["path"])
    if r["status"] == "FAILED":
        label += f"  ·  failed after {r.get('attempts', 1)} attempt(s)"
    elif r.get("attempts", 1) > 1:
        label += f"  ·  fixed itself after {r['attempts'] - 1} error(s)"
    with st.expander(label):
        st.code(r["code"], language="python")
        st.text(r["result"])
    if r["status"] == "OK" and agent.memory is not None and key is not None:
        # optional feedback: good answers are already remembered automatically when they pass the checks;
        # 👍 makes an answer preferred, 👎 removes it so it is never reused
        up, down, note = st.columns([1, 1, 10], vertical_alignment="center")
        if up.button("👍", key=f"up_{key}", help="Good answer: reuse this method for similar questions"):
            agent.remember(q)
            r["memory"] = "approved"
        if down.button("👎", key=f"down_{key}", help="Wrong answer: never reuse it"):
            agent.reject(q)
            r["memory"] = "forgotten"
        note.caption(MEMORY_NOTES.get(r.get("memory"), MEMORY_NOTES["not_saved"]))


with tab_ask:
    # the ask bar stays first; answers below it, newest on top
    with st.form("ask_form", clear_on_submit=True, border=False):
        q_col, b_col = st.columns([6, 1])
        question = q_col.text_input("Question", label_visibility="collapsed",
                                    placeholder="Ask anything about your data, e.g. What is the churn rate by contract type?")
        asked = b_col.form_submit_button("Ask", type="primary", width="stretch")
    if asked and question.strip() and spend():
        with st.spinner("Writing and running code..."):
            r = ask_graph(agent, graph, question.strip())
        if r.get("status") == "ERROR" and not r.get("daily_limit") and not own_key():
            st.session_state.used -= 1  # Groq failed (network, busy): do not charge the visitor
        st.session_state.qa.insert(0, {"q": question.strip(), "r": r})
        st.rerun()  # refresh the sidebar log with the new step

    if not st.session_state.qa:
        st.caption("Your questions and answers will appear here, newest first.")
    for item in st.session_state.qa:
        with st.container(border=True):
            st.markdown(f"**❓ {item['q']}**")
            if item.get("demo"):
                st.caption("Example answer, made earlier on this sample file")
            show_answer(item["r"], q=item["q"], key=None if item.get("demo") else abs(hash(item["q"])))


# ================== تاب التقرير ==================
with tab_report:
    st.caption("Reports use only results computed in this session. No numbers are estimated.")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Summary report")
        st.write("Summarizes the steps checked in the Analysis log.")
        picked = [i for i, s in enumerate(agent.steps) if st.session_state.get(pick_key(s))]
        if st.button("Write summary report", disabled=not picked, width="stretch") and spend():
            with st.spinner(f"Writing report from {len(picked)} steps..."):
                st.session_state.report = agent.report(selected=picked)

    with col2:
        st.subheader("Full auto report")
        st.write("The agent runs a standard analysis by itself, then writes the report.")
        options = ["(none)"] + list(agent.df.columns)
        guess = agent.guess_target()
        target = st.selectbox("Column to predict", options,
                              index=options.index(guess) if guess else 0,
                              help="Pre-selected when the agent recognizes a target column. "
                                   "Choose (none) for a descriptive report without a model.")
        steps_n = len(agent.auto_plan(None if target == "(none)" else target))
        st.caption(f"{steps_n} analysis steps will run"
                   + ("" if target != "(none)" else " (pick a column to add drivers and a model)"))
        if not own_key():
            st.caption("🔑 Needs your own Groq key: it runs about 10 model calls.")
        if st.button("Run full analysis", type="primary", width="stretch", disabled=not own_key()):
            with st.status("Running full analysis...", expanded=True) as status:
                def progress(i, total, q):
                    status.update(label=f"Step {i}/{total}")
                    st.write(f"{i}. {q}")

                def keep(q, r):  # each auto step also appears in the Ask tab, newest first
                    st.session_state.qa.insert(0, {"q": q, "r": r})
                st.session_state.report = agent.auto_report(
                    target=None if target == "(none)" else target, on_step=progress, on_result=keep)
                status.update(label="Analysis complete", state="complete")
            st.rerun()

    if st.session_state.report:
        st.divider()
        # show the report with each chart where the report placed it
        steps = agent.last_report_steps or agent.steps
        parts = CHART_MARK.split(st.session_state.report)  # text, step number, text, ...
        for k, part in enumerate(parts):
            if k % 2 == 0:
                if part.strip():
                    rtl(part)
            else:
                n = int(part)
                if 1 <= n <= len(steps) and steps[n - 1].get("chart") and os.path.exists(steps[n - 1]["chart"]):
                    st.image(steps[n - 1]["chart"], width=600, caption=f"Q{n}: {steps[n - 1]['question']}")
        d1, d2 = st.columns(2)
        d1.download_button("Download report with charts (.html)", build_html_report(agent).encode("utf-8"),
                           file_name="analysis_report.html", mime="text/html", type="primary",
                           width="stretch",
                           help="One file with every chart inside. Opens in any browser; print it to save as PDF.")
        d2.download_button("Download text only (.md)", CHART_MARK.sub("", st.session_state.report),
                           file_name="analysis_report.md", mime="text/markdown", width="stretch")
