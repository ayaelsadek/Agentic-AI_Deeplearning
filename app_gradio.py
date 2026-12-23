# Gradio page for Owlyst, the data analyst agent (made for Hugging Face Spaces)
# run locally:   python app_gradio.py          then open http://localhost:7860
# Same agent, same LangGraph flow and sandbox as app.py (Streamlit); only the page is different.
import json
import os
import re
import tempfile
import uuid

import gradio as gr
import pandas as pd
from groq import Groq

from agent_graph import ask_graph, build_graph
from data_analyst_agent import MIN_STEPS_FOR_REPORT, DataAnalystAgent
from report_html import CHART_MARK, build_html_report
import anon_log
import multi_table
from usage_limits import DAILY_LIMIT, USER_LIMIT, Quota
try:  # agent_memory needs chromadb; without it memory is simply off, and the page must still start
    from agent_memory import SIGN_IN_NUDGE
except Exception:
    SIGN_IN_NUDGE = "Sign in to keep your questions and notes."

try:  # only present on ZeroGPU hardware: it refuses to start without one @spaces.GPU function
    import spaces

    @spaces.GPU
    def _zerogpu_check():  # never called: the agent uses Groq's servers, not this machine's GPU
        return None
except ImportError:  # CPU hardware or your own computer: nothing to do
    pass

OWNER_KEY = os.getenv("GROQ_API_KEY")  # your key: a Space secret, never in the code
FREE_QUESTIONS = int(os.getenv("FREE_QUESTIONS_PER_VISITOR", "5"))  # per signed-in user, per day (UTC)
FREE_PER_DAY = int(os.getenv("FREE_QUESTIONS_PER_DAY", "100"))      # everyone together, per day, on your key
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "20"))                    # bigger uploads are refused by Gradio
MAX_ROWS = int(os.getenv("MAX_ROWS", "200000"))
MAX_COLUMNS = int(os.getenv("MAX_COLUMNS", "300"))
HEAVY_JOBS = int(os.getenv("HEAVY_JOBS", "3"))    # questions, cleaning and reports running at once (each sandbox may use 3 GB)
QUEUE_SIZE = int(os.getenv("QUEUE_SIZE", "30"))   # visitors waiting in line; more get "too busy, try again"
QUOTA = Quota(per_user=FREE_QUESTIONS, per_day=FREE_PER_DAY)  # Supabase when set up, else RAM
DEMO_FILE = "demo/answers.json"  # made once with  python make_demo.py <data file>
# who may add methods to the shared memory: you. HF sets SPACE_AUTHOR_NAME on every Space.
MEMORY_OWNER = os.getenv("MEMORY_OWNER") or os.getenv("SPACE_AUTHOR_NAME")
# "Sign in with Hugging Face" only exists on a Space with  hf_oauth: true  (HF then sets OAUTH_CLIENT_ID).
# On your own computer there is no sign-in: memory is for the open tab only.
OAUTH_ON = bool(os.getenv("OAUTH_CLIENT_ID"))

MEMORY_NOTES = {
    "auto": "🧠 Remembered: this answer passed the automatic checks and will guide similar questions.",
    "approved": "✅ Approved by you: this method is used first for similar questions.",
    "forgotten": "🚫 Forgotten: this answer will not be reused.",
    "not_saved": "Not remembered: it did not pass the automatic checks. 👍 to save it anyway.",
    "refused": "🔑 Not remembered: it contains something that looks like an API key, and keys are never saved.",
    "shared": "⭐ Shared: the method (no results, no data values) now helps every visitor.",
    "not_shared": "Could not share this one (no code, a key found in it, or shared memory is off).",
    "cleared": "🗑️ All your memory is deleted.",
}
KEY_NOTE = ("🔒 Your key stays only in this browser session: it is never saved, logged or sent anywhere "
            "except Groq, and the analysis code never sees it. Tip: create a separate key and delete it "
            "when you are done. Free key: [console.groq.com/keys](https://console.groq.com/keys)")


# ================== one session per visitor ==================
# gr.State keeps a separate copy for every browser tab, so visitors never see each other's data
def new_session():
    return {"agent": None, "graph": None, "user_key": None, "charged": None, "last_q": None,
            "user": None, "owner": False, "mem_label": "", "tab": uuid.uuid4().hex[:12]}


def agent_of(s):
    if s["agent"] is None:
        a = DataAnalystAgent(api_key=s["user_key"] or OWNER_KEY or "no-key", language="Auto")
        a.chart_dir = os.path.join("charts", uuid.uuid4().hex[:12])  # each visitor: own chart folder
        # no file with questions or code on a public Space; failures go to the anonymous log instead
        a.failure_log, a.anon_errors = None, anon_log.log
        # anonymous: memory for this tab only. Signed in: that user's own memory. Never shared.
        s["mem_label"] = a.enable_memory(user=s["user"], private=True, owner=s["owner"])
        s["agent"], s["graph"] = a, build_graph(a)
    return s["agent"]


def end_session(s):
    """the tab closed (or sat idle too long): delete its RAM-only memory"""
    try:
        if s and s.get("agent") and s["agent"].memory:
            s["agent"].memory.close()
    except Exception:
        pass


def sign_in(s, profile=None):
    """runs when the page opens; profile is the visitor's Hugging Face account, or None"""
    user = getattr(profile, "username", None)
    if user != s["user"]:
        end_session(s)
        s.update(agent=None, graph=None, user=user, last_q=None)
    s["owner"] = bool(user and MEMORY_OWNER and user == MEMORY_OWNER)
    a = agent_of(s)
    label = s["mem_label"] if a.memory else "Memory is off."
    if not OAUTH_ON:
        label = label.replace(" " + SIGN_IN_NUDGE, "")
    return s, label, gr.update(visible=s["owner"]), gr.update(visible=bool(user and a.memory))


def sign_in_hf(s, profile: gr.OAuthProfile | None):
    """same, on the Space: Gradio fills profile because of this type hint"""
    return sign_in(s, profile)


# ================== free questions on your key ==================
# Counted per Hugging Face account per day, outside the browser tab, so reloading the page gives nothing new
# (usage_limits.py). On a Space, visitors who are not signed in get no free questions: they can still open the
# example answers or paste their own key. On your own computer there is no sign-in, so the tab is counted.
def quota_user(s):
    if s["user"]:
        return "hf:" + s["user"]
    return None if OAUTH_ON else "tab:" + s["tab"]


def spend(s):
    """call before every model call; returns an error text, or None when the call may go ahead"""
    s["charged"] = None
    if s["user_key"] or (OWNER_KEY and s["owner"]):  # the visitor's own key, or you on yours: not counted
        return None
    if not OWNER_KEY:
        return "⚠️ Add your Groq key (🔑 at the top) to ask questions."
    uid = quota_user(s)
    if uid is None:
        return (f"⚠️ Sign in with Hugging Face (button on the left) for {FREE_QUESTIONS} free questions a day, "
                "or paste your own free Groq key (🔑 at the top).")
    left = QUOTA.take(uid)
    if left == USER_LIMIT:
        return (f"⚠️ You used today's {FREE_QUESTIONS} free questions. Paste your own free Groq key (🔑 at the top) "
                "to keep going, or come back tomorrow.")
    if left == DAILY_LIMIT:
        return ("⚠️ The free demo is used up for today, for everyone. Paste your own free Groq key (🔑 at the top) "
                "to keep going.")
    if left < 0:
        return "⚠️ The free-question counter is not reachable right now. Paste your own key, or try again in a minute."
    s["charged"] = uid
    return None


def refund(s):
    """the model call failed (network, Groq busy): do not charge the visitor"""
    if s.get("charged"):
        QUOTA.give_back(s["charged"])
        s["charged"] = None


def key_status(s):
    if s["user_key"]:
        return "✅ Using your key: unlimited questions."
    if not OWNER_KEY:
        return "Paste a Groq key to ask questions. You can still try the example answers without one."
    if s["owner"]:
        return "✅ Signed in as the Space owner: your questions are not counted."
    uid = quota_user(s)
    if uid is None:
        return (f"Free demo: **sign in** for {FREE_QUESTIONS} free questions a day, or paste your own key. "
                "The example answers are free.")
    return (f"Free demo: **{QUOTA.left(uid)} of {FREE_QUESTIONS}** questions left today. "
            "Paste your key for more.")


# ================== key ==================
def use_key(key, s):
    key = (key or "").strip()
    try:
        Groq(api_key=key).models.list()  # one free call to check the key
    except Exception:
        return s, key_status(s) + "\n\n❌ This key did not work. Check it at console.groq.com/keys.", ""
    s["user_key"] = key
    agent_of(s).use_api_key(key)
    return s, key_status(s), ""  # empty the box so the key is not left on screen


def remove_key(s):
    s["user_key"] = None
    if s["agent"]:
        s["agent"].use_api_key(OWNER_KEY or "no-key")
    return s, key_status(s)


# ================== data ==================
# the owl logo is embedded (OWL_LOGO_JPG at the end of this file), so it shows even when owl-logo.png was not
# uploaded next to the app; it is also written to a temp file for the browser-tab icon
LOGO = os.path.join(tempfile.gettempdir(), "owl-logo-96.jpg")

HELP = {  # who does what: one line under each action
    "data": "Your file stays in this session only. The agent reads it; nothing is uploaded anywhere else.",
    "clean": "Fixed, tested code trims spaces, merges values that differ only by letter case and converts number "
             "and date columns. No model call, so it is free. Doubtful fixes (repeated rows, placeholders, possible "
             "typos) are listed as suggestions: tick or untick them and apply. You can undo it.",
    "tables": "Every sheet of an Excel file is read. Tables with the same columns are stacked; a smaller table "
              "(products, customers...) is joined to the main one by a matching key column. You can change it.",
    "ask": "The agent writes Python for your question, runs it in a sandbox, checks the result (fixed rules + a "
           "reviewer model), then explains it in plain words. Every number comes from the code.",
    "log": "Every answer is added here. Tick the ones the report should use.",
    "report": "Writes a one-page report from the ticked answers only. No numbers are estimated.",
}
FLOW = "**1** Load data → **2** Clean *(optional)* → **3** Ask → **4** Report"


def refresh(s):
    """everything on the page that depends on the data: sidebar data line, buttons, issues, the analysis log,
    and the main area (empty message or preview + cleaning summary)"""
    a = agent_of(s)
    has = a.df is not None
    c = getattr(a, "cleaning", None) or {}
    info = (f"**{a.df.shape[0]:,} rows × {a.df.shape[1]} columns**" + ("  ·  cleaned ✓" if c else "")) if has \
        else "No data loaded yet."
    notes = list(a.notes or []) if has else []
    steps = list(getattr(a, "steps", []) or [])
    icon = {"OK": "✅ ", "LOW": "⚠️ "}
    choices = [(icon.get(st["status"], "❌ ") + st["question"][:70], i) for i, st in enumerate(steps)]
    picked = [i for i, st in enumerate(steps) if st["status"] == "OK"]
    clean_file = None
    sugs = c.get("suggestions") or []
    if c:
        clean_file = os.path.join(tempfile.mkdtemp(), "clean_data.csv")
        a.df.to_csv(clean_file, index=False, encoding="utf-8-sig")
    return (info,
            gr.update(visible=has and not c), gr.update(visible=bool(c)),
            gr.update(visible=has, label=f"⚠️ Data issues found ({len(notes)})"),
            "\n".join(f"- {n}" for n in notes) if notes else "No issues found.",
            gr.update(choices=choices, value=picked, visible=bool(steps)),
            gr.update(visible=not steps and has),
            gr.update(visible=not has), gr.update(visible=has),
            gr.update(label="🔍 Preview data" + (" (clean)" if c else "") + " · first 20 rows"),
            a.df.head(20) if has else None,
            gr.update(visible=bool(c), label=(f"🧹 Cleaning summary: {c.get('rows_before', 0):,} → "
                                              f"{c.get('rows_after', 0):,} rows, {len(c.get('log') or [])} fixes") if c else "🧹 Cleaning summary"),
            pd.DataFrame(c.get("log") or []) if c else None,
            c.get("summary") if c else None,
            c.get("code") or "",
            clean_file,
            gr.update(choices=[(("⭐ " if x["recommended"] else "") + x["text"][:220], x["id"]) for x in sugs],
                      value=[x["id"] for x in sugs if x.get("applied")], visible=bool(sugs)),
            gr.update(visible=bool(sugs))) + tables_view(a)


NO_TABLE = "(none: use table A alone)"


def tables_view(a):
    """the 🔗 Tables box: shown when the upload held 2+ tables (sheets or files): how they were combined, and
    the pickers to use one table alone or join two by hand"""
    names = a.table_names() if hasattr(a, "table_names") else []
    plan = getattr(a, "table_plan", None) or {}
    files = getattr(a, "files", None) or []
    if len(getattr(a, "tables", None) or {}) < 2:
        return (gr.update(visible=False), gr.update(visible=False), "", gr.update(), gr.update(), gr.update(),
                gr.update())
    picked = getattr(a, "picked_files", None)
    # one checkbox per file (no sheets: a file with 12 monthly sheets is still one line); hidden for one file
    box = gr.update(visible=len(files) > 1, value=list(range(len(files))) if picked is None else picked,
                    choices=[(f"{f['name']} ({f['sheets']} sheets, {f['rows']:,} rows)" if f["sheets"] > 1
                              else f"{f['name']} ({f['rows']:,} rows)", i) for i, f in enumerate(files)])
    head = (gr.update(visible=True, label=f"🔗 Tables ({len(names)})"), box)
    sizes = ", ".join(f"{multi_table._i(n)} ({len(d):,} rows)" for n, d in a.tables_in_use().items())
    how = "\n".join(f"- {x}" for x in plan.get("log") or []) if a.df is not None else ""
    main = plan.get("main") if plan.get("main") in names else names[0]
    joins = plan.get("joins") or []
    joined = joins[0]["table"] if joins and joins[0]["table"] in names else None
    # the join in use is shown in the pickers only when it was made on table A itself (not on a stacked block)
    direct = bool(joined) and plan.get("main") == main and joins[0]["left"] in multi_table.tidy(a.tables[main])[0].columns
    joined = joined if direct else None
    unsure = [x for x in plan.get("doubtful") or [] if x["table"] in names and plan.get("main") == main]
    if not joined and unsure:  # a join left out to be safe: ready in the pickers, one click to use it
        u = unsure[0]
        return head + (f"**Tables:** {sizes}\n\n**Now used:**\n{how}",
                       gr.update(choices=names, value=main), gr.update(choices=[NO_TABLE] + names, value=u["table"])) \
            + key_choices(a, main, u["table"], (u["left"], u["right"]))
    keys = key_choices(a, main, joined if direct else None, (joins[0]["left"], joins[0]["right"]) if direct else None)
    return head + (f"**Tables:** {sizes}\n\n**Now used:**\n{how}",
                   gr.update(choices=names, value=main),
                   gr.update(choices=[NO_TABLE] + names, value=joined or NO_TABLE)) + keys


def too_big(a):
    """the free Space's limit, checked after every load or new way of combining tables"""
    if a.df is not None and (len(a.df) > MAX_ROWS or a.df.shape[1] > MAX_COLUMNS):
        rows, cols = a.df.shape
        a.df = None  # too big for the free Space: every question would be slow and could run out of memory
        return (f"❌ This data has {rows:,} rows and {cols} columns. The limit here is {MAX_ROWS:,} rows and "
                f"{MAX_COLUMNS} columns. Upload a sample or a filtered copy.")
    return ""


def load_file(files, s):
    """one or more files; every sheet of an Excel file is read (multi_table.py combines them)"""
    a = agent_of(s)
    if not files:
        return s, [], ""
    files = files if isinstance(files, list) else [files]
    paths = [f if isinstance(f, str) else f.name for f in files]
    msg = a.load_files([(p, "csv" if p.lower().endswith(".csv") else "excel", multi_table.file_name(p))
                        for p in paths])
    big = too_big(a)
    if big:
        return s, [], big
    return s, [], ("" if a.df is not None else f"❌ {msg}")  # new data: no old answers


def table_keys(ta, tb, s):
    return key_choices(agent_of(s), ta, tb)


def key_choices(a, ta, tb, picked=None):
    """the key columns of the two picked tables: `picked` (left, right) when given, else the best matching pair"""
    tables = a.tables_in_use() if hasattr(a, "tables_in_use") else {}
    if ta not in tables:
        return gr.update(choices=[], value=None), gr.update(choices=[], value=None)
    l = multi_table.tidy(tables[ta])[0]
    if tb not in tables or tb == ta:
        return gr.update(choices=multi_table.key_order(l), value=None), gr.update(choices=[], value=None)
    r = multi_table.tidy(tables[tb])[0]
    k = [{"left": picked[0], "right": picked[1]}] if picked else multi_table.find_keys(l, r)
    return (gr.update(choices=multi_table.key_order(l), value=str(k[0]["left"]) if k else None),
            gr.update(choices=multi_table.key_order(r), value=str(k[0]["right"]) if k else None))


def use_files(picked, s):
    """the file checklist: combine again from the ticked files only"""
    a = agent_of(s)
    if not getattr(a, "tables", None):
        return s, gr.update(), "Load data first."
    try:
        a.use_tables("auto", files=list(picked or []))
    except Exception as e:
        return s, gr.update(), f"❌ {e}"
    return s, [], too_big(a)


def use_tables(how, ta, tb, ka, kb, s):
    """the user's pick: "auto", or table A alone, or A joined with B on the picked keys"""
    a = agent_of(s)
    if not a.table_names():
        return s, gr.update(), "Load data first."
    try:
        if how == "auto":
            a.use_tables("auto")
        elif not tb or tb == NO_TABLE or tb == ta:
            a.use_tables("only", left=ta)
        else:
            if not ka or not kb:
                return s, gr.update(), "❌ Pick the key column of both tables."
            cols = lambda n: {str(c): c for c in multi_table.tidy(a.tables_in_use()[n])[0].columns}
            a.use_tables("join", left=ta, right=tb, left_key=cols(ta)[ka], right_key=cols(tb)[kb])
    except Exception as e:
        return s, gr.update(), f"❌ {e}"
    return s, [], too_big(a)  # new table: answers made on the old one are no longer valid


def load_demo(s):
    a = agent_of(s)
    with open(DEMO_FILE, encoding="utf-8") as f:
        demo = json.load(f)
    a.load_data(demo["data"], "csv")
    return s, [card(it["q"], it["r"], example=True) for it in demo["items"]][::-1], ""  # newest first


def clean(s):
    a = agent_of(s)
    if a.df is None:
        return s, [], "Load data first."
    if getattr(a, "cleaning", None):
        return s, gr.update(), ""
    c = a.clean_data()  # hybrid: fixed code + the recommended suggestions, no model call, so nothing is spent
    if c["status"] != "OK":
        return s, gr.update(), f"❌ Cleaning failed: {c.get('error', '')[-300:]}"
    return s, [], ""  # answers made on the raw data are no longer valid


def apply_suggestions(picked, s):
    """clean again from the raw data with the suggestions the user ticked"""
    a = agent_of(s)
    if a.df is None:
        return s, [], "Load data first."
    c = a.clean_data(apply=list(picked or []))
    if c["status"] != "OK":
        return s, gr.update(), f"❌ Cleaning failed: {c.get('error', '')[-300:]}"
    return s, [], ""


def undo(s):
    agent_of(s).undo_cleaning()
    return s, [], ""


def set_language(lang, s):
    agent_of(s).language = lang
    return s


# ================== questions: one card per answer, newest first ==================
_LABEL = re.compile(r"^\s*\*\*[^*\n]{1,25}[:：]\*\*\s*")
def split_answer(text: str):
    """(short answer, explanation). The explainer starts with one line "**Answer:** ..." (any language);
    without it, the first sentence is the short answer."""
    text = (text or "").strip()
    m = re.search(r"(?m)^\s*\*\*[^*\n]{1,25}[:：]\*\*", text)
    if m and m.start() > 0 and len(text[:m.start()]) < 400:  # a notice (low confidence) above the answer line
        head, body = text[:m.start()].strip(), text[m.start():]
        short, rest = split_answer(body)
        return head + "\n\n" + short, rest
    if _LABEL.match(text):
        body = _LABEL.sub("", text, count=1)
        parts = re.split(r"\n\s*\n", body, maxsplit=1)
        if len(parts) == 1:  # no blank line: the first line is the answer
            parts = body.split("\n", 1)
        return parts[0].strip(), (parts[1].strip() if len(parts) > 1 else "")
    parts = re.split(r"(?<=[.!?؟])\s+", text, maxsplit=1)
    return parts[0].strip(), (parts[1].strip() if len(parts) > 1 else "")


def card(question, r, example=False):
    """everything one answer card shows (plain data, so it can live in gr.State)"""
    status, kind = r.get("status"), r.get("type")
    text = r.get("explanation") or ""
    note = ""
    if status == "ERROR":
        short, rest = text, ""
        if r.get("daily_limit"):
            note = "The free demo used up today's Groq limit. Paste your own key to continue."
    elif kind == "analysis" and status == "FAILED":
        short, rest = "❌ " + text, ""
    else:
        short, rest = split_answer(text)
    chart = r.get("chart") if r.get("chart") and os.path.exists(r["chart"]) else None
    return {"id": uuid.uuid4().hex[:8], "q": question, "short": short, "rest": rest, "note": note,
            "steps": steps_line(r),
            "chart": chart, "code": r.get("code") or "", "result": str(r.get("result") or "")[:3000],
            "example": example, "can_rate": kind == "analysis" and status == "OK" and not example}




STEP_NAMES = {"write_code": "wrote the code", "run_code": "ran it in the sandbox", "check": "checked it (fixed rules)",
              "self_check": "reviewed it", "explain": "explained it", "failed": "stopped honestly", "words": "answered in words",
              "general": "answered in words", "report": "wrote the report"}
CONF = {"high": "🟢 high", "medium": "🟡 medium", "low": "🔴 low"}


def steps_line(r) -> str:
    """who did what for this answer, from the steps the question really went through (no extra call)"""
    path = [p for p in (r.get("path") or []) if p != "route"]
    if not path:  # an older saved answer: only the number of tries is known
        return ""
    out = []
    for p in path:
        if p == "fix_code" or (p == "run_code" and "ran it in the sandbox" in out):
            continue
        name = STEP_NAMES.get(p)
        if name:
            out.append(name)
    conf = (r.get("confidence") or {}).get("confidence")
    return "🛠️ " + " → ".join(out) + (f" · confidence {CONF[conf]}" if conf in CONF else "")


def ask(question, cards, s):
    a = agent_of(s)
    question = (question or "").strip()
    if not question:
        return s, cards, "", ""
    if a.df is None:
        return s, cards, question, "Load a file or try the sample data first."
    err = spend(s)
    if err:
        return s, cards, question, err
    r = ask_graph(a, s["graph"], question)
    if r.get("status") == "ERROR" and not r.get("daily_limit"):
        refund(s)  # Groq failed (network, busy): do not charge the visitor
    s["last_q"] = question if r.get("status") == "OK" and r.get("type") == "analysis" else None
    note = MEMORY_NOTES.get(r.get("memory"), "") if s["last_q"] and a.memory else ""
    return s, [card(question, r)] + list(cards), "", note


def rate(question, up, s):
    """👍 / 👎 on one card"""
    a = agent_of(s)
    if not a.memory:
        return "Memory is off."
    try:
        if up:
            return MEMORY_NOTES["approved"] if a.remember(question) else MEMORY_NOTES["refused"]
        a.reject(question)
    except Exception as e:  # e.g. Supabase not reachable: the answer itself is still fine
        return f"Memory is not reachable right now ({type(e).__name__})."
    return MEMORY_NOTES["forgotten"]


def share_method(s):
    """owner only (the button is hidden for everyone else, and share() checks again)"""
    a = agent_of(s)
    if not s["owner"] or not s["last_q"]:
        return "Ask a question first."
    return MEMORY_NOTES["shared"] if a.share(s["last_q"]) else MEMORY_NOTES["not_shared"]


def forget_all(s):
    a = agent_of(s)
    if not a.memory:
        return "Memory is off."
    try:
        a.memory.clear()
    except Exception as e:
        return f"Memory is not reachable right now ({type(e).__name__})."
    return MEMORY_NOTES["cleared"]


def clear_log(s):
    a = agent_of(s)
    a.steps, s["last_q"] = [], None
    return s, []


# ================== report ==================
def write_report(picked, s):
    a = agent_of(s)
    if a.df is None:
        return "Load data first.", None, []
    picked = sorted(int(i) for i in (picked or []) if 0 <= int(i) < len(a.steps))
    ok = sum(a.steps[i]["status"] == "OK" for i in picked)
    if ok < MIN_STEPS_FOR_REPORT and not s["user_key"]:
        return (f"Tick at least {MIN_STEPS_FOR_REPORT} answered questions in the Analysis log first (you have {ok}). "
                "With your own key the agent can run the missing analysis by itself."), None, []
    err = spend(s)
    if err:
        return err, None, []
    text = a.report(selected=picked if ok >= MIN_STEPS_FOR_REPORT else None)
    if text.startswith("⚠️"):
        return text, None, []
    steps = a.last_report_steps or a.steps
    charts = []
    for n in CHART_MARK.findall(text):
        n = int(n)
        if 1 <= n <= len(steps) and steps[n - 1].get("chart") and os.path.exists(steps[n - 1]["chart"]):
            charts.append((steps[n - 1]["chart"], f"Q{n}: {steps[n - 1]['question']}"))
    out = os.path.join(tempfile.mkdtemp(), "analysis_report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(build_html_report(a))
    return CHART_MARK.sub(lambda m: f"_(chart Q{m.group(1)} below)_", text), out, charts


# the owl logo, 96 x 96 JPEG (from space/owl-logo.png), embedded so it never depends on an uploaded file
OWL_LOGO_JPG = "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"
try:
    import base64 as _b64
    with open(LOGO, "wb") as _f:
        _f.write(_b64.b64decode(OWL_LOGO_JPG))
except Exception:
    LOGO = None


# ================== the page ==================
CSS = """
html, body { overflow-y: auto !important; height: auto !important; }
.gradio-container { overflow: visible !important; max-width: 100% !important; width: 100% !important;
  padding-left: 16px !important; padding-right: 16px !important; }
.busy { display: flex; align-items: center; gap: 10px; padding: 8px 12px; font-size: 0.95em;
  color: var(--body-text-color-subdued); }
.busy .spin { flex: 0 0 18px; width: 18px; height: 18px; box-sizing: border-box; border: 3px solid #cbd5e1;
  border-top-color: #3b82f6; border-radius: 50%; animation: owl-spin 0.8s linear infinite; }
@keyframes owl-spin { to { transform: rotate(360deg); } }
#key-status p { margin: 0; font-size: 0.92em; }
.prose p, .prose li, .message p, .message li { unicode-bidi: plaintext; text-align: start; }
.answer-card { border-left: 4px solid var(--color-accent); margin-bottom: 10px; }
.card-text { padding: 4px 12px; }
.short-answer { padding: 2px 12px 6px; }
.short-answer p { font-size: 1.08em; font-weight: 600; color: var(--body-text-color); margin: 0; }
.steps-line p { font-size: 0.82em; color: var(--body-text-color-subdued); padding: 0 12px; margin: 2px 0; }
.help p { font-size: 0.8em; line-height: 1.35; color: var(--body-text-color-subdued); margin: 0; }
.step-title h3 { margin: 6px 0 0; font-size: 1.02em; }
#brand { display: flex; align-items: center; gap: 12px; margin: 0; }
#brand img { width: 56px; height: 56px; border-radius: 12px; }
#brand h1 { margin: 0; font-size: 1.6em; }
#brand .sub { font-size: 0.92em; color: var(--body-text-color-subdued); }
#flow p { margin: 0; font-size: 0.92em; }
#side { background: var(--background-fill-secondary); border-radius: 12px; padding: 10px; gap: 8px; }
#preview { font-size: 0.8em; }
#preview td, #preview th { padding: 4px 8px !important; }
"""
THEME = gr.themes.Soft(primary_hue="blue", secondary_hue="sky", spacing_size="sm", radius_size="md")
PRIVATE = {"api_visibility": "private"}  # the page only: nothing can be called from a script with your key


def brand_html() -> str:
    return (f'<div id="brand"><img src="data:image/jpeg;base64,{OWL_LOGO_JPG}" alt="Owl logo"><div>'
            '<h1>Owlyst</h1><div class="sub">Your sharp-eyed data analyst. Upload a table and ask in English or '
            'Arabic: Owlyst writes the Python, runs it in a safe sandbox, checks its own work and explains the '
            'answer in plain words.</div></div></div>')


def busy_html(text: str) -> str:
    return f'<div class="busy"><div class="spin"></div><div>{text}</div></div>'


with gr.Blocks(title="Owlyst · data analyst agent", fill_width=True) as demo:
    s = gr.State(None, time_to_live=6 * 3600, delete_callback=end_session)
    cards = gr.State([])  # the answers on the page, newest first

    gr.HTML(brand_html())
    gr.Markdown(FLOW, elem_id="flow")
    with gr.Row(equal_height=False):
        # left column = the steps (a normal column, not a fixed sidebar: a fixed one stopped the page from
        # scrolling inside the Space's frame). On a phone it stacks above the answers.
        with gr.Column(scale=1, min_width=290, elem_id="side"):
            status = gr.Markdown(key_status(new_session()), elem_id="key-status")
            with gr.Accordion("🔑 Your API key", open=not OWNER_KEY):
                key_box = gr.Textbox(placeholder="gsk_...", type="password", show_label=False)
                with gr.Row():
                    key_btn = gr.Button("Use my key", size="sm")
                    key_rm = gr.Button("Remove my key", size="sm")
                gr.Markdown(KEY_NOTE, elem_classes="help")
            lang = gr.Radio(["Arabic", "English", "Auto"], value="Auto", label="Answer language",
                            info="Auto answers in the language of your question.")

            gr.Markdown("### 1. Data", elem_classes="step-title")
            upload = gr.UploadButton("📂 Upload CSV or Excel files", file_types=[".csv", ".xlsx", ".xls"],
                                     file_count="multiple", variant="secondary", size="md")
            gr.Markdown("One or more files (.csv, .xlsx or .xls), up to "
                        f"{MAX_FILE_MB} MB each and {MAX_ROWS:,} rows. " + HELP["data"] + " " + HELP["tables"],
                        elem_classes="help")
            demo_btn = gr.Button("👀 Try it on sample data (free)", size="sm", visible=os.path.exists(DEMO_FILE))
            data_busy = gr.HTML(busy_html("Loading the data…"), visible=False)
            info = gr.Markdown("No data loaded yet.")
            data_msg = gr.Markdown()
            with gr.Accordion("🔗 Tables", open=True, visible=False) as tables_acc:
                files_box = gr.CheckboxGroup([], label="Files to use", visible=False,
                                             info="Untick a file to leave it out. Table A and B below offer only "
                                                  "the ticked files.")
                tables_md = gr.Markdown()
                with gr.Row():
                    tbl_a = gr.Dropdown([], label="Table A (the main one)")
                    tbl_b = gr.Dropdown([], label="Join with table B")
                with gr.Row():
                    key_a = gr.Dropdown([], label="Key column in A")
                    key_b = gr.Dropdown([], label="Key column in B")
                with gr.Row():
                    tables_btn = gr.Button("Use this", size="sm")
                    auto_btn = gr.Button("Combine automatically", size="sm")
            clean_btn = gr.Button("🧹 Clean data", variant="primary", visible=False)
            undo_btn = gr.Button("↩️ Undo cleaning", size="sm", visible=False)
            sugg = gr.CheckboxGroup(choices=[], label="Suggested fixes (ticked = applied, ⭐ = recommended)",
                                    visible=False)
            apply_btn = gr.Button("Apply ticked fixes", size="sm", visible=False)
            gr.Markdown(HELP["clean"], elem_classes="help")
            with gr.Accordion("⚠️ Data issues found", open=False, visible=False) as issues_acc:
                issues = gr.Markdown()

            gr.Markdown("### 2. Analysis log", elem_classes="step-title")
            log_empty = gr.Markdown("Every answer you get is added here.", elem_classes="help", visible=False)
            log = gr.CheckboxGroup(choices=[], label="Answers (ticked = used in the report)", visible=False)
            clear_btn_log = gr.Button("Clear log", size="sm")

            if OAUTH_ON:
                gr.LoginButton(size="sm")
            mem_status = gr.Markdown(elem_classes="help")
            with gr.Row():
                share_btn = gr.Button("⭐ Share newest method", size="sm", visible=False)
                clear_btn = gr.Button("🗑️ Delete my memory", size="sm", visible=False)

        # ---------------- main area ----------------
        with gr.Column(scale=3, min_width=340):
            with gr.Column(visible=True) as empty:
                gr.Markdown("### 👈 Start with step 1\nUpload a CSV or Excel file, or try the sample data. "
                            "Then (optionally) clean it, ask questions, and write a report.")
            with gr.Column(visible=False) as main:
                with gr.Accordion("🔍 Preview data", open=False) as preview_acc:
                    preview = gr.Dataframe(interactive=False, wrap=False, max_chars=20, max_height=280,
                                           elem_id="preview")
                with gr.Accordion("🧹 Cleaning summary", open=False, visible=False) as clean_acc:
                    gr.Markdown("**What was fixed**")
                    clean_log = gr.Dataframe(interactive=False, wrap=True, max_chars=80, max_height=260)
                    gr.Markdown("**Before / after** (only the columns that changed, computed from the data)")
                    clean_summary = gr.Dataframe(interactive=False, wrap=False, max_chars=40, max_height=260)
                    clean_file = gr.File(label="Download clean data (.csv)")
                    with gr.Accordion("Cleaning code", open=False):
                        clean_code = gr.Code(language="python")

                with gr.Tabs():
                    with gr.Tab("💬 Ask a question"):
                        with gr.Row(equal_height=True):
                            q = gr.Textbox(placeholder="Ask anything about your data, e.g. Which city pays the highest "
                                                       "median stipend?", show_label=False, scale=6, container=False)
                            ask_btn = gr.Button("Ask", variant="primary", scale=1, min_width=90)
                        gr.Markdown(HELP["ask"], elem_classes="help")
                        ask_busy = gr.HTML(busy_html("Thinking: writing the code, running it and checking it…"),
                                           visible=False)
                        mem_note = gr.Markdown()

                        @gr.render(inputs=cards)
                        def show_cards(items):
                            if not items:
                                gr.Markdown("_Your questions and answers appear here, newest first._")
                            for c in items:
                                with gr.Group(elem_classes="answer-card"):
                                    gr.Markdown(f"**❓ {c['q']}**" + ("  \n_Example answer, made earlier on this sample "
                                                                      "file_" if c["example"] else ""), elem_classes="card-text")
                                    gr.Markdown(c["short"], elem_classes="short-answer")
                                    if c["chart"]:
                                        gr.Image(c["chart"], show_label=False, interactive=False, height=300)
                                    if c["rest"]:
                                        gr.Markdown(c["rest"], elem_classes="card-text")
                                    if c["note"]:
                                        gr.Markdown(f"_{c['note']}_", elem_classes="card-text")
                                    if c.get("steps"):
                                        gr.Markdown(c["steps"], elem_classes="steps-line")
                                    if c["code"]:
                                        with gr.Accordion("Code and raw result", open=False):
                                            gr.Code(c["code"], language="python", label="Code")
                                            gr.Code(c["result"], language=None, label="Raw result")
                                    if c["can_rate"]:
                                        with gr.Row():
                                            up = gr.Button("👍", size="sm", scale=0, min_width=56)
                                            down = gr.Button("👎", size="sm", scale=0, min_width=56)
                                        up.click(lambda st, qq=c["q"]: rate(qq, True, st), [s], [mem_note], **PRIVATE)
                                        down.click(lambda st, qq=c["q"]: rate(qq, False, st), [s], [mem_note], **PRIVATE)

                    with gr.Tab("📄 Report"):
                        gr.Markdown(HELP["report"], elem_classes="help")
                        rep_btn = gr.Button("Write report", variant="primary")
                        rep_busy = gr.HTML(busy_html("Writing the report…"), visible=False)
                        rep_text = gr.Markdown()
                        rep_charts = gr.Gallery(show_label=False, columns=2, height="auto")
                        rep_file = gr.File(label="Report with charts (.html)")

    VIEW = [info, clean_btn, undo_btn, issues_acc, issues, log, log_empty, empty, main, preview_acc, preview,
            clean_acc, clean_log, clean_summary, clean_code, clean_file, sugg, apply_btn,
            tables_acc, files_box, tables_md, tbl_a, tbl_b, key_a, key_b]
    demo.load(new_session, None, [s], **PRIVATE) \
        .then(sign_in_hf if OAUTH_ON else sign_in, [s], [s, mem_status, share_btn, clear_btn], **PRIVATE) \
        .then(refresh, [s], VIEW, **PRIVATE) \
        .then(key_status, [s], [status], **PRIVATE)  # the free questions depend on who signed in
    key_btn.click(use_key, [key_box, s], [s, status, key_box], **PRIVATE)
    key_box.submit(use_key, [key_box, s], [s, status, key_box], **PRIVATE)
    key_rm.click(remove_key, [s], [s, status], **PRIVATE)
    lang.change(set_language, [lang, s], [s], **PRIVATE)
    show, hide = (lambda: gr.update(visible=True)), (lambda: gr.update(visible=False))
    def busy(trigger, fn, inputs, outputs, spinner, *after):
        """show the spinner, do the work, hide it (also after an error), then the follow-up steps"""
        e = trigger(show, None, [spinner], show_progress="hidden", **PRIVATE) \
            .then(fn, inputs, outputs, show_progress="minimal", concurrency_id="agent",
                  concurrency_limit=HEAVY_JOBS, **PRIVATE) \
            .then(hide, None, [spinner], show_progress="hidden", **PRIVATE)
        for f, i, o in after:
            e = e.then(f, i, o, **PRIVATE)
    busy(upload.upload, load_file, [upload, s], [s, cards, data_msg], data_busy, (refresh, [s], VIEW))
    busy(files_box.input, use_files, [files_box, s], [s, cards, data_msg], data_busy, (refresh, [s], VIEW))
    for picker in (tbl_a.input, tbl_b.input):
        picker(table_keys, [tbl_a, tbl_b, s], [key_a, key_b], **PRIVATE)
    busy(tables_btn.click, lambda ta, tb, ka, kb, s: use_tables("pick", ta, tb, ka, kb, s),
         [tbl_a, tbl_b, key_a, key_b, s], [s, cards, data_msg], data_busy, (refresh, [s], VIEW))
    busy(auto_btn.click, lambda s: use_tables("auto", None, None, None, None, s), [s], [s, cards, data_msg],
         data_busy, (refresh, [s], VIEW))
    busy(demo_btn.click, load_demo, [s], [s, cards, data_msg], data_busy, (refresh, [s], VIEW))
    busy(clean_btn.click, clean, [s], [s, cards, data_msg], data_busy, (refresh, [s], VIEW),
         (key_status, [s], [status]))
    undo_btn.click(undo, [s], [s, cards, data_msg], **PRIVATE).then(refresh, [s], VIEW, **PRIVATE)
    busy(apply_btn.click, apply_suggestions, [sugg, s], [s, cards, data_msg], data_busy, (refresh, [s], VIEW))
    for trigger in (ask_btn.click, q.submit):
        busy(trigger, ask, [q, cards, s], [s, cards, q, mem_note], ask_busy, (refresh, [s], VIEW),
             (key_status, [s], [status]))
    clear_btn_log.click(clear_log, [s], [s, cards], **PRIVATE).then(refresh, [s], VIEW, **PRIVATE)
    share_btn.click(share_method, [s], [mem_note], **PRIVATE)
    clear_btn.click(forget_all, [s], [mem_note], **PRIVATE)
    busy(rep_btn.click, write_report, [log, s], [rep_text, rep_file, rep_charts], rep_busy,
         (key_status, [s], [status]))

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4, max_size=QUEUE_SIZE).launch(
        css=CSS, theme=THEME, favicon_path=LOGO, footer_links=["gradio", "settings"],  # no "Use via API"
        allowed_paths=["charts", "demo"], max_file_size=f"{MAX_FILE_MB}mb")

