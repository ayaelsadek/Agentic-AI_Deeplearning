# SCORE_LOG.md: one line per counted run, so the agent's real level can be followed over time.
#
# A counted run is the FIRST full run on data the agent has never seen:
#   - questions: a dataset marked "unseen": True in golden_sets.py / golden_train.py (eval.py)
#   - cleaning:  cleaning cases marked held_out (eval_cleaning.py, cleaning_cases_unseen.py)
# Lines are only added, never edited. A later run on the same data can be logged with --log-score and is
# marked "re-run (not a first try)", so the first-try score always stays visible.
# Held-out cleaning cases stay out of the cleaning learning loop until their first run is in this log.
import os
import re
from datetime import datetime

LOG_FILE = os.getenv("SCORE_LOG_FILE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "SCORE_LOG.md"))
HEADER = """# Score log

One line per counted run: the first full run on data the agent has never seen. Question scores come from
`eval.py` (kind **questions**), cleaning scores from `eval_cleaning.py` (kind **cleaning**). Lines are only
added, never edited. A later run on the same data is marked "re-run (not a first try)".

| Date | Kind | Agent version | Dataset | First-try score | Models | Note |
|---|---|---|---|---|---|---|
"""


def agent_version() -> str:
    """CHECKS_VERSION of data_analyst_agent.py, read from the file (no import, no API key needed)"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_analyst_agent.py")
    try:
        with open(path, encoding="utf-8") as f:
            m = re.search(r'^CHECKS_VERSION\s*=\s*"([^"]+)"', f.read(), re.MULTILINE)
        return m.group(1) if m else "?"
    except OSError:
        return "?"


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    """95% range for a share k/n (Wilson): with few questions the range is wide, and that is the honest score"""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def score_text(k: int, n: int, extra: str = "") -> str:
    lo, hi = wilson(k, n)
    return f"{k} of {n}" + (f" ({extra})" if extra else "") + f", 95% range {lo:.0%}-{hi:.0%}"


def total(kind: str, path: str = None) -> int:
    """how many questions (or cleaning cases) all counted first tries of this kind hold together"""
    n = 0
    for r in rows(path):
        m = re.match(r"\s*\d+ of (\d+)", r["score"])
        if r["kind"] == kind and m and not r["note"].startswith("re-run"):
            n += int(m.group(1))
    return n


def rows(path: str = None) -> list:
    """the logged lines as dicts"""
    path = path or LOG_FILE
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) == 7 and cells[0][:2] == "20":
                out.append(dict(zip(("date", "kind", "version", "dataset", "score", "models", "note"), cells)))
    return out


def counted(kind: str, name: str, path: str = None) -> bool:
    """has this dataset (questions) or cleaning case already had its counted first run?"""
    for r in rows(path):
        if r["kind"] == kind and name in [x.strip() for x in r["dataset"].split(",")]:
            return True
    return False


def append(kind: str, dataset: str, score: str, models: str = "", note: str = "", path: str = None) -> str:
    """add one line (the file and its header are made on first use); returns the line"""
    path = path or LOG_FILE
    clean = lambda x: str(x).replace("|", "/").replace("\n", " ").strip() or "-"
    line = (f"| {datetime.now().strftime('%Y-%m-%d')} | {kind} | {clean(agent_version())} | {clean(dataset)} | "
            f"{clean(score)} | {clean(models)} | {clean(note)} |\n")
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write(HEADER)
        f.write(line)
    return line
