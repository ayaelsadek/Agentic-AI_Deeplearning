# Anonymous error log for the developer (the public Space). One JSON line per failed question, printed to
# the Space's Logs tab (only the Space owner can open it). Nothing goes to a file or a database.
#
# What a line holds: the question CATEGORY (the rule groups, e.g. "charts, time", never the question
# text), the step that failed, the error TYPE and a scrubbed message, and the agent version.
# Never: the question, the answer, the code, the dataset, column names or any value from the data.
# Every quoted text and every number in the error message is replaced, and so is every column name.
import json
import re
import sys
from datetime import datetime, timezone

PREFIX = "APP_ERROR"


def scrub(message: str, columns=()) -> str:
    """the error message without anything from the data: quoted texts -> '…', numbers -> #, column names -> <col>"""
    text = str(message or "")
    for col in sorted({str(c) for c in columns if str(c).strip()}, key=len, reverse=True):
        text = text.replace(col, "<col>")
    text = re.sub(r"'[^']*'|\"[^\"]*\"", "'…'", text)
    text = re.sub(r"\d+(?:[.,]\d+)*", "#", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:160]


def record(category, step: str, error_type: str, message: str, version: str, columns=()) -> dict:
    """the one line that is logged (also returned, for tests)"""
    cats = sorted(c for c in (category or []) if c != "core") or ["general"]
    return {"time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "category": ", ".join(cats),
            "step": step, "error_type": re.sub(r"[^\w.]", "", str(error_type or "Error"))[:40],
            "error": scrub(message, columns), "version": version}


def log(category, step: str, error_type: str, message: str, version: str, columns=(), stream=None) -> dict:
    rec = record(category, step, error_type, message, version, columns)
    try:
        print(PREFIX, json.dumps(rec, ensure_ascii=False), file=stream or sys.stdout, flush=True)
    except Exception:
        pass  # logging must never break an answer
    return rec
