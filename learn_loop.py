# The learning loop: the agent learns from its own eval failures, with a gate.
#
#   python learn_loop.py --dataset horror                 run the set with lessons, learn, verify, report
#   python learn_loop.py --from eval_results/horror_20261213-0810.json   learn from a saved run (no new asking)
#   python learn_loop.py --dataset horror --budget 80     stop verifying when about 80 model calls are used
#   python learn_loop.py --rules                          list the rules and their status (no calls)
#   python test_learn_loop.py                             the whole loop with a fake model: no API quota
#   python learn_loop.py --cleaning [--mode model]        the cleaning loop (clean_loop.py)
#
# What happens, in order:
#   1. RUN       the questions are asked with lessons and rules on (dev_lessons.py, like eval.py --learn).
#   2. DIAGNOSE  each wrong answer gets ONE failure class from a fixed list, from signals the code already gives
#                (no model call): empty filter, mixed units, mixed formats, "no value" words, what a row is,
#                same value written two ways, a reviewer issue. A system failure (quota, 429...) is never a lesson.
#   3. RULE      a failure class + a data fact becomes a candidate RULE, written from a fixed template, e.g.
#                "Column `budget` mixes units ($ 913, £ 97...). Never add or compare across units...".
#                A rule is keyed by the KIND of fact, not by the question's words or the column name, so on any
#                other data with the same kind of fact it is shown with that data's own column.
#   4. VERIFY    the candidate is tested: the failed question(s) again with the rule (must now pass), then a
#                sample of regression questions and held-out questions (none may go from pass to fail).
#                Pass -> "active". Otherwise -> "rejected". Every step is written down as evidence.
#   5. TRACK     an active rule shown later: helped (answer right) or repeated (same class again). Shown twice
#                with the same mistake and never helped -> rejected.
#   6. PROMOTE   an active rule that helped 3+ times becomes a PROPOSAL: proposals/<rule>.md with a draft fixed
#                check and a draft test made from the real failure. A person reviews it; only then is it code.
#   7. REPORT    eval_results/loop_<set>_<time>.md: failures by class, rules made / kept / rejected, proposals,
#                calls used, and the failures it could not classify (for a person).
#
# What stays human: answer keys and new questions, merging any proposal into the code, release approval.
# The loop never edits helpers.py, answer_checks.py, data_analyst_agent.py, sandbox.py or the golden sets.
# Rules live in learned_rules.json (or LEARNED_RULES_FILE). The app never loads them: only promoted code reaches it.
import argparse
import ast
import difflib
import json
import os
import re
import sys
import time
from datetime import datetime

import pandas as pd

try:  # Arabic text in a Windows console
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

MIN_SHARE, MIN_ROWS = 0.02, 5     # a detector fires only on a pattern this common
PROMOTE_AFTER = 3                  # helped this many times -> a proposal for fixed code
DROP_AFTER = 2                     # shown this many times, same class each time, never helped -> rejected
MAX_RULES_SHOWN = 3

# ================================================================== 1. data facts (data-agnostic detectors)
# Each fact: {"kind", "column", "detail", "counts": {...}, "examples": [...]} . They look at the SHAPE of the
# values (tokens, formats, statistics), never at a column's meaning, so they work on data never seen before.

PLACEHOLDER_WORDS = {
    "n/a", "na", "n.a.", "none", "null", "nil", "nan", "-", "--", "---", "?", "??", "unknown", "not known",
    "not rated", "unrated", "not provided", "not available", "not applicable", "not specified", "unspecified",
    "tbd", "tba", "pending", "missing", "no data", "no value", "blank", "empty", "undefined", "#n/a",
    "لا يوجد", "غير معروف", "غير متوفر", "غير محدد", "لا ينطبق",
}
_NUM = re.compile(r"[-+]?\d[\d,٬]*(?:[.٫]\d+)?")
_DATEISH = re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}",
                      re.IGNORECASE)


def _text_values(s: pd.Series, limit: int = 20000) -> pd.Series:
    v = s.dropna()
    if len(v) > limit:
        v = v.sample(limit, random_state=0)
    return v.astype(str).str.strip()


def _common(counts: dict, n: int) -> dict:
    """only patterns common enough to matter"""
    return {k: c for k, c in counts.items() if c >= MIN_ROWS and c / max(n, 1) >= MIN_SHARE}


def _unit_signature(v: str) -> str:
    """'AUD 30,000' -> 'AUD'; '₹ 10,000 - 15,000 /month' -> '₹ /month'; '42%' -> '%'; '1.2K' -> 'K'"""
    rest = _NUM.sub(" ", v)
    rest = re.sub(r"[\s\-–—:,.()]+", " ", rest).strip()
    return re.sub(r"\b([A-Za-z]{3,})s\b", r"\1", rest).lower()  # 'Months' = 'month': plural and case are not units


def _shape(v: str) -> str:
    """'26-Oct-12' -> '9-a-9', '2017' -> '9', '1,234.5' -> '9' (runs collapsed)"""
    out = re.sub(r"\d[\d,٬]*(?:[.٫]\d+)?", "9", v)  # '29.85' and '97' are both just a number
    out = re.sub(r"[^\W\d_]+", "a", out)
    return re.sub(r"\s+", " ", out)


def detect_mixed_units(col: str, v: pd.Series) -> list:
    has_num = v.str.contains(r"\d")
    if has_num.mean() < 0.6 or v.str.len().median() > 40 or v[has_num].str.contains(_DATEISH).mean() > 0.5:
        return []
    sigs = v[has_num].map(_unit_signature)
    sigs = sigs[(sigs.str.len() <= 15) & (sigs.str.count(" ") <= 1)]  # a unit is short; 'b s c l' is a list
    common = _common(sigs.value_counts().to_dict(), len(v))
    real = {k: c for k, c in common.items() if k}  # "" = a bare number
    if len(real) >= 2 or (len(real) == 1 and "" in common and common[""] >= MIN_ROWS):
        counts = dict(sorted(common.items(), key=lambda x: -x[1])[:8])
        detail = ", ".join(f"{k or 'no unit'} {c}" for k, c in counts.items())
        return [{"kind": "mixed_units", "column": col, "detail": detail, "counts": counts,
                 "examples": [v[sigs.index[sigs == k][0]] for k in list(counts)[:4]]}]
    return []


def detect_mixed_formats(col: str, v: pd.Series) -> list:
    if v.str.len().median() > 25 or not v.str.contains(r"\d").mean() > 0.6:
        return []
    shapes = v.map(_shape)
    counts = shapes.value_counts()
    if counts.size < 2 or counts.head(3).sum() / len(v) < 0.9:  # many shapes = free text, not a format mix
        return []
    common = _common(counts.head(3).to_dict(), len(v))
    if len(common) < 2:
        return []
    ex = {k: v[shapes == k].iloc[0] for k in common}
    detail = ", ".join(f"'{ex[k]}' {c}" for k, c in common.items())
    return [{"kind": "mixed_formats", "column": col, "detail": detail, "counts": {ex[k]: c for k, c in common.items()},
             "examples": list(ex.values())}]


def detect_placeholders(col: str, v: pd.Series) -> list:
    low = v.str.lower()
    hits = low[low.isin(PLACEHOLDER_WORDS)].value_counts().to_dict()
    # a few text tokens inside a mostly-number column are placeholders too ("Unknown" among ages)
    num = pd.to_numeric(v.str.replace(r"[,$€£₹%\s]", "", regex=True), errors="coerce")
    if num.notna().mean() >= 0.8:
        other = low[num.isna()].value_counts()
        if 0 < other.size <= 5:
            hits.update(other.to_dict())
    hits = _common(hits, len(v))
    if not hits:
        return []
    orig = {k: v[low == k].iloc[0] for k in hits}
    detail = ", ".join(f"'{orig[k]}' {c}" for k, c in hits.items())
    return [{"kind": "placeholder", "column": col, "detail": detail, "counts": {orig[k]: c for k, c in hits.items()},
             "examples": list(orig.values())}]


def _norm_name(x: str) -> str:
    return re.sub(r"[\W_]+", "", str(x).lower())


def detect_name_variants(col: str, v: pd.Series) -> list:
    counts = v.value_counts()
    if not 2 <= counts.size <= 500 or counts.size > 0.5 * len(v):
        return []
    if v.str.contains(r"\d").mean() > 0.6 or v.str.contains(r"[,|;]").mean() > 0.5:
        return []  # amounts ('$10,000' / '£10,000') and lists ('Crime, Drama') are not spellings of one name
    groups = {}
    for name in counts.index:
        groups.setdefault(_norm_name(name), []).append(name)
    pairs = [g for g in groups.values() if len(g) > 1]
    names = [n for n in counts.index if len(str(n)) >= 4][:200]
    for i, a in enumerate(names):  # near spellings ("Recieved" / "Received")
        for b in names[i + 1:]:
            if re.sub(r"\d", "", a) == re.sub(r"\d", "", b):
                continue  # '2 Months' / '12 Months' differ only in a number: different values, not spellings
            if _norm_name(a) != _norm_name(b) and difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() >= 0.92:
                pairs.append([a, b])
    if not pairs:
        return []
    pairs = pairs[:5]
    detail = "; ".join(" / ".join(f"'{n}'" for n in g) for g in pairs)
    return [{"kind": "name_variants", "column": col, "detail": detail, "counts": {}, "examples": pairs}]


_QTY = re.compile(r"(^|_|\b)(qty|quantity|units?|count|pieces|pcs)(\b|_|$)", re.IGNORECASE)
_ID = re.compile(r"(^|_|\b)(id|no|num|number|invoice|order|ref)(\b|_|$)|id$", re.IGNORECASE)


def _money(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(r"[^\d.\-]", "", regex=True), errors="coerce")


def _is_text(s: pd.Series) -> bool:
    """text column under pandas 1, 2 (object) and 3 (str dtype)"""
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def detect_grain(df: pd.DataFrame) -> list:
    """what one row is: lines of a repeated ID, and a price that is a line total vs a unit price"""
    facts, n = [], len(df)
    for c in df.columns:
        if _ID.search(str(c)) and 0.05 * n < df[c].nunique() < 0.95 * n:
            facts.append({"kind": "repeated_id", "column": str(c),
                          "detail": f"{df[c].nunique():,} distinct `{c}` over {n:,} rows", "counts": {}, "examples": []})
    from column_words import says  # English or Arabic names (الكمية, عدد العقارات)
    qty = [c for c in df.columns if (_QTY.search(str(c)) or says("qty", c) or says("count", c))
           and pd.api.types.is_numeric_dtype(df[c])]
    items = [c for c in df.columns if _is_text(df[c]) and 2 < df[c].nunique() < 0.2 * n
             and _money(df[c]).notna().mean() < 0.5]  # a price column with few values is not an item
    for q in qty[:1]:
        for p in df.columns:
            if p == q or p in items:
                continue
            price = _money(df[p]) if _is_text(df[p]) else df[p]
            if not pd.api.types.is_numeric_dtype(price) or price.notna().mean() < 0.8:
                continue
            for it in items[:3]:
                unit = price[df[q] == 1].groupby(df[it][df[q] == 1]).median()
                many = df[q] > 1
                u = df.loc[many, it].map(unit)
                r = (price[many] / u).dropna()
                qq = df.loc[r.index, q]
                if len(r) < 20:
                    continue
                total = int(((r / qq - 1).abs() < 0.15).sum())
                each = int(((r - 1).abs() < 0.15).sum())
                if max(total, each) >= 0.6 * len(r):
                    kind = "line_total" if total > each else "unit_price"
                    facts.append({"kind": kind, "column": str(p), "detail": f"`{p}` with `{q}` (by `{it}`): "
                                  f"{total} of {len(r)} lines with {q} > 1 match {q} x unit price, {each} match the unit price",
                                  "counts": {"line_total": total, "unit_price": each}, "examples": [], "qty": str(q)})
                    break
            if any(f["kind"] in ("line_total", "unit_price") for f in facts):
                break
    return facts


_NAME_STOP = {"name", "names", "type", "code", "date", "value", "values", "count", "total", "number", "with",
              "from", "the", "and", "for", "per", "data", "info", "text", "desc", "description", "status", "flag"}


def _name_words(c: str) -> set:
    return {w for w in re.split(r"[^a-z]+", str(c).lower()) if len(w) >= 4 and w not in _NAME_STOP}


def detect_similar_columns(df: pd.DataFrame) -> list:
    """two text columns whose names share a word ('country_of_bean_origin' / 'specific_bean_origin_or_bar_name'):
    a question that says 'origin' fits both, and picking the wrong one gives a confident wrong answer"""
    def is_label(c):  # names or categories, not amounts or dates written as text
        v = _text_values(df[c], 5000)
        return not v.empty and v.str.contains(r"\d").mean() < 0.5

    text = [c for c in df.columns if _is_text(df[c]) and df[c].nunique() > 1 and is_label(c)]
    facts = []
    for i, a in enumerate(text):
        for b in text[i + 1:]:
            shared = _name_words(a) & _name_words(b)
            if not shared:
                continue
            va, vb = set(df[a].dropna().astype(str).str.strip()), set(df[b].dropna().astype(str).str.strip())
            top = set(df[a].value_counts().head(20).index.astype(str)) | set(df[b].value_counts().head(20).index.astype(str))
            if len({x for x in top if x in va and x in vb}) < 2:
                continue  # look-alike names but different kinds of values: not easy to confuse
            na, nb = df[a].nunique(), df[b].nunique()
            gen, spec = (a, b) if na <= nb else (b, a)

            def show(c):
                top = df[c].value_counts().head(3).index
                return f"`{c}` ({df[c].nunique():,} values, e.g. " + ", ".join(str(x)[:25] for x in top) + ")"
            facts.append({"kind": "similar_columns", "column": str(gen), "other": str(spec),
                          "word": sorted(shared)[0], "detail": f"{show(gen)} and {show(spec)} both look like "
                          f"'{' '.join(sorted(shared))}'", "counts": {}, "examples": [str(gen), str(spec)]})
    return facts[:4]


_PREFIX = re.compile(r"^\s*\d+\s*[-:]\s*")  # '4- B,S,C,L': a count in front of the list


def detect_code_list(col: str, s: pd.Series) -> list:
    """a column of short codes in a list ('B,S,C,L'): the agent must see which codes exist before it can
    answer about one ('S*' = a sweetener other than sugar). Also says how many rows are empty."""
    v = _text_values(s)
    if v.empty or v.str.len().median() > 40:
        return []
    body = v.str.replace(_PREFIX, "", regex=True)
    if body.str.contains(r"[,;|]").mean() < 0.5:
        return []
    tok = body.str.split(r"\s*[,;|]\s*").explode().str.strip()
    tok = tok[tok != ""]
    if tok.empty or (tok.str.len() <= 3).mean() < 0.9 or not 3 <= tok.nunique() <= 40:
        return []
    counts = tok.value_counts()
    empty = int(s.isna().sum() + (s.astype(str).str.strip() == "").sum())
    detail = ", ".join(f"{k} {c:,}" for k, c in counts.head(15).items()) + f" (rows with no value: {empty:,})"
    return [{"kind": "code_list", "column": col, "detail": detail, "counts": counts.head(15).to_dict(),
             "examples": list(v.head(2)), "empty": empty}]


def own_facts(df: pd.DataFrame) -> list:
    facts = []
    for c in df.columns:
        s = df[c]
        if not (s.dtype == object or pd.api.types.is_string_dtype(s)):
            continue
        v = _text_values(s)
        if v.empty:
            continue
        units = detect_mixed_units(str(c), v)
        facts += units
        if not units:
            facts += detect_mixed_formats(str(c), v)
        facts += detect_placeholders(str(c), v)
        facts += detect_name_variants(str(c), v)
        facts += detect_code_list(str(c), s)
    return facts + detect_grain(df) + detect_similar_columns(df)


def data_facts(df: pd.DataFrame) -> list:
    """the fixes thread may build column facts in answer_checks.py; use them when they exist, else ours"""
    try:
        from answer_checks import column_facts  # noqa: F401  (built elsewhere; same fact shape expected)
        ext = column_facts(df)
        if not (isinstance(ext, list) and all(isinstance(f, dict) and "kind" in f and "column" in f for f in ext)):
            ext = []
    except Exception:
        ext = []
    try:
        own = own_facts(df)
    except Exception:
        own = []  # facts are help, never a reason to stop
    have = {(f["kind"], f["column"]) for f in ext}
    return ext + [f for f in own if (f["kind"], f["column"]) not in have]


# ================================================================== 2. diagnose: one failure class per failure
# Each class has a rule TEMPLATE. {col}, {detail}, {qty}, {entity} come from the CURRENT data's fact when shown.
CLASSES = {
    "empty_filter": {"fact": "any", "text":
        "A filter or text match can keep 0 rows when letters, spaces or spelling differ. Compare text "
        "case-insensitively on both sides (e.g. .str.contains(x, case=False) or has_item), check the filtered "
        "table is not empty, and if it is, put the closest real values in the result instead of 0 or NaN."},
    "mixed_units": {"fact": "mixed_units", "text":
        "Column `{col}` mixes units ({detail}). Never add, average or compare values across units: keep one "
        "unit and say which (with how many rows it has), or group by unit. Never print one unit over mixed values."},
    "mixed_formats": {"fact": "mixed_formats", "text":
        "Column `{col}` is written in several formats ({detail}). Read every format, not only the most common "
        "one, and put in the result how many rows could not be read."},
    "placeholder": {"fact": "placeholder", "text":
        "Column `{col}` uses words that mean 'no value' ({detail}). Count them as missing together with "
        "blanks, and say how many there are."},
    "line_total": {"fact": "line_total", "text":
        "`{col}` is already the total of its line ({detail}): add it up for revenue, never multiply it by `{qty}`."},
    "unit_price": {"fact": "unit_price", "text":
        "`{col}` is the price of ONE unit ({detail}): revenue is `{col}` x `{qty}`, never the plain sum of `{col}`."},
    "repeated_id": {"fact": "repeated_id", "text":
        "Rows are lines, not whole records: {detail}. Count distinct `{col}` when the question counts orders, "
        "invoices or customers, and call rows 'lines'."},
    "wrong_column": {"fact": "similar_columns", "text":
        "Some columns look alike: {detail}. Before you group, filter or rank, check which one holds what the "
        "question names (look at a few values of each), use that one, and say in the answer which column you used."},
    "explore_only": {"fact": "any", "text":
        "Your code must always end by setting `result`. Never answer with print() only: if you need to look at "
        "values first (for example the codes in a column), find them AND compute the answer in the same code, "
        "and put both in `result`.{extra}"},
    "name_variants": {"fact": "name_variants", "text":
        "Column `{col}` writes the same value in more than one way ({detail}). Merge them before counting or "
        "ranking, and say which you merged."},
}
NEEDS_PERSON = "needs a person"  # failures the fixed signals cannot place: listed in the report, never a rule


def columns_used(code: str, columns) -> list:
    code = str(code or "")
    return [str(c) for c in columns if re.search(r"""['"]""" + re.escape(str(c)) + r"""['"]""", code)]


def _empty_signal(row: dict) -> bool:
    res = str(row.get("result") or "")
    conf = json.dumps(row.get("confidence") or {}).lower()
    zero = re.search(r"'(?:n|count|rows|total\w*|n_\w+|\w*_rows|\w*count\w*)':\s*0\b", res)
    return bool(zero or re.search(r":\s*nan\b", res) or "matched no row" in res.lower()
                or re.search(r"zero rows|no rows|0 rows|case[- ]mismatch|matches nothing|empty", conf))


def _missing_names(row: dict) -> list:
    m = re.search(r"names not found:\s*(\[.*?\])", str(row.get("detail", "")))
    try:
        return [str(x) for x in ast.literal_eval(m.group(1))] if m else []
    except Exception:
        return []


def _column_with(df, names) -> tuple:
    """the text column that holds most of the expected names -> (column, how many rows)"""
    if df is None or not names:
        return None, 0
    best, hits = None, 0
    for c in df.columns:
        if not _is_text(df[c]):
            continue
        v = df[c].astype(str).str.strip()
        n = int(v.isin(names).sum()) or int(v.str.contains("|".join(map(re.escape, names)), regex=True).sum() > 0)
        if n > hits:
            best, hits = str(c), n
    return best, hits


def _evidence(row: dict, facts: list, used: set, df) -> str:
    """for 'needs a person': what the loop could see, so a person starts from evidence, not from zero"""
    bits = []
    names = _missing_names(row)
    if names:
        c, n = _column_with(df, names)
        bits.append(f"expected names {names} " + (f"are in `{c}` ({n:,} rows)" if c else "are in no column"))
    bits.append("code uses " + (", ".join(f"`{c}`" for c in sorted(used)) or "no column by name"))
    on = [f"{f['kind']} on `{f['column']}`" for f in facts if f["column"] in used]
    if on:
        bits.append("data facts on those columns: " + ", ".join(on))
    bits.append(f"grader: {str(row.get('detail', ''))[:120]}")
    issues = (row.get("confidence") or {}).get("issues") or []
    if issues:
        bits.append("reviewer: " + ", ".join(map(str, issues))[:160])
    return "; ".join(bits)


def classify(row: dict, facts: list, columns, df=None) -> dict:
    """-> {"cls", "fact" (or None), "evidence"}; cls None = a system failure (never a lesson)"""
    from dev_lessons import is_system_failure
    detail = f"{row.get('detail', '')} {row.get('explanation', '')[:300]}"
    if row.get("status") in ("ERROR",) or (row.get("grade") == "crashed" and is_system_failure(detail)):
        return {"cls": None, "fact": None, "evidence": "system failure (quota, network or model): not a lesson"}
    code, used = row.get("code") or "", set(columns_used(row.get("code"), columns))
    on_used = [f for f in facts if f["column"] in used]

    def pick(kind):
        return next((f for f in on_used if f["kind"] == kind), None)

    # never set `result` (often: looked at the data with print() and stopped there)
    if "EmptyResult" in str(row.get("detail", "")) + str(row.get("result", "")) and \
            not re.search(r"^\s*result\s*=", code, re.MULTILINE):
        how = "printed values and stopped" if "print(" in code else "never set it"
        return {"cls": "explore_only", "fact": pick("code_list"), "evidence": f"the code {how}: no `result`"}

    # the expected names live in another column than the one the code used
    names = _missing_names(row)
    if names and df is not None:
        right, hits = _column_with(df, names)
        if right and right not in used and hits:
            near = next((f for f in facts if f["kind"] == "similar_columns"
                         and {f["column"], f.get("other")} & {right} and {f["column"], f.get("other")} & used), None)
            wrong = sorted(used)[0] if used else "?"
            fact = near or {"kind": "similar_columns", "column": right, "other": wrong, "word": "",
                            "detail": f"`{right}` and `{wrong}`", "counts": {}, "examples": [right, wrong]}
            return {"cls": "wrong_column", "fact": fact,
                    "evidence": f"expected names {names} are in `{right}` ({hits:,} rows); the code used "
                                f"{', '.join(f'`{c}`' for c in sorted(used)) or 'another column'}"}

    # the sandbox's own run warnings (fixes thread, version 2026-12-13.2): 'ZeroMatch:', 'MixedUnits:', 'LossyParse:'
    warn = " ".join(map(str, row.get("warnings") or [])) + " " + str(row.get("result") or "")
    if "ZeroMatch:" in warn:
        return {"cls": "empty_filter", "fact": None, "evidence": "the sandbox warned ZeroMatch: a filter kept 0 rows"}
    for tag, kind in (("MixedUnits:", "mixed_units"), ("LossyParse:", "mixed_formats")):
        if tag in warn and pick(kind):
            f = pick(kind)
            return {"cls": kind, "fact": f, "evidence": f"the sandbox warned {tag} on `{f['column']}`"}
    if _empty_signal(row):
        return {"cls": "empty_filter", "fact": None, "evidence": "a filter kept 0 rows or the result is NaN"}
    lt = pick("line_total")
    if lt and re.search(rf"""['"]{re.escape(lt.get('qty', ''))}['"]\]?\s*\*|\*\s*\w*\[?['"]{re.escape(lt.get('qty', ''))}['"]""", code):
        return {"cls": "line_total", "fact": lt, "evidence": f"the code multiplies `{lt['column']}` by `{lt.get('qty')}`"}
    up = pick("unit_price")
    if up and not re.search(r"\*", code) and re.search(r"\.sum\(", code):
        return {"cls": "unit_price", "fact": up, "evidence": f"the code sums `{up['column']}` without x `{up.get('qty')}`"}
    for kind, why in (("mixed_units", "the code uses a column that mixes units"),
                      ("mixed_formats", "the code converts a column written in several formats"),
                      ("placeholder", "the code uses a column with 'no value' words")):
        f = pick(kind)
        if f:
            return {"cls": kind, "fact": f, "evidence": f"{why}: `{f['column']}` ({f['detail'][:120]})"}
    f = pick("name_variants")
    if f and "names not found" in str(row.get("detail", "")):
        return {"cls": "name_variants", "fact": f, "evidence": f"names missing and `{f['column']}` has variants"}
    f = pick("repeated_id")
    if f and re.search(r"len\(d(f)?\)|\.shape\[0\]|\.size\(\)", code):
        return {"cls": "repeated_id", "fact": f, "evidence": f"the code counts rows while `{f['column']}` repeats"}
    return {"cls": NEEDS_PERSON, "fact": None, "evidence": _evidence(row, facts, used, df)}


# ================================================================== 3. the rule book
class RuleBook:
    def __init__(self, path: str = None):
        self.path = path or os.getenv("LEARNED_RULES_FILE", "learned_rules.json")
        self.rules = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                self.rules = {r["id"]: r for r in json.load(f)}

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(list(self.rules.values()), f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)

    @staticmethod
    def rule_id(cls: str) -> str:
        return "rule:" + cls

    def candidate(self, cls: str, failure: dict) -> dict:
        rid, now = self.rule_id(cls), time.strftime("%Y-%m-%d %H:%M:%S")
        r = self.rules.get(rid)
        if r is None:
            r = self.rules[rid] = {"id": rid, "cls": cls, "fact_kind": CLASSES[cls]["fact"], "template": CLASSES[cls]["text"],
                                   "status": "candidate", "failures": [], "verify": [], "shown": 0, "helped": 0,
                                   "repeated": 0, "promoted": None, "created": now, "updated": now}
        r["failures"] = (r["failures"] + [failure])[-10:]
        r["updated"] = now
        return r

    @staticmethod
    def render(rule: dict, fact: dict = None) -> str:
        f = fact or {}
        extra = ""
        if f.get("kind") == "code_list":
            extra = f" Column `{f['column']}` holds short codes: {str(f.get('detail', ''))[:200]}."
        detail_len = 400 if f.get("kind") == "similar_columns" else 160
        return rule["template"].format(col=f.get("column", "?"), detail=str(f.get("detail", ""))[:detail_len],
                                       qty=f.get("qty", "quantity"), entity="records", extra=extra)

    def applicable(self, facts: list, force=()) -> list:
        """(rule, fact) pairs to show for this data: active rules (and forced candidates) whose kind of fact is here"""
        out = []
        for r in self.rules.values():
            if not (r["status"] == "active" or r["id"] in force):
                continue
            if r["fact_kind"] == "any":
                out.append((r, next((f for f in facts or [] if f["kind"] == "code_list"), None)
                            if r["cls"] == "explore_only" else None))
                continue
            same = [f for f in facts or [] if f["kind"] == r["fact_kind"]]
            if r["fact_kind"] == "similar_columns" and len(same) > 1:  # show every look-alike pair, not one
                same = [dict(same[0], detail="; ".join(x["detail"] for x in same[:3]))]
            f = same[0] if same else None
            if f:
                out.append((r, f))
        out.sort(key=lambda x: (x[0]["id"] not in force, -x[0]["helped"]))
        return out[:MAX_RULES_SHOWN]

    def as_lessons(self, facts: list, step: str = "code", force=()) -> list:
        """the shape dev_lessons.LessonBook.prompt_text prints"""
        if step != "code":
            return []
        return [{"id": r["id"], "rule": True, "reason": self.render(r, f), "question": "", "step": "code"}
                for r, f in self.applicable(facts, force)]

    def track(self, shown_ids, cls, passed: bool) -> list:
        """after a normal (non-verification) answer: did the rules shown help? returns rules newly rejected"""
        dropped = []
        for rid in dict.fromkeys(i for i in shown_ids if str(i).startswith("rule:")):
            r = self.rules.get(rid)
            if not r or r["status"] != "active":
                continue
            r["shown"] += 1
            if passed:
                r["helped"] += 1
            elif cls == r["cls"]:
                r["repeated"] += 1
                if r["helped"] == 0 and r["repeated"] >= DROP_AFTER:
                    r["status"] = "rejected"
                    r["why"] = "shown twice, same mistake both times, never helped"
                    dropped.append(rid)
        return dropped


# ================================================================== the loop
def _grade_row(spec, q, raw, answer, keys):
    from answer_checks import all_checks
    from eval import grade
    r = {"id": q["id"], "q": q["q"], "kind": q.get("kind", "value"), "key": keys[q["id"]],
         **{k: answer.get(k) for k in ("type", "status", "attempts", "code", "result", "explanation", "chart",
                                      "wording", "llm_calls", "confidence", "models")}}
    r["grade"], r["detail"] = grade(q, r["key"], r)
    try:
        r["checks"] = all_checks(r, raw)
    except Exception:
        r["checks"] = []
    return r


def _passed(row) -> bool:
    return row.get("grade") in ("exact", "close")


class Loop:
    def __init__(self, datasets=None, rules: RuleBook = None, lesson_store=None, agent_factory=None,
                 out_dir: str = "eval_results", proposals_dir: str = "proposals", budget: int = 120,
                 regression_sets=None, sample_regression: int = 4, sample_heldout: int = 2, log=print):
        if datasets is None:
            from golden_sets import DATASETS
            datasets = DATASETS
        # unseen sets are never used to make or check rules before their first run is counted in SCORE_LOG.md
        # (that would be tuning on the test); after it, they are ordinary data
        import score_log
        self.locked_unseen = [n for n, sp in datasets.items() if sp.get("unseen") and not score_log.counted("questions", n)]
        datasets = {n: sp for n, sp in datasets.items() if n not in self.locked_unseen}
        self.datasets, self.rules, self.lesson_store = datasets, rules or RuleBook(), lesson_store
        self.agent_factory = agent_factory or self._real_agent
        self.out_dir, self.proposals_dir, self.budget, self.log = out_dir, proposals_dir, budget, log
        self.regression_sets = regression_sets or [n for n in datasets if not n.startswith("train_")
                                                   and n not in ("chipotle", "horror", "chocolate")]
        self.sample_regression, self.sample_heldout = sample_regression, sample_heldout
        self.calls, self._loaded, self.report = 0, {}, {"failures": [], "rules": [], "verify": [], "promoted": [],
                                                       "tracked": [], "skipped": []}

    # ---- data and agents
    @staticmethod
    def _real_agent():
        from data_analyst_agent import DataAnalystAgent
        a = DataAnalystAgent()
        a.language, a.memory = "Auto", None
        return a

    def load(self, name):
        if name not in self._loaded:
            from eval import compute_key, load_csv, prepare_file
            spec = self.datasets[name]
            path = prepare_file(spec, spec["file"])
            raw = load_csv(path)
            keys = {q["id"]: compute_key(spec["helpers"], q, raw) for q in spec["questions"]}
            self._loaded[name] = (spec, path, raw, keys, data_facts(raw))
        return self._loaded[name]

    def agent_for(self, name, force=()):
        from dev_lessons import LessonBook
        spec, path, raw, keys, facts = self.load(name)
        a = self.agent_factory()
        a.load_data(path, "excel" if str(path).lower().endswith((".xlsx", ".xls")) else "csv")
        a.lessons = LessonBook(self.lesson_store, model_notes=None)
        a.lessons.rules, a.lessons.facts, a.lessons.force_rules = self.rules, facts, set(force)
        return a

    def ask(self, agent, name, q):
        spec, path, raw, keys, facts = self.load(name)
        agent.start_question() if hasattr(agent, "start_question") else None
        answer = agent.ask(q["q"])
        self.calls += int(answer.get("llm_calls") or 0)
        row = _grade_row(spec, q, raw, answer, keys)
        row["shown"] = list(getattr(agent, "lessons_shown", []) or [])
        return row, answer

    # ---- 1-3: run, diagnose, candidate rules
    def run(self, name: str, ids=None, rows=None) -> dict:
        from dev_lessons import is_held_out
        spec, path, raw, keys, facts = self.load(name)
        self.report.update({"dataset": name, "facts": facts, "started": datetime.now().strftime("%Y-%m-%d %H:%M")})
        if rows is None:  # ask now, with lessons and rules on
            rows, agent = [], self.agent_for(name)
            for q in spec["questions"]:
                if ids and q["id"] not in ids:
                    continue
                row, answer = self.ask(agent, name, q)
                row["held_out"] = is_held_out(q["id"])
                agent.finish_lessons(q["q"], answer, correct=_passed(row), eval_detail=row["detail"],
                                     learn=not row["held_out"])
                rows.append(row)
                self.log(f"  {q['id']} {row['grade']:<7} {row['detail'][:80]}")
                if answer.get("daily_limit"):
                    self.report["skipped"].append("stopped: daily limit")
                    break
        self.report["rows"] = [{k: r.get(k) for k in ("id", "grade", "detail", "held_out")} for r in rows]
        new = {}
        for r in rows:
            d = classify(r, facts, raw.columns, raw) if not _passed(r) else {"cls": "passed"}
            self.rules.track(r.get("shown", []), d["cls"], _passed(r))
            if _passed(r):
                continue
            self.report["failures"].append({"id": r["id"], **{k: d[k] for k in ("cls", "evidence")},
                                            "held_out": bool(r.get("held_out"))})
            if d["cls"] in (None, NEEDS_PERSON) or r.get("held_out"):
                continue  # system failures, unclassified failures and held-out questions never make rules
            fail = {"dataset": name, "id": r["id"], "q": r["q"], "detail": r["detail"], "evidence": d["evidence"],
                    "code": (r.get("code") or "")[:2000], "fact": d["fact"]}
            rule = self.rules.candidate(d["cls"], fail)
            if rule["status"] in ("candidate", "rejected") and rule["id"] not in new:
                rule["status"] = "candidate"
                new[rule["id"]] = rule
        self.rules.save()
        self.report["rules"] = list(new)
        return new

    # ---- 4: verify
    def _baseline_ok(self, name, qid) -> bool:
        """the last saved eval result for this question passed (so a fail with the rule is a regression)"""
        import glob
        files = sorted(glob.glob(os.path.join(self.out_dir, f"{name}_*.json")))
        for fpath in reversed(files):
            try:
                with open(fpath, encoding="utf-8") as f:
                    for r in json.load(f).get("results", []):
                        if r.get("id") == qid:
                            return _passed(r)
            except Exception:
                continue
        return None

    def _sample(self, kind: str, rule) -> list:
        """regression: questions from the regression sets, data with the rule's kind of fact first.
        held-out: questions that never write lessons, from any set."""
        from dev_lessons import is_held_out
        names = self.regression_sets if kind == "regression" else list(self.datasets)
        want = self.sample_regression if kind == "regression" else self.sample_heldout
        picked, failed_ids = [], {f["id"] for f in rule["failures"]}
        ranked = sorted(names, key=lambda n: 0 if self._has_kind(n, rule["fact_kind"]) else 1)
        pools = []
        for n in ranked:
            pools.append([(n, q) for q in self.datasets[n]["questions"]
                          if q["id"] not in failed_ids and "XGBoost" not in q["q"]
                          and (kind == "heldout") == bool(is_held_out(q["id"]))])
        while len(picked) < want and any(pools):  # round robin: spread the sample over datasets
            for pool in pools:
                if pool and len(picked) < want:
                    picked.append(pool.pop(0))
        return picked

    def _has_kind(self, name, kind) -> bool:
        if kind == "any":
            return True
        try:
            return any(f["kind"] == kind for f in self.load(name)[4])
        except Exception:
            return False

    def verify(self, rule: dict) -> bool:
        ev = {"when": time.strftime("%Y-%m-%d %H:%M"), "failed": [], "regression": [], "heldout": []}
        # (a) the failed question(s) again, with the candidate forced into the prompt: they must now pass
        for f in rule["failures"][-2:]:
            if self.calls >= self.budget:
                ev["stopped"] = "budget"
                break
            q = next(q for q in self.datasets[f["dataset"]]["questions"] if q["id"] == f["id"])
            row, _ = self.ask(self.agent_for(f["dataset"], force={rule["id"]}), f["dataset"], q)
            ev["failed"].append({"id": q["id"], "grade": row["grade"], "rule_shown": rule["id"] in row["shown"]})
        fixed = bool(ev["failed"]) and all(x["grade"] in ("exact", "close") for x in ev["failed"])
        # (b) regression + held-out samples: nothing that passed before may fail with the rule
        broke = []
        if fixed:
            for kind in ("regression", "heldout"):
                for n, q in self._sample(kind, rule):
                    if self.calls >= self.budget:
                        ev["stopped"] = "budget"
                        break
                    row, _ = self.ask(self.agent_for(n, force={rule["id"]}), n, q)
                    base = self._baseline_ok(n, q["id"])
                    if base is None:  # no saved result: ask once without the rule (costs calls, done once)
                        base_row, _ = self.ask(self.agent_for(n), n, q)
                        base = _passed(base_row)
                    ev[kind].append({"dataset": n, "id": q["id"], "before": "pass" if base else "fail",
                                     "with_rule": row["grade"]})
                    if base and not _passed(row):
                        broke.append(f"{n}/{q['id']}")
        if ev.get("stopped") and not (fixed and ev["regression"]):
            rule["verify"] = (rule["verify"] + [ev])[-5:]
            self.report["verify"].append({"rule": rule["id"], "result": "not finished (budget)", **ev})
            self.rules.save()
            return False
        keep = fixed and not broke
        rule["status"] = "active" if keep else "rejected"
        rule["why"] = ("fixed the failed question, no regression" if keep else
                       "did not fix the failed question" if not fixed else f"broke {', '.join(broke)}")
        if keep:
            rule["helped"] += len(ev["failed"])
        rule["verify"] = (rule["verify"] + [ev])[-5:]
        rule["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.rules.save()
        self.report["verify"].append({"rule": rule["id"], "result": rule["status"], "why": rule["why"], **ev})
        return keep

    # ---- 6: promote
    def promote(self) -> list:
        os.makedirs(self.proposals_dir, exist_ok=True)
        out = []
        for r in self.rules.rules.values():
            if r["status"] != "active" or r["helped"] < PROMOTE_AFTER or r.get("promoted"):
                continue
            path = os.path.join(self.proposals_dir, r["id"].replace(":", "_") + ".md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(proposal_text(r))
            r["promoted"] = path
            out.append(path)
        self.rules.save()
        self.report["promoted"] = out
        return out

    # ---- 7: report
    def write_report(self) -> str:
        os.makedirs(self.out_dir, exist_ok=True)
        name = self.report.get("dataset", "loop")
        path = os.path.join(self.out_dir, f"loop_{name}_{datetime.now().strftime('%Y%m%d-%H%M')}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(report_text(self.report, self.rules, self.calls, self.budget))
        return path

    def cycle(self, name: str, ids=None, rows=None) -> str:
        new = self.run(name, ids, rows)
        for rid, rule in new.items():
            if self.calls >= self.budget:
                self.report["skipped"].append(f"{rid}: not verified (budget of {self.budget} calls used)")
                continue
            self.log(f"verifying {rid} ...")
            self.verify(rule)
        self.promote()
        return self.write_report()


# ================================================================== texts
DRAFT_CHECKS = {
    "empty_filter": "after the run, any boolean filter that keeps 0 rows (or a NaN share / empty table) sends the "
                    "code back once with the line and the closest real values",
    "mixed_units": "a sum / mean / median / comparison over a column with a mixed_units fact, without a filter or "
                   "group by unit, sends the code back once with the units and their counts",
    "mixed_formats": "a conversion (number, date, yes/no) that loses more than ~20% of non-missing rows sends the "
                     "code back once with the formats and their counts",
    "placeholder": "a 'missing / without / no value' figure that ignores the placeholder words of the column gets a hint",
    "line_total": "`price * quantity` on a column with a line_total fact sends the code back once with the data note",
    "unit_price": "a plain sum of a unit_price column for revenue sends the code back once with the data note",
    "repeated_id": "a count of rows called orders / invoices / customers while the ID column repeats sends it back",
    "name_variants": "a ranking or count over a column with name variants, without merging them, gets a hint",
    "wrong_column": "when the question's words fit two look-alike columns, the code step gets both columns with a few "
                    "values each, and the answer must name the column it used",
    "explore_only": "code that sets no `result` is sent back WITH what it printed, so the next try can use it",
}


def proposal_text(r: dict) -> str:
    f = (r["failures"] or [{}])[-1]
    code = (f.get("code") or "").strip()
    fact = f.get("fact") or {}
    test_name = re.sub(r"\W+", "_", r["cls"])
    return f"""# DRAFT proposal: turn the rule "{r['cls']}" into fixed code

Status: waiting for review. Nothing here is in the agent yet.
Rule (active, helped {r['helped']} times, shown {r['shown']}, repeated {r['repeated']}):

> {RuleBook.render(r, fact)}

## Why
{len(r['failures'])} real failure(s) of this class:
""" + "\n".join(f"- {x['dataset']}/{x['id']}: {x['detail'][:160]} ({x['evidence'][:160]})" for x in r["failures"]) + f"""

Verification (latest): {json.dumps(r['verify'][-1] if r['verify'] else {}, ensure_ascii=False)[:600]}

## Draft fixed check (answer_checks.py)
{DRAFT_CHECKS.get(r['cls'], 'a fixed check for this class')}.
Detector: learn_loop.data_facts -> kind "{r['fact_kind']}" (data-agnostic: shapes, tokens, statistics).

## Draft test (test_data_check.py)
```python
def test_{test_name}_is_sent_back():
    # built from the real failure {f.get('dataset')}/{f.get('id')}
    code = {code[:1200]!r}
    # TODO: a small table with the same kind of fact ({fact.get('kind')}: {str(fact.get('detail', ''))[:80]!r})
    # assert the new check sends this code back, and that the fixed code is not sent back
```
"""


def report_text(rep: dict, rules: RuleBook, calls: int, budget: int) -> str:
    rows = rep.get("rows", [])
    passed = sum(r["grade"] in ("exact", "close") for r in rows)
    by_cls = {}
    for f in rep["failures"]:
        by_cls.setdefault(str(f["cls"]), []).append(f["id"])
    lines = [f"# Learning loop: {rep.get('dataset')} ({rep.get('started')})", "",
             f"Score {passed}/{len(rows)} · model calls about {calls} (budget {budget})", "",
             "## Data facts found", ""]
    lines += [f"- {f['kind']}: `{f['column']}` ({str(f['detail'])[:140]})" for f in rep.get("facts", [])] or ["- none"]
    lines += ["", "## Failures by class", "", "| Class | Questions |", "|---|---|"]
    lines += [f"| {c if c != 'None' else 'system (not a lesson)'} | {', '.join(ids)} |" for c, ids in by_cls.items()] or ["| none | |"]
    lines += ["", "## Rules verified this run", ""]
    for v in rep["verify"]:
        lines.append(f"- **{v['rule']}: {v['result']}** — {v.get('why', '')}. Failed again: "
                     f"{[(x['id'], x['grade']) for x in v['failed']]}; regression: "
                     f"{[(x['id'], x['before'], x['with_rule']) for x in v['regression']]}; held-out: "
                     f"{[(x['id'], x['before'], x['with_rule']) for x in v['heldout']]}")
    if not rep["verify"]:
        lines.append("- none")
    lines += ["", "## Proposals waiting for review", ""]
    lines += [f"- {p}" for p in rep["promoted"]] or ["- none"]
    need = [f for f in rep["failures"] if f["cls"] == NEEDS_PERSON]
    lines += ["", "## For a person (no known class; what the loop saw)", ""]
    lines += [f"- {f['id']}: {f['evidence']}" for f in need] or ["- none"]
    if rep["skipped"]:
        lines += ["", "## Skipped", ""] + [f"- {s}" for s in rep["skipped"]]
    lines += ["", "## All rules", "", "| Rule | Status | Shown | Helped | Repeated | Why |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['status']} | {r['shown']} | {r['helped']} | {r['repeated']} | {r.get('why', '')} |"
              for r in rules.rules.values()]
    return "\n".join(lines) + "\n"


# ================================================================== command line
def main():
    p = argparse.ArgumentParser(description="The learning loop: learn rules from eval failures, verify, report")
    p.add_argument("--dataset", help="a set from golden_sets.py (the train pool: train_*, chipotle, horror, chocolate)")
    p.add_argument("--from", dest="from_file", help="a saved eval_results .json: learn from it without asking again")
    p.add_argument("--ids", nargs="*", help="only these questions")
    p.add_argument("--budget", type=int, default=120, help="stop verifying after about this many model calls")
    p.add_argument("--rules", action="store_true", help="list the rules and their status (no calls)")
    if "--cleaning" in sys.argv[1:]:  # the cleaning loop has its own options: clean_loop.py --help
        import clean_loop
        return clean_loop.main([x for x in sys.argv[1:] if x != "--cleaning"])
    args = p.parse_args()
    book = RuleBook()
    if args.rules:
        for r in book.rules.values():
            print(f"{r['id']:<22} {r['status']:<10} shown {r['shown']} helped {r['helped']} repeated {r['repeated']}  {r.get('why', '')}")
        return 0
    rows, name = None, args.dataset
    if args.from_file:
        with open(args.from_file, encoding="utf-8") as f:
            saved = json.load(f)
        name, rows = saved["dataset"], saved["results"]
        from dev_lessons import is_held_out
        for r in rows:
            r.setdefault("shown", [])
            r.setdefault("held_out", is_held_out(r["id"]))  # held-out questions never make rules
    if not name:
        p.error("give --dataset or --from")
    loop = Loop(None, book, budget=args.budget)
    if name in loop.locked_unseen:
        p.error(f"{name} is an unseen set: it is not learned from before its first run is counted in SCORE_LOG.md")
    path = loop.cycle(name, args.ids, rows)
    print(f"\nReport: {path}\nCalls used: about {loop.calls}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
