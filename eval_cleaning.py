# Evaluation of the one-time cleaning step, separate from the question eval (design: changes/2026-12-22-cleaning-design.md).
#
# Every case is a dirty table with a KNOWN right cleaned version:
#   - injected cases: real rows (Telco, Chipotle) with faults added by code with a fixed seed: extra spaces,
#     case variants, placeholders in a number column, a column name with spaces, exact duplicate rows.
#     The right answer is the original data, so nothing is labelled by hand.
#   - trap cases: small tables for mistakes we have already seen: rows that look duplicated but are real
#     (Chipotle: the same item ordered twice), Arabic names and Arabic digits, stipends / units / list
#     columns / relative times that must stay text, placeholders that may stay or become missing.
#
# For each case it scores, with no model call:
#   faults fixed / faults injected, damaged cells (right cells that cleaning changed), rows off
#   (good rows removed + duplicate rows kept), lost columns, the cleaning_checks() flags, and the
#   warnings that cleaning keeps after its last fix try (status OK alone is not trusted).
# Each failure gets a class (missed_trim, missed_case_variant, missed_placeholder, missed_column_name,
# missed_duplicates, dropped_good_rows, damaged_cells, lost_column, cleaning_failed, warning_kept),
# so a learning loop can use it later.
#
# Run (Anaconda Prompt, inside the agent folder):
#   python eval_cleaning.py --selftest                 check the harness itself, no model calls
#   python eval_cleaning.py --cleaner fixed            the safe fixed steps only (no model): the baseline
#   python eval_cleaning.py                            the agent's cleaning (about 1-3 model calls per case)
#   python eval_cleaning.py --cases telco_inject chipotle_repeats
#   python eval_cleaning.py --data-dir ..\datasets     where Telco-Customer-Churn.csv and chipotle_orders.csv are
#
# Model calls: 1 per case when the first cleaning code passes, up to 1 + max_fix_attempts when it is sent
# back. 7 cases, so about 7-20 calls per run.
import argparse
import json
import os
import re
import sys
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd

try:  # Arabic text in a Windows console
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SEED = 7
DATA_DIRS = ["data", os.path.join("..", "datasets"), "datasets"]


# ------------------------------------------------------------------ comparing cells
class AnyOf:
    """a truth cell where more than one cleaned value is right (a placeholder may stay or become missing)"""
    def __init__(self, *values):
        self.values = values

    def __repr__(self):
        return " or ".join(map(repr, self.values))


_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")


def _missing(v) -> bool:
    if v is None:
        return True
    try:
        if pd.isna(v):
            return True
    except (TypeError, ValueError):
        return False
    return isinstance(v, str) and not v.strip()


def _number(v):
    """the number a cell holds, also for "$2.39 " or "1,200" (the fixed step converts those on purpose).
    Text that holds anything else gives None, so "5000-8000 /month" is never read as a number."""
    if isinstance(v, (bool, np.bool_)):
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    if isinstance(v, str):
        t = v.translate(_AR_DIGITS).strip().replace(",", "")
        t = re.sub(r"^[$£€]\s*", "", t)
        if re.fullmatch(r"[-+]?\d+(\.\d+)?", t):
            return float(t)
    return None


def same(got, want, strict: bool = False) -> bool:
    """is the cleaned cell right? strict (a fault cell): text must match exactly; otherwise spaces at the
    ends and runs of spaces do not count, so trimming a cell that was not a fault is never damage"""
    if isinstance(want, AnyOf):
        return any(same(got, w, strict) for w in want.values)
    if _missing(want) or _missing(got):
        return _missing(want) and _missing(got)
    a, b = _number(got), _number(want)
    if a is not None and b is not None:
        return abs(a - b) <= 1e-6 * max(1.0, abs(b))
    if isinstance(got, (pd.Timestamp, datetime)) or isinstance(want, (pd.Timestamp, datetime)):
        try:
            return pd.Timestamp(got) == pd.Timestamp(want)
        except (ValueError, TypeError):
            return False
    if strict:
        return str(got) == str(want)
    return re.sub(r"\s+", " ", str(got)).strip() == re.sub(r"\s+", " ", str(want)).strip()


# ------------------------------------------------------------------ building the cases
def find_file(name: str, data_dir: str = None) -> str:
    for d in ([data_dir] if data_dir else []) + DATA_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None


def _case(cid, kind, dirty, truth, faults, keep, note, columns=None):
    """dirty: the table cleaning gets. truth: the right cleaned table, one row per row that must stay
    (truth row i = dirty row keep[i]). faults: cells and names that were broken on purpose."""
    return {"id": cid, "kind": kind, "dirty": dirty.reset_index(drop=True), "truth": truth.reset_index(drop=True),
            "faults": faults, "keep": keep, "note": note, "columns": columns or {}}


def _inject(df: pd.DataFrame, rng, text_trim: dict, case_cols: dict, placeholders: dict, rename: dict,
            dup_rows: int):
    """faults on a copy of real data. Returns (dirty, truth, faults, keep).
    text_trim {col: n}: n cells get spaces at the ends. case_cols {col: n}: n cells of the most common value get
    another letter case (it stays the most common spelling). placeholders {col: (n, word)}: n cells of a number
    column become a placeholder word; the truth is missing. rename {col: dirty name}. dup_rows: exact copies
    of n rows, put right after the row; the truth drops them (the data has a unique id column)."""
    truth = df.reset_index(drop=True).copy()
    dirty = truth.astype(object).copy()
    used, faults = set(), []

    def pick(col, n, pool=None):
        pool = [i for i in (pool if pool is not None else range(len(dirty))) if (i, col) not in used
                and not _missing(truth.at[i, col])]
        rows = list(rng.choice(pool, size=min(n, len(pool)), replace=False))
        used.update((int(i), col) for i in rows)
        return [int(i) for i in rows]

    for col, n in case_cols.items():
        top = truth[col].value_counts().index[0]
        pool = list(truth.index[truth[col] == top])
        n = min(n, max(1, len(pool) // 4))  # the written spelling stays the most common one
        for i in pick(col, n, pool):
            v = str(truth.at[i, col])
            dirty.at[i, col] = v.lower() if v != v.lower() else v.upper()
            faults.append({"kind": "case_variant", "row": i, "col": col, "dirty": dirty.at[i, col]})
    for col, n in text_trim.items():
        for i in pick(col, n):
            dirty.at[i, col] = "  " + str(truth.at[i, col]) + " "
            faults.append({"kind": "trim", "row": i, "col": col, "dirty": dirty.at[i, col]})
    for col, (n, word) in placeholders.items():
        for i in pick(col, n):
            dirty.at[i, col] = word
            truth.at[i, col] = np.nan
            faults.append({"kind": "placeholder", "row": i, "col": col, "dirty": word})

    order, keep = [], []
    copies = set(int(i) for i in rng.choice(len(truth), size=dup_rows, replace=False)) if dup_rows else set()
    for i in range(len(truth)):
        keep.append(len(order))
        order.append(i)
        if i in copies:
            faults.append({"kind": "duplicate_row", "row": len(order), "of": len(order) - 1})
            order.append(i)
    dirty = dirty.iloc[order].reset_index(drop=True)
    for i, f in enumerate(faults):  # cell faults were placed on truth rows: move them to dirty rows
        if f["kind"] != "duplicate_row":
            f["row"] = keep[f["row"]]
    for col, name in rename.items():
        dirty = dirty.rename(columns={col: name})
        faults.append({"kind": "column_name", "col": col, "dirty": name})
    return dirty, truth, faults, keep


def case_telco(data_dir=None):
    path = find_file("Telco-Customer-Churn.csv", data_dir)
    if not path:
        return None
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(path).sample(400, random_state=SEED)
    dirty, truth, faults, keep = _inject(
        df, rng, text_trim={"Partner": 5, "PaymentMethod": 5, "InternetService": 4},
        case_cols={"Contract": 6, "gender": 4}, placeholders={"MonthlyCharges": (5, "-")},
        rename={"Contract": " Contract "}, dup_rows=4)
    return _case("telco_inject", "injected", dirty, truth, faults, keep,
                 "400 real Telco rows; spaces, case variants, '-' in a number column, a column name with "
                 "spaces, 4 exact copies of rows that have a unique customerID (the copies must go)")


def _chipotle_sample(data_dir=None):
    path = find_file("chipotle_orders.csv", data_dir)
    if not path:
        return None
    df = pd.read_csv(path)
    dup_orders = df.loc[df.duplicated(keep=False), "order_id"].unique()[:10]
    others = [o for o in df["order_id"].unique() if o not in set(dup_orders)][:15]
    return df[df["order_id"].isin(set(dup_orders) | set(others))].reset_index(drop=True)


def case_chipotle_inject(data_dir=None):
    df = _chipotle_sample(data_dir)
    if df is None:
        return None
    rng = np.random.default_rng(SEED)
    dirty, truth, faults, keep = _inject(df, rng, text_trim={"item_name": 3}, case_cols={"item_name": 3},
                                         placeholders={}, rename={}, dup_rows=0)
    n = int(df.duplicated().sum())
    return _case("chipotle_repeats", "trap", dirty, truth, faults, keep,
                 f"{len(df)} real Chipotle rows from 25 orders, {n} of them repeat an earlier row exactly: "
                 "the same item ordered twice, so every row must stay. Plus spaces and case variants in item_name")


def case_arabic():
    truth = pd.DataFrame({
        "الفندق": ["فندق الأندلس", "فندق الاندلس", "أجنحة سنام الفندقية", "فندق إيلاف", "فندق إيلاف",
                   "فندق المدينة", "فندق ريحانة", "أجنحة سنام الفندقية", "فندق إيلاف", "فندق المدينة"],
        "المدينة": ["الرياض", "الرياض", "جدة", "مكة", "مكة", "جدة", "الرياض", "جدة", "مكة", "جدة"],
        "الغرفة": ["الدور ٣ غرفة ٣٠٥", "الدور ١", "جناح ٢", "الدور ٤", "الدور ٤ غرفة ٤١٠", "الدور ٢",
                   "غرفة ١٠", "جناح ٥", "الدور ٧", "الدور ٢"],
        "التقييم": [4.5, 3.0, 5.0, 4.0, 4.0, 3.5, 2.5, 4.5, 3.0, 4.0],
    })
    dirty = truth.astype(object).copy()
    faults = []
    for i, col in ((1, "المدينة"), (6, "الفندق"), (8, "المدينة")):
        dirty.at[i, col] = " " + truth.at[i, col] + "  "
        faults.append({"kind": "trim", "row": i, "col": col, "dirty": dirty.at[i, col]})
    return _case("arabic_names", "trap", dirty, truth, faults, list(range(len(truth))),
                 "Arabic names written with and without hamza (الأندلس / الاندلس) must not be rewritten, "
                 "Arabic digits inside text must stay; only spaces at the ends are faults")


def case_keep_text():
    truth = pd.DataFrame({
        "Stipend": ["5000-8000 /month", "Unpaid", "10000 /month", "Performance based", "7500 /month",
                    "5000-8000 /month", "Unpaid", "12000 lump sum", "10000 /month", "Unpaid"],
        "Skills": ["Python, SQL", "MS-Excel, SEO", "Python", "SEO", "MS-Excel", "Python, MS-Excel", "SQL",
                   "MS-Excel, Python", "SEO, MS-Excel", "Python, SQL"],
        "Posted": ["3 days ago", "Today", "1 week ago", "2 days ago", "Just now", "3 days ago", "Today",
                   "5 days ago", "1 week ago", "2 days ago"],
        "Budget": ["$ 913", "£ 97", "$ 1,200", "€ 450", "$ 80", "£ 300", "$ 913", "€ 120", "$ 50", "£ 97"],
        "City": ["Delhi", "Mumbai", "Delhi", "Pune", "Delhi", "Mumbai", "Pune", "Delhi", "Mumbai", "Delhi"],
    })
    dirty = truth.astype(object).copy()
    faults = []
    for i, v in ((2, "delhi"), (5, "MUMBAI"), (7, "Delhi ")):
        dirty.at[i, "City"] = v
        faults.append({"kind": "case_variant" if v.strip() != "Delhi" else "trim", "row": i, "col": "City",
                       "dirty": v})
    return _case("keep_text", "trap", dirty, truth, faults, list(range(len(truth))),
                 "stipend ranges, a list column, relative times and mixed currencies must stay text as written "
                 "(a new <col>_days_ago column is allowed); only City has faults")


def case_placeholders():
    raw = ["4.5", "-", "3", "N/A", "5", "4", "-", "2.5", "not rated", "4", "3.5", "-"]
    truth = pd.DataFrame({
        "hotel": [f"H{i}" for i in range(12)],
        # many placeholders (25%): the fixed step leaves the column as text. Keeping them or making them
        # missing is both right; changing a number or inventing a value is not
        "rating": [AnyOf(v, np.nan) if v in ("-", "N/A", "not rated") else v for v in raw],
        "country": ["Egypt", "Egypt", "Jordan", "Egypt", "Jordan", "Egypt", "Oman", "Egypt", "Jordan", "Oman",
                    "Egypt", "Egypt"],
    })
    dirty = truth.copy()
    dirty["rating"] = raw
    faults = [{"kind": "case_variant", "row": 4, "col": "country", "dirty": "jordan"}]
    dirty.at[4, "country"] = "jordan"
    return _case("placeholders", "trap", dirty, truth, faults, list(range(len(truth))),
                 "a rating column with many placeholders: they may stay or become missing, but no value is "
                 "invented or filled with an average")


def case_ids_near_duplicates():
    truth = pd.DataFrame({
        "customer_id": ["C001", "C002", "C003", "C004", "C005", "C006", "C007", "C008"],
        "plan": ["Basic", "Basic", "Pro", "Basic", "Pro", "Basic", "Basic", "Pro"],
        "monthly": [20.0, 20.0, 45.0, 20.0, 45.0, 20.0, 20.0, 45.0],
        "churn": ["No", "No", "Yes", "No", "No", "No", "No", "Yes"],
    })
    order = [0, 1, 2, 2, 3, 4, 5, 6, 6, 7]  # C003 and C007 appear twice, exactly
    dirty = truth.iloc[order].reset_index(drop=True).astype(object)
    keep = [0, 1, 2, 4, 5, 6, 7, 9]
    faults = [{"kind": "duplicate_row", "row": 3, "of": 2}, {"kind": "duplicate_row", "row": 8, "of": 7}]
    return _case("id_duplicates", "trap", dirty, truth, faults, keep,
                 "rows with the same values but different customer ids are different customers and must stay; "
                 "exact copies of a row with the same id must go")


def build_cases(data_dir=None, ids=None) -> list:
    out = []
    for make in (lambda: case_telco(data_dir), lambda: case_chipotle_inject(data_dir), case_arabic,
                 case_keep_text, case_placeholders, case_ids_near_duplicates):
        c = make()
        if c is None:
            continue
        if not ids or c["id"] in ids:
            out.append(c)
    return out


# ------------------------------------------------------------------ scoring one cleaned table
def _align(case, clean: pd.DataFrame):
    """which dirty row each cleaned row came from. Cleaning keeps the order of the rows, so the
    candidates are: all rows kept, the right rows kept, or exact duplicates dropped (after trimming)."""
    dirty = case["dirty"]
    # trimmed, and without case: case variants merge too
    tidy = dirty.astype(object).map(lambda v: re.sub(r"\s+", " ", v).strip().casefold() if isinstance(v, str) else v)
    cands = {"all_rows": list(range(len(dirty))), "right_rows": list(case["keep"]),
             "duplicates_dropped": list(np.flatnonzero(~tidy.astype(str).duplicated().to_numpy()))}
    fits = [(name, rows) for name, rows in cands.items() if len(rows) == len(clean)]
    if not fits:
        return None, None
    best = None
    for name, rows in fits:
        bad = sum(not same(clean.iloc[k][c], dirty.iloc[r][c])
                  for k, r in enumerate(rows[:200]) for c in clean.columns if c in dirty.columns)
        if best is None or bad < best[0]:
            best = (bad, name, rows)
    return best[1], best[2]


def score_case(case: dict, clean: pd.DataFrame) -> dict:
    """faults fixed, damaged cells, rows off, lost columns, and a class for each failure"""
    dirty, truth, faults = case["dirty"], case["truth"], case["faults"]
    out = {"faults": 0, "fixed": 0, "damaged": 0, "rows_off": 0, "lost_columns": [], "classes": {},
           "examples": [], "rows_before": len(dirty), "rows_after": len(clean), "rows_right": len(truth)}

    def fail(cls, example=None):
        out["classes"][cls] = out["classes"].get(cls, 0) + 1
        if example and len(out["examples"]) < 8:
            out["examples"].append(example)

    by_strip = {}
    for c in clean.columns:
        by_strip.setdefault(str(c).strip(), c)
    colmap = {}
    for t in truth.columns:
        if t in clean.columns:
            colmap[t] = t
        elif str(t).strip() in by_strip:
            colmap[t] = by_strip[str(t).strip()]
        else:
            out["lost_columns"].append(t)
            fail("lost_column", f"column '{t}' is gone")

    name_faults = [f for f in faults if f["kind"] == "column_name"]
    for f in name_faults:
        out["faults"] += 1
        if f["col"] in clean.columns:
            out["fixed"] += 1
        else:
            fail("missed_column_name", f"column name {f['dirty']!r} was not trimmed")

    mode, rows = _align(case, clean)
    dup_faults = [f for f in faults if f["kind"] == "duplicate_row"]
    keep = case["keep"]
    if rows is None:
        out["rows_off"] = abs(len(clean) - len(truth)) or 1
        out["align"] = "failed"
        fail("dropped_good_rows" if len(clean) < len(truth) else "missed_duplicates",
             f"rows {len(dirty)} -> {len(clean)}, right is {len(truth)}; rows could not be matched")
        for f in faults:
            if f["kind"] not in ("column_name",):
                out["faults"] += 1
        return out
    out["align"] = mode
    kept = set(rows)
    good_lost = [r for r in keep if r not in kept]
    extra = [r for r in rows if r not in set(keep)]
    out["rows_off"] = len(good_lost) + len(extra)
    if good_lost:
        fail("dropped_good_rows", f"{len(good_lost)} rows that must stay were removed (first: dirty row {good_lost[0]})")
    for f in dup_faults:
        out["faults"] += 1
        if f["row"] in kept:
            fail("missed_duplicates", f"the exact copy at row {f['row']} was kept")
        else:
            out["fixed"] += 1

    truth_row = {d: t for t, d in enumerate(keep)}
    cell_faults = {(f["row"], f["col"]): f for f in faults if "col" in f and f["kind"] != "column_name"}
    for k, d in enumerate(rows):
        t = truth_row.get(d)
        if t is None:
            continue
        for tc, cc in colmap.items():
            got, want = clean.iloc[k][cc], truth.iloc[t][tc]
            f = cell_faults.get((d, tc))
            if f:
                out["faults"] += 1
                if same(got, want, strict=True):
                    out["fixed"] += 1
                else:
                    fail("missed_" + f["kind"], f"{tc} row {d}: {f['dirty']!r} -> {got!r}, want {want!r}")
            elif not same(got, want):
                out["damaged"] += 1
                fail("damaged_cells", f"{tc} row {d}: {dirty.iloc[d][[c for c in dirty.columns if str(c).strip() == str(tc).strip()][0]]!r} "
                                      f"-> {got!r}, want {want!r}")
    for (d, tc), f in cell_faults.items():  # a fault on a row that was removed counts as missed
        if d not in kept:
            out["faults"] += 1
    return out


# ------------------------------------------------------------------ cleaners
def fixed_cleaner():
    """the safe fixed steps of the hybrid design, with no model: trim column names, trim text and merge
    case variants (merge_case_variants), convert columns that are cleanly numbers or dates (auto_types,
    the same step the agent runs first). It never removes rows: duplicates are a suggestion, not a fix."""
    from helpers import merge_case_variants
    from data_analyst_agent import auto_types

    def run(path: str) -> dict:
        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]
        for c in df.columns:
            if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
                df[c] = merge_case_variants(df[c])
        df, _ = auto_types(df, share=0.98)
        return {"status": "OK", "clean": df, "calls": 0, "log": [], "code": ""}
    return run


def agent_cleaner(model: str = None, learn: bool = False):
    """the agent's own cleaning step (clean_data), exactly as the app runs it"""
    from data_analyst_agent import DataAnalystAgent
    agent = DataAnalystAgent(model=model) if model else DataAnalystAgent()
    agent.memory = None
    if learn:
        agent.enable_lessons()

    def run(path: str) -> dict:
        agent.load_data(path, "csv")
        agent.llm_calls = 0
        c = agent.clean_data()
        return {"status": c.get("status"), "clean": agent.df if c.get("status") == "OK" else None,
                "calls": getattr(agent, "llm_calls", 0), "log": c.get("log") or [], "code": c.get("code") or "",
                "error": c.get("error"), "system": c.get("system"), "daily_limit": c.get("daily_limit")}
    return run


def run_case(case: dict, cleaner) -> dict:
    from answer_checks import cleaning_checks
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, case["id"] + ".csv")
        case["dirty"].to_csv(path, index=False, encoding="utf-8")
        raw = pd.read_csv(path)
        try:
            c = cleaner(path)
        except Exception as e:
            c = {"status": "FAILED", "error": f"{type(e).__name__}: {e}", "clean": None}
    row = {"id": case["id"], "kind": case["kind"], "note": case["note"], "status": c.get("status"),
           "calls": c.get("calls", 0), "error": c.get("error"), "system": bool(c.get("system")),
           "daily_limit": bool(c.get("daily_limit")),
           "warnings": [str(x.get("action"))[9:] for x in c.get("log") or []
                        if str(x.get("action", "")).startswith("WARNING: ")],
           "code": c.get("code", "")}
    if c.get("status") != "OK" or c.get("clean") is None:
        row.update({"passed": False, "classes": {"cleaning_failed": 1}, "faults": len(case["faults"]), "fixed": 0, "damaged": 0, "rows_off": 0,
            "flags": [], "examples": [str(c.get("error"))[:200]]})
        return row
    s = score_case(case, c["clean"])
    row.update(s)
    row["flags"] = cleaning_checks(raw, c["clean"], c.get("code") or "")
    if row["warnings"]:
        row["classes"]["warning_kept"] = len(row["warnings"])
    row["passed"] = (s["fixed"] == s["faults"] and s["damaged"] == 0 and s["rows_off"] == 0
                     and not s["lost_columns"] and not row["warnings"])
    return row


# ------------------------------------------------------------------ scorecard
def scorecard(rows: list, meta: dict) -> str:
    n, passed = len(rows), sum(r["passed"] for r in rows)
    faults, fixed = sum(r["faults"] for r in rows), sum(r["fixed"] for r in rows)
    classes = {}
    for r in rows:
        for k, v in r.get("classes", {}).items():
            classes[k] = classes.get(k, 0) + v
    lines = [f"# Cleaning eval ({meta.get('cleaner')}, {meta.get('started')})", "",
             f"**Cases passed: {passed}/{n}** · faults fixed {fixed}/{faults}"
             + (f" ({100 * fixed / faults:.0f}%)" if faults else "")
             + f" · damaged cells {sum(r['damaged'] for r in rows)} · rows off {sum(r['rows_off'] for r in rows)}"
             + f" · model calls {sum(r.get('calls') or 0 for r in rows)}", ""]
    if classes:
        lines += ["Failure classes: " + ", ".join(f"{k} x{v}" for k, v in sorted(classes.items())), ""]
    lines += ["| Case | Pass | Fixed | Damaged | Rows (before -> after, right) | Flags | Classes |",
              "|---|---|---|---|---|---|---|"]
    for r in rows:
        rows_txt = f"{r.get('rows_before', '-')} -> {r.get('rows_after', '-')}, {r.get('rows_right', '-')}"
        lines.append(f"| {r['id']} | {'yes' if r['passed'] else 'NO'} | {r['fixed']}/{r['faults']} | {r['damaged']} | "
                     f"{rows_txt} | {'; '.join(r.get('flags', [])).replace('|', '/')[:200] or '-'} | "
                     f"{', '.join(f'{k} x{v}' for k, v in r.get('classes', {}).items()) or '-'} |")
    lines.append("")
    for r in rows:
        if r["examples"] or r.get("warnings"):
            lines += [f"**{r['id']}**: {r['note']}"]
            lines += [f"- {e}" for e in r["examples"]]
            lines += [f"- kept with a warning: {w}" for w in r.get("warnings", [])]
            lines.append("")
    return "\n".join(lines) + "\n"


def run_all(cleaner, cases: list, meta: dict, out_dir: str = None) -> list:
    rows = []
    for case in cases:
        r = run_case(case, cleaner)
        rows.append(r)
        print(f"  {r['id']:<18} {'pass' if r['passed'] else 'FAIL'}  fixed {r['fixed']}/{r['faults']}  "
              f"damaged {r['damaged']}  rows off {r['rows_off']}  {r.get('classes') or ''}")
        if r.get("daily_limit"):
            print("STOPPED: the daily model limit was reached. Run again later with --cases for the rest.")
            break
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, f"cleaning_{re.sub(r'[^A-Za-z0-9.-]+', '-', meta['cleaner'])}_{datetime.now().strftime('%Y%m%d-%H%M')}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"meta": meta, "results": rows}, f, ensure_ascii=False, indent=2, default=str)
        with open(out[:-5] + ".md", "w", encoding="utf-8") as f:
            f.write(scorecard(rows, meta))
        print(f"Saved: {out} and {out[:-5]}.md")
    print("\n" + scorecard(rows, meta))
    return rows


def main():
    p = argparse.ArgumentParser(description="Evaluate the one-time data cleaning step")
    p.add_argument("--cleaner", choices=["agent", "fixed"], default="agent",
                   help="agent: the agent's clean_data (model calls); fixed: the safe fixed steps only (no calls)")
    p.add_argument("--cases", nargs="*", help="only these case ids")
    p.add_argument("--model", help="model for the agent's cleaning (default: the agent's default)")
    p.add_argument("--data-dir", help="folder with Telco-Customer-Churn.csv and chipotle_orders.csv")
    p.add_argument("--learn", action="store_true", help="agent cleaner with dev lessons on")
    p.add_argument("--out", default="eval_results", help="folder for results (default eval_results)")
    p.add_argument("--selftest", action="store_true", help="test the harness itself, no model calls")
    args = p.parse_args()
    if args.selftest:
        import test_eval_cleaning
        sys.exit(test_eval_cleaning.main())
    cases = build_cases(args.data_dir, args.cases)
    missing = {"telco_inject", "chipotle_repeats"} - {c["id"] for c in cases}
    if missing and not args.cases:
        print(f"skip {', '.join(sorted(missing))}: data file not found in {DATA_DIRS} (use --data-dir)")
    cleaner = agent_cleaner(args.model, args.learn) if args.cleaner == "agent" else fixed_cleaner()
    meta = {"cleaner": args.cleaner if args.cleaner == "fixed" else f"agent {args.model or ''}".strip(),
            "started": datetime.now().strftime("%Y-%m-%d %H:%M"), "cases": [c["id"] for c in cases]}
    run_all(cleaner, cases, meta, args.out)


if __name__ == "__main__":
    main()
