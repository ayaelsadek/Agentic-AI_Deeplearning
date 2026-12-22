# Hybrid cleaning (scenario C, design: changes/2026-12-22-cleaning-design.md). No model calls.
#
#   1. safe steps, always: trim column names, trim text and merge values that differ only by case
#      (merge_case_variants keeps the most common spelling AS WRITTEN), convert columns that are cleanly
#      numbers or dates (auto_types, 98% of filled values must read)
#   2. suggestions, for the user to apply or skip (each has a recommended default):
#      - duplicate_rows   exact copies of a row. Recommended only when a unique id column repeats with
#                         identical values; with no such id they may be real repeats (Chipotle: the same item
#                         ordered twice), so they are kept unless the user ticks it
#      - placeholders     "-", "N/A", "not rated"... in a column that is otherwise numbers: mark them missing
#                         and read the column as numbers (recommended); in a text column (not recommended)
#      - spelling         a rare value that looks like a typo of a common one in the same column
#                         ("Electronic chek" -> "Electronic check"); never recommended. Arabic letter variants
#                         (أ/ا, ة/ه, ى/ي) are listed apart and never recommended: they can be different names
#   3. apply(): the safe steps plus the chosen suggestions, by fixed code, on the raw table every time,
#      so the user can change the choice and nothing piles up
import difflib
import re

import pandas as pd

from helpers import is_missing, merge_case_variants

# Arabic id names: رقم الفاتورة, الرقم المرجعي للصفقة, معرف العميل, كود المنتج, رمز ... (Saudi MOJ, 2026-12-22)
_AR_ID_NAME = re.compile(r"(^|\s|_)(ال)?(رقم|معرف|كود|رمز|مرجع|المرجعي|مرجعي)(\s|_|$)")
_AR_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي"})
_DIGITS = re.compile(r"\d+")
_NUMBER = re.compile(r"^\s*[-+]?[$£€]?\s*\d[\d,]*(\.\d+)?\s*%?\s*$")


def _text(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def safe_steps(raw: pd.DataFrame) -> tuple:
    """(table, log) after the fixed steps that are always right"""
    from data_analyst_agent import auto_types
    d = raw.copy()
    log = []
    names = [str(c).strip() for c in d.columns]
    renamed = {c: n for c, n in zip(d.columns, names) if c != n}
    if renamed and len(set(names)) == len(names):
        d = d.rename(columns=renamed)
        for old, new in renamed.items():
            log.append({"action": f"trimmed the column name {old!r} (fixed step)", "column": new, "rows_affected": 0})
    for c in d.columns:
        if not _text(d[c]):
            continue
        before = d[c]
        after = merge_case_variants(before)
        changed = int(((before.astype("string") != after.astype("string")) & before.notna()).sum())
        if changed:
            d[c] = after
            log.append({"action": "trimmed spaces and merged values that differ only by letter case (fixed step)",
                        "column": c, "rows_affected": changed})
    before_types = d
    d, converted = auto_types(d, share=0.98)
    for c in list(converted):
        # a Hijri date ("1445/06/19") reads as a date in the year 1445: keep it as text, as written
        if converted[c].get("to") == "date" and pd.api.types.is_datetime64_any_dtype(d[c]):
            years = d[c].dropna().dt.year
            if len(years) and ((years < 1800) | (years > 2200)).mean() > 0.5:
                d[c] = before_types[c]
                del converted[c]
                log.append({"action": "kept as text: the dates are not in the Gregorian calendar (for example Hijri "
                                      "years like 1445)", "column": c, "rows_affected": 0})
    for c, info in converted.items():
        log.append({"action": f"converted text to {info['to']} (fixed step)"
                    + (f"; {info['lost']} values could not be read" if info.get("lost") else ""),
                    "column": c, "rows_affected": int(info["converted"])})
    return d, log


def _unique_ids(d: pd.DataFrame) -> list:
    """columns NAMED as ids (customerID, order_no, رقم الفاتورة...) whose values are all filled and all different once
    exact copies are set aside. The name must say id: "different on every row" alone is not enough, because after
    removing the copies almost any column of a small table is different on every row"""
    try:
        from answer_checks import _ID_NAME, _ID_NAME_LOW
    except ImportError:
        _ID_NAME = _ID_NAME_LOW = re.compile(r"(^|_|\s)(id|code|no|number)$", re.IGNORECASE)
    if d.shape[1] < 2:
        return []
    base = d.drop_duplicates()
    out = []
    for c in d.columns:
        name = str(c).strip()
        if not (_ID_NAME.search(name) or _ID_NAME_LOW.search(name.lower()) or _AR_ID_NAME.search(name)):
            continue
        s = base[c]
        if pd.api.types.is_float_dtype(s) and not (s.dropna() % 1 == 0).all():
            continue  # 12.5 is a measure, not an id (a numeric id is whole numbers, often read as float)
        if s.notna().all() and s.is_unique:
            out.append(c)
    return out


def _duplicates(d: pd.DataFrame) -> list:
    dup = d.duplicated()
    n = int(dup.sum())
    if not n:
        return []
    ids = _unique_ids(d)
    if ids:
        example = d.loc[dup, ids[0]].astype(str).head(3).tolist()
        return [{"id": "duplicate_rows", "kind": "duplicate_rows", "column": "-", "rows_affected": n,
                 "recommended": True,
                 "text": f"Remove {n} exact copies of rows: the id column '{ids[0]}' repeats with identical values "
                         f"({', '.join(example)}), so each copy is the same record twice."}]
    return [{"id": "duplicate_rows", "kind": "duplicate_rows", "column": "-", "rows_affected": n,
             "recommended": False,
             "text": f"{n} rows repeat an earlier row exactly. There is no unique id column, so they may be real "
                     "repeats (for example the same item ordered twice). Kept unless you tick this."}]


def _placeholders(d: pd.DataFrame) -> list:
    out = []
    for c in d.columns:
        s = d[c]
        if not _text(s):
            continue
        miss = is_missing(s) & s.notna() & (s.astype("string").str.strip() != "")
        if not miss.any():
            continue
        words = s[miss].astype(str).str.strip().value_counts()
        rest = s[~is_missing(s)].astype(str)
        numeric = len(rest) > 0 and rest.str.match(_NUMBER).mean() >= 0.95
        shown = ", ".join(f"'{w}' x{k}" for w, k in words.head(4).items())
        out.append({"id": f"placeholders:{c}", "kind": "placeholders", "column": c, "rows_affected": int(miss.sum()),
                    "recommended": bool(numeric), "to_number": bool(numeric),
                    "text": (f"Mark {shown} in '{c}' as missing and read the column as numbers (the other values are "
                             "all numbers)." if numeric else
                             f"Mark {shown} in '{c}' as missing. The column stays text.")})
    return out


def _spelling(d: pd.DataFrame, max_values: int = 300) -> list:
    out = []
    for c in d.columns:
        s = d[c]
        if not _text(s):
            continue
        counts = s.dropna().astype(str).value_counts()
        if len(counts) < 2 or len(counts) > max_values or counts.index.str.contains(",").mean() > 0.2:
            continue  # free text, or a list column
        common = [v for v, k in counts.items() if k >= 3]
        merges, arabic = {}, {}
        for rare, k in counts.items():
            for good in common:
                if good == rare or counts[good] < 3 * k:
                    continue
                if _DIGITS.findall(good) != _DIGITS.findall(rare):
                    continue  # "Room 101" / "Room 102" are different values
                if good.translate(_AR_FOLD) == rare.translate(_AR_FOLD):
                    arabic[rare] = good
                    break
                if len(rare) >= 5 and difflib.SequenceMatcher(None, rare.casefold(), good.casefold()).ratio() >= 0.88:
                    merges[rare] = good
                    break
        if merges:
            rows = int(s.isin(list(merges)).sum())
            out.append({"id": f"spelling:{c}", "kind": "spelling", "column": c, "rows_affected": rows,
                        "recommended": False, "map": merges,
                        "text": f"In '{c}', these look like typos of a more common value: "
                                + "; ".join(f"'{a}' -> '{b}'" for a, b in list(merges.items())[:5]) + "."})
        if arabic:
            rows = int(s.isin(list(arabic)).sum())
            out.append({"id": f"arabic_letters:{c}", "kind": "arabic_letters", "column": c, "rows_affected": rows,
                        "recommended": False, "map": arabic,
                        "text": f"In '{c}', these differ only by أ/ا, ة/ه or ى/ي: "
                                + "; ".join(f"'{a}' -> '{b}'" for a, b in list(arabic.items())[:5])
                                + ". They may be different names, so they are kept unless you tick this."})
    return out


# ------------------------------------------------------------------ hand-edited sheets (2026-12-22)
_TOTAL_WORDS = {"total", "totals", "grand total", "sum", "subtotal", "sub total", "sub-total", "overall", "all",
                "الإجمالي", "الاجمالي", "إجمالي", "اجمالي", "المجموع", "مجموع", "الإجمالي الكلي", "الاجمالي الكلي",
                "المجموع الكلي", "الكل"}


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or (isinstance(v, str) and not v.strip()) or \
        (not isinstance(v, str) and pd.isna(v))


def empty_rows(d: pd.DataFrame) -> pd.Series:
    """rows where every cell is empty (a sheet's trailing or spacer rows)"""
    if not len(d):
        return pd.Series([], dtype=bool)
    blank = d.isna()
    for c in d.columns:
        if _text(d[c]):
            blank[c] = blank[c] | d[c].astype("string").str.strip().eq("").fillna(True)
    return blank.all(axis=1)


def header_suggestion(raw: pd.DataFrame):
    """a title above the real headers: most column names are "Unnamed: n" and one of the first rows is filled with
    distinct text. Returns a suggestion that names that row, or None"""
    cols = [str(c) for c in raw.columns]
    unnamed = sum(c.startswith("Unnamed:") for c in cols)
    if raw.shape[1] < 2 or unnamed < 0.5 * len(cols):
        return None
    for k in range(min(10, len(raw))):
        vals = raw.iloc[k].tolist()
        filled = [v for v in vals if not _blank(v)]
        if len(filled) < 0.8 * len(vals):
            continue
        texts = [str(v).strip() for v in filled]
        if len(set(texts)) != len(texts) or sum(_number_like(t) for t in texts) > 0.2 * len(texts):
            continue
        title = " ".join(c for c in cols if not c.startswith("Unnamed:"))
        title_rows = [" ".join(str(v).strip() for v in raw.iloc[j].tolist() if not _blank(v)) for j in range(k)]
        above = "; ".join(x for x in [title] + title_rows if x)
        return {"id": "header_row", "kind": "header_row", "column": "-", "rows_affected": k + 1, "recommended": True,
                "row": k, "names": texts,
                "text": f"Use row {k + 2} of the file as the column names ({', '.join(texts[:6])}"
                        f"{'...' if len(texts) > 6 else ''}). What is above it looks like a title: '{above[:80]}'."}
    return None


def _number_like(t: str) -> bool:
    return bool(_NUMBER.match(t))


def use_header(raw: pd.DataFrame, k: int) -> pd.DataFrame:
    names = [str(v).strip() if not _blank(v) else f"column_{i + 1}" for i, v in enumerate(raw.iloc[k].tolist())]
    out = raw.iloc[k + 1:].copy()
    out.columns = names
    out = out[~empty_rows(out)].reset_index(drop=True)
    # every column was read as text because of the title: read numbers back the way pandas would have
    for c in out.columns:
        num = pd.to_numeric(out[c], errors="coerce")
        if num.notna().sum() == out[c].map(lambda v: not _blank(v)).sum() and num.notna().any():
            out[c] = num
    return out


def total_rows(d: pd.DataFrame):
    """rows that say Total / الإجمالي AND whose numbers equal the sum of the rows they close (all rows above since the
    last total, or every other row). A product that is only NAMED "Total" has numbers that do not add up: it stays."""
    from helpers import to_number
    label = pd.Series(False, index=d.index)
    for c in d.columns:
        if _text(d[c]):
            t = d[c].astype("string").str.strip().str.rstrip(":").str.strip().str.casefold()
            label |= t.isin(_TOTAL_WORDS).fillna(False)
    if not label.any():
        return None
    nums = {}
    for c in d.columns:
        x = to_number(d[c]) if not pd.api.types.is_numeric_dtype(d[c]) else d[c].astype(float)
        if x.notna().mean() >= 0.6:
            nums[c] = x
    if not nums:
        return None
    hits, start = [], 0
    cand = set(int(i) for i in label.to_numpy().nonzero()[0])
    for i in sorted(cand):
        ok = []
        for c, x in nums.items():
            v = x.iloc[i]
            if pd.isna(v) or v == 0:
                continue
            block = x.iloc[[j for j in range(start, i) if j not in cand]].sum()
            others = x.iloc[[j for j in range(len(x)) if j not in cand]].sum()
            if abs(block - v) <= 0.005 * abs(v) or abs(others - v) <= 0.005 * abs(v):
                ok.append(c)
        if ok:
            hits.append((i, ok))
            start = i + 1
    if not hits:
        return None
    rows = [i for i, _ in hits]
    shown = "; ".join(f"row {i + 2}: " + ", ".join(f"{c}={d.iloc[i][c]}" for c in ok[:3]) for i, ok in hits[:4])
    return {"id": "total_rows", "kind": "total_rows", "column": "-", "rows_affected": len(rows), "recommended": True,
            "rows": rows,
            "text": f"Remove {len(rows)} total row(s): they say Total and their numbers are the sum of the rows above "
                    f"({shown}). Kept, they would count every amount twice."}


def suggest(d: pd.DataFrame) -> list:
    """suggestions for a table that already went through safe_steps"""
    return _duplicates(d) + _placeholders(d) + _spelling(d)


def plan(raw: pd.DataFrame, chosen=None) -> dict:
    """the table after the sheet-level steps, plus every suggestion (header row and total rows first). Order:
    1. a title above the headers (suggestion) 2. fully empty rows (always removed) 3. total rows (suggestion,
    found before numbers are converted, so a 'Total' label in a number column is still seen) 4. safe steps
    5. the other suggestions"""
    t, log, code, sheet = raw, [], ["clean = df.copy()"], []
    by = lambda s: (chosen is None and s["recommended"]) or (chosen is not None and s["id"] in set(chosen))
    who = lambda: " (you chose it)" if chosen is not None else " (recommended)"
    h = header_suggestion(t)
    if h:
        sheet.append(h)
        h["applied"] = by(h)
        if h["applied"]:
            t = use_header(t, h["row"])
            code.append(f"clean = use_header(clean, {h['row']})  # cleaning.py: row {h['row'] + 2} holds the names")
            log.append({"action": "used the real header row; the title above it was dropped" + who(),
                        "column": "-", "rows_affected": h["row"] + 1})
    blank = empty_rows(t)
    if blank.any():
        t = t[~blank].reset_index(drop=True)
        code.append("clean = clean[~empty_rows(clean)].reset_index(drop=True)")
        log.append({"action": "removed rows where every cell is empty (fixed step)", "column": "-",
                    "rows_affected": int(blank.sum())})
    tot = total_rows(t)
    if tot:
        sheet.append(tot)
        tot["applied"] = by(tot)
        if tot["applied"]:
            t = t.drop(index=t.index[tot["rows"]]).reset_index(drop=True)
            code.append(f"clean = clean.drop(index={tot['rows']}).reset_index(drop=True)  # total rows")
            log.append({"action": "removed total rows" + who(), "column": "-", "rows_affected": tot["rows_affected"]})
    return {"table": t, "log": log, "code": code, "sheet": sheet}


def suggestions_for(raw: pd.DataFrame) -> list:
    """every suggestion for a raw table, before anything is applied"""
    p = plan(raw)
    return p["sheet"] + suggest(safe_steps(p["table"])[0])


def apply(raw: pd.DataFrame, chosen=None) -> dict:
    """sheet steps + safe steps + the chosen suggestions (None = the recommended ones). Returns
    {"clean", "log", "suggestions" (each with "applied"), "code" (the same steps as readable Python)}"""
    p = plan(raw, chosen)
    d, safe_log = safe_steps(p["table"])
    log = p["log"] + safe_log
    sugs = suggest(d)
    ids = {s["id"] for s in sugs if s["recommended"]} if chosen is None else set(chosen)
    code = p["code"] + ["clean.columns = [str(c).strip() for c in clean.columns]",
                        "for c in clean.select_dtypes(include=['object', 'string']).columns:",
                        "    clean[c] = merge_case_variants(clean[c])",
                        "clean, _ = auto_types(clean, share=0.98)  # columns that are cleanly numbers or dates"]
    # duplicates last, so a typo fix or a placeholder can make two rows equal first
    for s in sorted(sugs, key=lambda x: x["kind"] == "duplicate_rows"):
        s["applied"] = s["id"] in ids
        if not s["applied"]:
            continue
        c = s["column"]
        if s["kind"] in ("spelling", "arabic_letters"):
            d[c] = d[c].replace(s["map"])
            code.append(f"clean[{c!r}] = clean[{c!r}].replace({s['map']!r})")
            action = "merged " + ", ".join(f"'{a}' into '{b}'" for a, b in s["map"].items())
        elif s["kind"] == "placeholders":
            d[c] = d[c].where(~is_missing(d[c]))
            code.append(f"clean[{c!r}] = clean[{c!r}].where(~is_missing(clean[{c!r}]))")
            if s.get("to_number"):
                from helpers import to_number
                d[c] = to_number(d[c])
                code.append(f"clean[{c!r}] = to_number(clean[{c!r}])")
            action = "marked placeholders as missing" + (" and read as numbers" if s.get("to_number") else "")
        else:  # duplicate_rows
            n = int(d.duplicated().sum())
            d = d.drop_duplicates().reset_index(drop=True)
            code.append("clean = clean.drop_duplicates().reset_index(drop=True)")
            action, s["rows_affected"] = "removed exact copies of rows", n
        log.append({"action": action + " (you chose it)" if chosen is not None else action + " (recommended)",
                    "column": c, "rows_affected": int(s["rows_affected"])})
    return {"clean": d.reset_index(drop=True), "log": log, "suggestions": p["sheet"] + sugs, "code": "\n".join(code)}
