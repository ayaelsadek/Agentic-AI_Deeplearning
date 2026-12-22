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
    d, converted = auto_types(d, share=0.98)
    for c, info in converted.items():
        log.append({"action": f"converted text to {info['to']} (fixed step)"
                    + (f"; {info['lost']} values could not be read" if info.get("lost") else ""),
                    "column": c, "rows_affected": int(info["converted"])})
    return d, log


def _unique_ids(d: pd.DataFrame) -> list:
    """columns NAMED as ids (customerID, order_no...) whose values are all different once exact copies are set
    aside. The name must say id: "different on every row" alone is not enough, because after removing the
    copies almost any column of a small table is different on every row"""
    try:
        from answer_checks import _ID_NAME, _ID_NAME_LOW, column_roles
    except ImportError:
        return []
    if d.shape[1] < 2:
        return []
    roles = column_roles(d.drop_duplicates())
    return [c for c, r in roles.items() if r.get("role") == "id" and r.get("unique")
            and (_ID_NAME.search(str(c).strip()) or _ID_NAME_LOW.search(str(c).strip().lower()))]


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


def suggest(d: pd.DataFrame) -> list:
    """suggestions for a table that already went through safe_steps"""
    return _duplicates(d) + _placeholders(d) + _spelling(d)


def apply(raw: pd.DataFrame, chosen=None) -> dict:
    """safe steps + the chosen suggestions (None = the recommended ones). Returns
    {"clean", "log", "suggestions" (each with "applied"), "code" (the same steps as readable Python)}"""
    d, log = safe_steps(raw)
    sugs = suggest(d)
    ids = {s["id"] for s in sugs if s["recommended"]} if chosen is None else set(chosen)
    code = ["clean = df.copy()", "clean.columns = [str(c).strip() for c in clean.columns]",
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
    return {"clean": d.reset_index(drop=True), "log": log, "suggestions": sugs, "code": "\n".join(code)}
