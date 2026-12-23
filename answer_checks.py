# Rule checks with no LLM: every bug we fixed once becomes a check, so it cannot quietly come back.
#
# Two uses:
#   wording_checks(answer)                  senior-analyst wording of the explanation (must-have / banned);
#                                           the agent rewrites the explanation once when it fails
#   live_checks(answer, columns)            fast, runs inside the agent on every answer (ask()):
#                                           an answer with a problem is never auto-saved to memory
#   all_checks(answer, df_raw, df_clean)    everything, used by eval.py
#   cleaning_checks(raw, clean, code)       checks the one-time cleaning step
#
# Arabic data has its own checks: Arabic-Indic digits (٠-٩) lost in conversion, one name in two
# spellings (أ/ا, ى/ي, ة/ه), names rewritten by cleaning, and Arabic chart labels drawn broken.
#
# Each check returns a list of short problem strings; [] means OK.
import math
import re

import pandas as pd

VERSION = "2026-12-23.3"  # must match data_analyst_agent.CHECKS_VERSION and helpers.VERSION

CHART_LINE = re.compile(r"^تم حفظ الرسم في .*$", re.MULTILINE)  # the app's own "chart saved" line

# internal result keys that must never appear as words in the explanation (demo review 4)
INTERNAL_KEYS = ["small_group_below", "parsed_check", "cannot_answer", "data_covers",
                 "groups_with_1_or_2_rows", "class_balance_%", "recall_per_class_%",
                 "few_rows", "n_rows", "total_groups"]


def _result_text(answer: dict) -> str:
    return CHART_LINE.sub("", str(answer.get("result") or ""))


def numbers_in(text: str, split: bool = True) -> set:
    """every number written in a text: '10,000' gives 10000 (and, with split, 10 and 0 too, because
    '[10,0]' in a result is a list), '42.71' gives 42.71"""
    found = set()
    text = re.sub(r"(?<=\d)[ \u00a0\u202f\u2009](?=\d{3}(?!\d))", "", text or "")  # "44 606" -> 44606
    for tok in re.findall(r"-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?", text):
        for part in [tok.replace(",", "")] + (tok.split(",") if split else []):
            try:
                found.add(float(part))
            except ValueError:
                pass
    return found


# ------------------------------------------------------------------ single checks
def check_invented_dates(code: str) -> list:
    """relative times ('3 days ago') turned into calendar dates with today's date"""
    code = code or ""
    today = re.search(r"(datetime|date|Timestamp)\.(now|today)\(|Timestamp\(\s*['\"](today|now)|"
                      r"to_datetime\(\s*['\"](today|now)", code)
    relative = re.search(r"days?_ago|\bago\b|to_timedelta|Timedelta|timedelta|DateOffset", code)
    if today and relative:
        return ["invented_dates: the code builds dates from today's date and a relative time "
                "('x days ago'); the collection date is unknown"]
    return []


def check_missing_n(answer: dict) -> list:
    """a median/mean per group (a chart or a table) must come with the group's n (rule 8d / 13)"""
    code, result = answer.get("code") or "", _result_text(answer)
    grouped = re.search(r"groupby|pivot_table|crosstab", code)
    stat = re.search(r"\.(median|mean)\(|['\"](median|mean)['\"]", code)
    if not (grouped and stat):
        return []
    if re.search(r"(^|[^a-z])n($|[^a-z])|n_|count|size|rows", result, re.IGNORECASE):
        return []
    where = "chart" if answer.get("chart") else "table"
    return [f"missing_n: a median/mean per group ({where}) has no n (rows per group) in the result"]


def check_leaked_keys(answer: dict, columns=()) -> list:
    """result keys such as small_group_below written as words in the explanation"""
    text = answer.get("explanation") or ""
    cols = {str(c) for c in columns}
    keys = set(INTERNAL_KEYS)
    # snake_case dict keys of this result (n_with_stipend, share_%...) that are not data columns
    keys |= {k for k in re.findall(r"['\"]([a-z][a-z0-9]*_[a-z0-9_%]+)['\"]\s*:", _result_text(answer))}
    leaked = sorted(k for k in keys - cols if re.search(r"(?<![\w])" + re.escape(k) + r"(?![\w])", text))
    return [f"leaked_keys: the explanation shows internal key(s) {leaked}"] if leaked else []


# ------------------------------------------------------------------ names: data names vs names the code made up
# The explainer writes data names in backticks. A name is allowed in backticks only when it is IN THE DATA
# (a column or a value) or a value in the result's rows (a group label). Names the code made up
# (median_stipend, internships, few_rows = False) are turned into plain words BEFORE explaining
# (render_result), and any that still appear in backticks are sent back (check_names).
READABLE = {"n": "n", "n_rows": "rows", "few_rows": "few rows", "small_group_below": "small-group cutoff (rows)",
            "cannot_answer": "cannot answer", "data_covers": "data covers", "parsed_check": "conversion check",
            "share_%": "% of all rows", "rate_%": "rate %", "total_groups": "number of groups",
            "groups_with_1_or_2_rows_%": "groups with 1 or 2 rows (%)", "ci_low_%": "95% interval low",
            "ci_high_%": "95% interval high"}


def _is_table(x) -> bool:
    return isinstance(x, dict) and "_table" in x and "rows" in x


def readable(name, keep=()) -> str:
    """a result label in plain words: data names (`keep`) stay as they are, made-up snake_case names
    lose their underscores (median_stipend -> median stipend), internal keys get a fixed wording"""
    name = str(name)
    if name in keep:
        return name
    if name in READABLE:
        return READABLE[name]
    if "_" in name and re.fullmatch(r"[\w%]+", name):
        return re.sub(r"\s+", " ", name.replace("_", " ")).strip()
    return name


def _fmt(v, sep: bool = False) -> str:
    """a number for the reader; sep=True writes thousands separators (10,250), as the charts do. Labels
    (the first column of a table, years) keep sep=False: "2024" never becomes "2,024"."""
    if isinstance(v, bool) or v is None:
        return "-" if v is None else str(v)
    if isinstance(v, int):
        return f"{v:,}" if sep else str(v)
    if isinstance(v, float):
        if v.is_integer():
            return f"{v:,.0f}" if sep else f"{v:.0f}"
        if abs(v) >= 1:
            return (f"{v:,.2f}" if sep else f"{v:.2f}").rstrip("0").rstrip(".")
        return f"{v:.4g}"
    return str(v)


_YEAR = re.compile(r"year|سنة|عام|\bid\b|_id$|code|zip|phone", re.IGNORECASE)


def small_cutoff_of(struct):
    """the small-group cutoff the result states (small_group_below, small_group_cutoff...), or None"""
    if isinstance(struct, dict):
        for k, v in struct.items():
            if re.search(r"small_group|cutoff", str(k), re.IGNORECASE) and _num(v):
                return v
    return None


def split_small(table: dict, cutoff=None) -> tuple:
    """(rows with enough data, small rows) of a table: small = few_rows True, or n below the cutoff"""
    cols = [str(c) for c in table["_table"]]
    few = cols.index("few_rows") if "few_rows" in cols else None
    n_idx = cols.index("n") if "n" in cols else next((i for i, c in enumerate(cols) if _is_n(c)), None)
    big, small = [], []
    for r in table["rows"]:
        is_small = (few is not None and r[few] is True) or (
            cutoff is not None and n_idx is not None and _num(r[n_idx]) and r[n_idx] < cutoff)
        (small if is_small else big).append(r)
    return big, small


def render_result(struct, keep=(), max_rows: int = 30) -> str:
    """the result for the explainer: tables as 'a | b' rows, dicts as 'label: value', every made-up
    label in plain words (readable), whole numbers without '.0'. keep = data columns and values.
    Small groups are a block of their own, so the explainer never counts one as reliable (demo run 4, Q4:
    "5 months" with n=60 was listed among the groups "with at least 66 rows")."""
    keep = set(keep)
    lines = []
    cutoff = small_cutoff_of(struct)

    def walk(x, indent, label=None):
        if _is_table(x):
            if label:
                lines.append(f"{indent}{label}:")
                indent += "  "
            cols = [str(c) for c in x["_table"]]
            big, small = split_small(x, cutoff)
            keep_idx = [i for i, c in enumerate(cols) if c != "few_rows"]
            g = group_col(cols, x["rows"]) if x["rows"] else -1
            dur = g >= 0 and _dur_col(cols[g])  # months as groups: 0.2308 -> "1 week" (never "0.2308 months")
            row = lambda r: indent + " | ".join(group_name(r[i], cols[i], words=False) if dur and i == g else
                                                p_text(r[i]) if _P_KEY.search(cols[i]) else
                                                _fmt(r[i], sep=j > 0 and not _YEAR.search(cols[i]))
                                                for j, i in enumerate(keep_idx))
            lines.append(indent + " | ".join(readable(cols[i], keep) for i in keep_idx))
            if small:
                lines.append(indent + "groups with enough rows:")
            lines.extend(row(r) for r in big[:max_rows])
            if small:
                why = f"fewer than {_fmt(cutoff)} rows" if cutoff is not None else "too few rows"
                lines.append(f"{indent}small groups ({why}; not reliable, never part of a trend or a ranking):")
                lines.extend(row(r) for r in small[:max_rows])
            shown = len(big[:max_rows]) + len(small[:max_rows])
            if x.get("n_rows", shown) > shown:
                lines.append(f"{indent}(first {shown} of {x['n_rows']} rows)")
        elif isinstance(x, dict):
            if label:
                lines.append(f"{indent}{label}:")
                indent += "  "
            for k, v in x.items():
                walk(v, indent, readable(k, keep))
        elif isinstance(x, list) and any(isinstance(i, (dict, list)) for i in x):
            if label:
                lines.append(f"{indent}{label}:")
            for i in x:
                walk(i, indent + "  ", "-")
        elif label and _P_KEY.search(str(label).replace(" ", "_")) and _num(x):
            lines.append(f"{indent}{label}: {p_text(x)}")  # p = 0.0 is "< 0.001" (fix run 11b, B)
        else:
            sep = not _YEAR.search(str(label or ""))
            val = ", ".join(_fmt(i, sep) for i in x) if isinstance(x, list) else _fmt(x, sep)
            lines.append(f"{indent}{label}: {val}" if label else indent + val)

    walk(struct, "")
    return "\n".join(lines)


def data_names(df: pd.DataFrame = None, limit: int = 20000) -> set:
    """every name that is IN the data: columns, values of text columns, items of list columns"""
    ok = set()
    if df is None:
        return ok
    ok |= {str(c).strip() for c in df.columns}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        u = pd.Series(s.dropna().astype(str).str.strip().unique())
        if len(u) > limit:
            continue
        ok |= {v for v in u if len(v) <= 80}
        if len(u) and u.str.contains(",").mean() > 0.3:  # list column "A, B, C": its items too
            ok |= {v for v in u.str.split(",").explode().str.strip() if 0 < len(v) <= 80}
    return ok


def allowed_names(df: pd.DataFrame = None, struct=None, data: set = None) -> set:
    """names allowed in backticks: data_names + the labels in the result's rows + dict keys that are
    labels, not made-up identifiers ('Work from home' yes, 'median_stipend_wfh' no)"""
    ok = set(data) if data is not None else data_names(df)

    def walk(x):
        if _is_table(x):
            for r in x["rows"]:
                ok.update(v.strip() for v in r if isinstance(v, str))
        elif isinstance(x, dict):
            for k, v in x.items():
                if "_" not in k:
                    ok.add(k.strip())
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            ok.add(x.strip())
    walk(struct)
    return ok


def check_names(answer: dict, allowed: set) -> list:
    """names in backticks that are not in the data: column names the code made up (`median_stipend`,
    `internships`), internal flags (`few_rows = False`). Backticks promise the reader a data name."""
    low = {str(a).lower() for a in allowed}
    bad = []
    for span in re.findall(r"`([^`\n]{1,80})`", answer.get("explanation") or ""):
        t = span.strip()
        if t.lower() in low or re.fullmatch(r"[\d.,%\s₹$€£-]*", t) or t in bad:
            continue
        bad.append(t)
    if bad:
        return [f"names: {bad[:4]} in backticks are not columns or values of the data; backticks are only for data "
                f"names. Write made-up labels in plain words (e.g. 'median stipend', not `median_stipend`)"]
    return []


# ------------------------------------------------------------------ comparisons, found from the structure
# A comparison = two or more groups set side by side by a statistic (median, mean, rate...). Found from the
# RESULT'S STRUCTURE (sandbox.to_struct), whatever the code called its keys:
#   a table with 2+ rows and a statistic column        (group_stats, groupby().agg, rate_by, pivot)
#   a dict of 2+ dicts that share a statistic key      ({'Work from home': {'median':..}, 'Other': {...}})
#   a flat dict with 2+ keys of the same statistic     ({'median_wfh': .., 'median_other': ..})
#   or, when the result shows none of these, code that compares (group_stats, rate_by, compare_two,
#   groupby(..).mean/median, d[m] vs d[~m])
# Each comparison needs every group's n (the base of the statistic) -> comparison_hints sends it back once;
# its explanation needs the association sentence, and a small-group warning when a group is small.
_STAT_TOKEN = re.compile(r"(?:^|[_ ])(median|mean|avg|average|rate)(?=$|[_ %])", re.IGNORECASE)
_N_NAME = re.compile(r"^(?:n|n_rows|rows|count|size)$|^n_|_n$|(?:^|_)(?:count|rows)(?:_|$)", re.IGNORECASE)
_CODE_COMPARES = re.compile(r"\b(?:group_stats|rate_by|compare_two)\(|groupby\([^\n]*\)[^\n]*\.(?:mean|median)\(|"
                            r"\.agg\([^\n]*(?:mean|median)|\[\s*~\s*\w+\s*\][^\n]*\.(?:mean|median)\(")


def _is_n(name) -> bool:
    """a column / key that holds rows per group (n, n_rows, n_with_stipend, count_wfh), not a flag or a share"""
    name = str(name)
    return bool(_N_NAME.search(name)) and name != "few_rows" and not name.endswith("%") and "below" not in name


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def find_comparisons(code: str = "", struct=None) -> list:
    """every comparison of groups by a statistic in this answer: [{"where", "stat", "groups", "has_n", "small"}]"""
    found = []
    cutoff = struct.get("small_group_below") if isinstance(struct, dict) else None
    cutoff = cutoff if _num(cutoff) else None

    def n_column(cols, rows):
        """the column with rows per group: a name like n / n_rows / count_x, or else a column of whole
        numbers that is not the label or a statistic (demo Q1 called it 'internships')"""
        named = next((i for i, c in enumerate(cols) if _is_n(c)), None)
        if named is not None:
            return named
        return next((i for i, c in enumerate(cols) if i > 0 and not _STAT_TOKEN.search(c) and "%" not in c
                     and rows and all(isinstance(r[i], int) and not isinstance(r[i], bool) and r[i] >= 0
                                      for r in rows)), None)

    def small_rows(cols, rows, idx_n):
        idx_few = cols.index("few_rows") if "few_rows" in cols else None
        return any((idx_few is not None and r[idx_few] is True) or
                   (cutoff and idx_n is not None and _num(r[idx_n]) and r[idx_n] < cutoff) for r in rows)

    def walk(x, path):
        if _is_table(x):
            cols = [str(c) for c in x["_table"]]
            stat = [c for c in cols if _STAT_TOKEN.search(c) and not c.startswith("ci_")]
            if x.get("n_rows", len(x["rows"])) >= 2 and stat:
                idx_n = n_column(cols, x["rows"])
                found.append({"where": path or "table", "stat": stat[0], "groups": x.get("n_rows", len(x["rows"])),
                              "has_n": idx_n is not None, "small": small_rows(cols, x["rows"], idx_n)})
            return
        if isinstance(x, dict):
            subs = {k: v for k, v in x.items() if isinstance(v, dict) and not _is_table(v)}
            if len(subs) >= 2:
                keys = [{k for k, v in s.items() if _num(v) and _STAT_TOKEN.search(k)} for s in subs.values()]
                common = set.intersection(*keys) if keys else set()
                if common:
                    has_n = all(any(_is_n(k) and _num(v) for k, v in s.items()) for s in subs.values())
                    small = any(s.get("few_rows") is True or (cutoff and _num(s.get("n")) and s["n"] < cutoff)
                                for s in subs.values())
                    found.append({"where": path or "dict", "stat": sorted(common)[0], "groups": len(subs),
                                  "has_n": has_n, "small": small})
            flat = {k: v for k, v in x.items() if _num(v)}
            by_stat = {}
            for k in flat:
                m = _STAT_TOKEN.search(k)
                if m and not k.startswith("ci_"):
                    by_stat.setdefault(m.group(1).lower(), []).append(k)
            for stat, ks in by_stat.items():
                if len(ks) >= 2:
                    n_keys = [k for k in flat if _is_n(k)]
                    found.append({"where": path or "dict", "stat": f"{ks[0]} / {ks[1]}", "groups": len(ks),
                                  "has_n": len(n_keys) >= len(ks), "small": False})
            for k, v in x.items():
                walk(v, f"{path}.{k}" if path else k)
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]")

    walk(struct, "")
    if not found and _CODE_COMPARES.search(code or ""):
        def any_n(x):
            if _is_table(x):
                return any(_is_n(c) for c in x["_table"])
            if isinstance(x, dict):
                return any(_is_n(k) for k in x) or any(any_n(v) for v in x.values())
            return isinstance(x, list) and any(any_n(v) for v in x)
        found.append({"where": "code", "stat": "a statistic", "groups": 2, "has_n": any_n(struct), "small": False})
    return found


def _as_struct(output):
    """a printed dict result back to data (for callers that only have the text); None when not possible"""
    import ast
    try:
        return ast.literal_eval(CHART_LINE.sub("", str(output or "")).strip())
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None


_TEXT_OK = re.compile(r"cannot_answer|definition|cleaning|data_covers|lost_examples|examples|keywords|note", re.IGNORECASE)


def text_in_result_hints(struct) -> list:
    """sentences the CODE wrote into `result` ("stable compensation", "correlated with full-time roles"):
    claims nobody checked, which the explainer then repeats (demo run 4, Q5). Numbers only."""
    long = []

    def walk(x, key=""):
        if isinstance(x, dict) and not _is_table(x):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif isinstance(x, str) and len(x) > 160 and len(x.split()) > 20 and not _TEXT_OK.search(key):
            long.append(key or "result")
    walk(struct)
    if long:
        return [f"`result` holds written sentences ({', '.join(dict.fromkeys(long))}): the code must return numbers "
                "and tables only (rule 5); the explanation writes the words. Replace each sentence with the numbers "
                "it is based on (an empty or missing period goes in `cannot_answer`)"]
    return []


def agg_size_hints(code: str) -> list:
    """agg(n=size, median=...) : size counts every row of the group, also rows whose value is empty, so
    it is not the base of the median (demo run 4, Q1: n=2046 but only 1775 stipends)"""
    code = code or ""
    for m in re.finditer(r"\.agg\(", code):
        call = code[m.end():m.end() + 500]
        if re.search(r"['\"]size['\"]|\blen\b", call) and re.search(r"['\"](?:median|mean)['\"]", call) \
                and "group_stats(" not in code:
            return ["the n next to the median counts ALL rows of each group (size), also rows whose value is empty, "
                    "so it is not the base of the median: use group_stats(d, by, col), which gives n_rows (all rows) "
                    "and n (rows with a value)"]
    return []


def comparison_hints(code: str = "", struct=None) -> list:
    """a comparison whose groups have no n: sent back to the coder once (helper_check)"""
    return [f"the result compares {c['groups']} groups by {c['stat']} but has no n (rows) for each group: put every "
            "group's n next to its statistic, e.g. {'Work from home': {'median': ..., 'n': ...}, 'Other': "
            "{'median': ..., 'n': ...}}, or use group_stats / rate_by, which give n"
            for c in find_comparisons(code, struct) if not c["has_n"]][:1]


# ------------------------------------------------------------------ the method, in one short line (no code)
# The explainer gets the question, the result and this line, never the code: with code in front of it, it
# wrote about the code ("the extra column was not requested"). The line holds what the reader needs:
# rows, columns used, conversions, filters and definitions.
_STEPS = [
    (r"\bto_number\(", "text converted to numbers (values that could not be read are left out)"),
    (r"\bto_dates\(", "text converted to dates"),
    (r"\bdays_ago\(", "relative times ('3 days ago') read as days; there are no calendar dates"),
    (r"\bis_missing\(", "placeholders such as '-' or 'N/A' counted as missing"),
    (r"\bcount_by\(", "rows counted per value"),
    (r"\bgroup_stats\(", "median and mean per group, with rows per group"),
    (r"\brate_by\(", "rate per group with a 95% interval and rows per group"),
    (r"\bcompare_two\(", "two groups compared with a Mann-Whitney test"),
    (r"\bcrosstab_share\(|crosstab\(", "a cross-table of two columns"),
    (r"\bhas_item\(|sep\s*=\s*['\"],", "list values split into items; one row can count for several items"),
    (r"\bcategorize\(", "values put into categories by keywords; no match is 'Other'"),
    (r"\btop_bottom\(|\.head\(|\.nlargest\(|\.nsmallest\(", "only the top / bottom rows are shown"),
    (r"\bover_time\(", "values per period"),
    (r"\btop_correlations\(|\.corr\(", "correlations between columns"),
    (r"\.dropna\(", "rows with an empty value dropped"),
    (r"\.sample\(", "a random sample of rows"),
    (r"\.query\(|\w\[\s*~|\w\[\s*\(?\s*\w+\[['\"]|\.loc\[\s*~?\s*\(?\s*[A-Za-z_][\w\[\]'\"]*\s*[,&|=]|\.isin\(",
     "some figures use only part of the rows (a filter or one group)"),
]


_F_COL = r"\w+\s*\[\s*['\"]([^'\"]+)['\"]\s*\]"
_F_MODS = r"((?:\.\s*(?:str\.)?(?:lower|upper|strip|casefold)\(\s*\)|\.astype\(\s*str\s*\))*)"
_F_TEXT = re.compile(r"(~\s*\(?\s*)?" + _F_COL + _F_MODS + r"\s*\.\s*str\s*\.\s*(contains|startswith|endswith|match|fullmatch)"
                     r"\(\s*(r?['\"][^'\"]+['\"])([^)]*)\)")
_F_HAS = re.compile(r"(~\s*\(?\s*)?has_item\(\s*" + _F_COL + r"\s*,\s*(['\"][^'\"]+['\"])")
_F_CMP = re.compile(_F_COL + _F_MODS + r"\s*(==|!=)\s*(['\"][^'\"]+['\"])")
_F_ISIN = re.compile(r"(~\s*\(?\s*)?" + _F_COL + _F_MODS + r"\s*\.\s*isin\(\s*(\[[^\]]*\])")
_F_VERB = {"contains": "contains", "startswith": "starts with", "endswith": "ends with", "match": "starts with",
           "fullmatch": "is"}


def text_filters(code: str, limit: int = 6) -> list:
    """the text filters the code applied, in plain words, for the explainer: "kept rows where `item_name` contains
    'Canned' and not 'pack'" (Chipotle cp06: with only the method line, the explainer guessed from a variable
    name and wrote "orders where quantity equals 1"). Only what the code literally does; no model."""
    import ast
    code = code or ""
    found = []  # (position, column, phrase)

    def lit(s):
        try:
            return repr(ast.literal_eval(s))
        except Exception:
            return s

    for m in _F_TEXT.finditer(code):
        neg, col, mods, verb, pat, rest = m.groups()
        how = f"{_F_VERB[verb]} {lit(pat)}" + (" (any case)" if re.search(r"case\s*=\s*False", rest) or
                                                re.search(r"lower|upper|casefold", mods or "") else "")
        if neg:
            how = "does not " + {"contains": "contain", "starts with": "start with", "ends with": "end with",
                                 "is": "equal"}[_F_VERB[verb]] + how[len(_F_VERB[verb]):]
        found.append((m.start(), col, how))
    for m in _F_HAS.finditer(code):
        neg, col, item = m.groups()
        found.append((m.start(), col, ("does not list " if neg else "lists the item ") + lit(item)))
    for m in _F_CMP.finditer(code):
        col, mods, op, val = m.groups()
        found.append((m.start(), col, ("is " if op == "==" else "is not ") + lit(val)))
    for m in _F_ISIN.finditer(code):
        neg, col, mods, vals = m.groups()
        try:
            items = ast.literal_eval(vals)
            shown = ", ".join(repr(x) for x in items[:5]) + (" ..." if len(items) > 5 else "")
        except Exception:
            shown = vals
        found.append((m.start(), col, ("is not one of " if neg else "is one of ") + shown))
    by_col = {}
    for _, col, phrase in sorted(found):
        if phrase not in by_col.setdefault(col, []):
            by_col[col].append(phrase)
    return [f"kept rows where `{c}` " + " and ".join(p) for c, p in list(by_col.items())[:limit]]


def method_summary(code: str, df: pd.DataFrame = None) -> str:
    """one plain line on how the result was made: rows, data columns used, steps (no code)"""
    code = code or ""
    parts = []
    if df is not None:
        m = re.search(r"\[\s*['\"]([^'\"]+)['\"]\s*\]\s*\.nunique\(|subset\s*=\s*\[?\s*['\"]([^'\"]+)['\"]", code)
        if m or re.search(r"\.nunique\(|drop_duplicates\(", code):
            col = next((g for g in (m.groups() if m else ()) if g), None)
            what = f"distinct `{col}` values" if col else "distinct values"
            parts.append(f"{len(df)} rows in the data (one per line); the result counts {what}, so {len(df)} is "
                         f"rows, never the result's unit (orders, invoices, customers)")
        else:
            parts.append(f"{len(df)} rows in the data")
        used = [str(c) for c in df.columns if re.search(r"['\"]" + re.escape(str(c)) + r"['\"]", code)]
        if used:
            parts.append("columns used: " + ", ".join(f"`{c}`" for c in used[:8]))
    filters = text_filters(code)
    if filters:  # what the code actually filtered: the answer describes this, not a guess from names
        parts.append("filters in the code: " + "; ".join(filters))
    steps = [what for pattern, what in _STEPS if re.search(pattern, code)]
    if steps:
        parts.append("; ".join(dict.fromkeys(steps)))
    return ". ".join(parts) + "." if parts else ""


def check_file_paths(answer: dict) -> list:
    """plt.savefig in the code, or a file path in the result (rule 8g)"""
    problems = []
    if re.search(r"\.savefig\(", answer.get("code") or ""):
        problems.append("file_paths: the code calls savefig (the app saves the chart itself)")
    if re.search(r"\.(png|jpe?g|svg|pdf|csv)\b|[A-Za-z]:\\\\|/tmp/|charts/", _result_text(answer), re.IGNORECASE):
        problems.append("file_paths: the result contains a file path")
    if re.search(r"\.(png|jpe?g|svg)\b|charts/", answer.get("explanation") or "", re.IGNORECASE):
        problems.append("file_paths: the explanation mentions a file path")
    return problems


def check_numbers_supported(answer: dict, min_share: float = 0.8, rows: int = None) -> list:
    """numbers in the explanation that are not in the result (an invented or mis-copied number).
    Numbers from the question itself ("at least 300 reviews") are supported too."""
    said = {x for x in numbers_in(answer.get("explanation") or "", split=False) if abs(x) >= 100}
    real = numbers_in(_result_text(answer)) | numbers_in(answer.get("question") or answer.get("q") or "")
    if rows:
        real.add(float(rows))  # the data's own row count is a real number (eval in09, ar09, nf10)
    if not said:
        return []
    # a gap or a total of two result numbers is supported too (nf07: 2437 - 2106 = 331)
    big = sorted(y for y in real if abs(y) >= 1)[:300]
    real = real | {a + b for i, a in enumerate(big) for b in big[i:]} | {abs(a - b) for a in big for b in big}
    near = lambda x: any(abs(x - y) <= max(0.01, abs(y) * 0.005) for y in real)
    missing = sorted(x for x in said if not near(x))
    if 1 - len(missing) / len(said) < min_share:
        shown = ", ".join(f"{x:g}" for x in missing[:5])
        return [f"unsupported_numbers: explanation numbers not in the result: {shown}"]
    return []


def check_text_under_count(answer: dict) -> list:
    """a name stored under a count key, e.g. {'title_count': 'United States', 'count': 3297} (nf04):
    the labels were shifted by a column rename, so names and numbers no longer match"""
    bad = re.findall(r"['\"]((?:n|count|total|size|n_[\w%]*|[\w%]*_(?:count|n|total))|[\w%]*_%)['\"]\s*:\s*['\"]([^'\"]{1,60})['\"]",
                     _result_text(answer))
    bad = [(k, v) for k, v in bad if not re.fullmatch(r"\s*-?[\d.,]+\s*%?\s*", v)]
    if bad:
        return [f"text_under_count: a count key holds a name ({bad[0][0]}={bad[0][1]!r}); labels and counts are shifted"]
    return []


# hand-written pandas that a tested helper in helpers.py replaces (eval only: a hint, not an error)
HELPER_BYPASS = [
    (r"value_counts\([^)]*\)\s*\.\s*reset_index\(\s*\)", "count_by",
     "value_counts().reset_index() (its column names change between pandas versions)"),
    (r"\.str\.split\([^)]*\)\s*\.\s*explode\(", "count_by(..., sep=',') or has_item",
     "a hand-written split + explode of a list column"),
    (r"^(?!.*is_datetime64).*pd\.to_datetime\((?![^\n]*strip)(?![^\n]*to_dates)", "to_dates",
     "pd.to_datetime without stripping spaces first (nf05 lost 17 dates)"),
    (r"\.str\.replace\(\s*['\"],['\"]", "to_number", "hand-written thousands-separator parsing"),
]


def check_helper_bypass(code: str) -> list:
    """code that re-does by hand what a tested helper does (the prompt says to use the helper)"""
    code = code or ""
    if re.search(r"is_datetime64", code):  # converting a column that is already a date is harmless
        code = re.sub(r"pd\.to_datetime\(", "", code)
    found = [f"{what} -> use {helper}" for pattern, helper, what in HELPER_BYPASS
             if re.search(pattern, code, re.MULTILINE)]
    return [f"helper_bypass: {'; '.join(found)}"] if found else []


def check_unsplit_list(answer: dict, df_raw: pd.DataFrame = None) -> list:
    """value_counts / count_by / groupby on a list column without splitting it (nf10: "Raúl Campos,
    Jan Suter" counted as one director). Needs the data to know which columns are lists."""
    if df_raw is None:
        return []
    from helpers import looks_like_list
    code = answer.get("code") or ""
    bad = []
    for col in sorted({str(c) for c in df_raw.columns}):
        q = r"['\"]" + re.escape(col) + r"['\"]"
        used = re.search(r"count_by\([^)]*" + q + r"(?![^)]*\bsep\s*=)", code) or \
            re.search(r"\[\s*" + q + r"\s*\]\s*\.\s*value_counts\(", code) or \
            re.search(r"groupby\(\s*\[?\s*" + q, code)
        dropped_lists = re.search(r"~\s*\(?\s*\w+\[\s*" + q + r"\s*\]\s*\.str\.contains\(\s*['\"],['\"]", code)
        if used and not dropped_lists and not re.search(q + r"[^\n]*\.str\.split\(", code) and looks_like_list(df_raw[col]):
            bad.append(col)
    return [f"unsplit_list: {bad} hold comma lists but were counted whole; use count_by(..., sep=',')"] if bad else []


# ------------------------------------------------------------------ hints that trigger ONE retry
_PLACEHOLDER_LITERAL = re.compile(r"""['"](?:\?|N/?A|n/?a|na|NA|null|NULL|none|None|missing)['"]""")
_HAND_BARS = re.compile(r"""\.barh?\(|kind\s*=\s*['"]barh?['"]|\.plot\.barh?\(""")
_GROUPED = re.compile(r"groupby\(|group_stats\(|count_by\(|rate_by\(|crosstab|pivot_table\(")
_HAND_DURATION = re.compile(r"/\s*4\.3|\*\s*4\.3|/\s*30(?:\.4)?\b|/\s*7\b|/\s*52\b|/\s*365|\*\s*12\b|"
                            r"str\.extract\([^)]*\\d", re.IGNORECASE)
_DIGITS_ONLY = re.compile(r"""\\d\+|\[0-9\]\+""")


_CHARTS = ["bar_chart", "line_chart", "scatter_chart", "hist_chart"]
_HAND_CHARTS = [
    (r"plt\.plot\(|\.plot\.line\(|kind\s*=\s*['\"]line['\"]|sns\.lineplot\(|\.plot\(\s*\)|"
     r"\.plot\((?![^)]*kind\s*=)[^)]*\b[xy]\s*=", "line_chart", "a line chart"),
    (r"plt\.scatter\(|\.scatter\(|kind\s*=\s*['\"]scatter['\"]|sns\.(?:scatterplot|regplot)\(", "scatter_chart",
     "a scatter chart"),
    (r"plt\.hist\(|\.hist\(|kind\s*=\s*['\"]hist['\"]|sns\.(?:histplot|displot)\(", "hist_chart", "a histogram"),
]


def plotted_table_hints(code: str) -> list:
    """bar_chart / line_chart draw one table and `result` holds another: the words would describe other
    numbers than the picture. The table passed to the chart must be in `result` (alone or inside a dict)."""
    import ast
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return []
    drawn = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("bar_chart", "line_chart") \
                and node.args and isinstance(node.args[0], ast.Name):
            drawn.append((node.func.id, node.args[0].id))
    if not drawn:
        return []
    in_result = set()
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AugAssign) else []
        for t in targets:
            base = t.value if isinstance(t, ast.Subscript) else t
            if isinstance(base, ast.Name) and base.id == "result":
                in_result |= {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
    return [f"{fn} draws `{name}` but `result` does not hold `{name}`: put the plotted table in result (e.g. "
            f"result = {{'table': {name}, ...}}) so the explanation describes the same numbers as the chart"
            for fn, name in drawn if name not in in_result][:1]


def helper_hints(code: str, df: pd.DataFrame) -> list:
    """problems in code that RAN, which a helper would have avoided. The agent sends them to the fixer
    once (HARD ar03: a hand-written placeholder list without '-' gave 0% instead of 12.69%; ar04: a
    hand-written digits + word map missed the dual 'ليلتين'). Data-aware, no LLM."""
    if df is None or not code:
        return []
    from helpers import is_missing, to_number
    hints = []
    # bakery bk09: parse_check(...)["converted"] (a COUNT of rows) was used as the price of every row
    held = set(re.findall(r"(\w+)\s*=\s*parse_check\(", code))
    used = re.search(r"parse_check\([^\n]*\)\s*\[", code) or any(
        re.search(rf"(?<![\w\"'\[]){re.escape(v)}\s*\[\s*['\"](?:rows|converted|missing|lost|min|median|max)", code)
        for v in held)
    if used:
        hints.append("parse_check(...) returns COUNTS about a conversion (rows, converted, lost), only for "
                     "result['parsed_check']; never take a number out of it as data. Use the converted column itself, "
                     "e.g. d['price'] = to_number(d['price_text']).")
    text_cols = [c for c in df.select_dtypes(exclude=["number", "datetime"]).columns
                 if re.search(r"['\"]" + re.escape(str(c)) + r"['\"]", code)]
    if "is_missing(" not in code and _PLACEHOLDER_LITERAL.search(code):
        for c in text_cols:
            v = df[c].dropna().astype(str).str.strip()
            marks = v[is_missing(v)].value_counts()
            listed = set(re.findall(r"""['"]([^'"\n]{0,15})['"]""", code))
            missed = {k: int(n) for k, n in marks.items() if k not in listed}
            if missed:
                shown = ", ".join(f"'{k}' x{n}" for k, n in list(missed.items())[:3])
                hints.append(f"column '{c}' has placeholder values your list misses ({shown}): "
                             f"use is_missing(d['{c}']) instead of a hand-written list")
    if "to_number(" not in code and _DIGITS_ONLY.search(code):
        for c in text_cols:
            v = df[c]
            digits = v.astype(str).str.contains(r"\d", regex=True) & v.notna()
            helper = to_number(v).notna()
            if helper.sum() > digits.sum() + 0.05 * len(v):
                hints.append(f"column '{c}': reading digits finds a number in {int(digits.sum())} rows, "
                             f"to_number(d['{c}']) reads {int(helper.sum())} (it also reads number words such as "
                             f"'ليلة واحدة' and 'ليلتين'): use to_number")
    conv = re.findall(r"\b(to_number|to_dates|days_ago)\(\s*d\[\s*['\"]([^'\"]+)['\"]", code)
    if conv and "parse_check(" not in code:
        fn, col = conv[0]
        hints.append(f"you converted '{col}' with {fn} but did not report what the conversion kept and lost: add "
                     f"result[\"parsed_check\"] = parse_check(d['{col}'], <the converted column>) so the answer can "
                     "state the rows converted and the rows lost (ar04: 932 rows were lost without a word)")
    if "to_months(" not in code and _HAND_DURATION.search(code) and re.search(r"week|\bdays?\b", code, re.IGNORECASE) \
            and re.search(r"month", code, re.IGNORECASE):  # weeks or days turned into months by hand
        hints.append("durations were parsed by hand (weeks / days -> months): use to_months(d[col]) and group with "
                     "months_group(...), which labels under a month as '<1' instead of rounding it to a fake 0")
    if "to_months(" in code and "months_group(" not in code and any(f + "(" in code for f in _CHARTS):
        hints.append("the chart groups by months from to_months, which gives labels like 0.23 and 0.46 for weeks: "
                     "group with months_group(d['<months column>']) so the axis reads '<1', '1', '1-2', ... in order")
    if "days_ago(" in code and re.search(r"Timestamp\(\s*['\"](?:now|today)|Timestamp\.(?:now|today)\(|datetime\.(?:now|today)\(|"
                                         r"date\.today\(|to_datetime\(\s*['\"](?:now|today)|\.now\(\)|today\(\)", code):
        hints.append("rule 11: relative times ('3 days ago') are not dates, and the day the data was collected is "
                     "unknown, so never build dates from today's date. If the question needs calendar dates, return "
                     "result = {'cannot_answer': '<why>', 'data_covers': 'no calendar dates'} plus what CAN be "
                     "measured with days_ago, and nothing else")
    used = [f for f in _CHARTS if f + "(" in code]
    if used and re.search(r"plt\.(?:x|y)label\(|\.set_(?:x|y)label\(", code):
        hints.append(f"plt.xlabel / plt.ylabel after {used[0]} overwrite its axis titles (on a horizontal bar chart "
                     "they land on the wrong axis, demo Q4): pass the titles as arguments (value_label=, label_title=, "
                     "x_title=, y_title=) and remove those lines")
    for pattern, helper, what in _HAND_CHARTS:
        if re.search(pattern, code) and helper + "(" not in code:
            hints.append(f"{what} was drawn by hand: draw it with {helper}, which shows n, marks small groups "
                         "and writes plain axis titles")
    hints += plotted_table_hints(code)
    if _HAND_BARS.search(code) and "bar_chart(" not in code and _GROUPED.search(code) \
            and not re.search(r"bar_label\(|\.text\(|annotate\(", code):
        hints.append("a bar chart by group was drawn by hand with no n on the bars: draw it with "
                     "bar_chart(table, label, value) so every bar shows n and small groups are grey")
    return hints


_META = re.compile(r"not requested|was not asked|which may mislead|the code (?:used|computed|returns?)|this code|"
                   r"the result (?:table|dict\w*)|extra [`'\w%]+ column|الكود|لم يُطلب|لم يطلب|\breviewer|"
                   r"ملاحظات المراجع|المراجِع|المُراجع|المراجع:", re.IGNORECASE)
_STAT_KEY = re.compile(r"['\"](\w*(?:median|mean|avg|average|rate)\w*)['\"]\s*:\s*-?[\d.]+", re.IGNORECASE)


def result_hints(output: str, code: str = "", struct=None) -> list:
    """problems visible in the RESULT of code that ran (sent back once with helper_check): groups compared
    by a statistic with no n for each group (demo Q3: {'median_stipend_wfh': 5000, 'median_stipend_other':
    8000}). Reads the structure (find_comparisons); with only the text, a printed dict is read back."""
    struct = struct if struct is not None else _as_struct(output)
    return (comparison_hints(code, struct) + text_in_result_hints(struct) + agg_size_hints(code)
            + empty_column_hints(struct) + all_zero_hints(struct) + group_n_hints(struct) + lossy_parse_hints(struct))


def lossy_parse_hints(struct) -> list:
    """result["parsed_check"] says a conversion lost more than 20% of the filled values (horror run hm04: dates in
    3 formats read with one pd.to_datetime, two thirds became NaT): the answer stands on a fraction of the rows"""
    found = []

    def walk(x):
        if isinstance(x, dict):
            pc = x.get("parsed_check")
            if isinstance(pc, dict):
                found.append(pc)
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x[:50]:
                walk(v)
    walk(struct)
    out = []
    for pc in found:
        try:
            filled = int(pc.get("rows", 0)) - int(pc.get("missing", 0))
            lost = int(pc.get("lost", 0))
        except (TypeError, ValueError):
            continue
        if filled >= 5 and lost / filled > 0.2:
            ex = pc.get("lost_examples") or {}
            out.append(f"the conversion could not read {lost:,} of {filled:,} filled values ({lost / filled:.0%})"
                       + (", e.g. " + ", ".join(repr(k) for k in list(ex)[:3]) if ex else "")
                       + ": the answer would stand on a fraction of the rows. Read them (to_dates reads mixed date "
                       "formats, to_number reads '1,200' and '$5' text), or keep the count and say how many were left out")
    return out[:1]


def all_zero_hints(struct) -> list:
    """a table whose counts are 0 in every row (demo run 10: "0 internships in every month of 2025" from data with
    no calendar dates): the filter or the dates matched nothing"""
    if struct is None:
        return []
    for t in _tables(struct):
        if len(t["rows"]) < 3:
            continue
        for i, c in enumerate(t["_table"]):
            vals = [r[i] for r in t["rows"]]
            if i and all(_num(v) for v in vals) and all(v == 0 for v in vals):
                return [f"`{c}` is 0 in every row: the filter or the dates matched nothing. Check the values first; if "
                        "the data has no calendar dates, return result = {'cannot_answer': '<why>', "
                        "'data_covers': 'no calendar dates'} (rule 11) instead of a table of zeros"]
    return []


def empty_column_hints(struct) -> list:
    """a column of a result table that is empty in EVERY row (demo run 8, Q4: result["parsed_check"] = <a dict>
    made a column of NaN): it says nothing and the reader sees a broken table"""
    if struct is None:
        return []
    for t in _tables(struct):
        if not t["rows"]:
            continue
        for i, c in enumerate(t["_table"]):
            if all(r[i] is None for r in t["rows"]):
                return [f"the result table has a column `{c}` that is empty in every row (a dict or list assigned to a "
                        f"DataFrame column does this): drop it, and put extra information next to the table, e.g. "
                        f"result = {{'table': t, '{c}': ...}}"]
    return []


_CHANGE_KEY = re.compile(r"chang|growth|grow|diff|delta|increase|decrease|decline|drop|rise|yoy|mom|wow|qoq|"
                         r"lift|uplift|variation|vs|versus|over_prev|compared|تغير|نمو|زيادة|انخفاض|فرق", re.IGNORECASE)


def check_impossible_percent(answer: dict) -> list:
    """a share or rate above 100 or below 0 (a CHANGE in percent may be either: growth -12%, +150%)"""
    bad = []
    for key, val in re.findall(r"['\"]([^'\"]*(?:%|pct|percent|_rate)[^'\"]*)['\"]\s*:\s*(-?\d+(?:\.\d+)?)",
                               _result_text(answer), re.IGNORECASE):
        if _CHANGE_KEY.search(key):
            continue  # a change can be negative (a decline) or above 100 (more than doubled)
        if float(val) > 100.0001 or float(val) < 0:
            bad.append(f"{key}={val}")
    return [f"impossible_percent: {', '.join(bad[:3])}"] if bad else []


def check_dollar_added(answer: dict, data_text: str = "") -> list:
    """'$' in the answer when neither the data nor the result uses it"""
    text = answer.get("explanation") or ""
    if "$" in text and "$" not in _result_text(answer) and "$" not in (answer.get("code") or "") \
            and "$" not in data_text:
        return ["dollar_added: the explanation adds a $ that is not in the data"]
    return []


def check_case_changed(raw: pd.DataFrame, clean: pd.DataFrame, limit: int = 3) -> list:
    """cleaning changed the letter case of values ('MS-Excel' -> 'Ms-Excel'). Merging spelling
    variants into one spelling that is already in the data is fine; a new spelling is not."""
    problems = []
    raw_cols = {str(c).strip(): c for c in raw.columns}
    for col in clean.select_dtypes(exclude=["number", "datetime"]).columns:
        src = raw_cols.get(str(col).strip())
        if src is None:
            continue
        norm = lambda s: s.dropna().astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
        before, after = norm(raw[src]), norm(clean[col])
        # list columns ("A, B, C"): compare the items
        if before.str.contains(",").mean() > 0.3:
            before = before.str.split(",").explode().str.strip()
            after = after.str.split(",").explode().str.strip()
        before_set = set(before.unique())
        before_lower = {v.lower() for v in before_set}
        changed = [v for v in after.unique() if v not in before_set and v.lower() in before_lower]
        if changed:
            orig = {v.lower(): v for v in before_set}
            ex = ", ".join(f"'{orig[v.lower()]}' -> '{v}'" for v in changed[:limit])
            problems.append(f"case_changed: '{col}' has {len(changed)} values with new letter case, e.g. {ex}")
    return problems


def check_relative_dates_in_clean(raw: pd.DataFrame, clean: pd.DataFrame) -> list:
    """a column of 'x days ago' turned into calendar dates during cleaning"""
    problems = []
    for col in raw.select_dtypes(exclude=["number", "datetime"]).columns:
        text = raw[col].dropna().astype(str)
        if not len(text) or text.str.contains(r"\bago\b|^today$|^just now$|hours? ago", case=False).mean() < 0.5:
            continue
        name = str(col).strip()
        same = [c for c in clean.columns if str(c).strip() == name or str(c).strip().startswith(name)]
        for c in same:
            if pd.api.types.is_datetime64_any_dtype(clean[c]):
                problems.append(f"invented_dates: '{c}' was made from the relative times in '{name}' "
                                "and holds calendar dates")
    return problems


# ------------------------------------------------------------------ Arabic data
ARABIC = re.compile(r"[؀-ۿ]")
ARABIC_DIGITS = re.compile(r"[٠-٩۰-۹]")  # ٠١٢٣٤٥٦٧٨٩ and the Persian ۰۱۲...


def arabic_norm(text: str) -> str:
    """one spelling for comparing Arabic: أ إ آ -> ا, ى -> ي, ة -> ه, no tatweel or diacritics"""
    text = re.sub("[أإآٱ]", "ا", str(text)).replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[ـً-ْ]", "", text)  # tatweel ـ and harakat
    return re.sub(r"\s+", " ", text.replace("–", "-")).strip()


def check_arabic_digits(answer: dict, df_raw: pd.DataFrame = None) -> list:
    """pd.to_numeric('٢٥٠') is NaN with no warning: converting a column that holds Arabic-Indic
    digits without translating them first silently drops those rows"""
    if df_raw is None:
        return []
    code = answer.get("code") or ""
    convert = r"to_numeric\(|astype\(\s*['\"]?(float|int)|\\d|\[0-9\]"
    if not re.search(convert, code):
        return []
    if re.search(r"[٠-٩]|\\u066|\\u06f|translate|maketrans|unicodedata|arabic_digits", code, re.IGNORECASE):
        return []
    # only a column that is CONVERTED on the same line counts (not 'review' inside "total_reviews",
    # not int(len(d))); to_number() handles Arabic-Indic digits itself
    lines = [ln for ln in code.splitlines() if re.search(convert, ln) and "to_number(" not in ln]
    hit = []
    for col in df_raw.select_dtypes(exclude=["number", "datetime"]).columns:
        q = r"['\"]" + re.escape(str(col)) + r"['\"]"
        if not any(re.search(q, ln) for ln in lines):
            continue
        text = df_raw[col].dropna().astype(str)
        n = int(text.str.contains(ARABIC_DIGITS).sum())
        if n:
            hit.append(f"'{col}' ({n} rows)")
    return ([f"arabic_digits: the code converts {', '.join(hit)} to numbers without translating "
             "Arabic-Indic digits (٠-٩); pd.to_numeric turns them into NaN silently"] if hit else [])


def check_arabic_variants(answer: dict) -> list:
    """two groups in the result that are the same Arabic name in two spellings (أ/ا, ى/ي, ة/ه)"""
    names = {s for s in re.findall(r"['\"]([^'\"\n]{2,80})['\"]", _result_text(answer)) if ARABIC.search(s)}
    groups = {}
    for s in names:
        groups.setdefault(arabic_norm(s), set()).add(s.strip())
    split = [sorted(v) for v in groups.values() if len(v) > 1]
    if split:
        ex = "; ".join(" / ".join(v) for v in split[:2])
        return [f"arabic_variants: {len(split)} name(s) are counted as separate groups in different spellings, e.g. {ex}"]
    return []


def check_arabic_chart_labels(answer: dict) -> list:
    """matplotlib draws Arabic letters disconnected and left-to-right unless the text goes through
    arabic_reshaper.reshape() and bidi.algorithm.get_display()"""
    if not answer.get("chart"):
        return []
    code = answer.get("code") or ""
    plotted_arabic = any(ARABIC.search(s) for s in re.findall(r"['\"]([^'\"\n]*)['\"]", code)) \
        or ARABIC.search(_result_text(answer))
    if plotted_arabic and not re.search(r"arabic_reshaper|get_display", code):
        return ["arabic_chart_labels: the chart has Arabic text but does not use arabic_reshaper + "
                "bidi.get_display, so the letters show disconnected and reversed"]
    return []


def check_arabic_spelling_changed(raw: pd.DataFrame, clean: pd.DataFrame, limit: int = 2) -> list:
    """cleaning rewrote Arabic names into a spelling that is not in the data (e.g. normalised every
    أ to ا: 'أجنحة سنام' -> 'اجنحه سنام'). Merging variants into a spelling that IS in the data is fine."""
    problems = []
    raw_cols = {str(c).strip(): c for c in raw.columns}
    for col in clean.select_dtypes(exclude=["number", "datetime"]).columns:
        src = raw_cols.get(str(col).strip())
        if src is None or not raw[src].dropna().astype(str).head(200).str.contains(ARABIC).any():
            continue
        if raw[src].nunique() > 5000:  # free text (reviews): not names
            continue
        before = set(raw[src].dropna().astype(str).str.strip().str.replace(r"\s+", " ", regex=True))
        before_norm = {arabic_norm(v): v for v in before}
        after = clean[col].dropna().astype(str).str.strip().str.replace(r"\s+", " ", regex=True).unique()
        changed = [v for v in after if v not in before and arabic_norm(v) in before_norm]
        if changed:
            ex = ", ".join(f"'{before_norm[arabic_norm(v)]}' -> '{v}'" for v in changed[:limit])
            problems.append(f"arabic_spelling_changed: '{col}' has {len(changed)} names in a spelling that is "
                            f"not in the data, e.g. {ex}")
    return problems


def check_arabic_digits_lost(raw: pd.DataFrame, clean: pd.DataFrame) -> list:
    """a column converted to numbers in cleaning where the rows written with Arabic-Indic digits became empty"""
    problems = []
    raw_cols = {str(c).strip(): c for c in raw.columns}
    for col in clean.select_dtypes(include="number").columns:
        src = raw_cols.get(str(col).strip())
        if src is None or pd.api.types.is_numeric_dtype(raw[src]) or len(raw) != len(clean):
            continue
        has = raw[src].astype(str).str.contains(ARABIC_DIGITS).to_numpy()
        lost = int((has & clean[col].isna().to_numpy()).sum())
        if lost:
            problems.append(f"arabic_digits: cleaning turned {lost} values of '{col}' written with Arabic-Indic "
                            "digits (٠-٩) into empty values")
    return problems


# ------------------------------------------------------------------ groups of checks
# ------------------------------------------------------------------ wording: does it read like a senior analyst?
# A senior data analyst never claims more than the numbers show. wording_checks() reads the
# explanation against the real result; the agent rewrites the explanation ONCE with these hints
# (agent.explain_with_check), and an answer that still fails is never auto-saved to memory.
#
# MUST be present (when the result calls for it):
#   - association_caveat : a correlation, or groups compared by a statistic -> "associated, not a cause"
#   - small_group_caveat : a group with too few rows in the result -> say that comparison is not reliable
#   - base_n             : groups with n in the result -> give the n behind the main figure
#   - lost_rows_caveat   : rows the conversion could not read (parsed_check lost > 0) -> say they were left out
#   - conversion_counts  : a conversion (parsed_check in the result) -> say how many rows were converted
#   (caveats are required ONLY where relevant; on a single value they are banned: irrelevant_caveat)
# BANNED:
#   - unsupported_share    : "dominates", "majority", "most of", "accounts for" with no % in that sentence
#   - unsupported_signif   : "significant" with no p-value in the result
#   - unsupported_strength : "strong / moderate / weak correlation or association" with no r in the result
#   - causal_claim         : "causes", "leads to", "drives", "results in"
#   - forecast_certainty   : "will increase", "definitely", "guaranteed" (the data shows the past only)
#   - hype                 : "huge", "massive", "alarming", "skyrocketing", "dramatic"
#   - filler               : "it seems", "interestingly", "it is worth noting", "perhaps"
#   - irrelevant_caveat    : association / cause / small-group sentences when nothing is compared (ar03, ar04)
#   - whole_data_called_sample : "sample" when every row was used
#   - number_format        : "7500.0" (a whole number written with decimals)
#   - meta_comment         : remarks about the code or the result table ("the extra column was not requested")
#   - basis_column         : the numbers come from one end of a range (Stipend_min) and the answer does not say so
#   - repeat_table         : the explanation lists 8+ rows of the table instead of summarising it
#   (internal key names and invented numbers have their own checks: check_leaked_keys, check_numbers_supported)
_W = re.IGNORECASE
_SENT = re.compile(r"(?<=[.!?؟])\s+|\n+")
_PCT = re.compile(r"\d\s*(?:%|٪|percent|في المائة|بالمئة)", _W)
_SHARE_WORDS = re.compile(r"\bdominat\w*|\bmajority\b|\bmost of\b|\bthe bulk\b|\baccounts? for\b|\bvast\b|"
                          r"يهيمن|تهيمن|الغالبية|غالبية|معظم|أغلب|يستحوذ|تستحوذ|الجزء الأكبر|النصيب الأكبر|الحصة الأكبر|"
                          r"القسم الأكبر|الجانب الأكبر", _W)
_MENTIONS = re.compile(r"of (?:all |the )?(?:mentions|skill mentions|occurrences|items listed)|"
                       r"(?:من|جميع|كل|إجمالي|مجموع)\s+(?:\S+\s+)?(?:الإشارات|الإشارة|الذكر|مرات الذكر|التكرارات|"
                       r"المهارات المذكورة)", _W)
_LIST_LINE = re.compile(r"^\s*(?:#{1,6}\s|\*\*[^*\n]{2,60}\*\*\s*$|[-*•]\s|\d+[.)]\s)", re.MULTILINE)
_TREND_UP = re.compile(r"\bincreas\w*|\brises?\b|\brising\b|\bgrows?\b|\bclimbs?\b|longer\s.{0,40}higher|"
                       r"more\s.{0,40}higher|يزيد|تزيد|يرتفع|ترتفع|يتزايد|تتزايد|كلما", _W)
_TREND_DOWN = re.compile(r"\bdecreas\w*|\bdeclin\w*|\bfalls?\b|\bdrops?\b|ينخفض|تنخفض|يتناقص|تتناقص|يقل|تقل", _W)
_CUTOFF_SAID = re.compile(r"(?:fewer than|less than|at least|under|below|أقل من|على الأقل|لا يقل عن)\s*(\d+)\s*"
                          r"(?:rows|records|internships|customers|صف|صفوف)", _W)
_SIGNIF = re.compile(r"\bsignifican\w*|دال(?:ة)? إحصائي|دلالة إحصائية", _W)
_STRENGTH = re.compile(r"\b(?:strong|moderate|weak|clear|high|low)(?:ly)?\s+(?:positive\s+|negative\s+)?"
                       r"(?:correlat\w*|association|relationship|link)|"
                       r"(?:ارتباط|علاقة)\s+(?:\S+\s+)?(?:قوي|قوية|متوسط|متوسطة|ضعيف|ضعيفة)", _W)
_CAUSAL = re.compile(r"\bcaus(?:e|es|ed|ing)\b|\bleads? to\b|\bdriv(?:es|en by|ing)\b|\bresults? in\b|"
                     r"\bis responsible for\b|يسبب|تسبب في|يؤدي إلى|تؤدي إلى|يؤدي الى|تؤدي الى", _W)
_NOT_CAUSE = re.compile(r"not (?:prove|show|mean|necessarily|a cause|the cause|proof|evidence)|no proof|"
                        r"cannot (?:prove|show)|does not cause|association, not|"
                        r"لا يثبت|لا يعني|ليس دليل", _W)
_CERTAIN = re.compile(r"\bwill (?:\w+ )?(?:increase|decrease|grow|rise|fall|drop|continue|reach|decline)\b|"
                      r"\bdefinitely\b|\bguarantee\w*|\bcertainly\b|\bwithout (?:a )?doubt\b|"
                      r"سوف (?:يزيد|ينخفض|يستمر|يرتفع|تزيد|تنخفض|تستمر|ترتفع)|سيزيد|سينخفض|سيستمر|سيرتفع|"
                      r"ستزيد|ستنخفض|ستستمر|سترتفع|بالتأكيد|حتما|حتماً|بلا شك", _W)
_HYPE = re.compile(r"\b(?:huge|massive|staggering|alarming|skyrocket\w*|dramatic\w*|incredibl\w*|remarkabl\w*|"
                   r"shocking|game[- ]chang\w*|explod\w*)\b|هائل|ضخم|مذهل|كارثي|صادم", _W)
_FILLER = re.compile(r"\bit seems\b|\bit appears\b|\binterestingly\b|\bit is (?:worth|important to) not\w*|"
                     r"\bperhaps\b|\bneedless to say\b|\bin conclusion\b|"
                     r"يبدو أن|من الجدير بالذكر|من المهم ملاحظة|ربما", _W)
_ASSOC = re.compile(r"associat\w*|not (?:a |the |proof of )?caus\w*|correlation is not|does not prove|"
                    r"ارتباط|مرتبط|لا يثبت|ليس دليل|ليس سبب|لا يعني", _W)
_CORR_TALK = re.compile(r"correlat\w*|relationship|linked|ارتباط|علاقة", _W)
_SMALL_SAID = re.compile(r"few rows|too few|small (?:group|sample)|not reliable|unreliable|read with care|caution|cautious|"
                         r"with care|tentative|"
                         r"only \d+ (?:rows|customers|records|people|items)|"
                         r"قليل|غير موثوق|صغيرة|محدود|بحذر", _W)
_LOST_SAID = re.compile(r"missing|could not be read|unreadable|left out|excluded|not counted|without a value|"
                        r"no value|blank|مفقود|غير مقروء|استبعاد|مستبعد|بدون قيمة|فارغ", _W)
_R_IN_RESULT = re.compile(r"['\"](?:r|corr\w*|correlation|spearman\w*|pearson\w*|cramer\w*|r2|r_squared)['\"]|"
                          r"\bcorr(?:elation)?\b|\bspearman\b|\bpearson\b", _W)
_P_IN_RESULT = re.compile(r"p[_ -]?value|['\"]p['\"]\s*:", _W)


def _sentences(text: str) -> list:
    return [s for s in _SENT.split(text or "") if s.strip()]


_ANY_CAUSE_TALK = re.compile(r"associat\w*|\bcaus\w*|correlat\w*|ارتباط|سببي|لا يثبت|علاقة", _W)
_SMALL_TALK = re.compile(r"small (?:group|sample)s?|few rows|too few|reliab\w*|مجموعات صغيرة|مجموعة صغيرة|موثوقي", _W)
_SAMPLE = re.compile(r"\bsample\b|عينة|العينة|عيّنة", _W)


def _tables(x):
    if _is_table(x):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _tables(v)
    elif isinstance(x, list):
        for v in x:
            yield from _tables(v)


def check_trend(text: str, struct) -> list:
    """ "the median increases with duration" must hold across the groups that are NOT small, in the order
    of the numeric label (demo run 4, Q4: 4 months 8750 < 3 months 9500). Read from the result's structure."""
    up, down = _TREND_UP.search(text or ""), _TREND_DOWN.search(text or "")
    if not (up or down) or struct is None:
        return []
    cutoff = small_cutoff_of(struct)
    for t in _tables(struct):
        cols = [str(c) for c in t["_table"]]
        stat = next((i for i, c in enumerate(cols) if _STAT_TOKEN.search(c) and not c.startswith("ci_")), None)
        if stat is None or len(t["rows"]) < 3 or not all(_num(r[0]) for r in t["rows"]):
            continue
        big, _ = split_small(t, cutoff)
        pts = sorted((r[0], r[stat]) for r in big if _num(r[stat]))
        if len(pts) < 3:
            continue
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            if (up and y2 < y1) or (down and not up and y2 > y1):
                word = (up or down).group(0)
                return [f"trend_claim: \"{word}\" is not true across the groups with enough rows: {cols[0]} "
                        f"{_fmt(x2)} ({_fmt(y2)}) is {'lower' if y2 < y1 else 'higher'} than {_fmt(x1)} ({_fmt(y1)}). "
                        "Say \"generally higher\" (or lower) and name the exception"]
    return []


_EXTREME = re.compile(r"(?:\bpeaks?\b|\bpeaking\b|\bhighest\b|\bmaximum\b|ذروت?ه?ا?|أعلى قيمة|الأعلى)\D{0,40}?(\d[\d,]*(?:\.\d+)?)", _W)
_NOT_SHOWN = re.compile(r"not shown|not (?:drawn|plotted|included in the (?:chart|trend))|excluded from the (?:chart|trend)|"
                        r"left off the chart|لا تظهر|غير معروضة|لم تُعرض|لم تعرض", _W)


def check_extremes(text: str, struct, chart=None) -> list:
    """ "peaks at 9,500" must be the largest value among the groups with enough rows (demo run 10, Q4: it then
    rose to 10,250); "small groups are not shown" is false when the chart draws them in grey"""
    out = []
    if struct is None:
        return out
    cutoff = small_cutoff_of(struct)
    best = None
    for t in _tables(struct):
        cols = [str(c) for c in t["_table"]]
        stat = next((i for i, c in enumerate(cols) if _STAT_TOKEN.search(c) and not c.startswith("ci_")), None)
        if stat is None or len(t["rows"]) < 3:
            continue
        big, small = split_small(t, cutoff)
        vals = [r[stat] for r in big if _num(r[stat])]
        if vals:
            best = (max(vals), {float(r[stat]) for r in t["rows"] if _num(r[stat])}, bool(small))
            break
    if best is None:
        return out
    top, values, has_small = best
    for m in _EXTREME.finditer(text or ""):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        if v in values and v < top:
            out.append(f"extreme_word: \"{m.group(0)[:40]}\" but {_fmt(top, True)} is higher among the groups with "
                       "enough rows: use \"peak\" / \"highest\" only for the largest value")
            break
    if chart and has_small and _NOT_SHOWN.search(text or ""):
        out.append("small_groups_shown: the chart DOES draw the small groups (in grey); say they are shown in grey "
                   "and should be read with care, not that they are not shown")
    return out


_CAUSE_Q = re.compile(r"because|\bwhy\b|caus|reason|due to|explain|driv|impact|effect|affect|ليه|لماذا|ليش|سبب|يفسر|تأثير|يؤثر", _W)


_CHART_TALK = re.compile(r"\b(?:the|this|a|in the|on the|see the)\s+(?:chart|graph|plot|figure|bar chart|line chart|"
                         r"histogram|visuali[sz]ation)\b|\b(?:chart|graph|plot)\s+(?:shows|below|above)\b|"
                         r"الرسم البياني|المخطط|الشكل البياني|الرسم", re.IGNORECASE)


def wording_checks(answer: dict, rows: int = None) -> list:
    """senior-analyst wording rules for the explanation (see the table above); [] means it reads well.
    rows = rows of the data (lets the check ban "sample" when every row was used).
    answer["comparisons"] (find_comparisons, set by the agent) decides what is compared; without it the
    printed result is read as text."""
    if answer.get("type") != "analysis" or answer.get("status") != "OK":
        return []
    text, result = answer.get("explanation") or "", _result_text(answer)
    if not text.strip():
        return []
    out = []
    table_rows = re.findall(r"^\s*\d+\s+\S", result, re.MULTILINE)  # a printed DataFrame: "0  mumbai  793 ..."
    no_share = [s.strip() for s in _sentences(text) if _SHARE_WORDS.search(s) and not _PCT.search(s)]
    if no_share:
        out.append(f"unsupported_share: \"{_SHARE_WORDS.search(no_share[0]).group(0)}\" needs a share (%) from the "
                   "result in the same sentence; otherwise describe the order and the gap only")
    if _SIGNIF.search(text) and not _P_IN_RESULT.search(result):
        out.append("unsupported_signif: \"significant\" needs a p-value in the result; say \"higher\" or give the gap")
    m = _STRENGTH.search(text)
    if m and not _R_IN_RESULT.search(result):
        out.append(f"unsupported_strength: \"{m.group(0)}\" needs a correlation coefficient in the result; "
                   "describe the numbers instead of naming a strength")
    m = _CAUSAL.search(text)
    if m and not _NOT_CAUSE.search(text):
        out.append(f"causal_claim: \"{m.group(0)}\" claims a cause; this data shows an association only")
    out += check_partial_wording(answer)
    m = _CHART_TALK.search(text)
    if m and not answer.get("chart"):  # cp02: "The chart shows" with no chart drawn
        out.append(f"no_chart: \"{m.group(0)}\" talks about a chart, but this answer has none; describe the numbers")
    m = _CERTAIN.search(text)
    if m:
        out.append(f"forecast_certainty: \"{m.group(0)}\" states the future as certain; the data describes the past")
    hype = sorted({x.group(0).lower() for x in _HYPE.finditer(text)})
    if hype:
        out.append(f"hype: {hype}: use plain words and let the numbers show the size")
    m = _META.search(text)
    if m:
        out.append(f"meta_comment: \"{m.group(0)}\" talks about the code or the result table; the reader only "
                   "needs what the numbers say about the data")
    filler = sorted({x.group(0).lower() for x in _FILLER.finditer(text)})
    if filler:
        out.append(f"filler: {filler}: state the finding directly")
    trailing = sorted(set(re.findall(r"(?<![\d.])\d[\d,]*\.0+(?![\d])(?!\s*(?:%|٪))", text)))  # 16.0% is fine
    if trailing:
        out.append(f"number_format: write whole numbers without decimals ({trailing[0]} -> {trailing[0].split('.')[0]})")
    listed = re.findall(r"`[^`]+`\s*\(", text) or re.findall(r"`[^`]+`", text)
    if len(set(listed)) >= 8 and len(table_rows) >= 8:
        out.append("repeat_table: do not list every row; give the top and bottom groups, the range, and the pattern")

    # ---- must be present, ONLY where it is relevant (ar03/ar04: boilerplate caveats on one number)
    ns = {int(v) for v in re.findall(r"['\"]n(?:_rows)?['\"]\s*:\s*(\d+)", result)}
    header = next((l for l in result.splitlines() if re.search(r"[A-Za-z_]", l) and not re.match(r"\s*\d+\s", l)), "")
    compared = len(_STAT_KEY.findall(result)) >= 2 or (bool(re.search(r"['\"](?:median|mean|rate_%|avg|average)['\"]", result))
                and len(re.findall(r"['\"](?:n|n_rows)['\"]\s*:", result)) >= 2) or \
        (len(table_rows) >= 2 and bool(re.search(r"median|mean|rate|avg|average", header, re.IGNORECASE)))
    corr = bool(_R_IN_RESULT.search(result))
    groups = len(ns) >= 2 or "few_rows" in result or "small_group_below" in result or len(table_rows) >= 2
    comps = answer.get("comparisons")  # from the result's structure (find_comparisons): wins over the text guess
    # a small group = a True in a few_rows cell; a dict flag such as 'significant': True is not one (eval in03)
    small = "few_rows" in result and bool(re.search(r"\bTrue\b", re.sub(r"['\"](?!few_rows['\"])[\w%]+['\"]\s*:\s*True", "", result)))
    if comps is not None:
        compared, groups, small = bool(comps), groups or bool(comps), small or any(c["small"] for c in comps)
    if not (compared or corr) and _ANY_CAUSE_TALK.search(text):
        out.append("irrelevant_caveat: nothing is compared or correlated here, so drop the sentence about "
                   "association / cause; state the number and what it measures")
    if not groups and _SMALL_TALK.search(text):
        out.append("irrelevant_caveat: the result has no groups, so drop the sentence about small groups or reliability")
    if rows and _SAMPLE.search(text) and not re.search(r"\.sample\(|\.head\(|train_test_split", answer.get("code") or ""):
        out.append(f"whole_data_called_sample: every row ({rows}) was used, so do not call the data a sample")
    question = answer.get("question") or answer.get("q")  # eval keeps it under "q"
    cause_q = bool(_CAUSE_Q.search(question)) if question else True
    if (compared or corr) and cause_q and not _ASSOC.search(text):
        out.append("association_caveat: groups compared by a statistic (or a correlation) need one sentence that "
                   "this is an association, not proof of a cause")
    if small and not _SMALL_SAID.search(text):
        out.append("small_group_caveat: a group in the result has too few rows; say its comparison is not reliable")
    if len(ns) >= 2 and not (numbers_in(text, split=False) & {float(v) for v in ns}) \
            and not re.search(r"\bn\s*=", text):
        out.append("base_n: give the number of rows behind the main figure (the n of the groups you name)")
    refusal = "cannot_answer" in result  # a refusal stays short: no conversion details (fix 7, eval in11)
    lost = re.search(r"['\"]lost['\"]\s*:\s*(\d+)", result)
    if lost and int(lost.group(1)) > 0 and not _LOST_SAID.search(text) and not refusal:
        out.append(f"lost_rows_caveat: {lost.group(1)} values could not be read; say they were left out")
    ends = sorted(set(re.findall(r"['\"](\w+_(?:min|max|low|high|lower|upper|start|end))['\"]", answer.get("code") or "",
                                 re.IGNORECASE)))
    named = [e for e in ends if e.lower() in text.lower() or re.search(
        r"minimum|maximum|lower end|upper end|lowest|highest end|الحد الأدنى|الحد الأقصى|أدنى|أقصى", text, _W)]
    if ends and not named:
        out.append(f"basis_column: the numbers come from {ends} (one end of a range); say so, e.g. "
                   f"\"the minimum stipend (`{ends[0]}`)\"")
    if _LIST_LINE.search(text):
        out.append("format: write the answer as 2 to 4 sentences of plain prose; no headings, bullet points or "
                   "numbered lists (fold any note into a sentence)")
    if _MENTIONS.search(text) and _PCT.search(text):
        out.append("share_base: a share here is of all rows (e.g. internships), not of mentions; one row can list "
                   "several items, so the shares do not add up to 100%")
    struct = answer.get("struct")
    for m in _CUTOFF_SAID.finditer(text):
        n = float(m.group(1))
        if n not in numbers_in(result) and n not in numbers_in(answer.get("question") or ""):
            cut = small_cutoff_of(struct)
            out.append(f"small_group_cutoff: \"{m.group(0)}\" uses a cutoff that is not in the result"
                       + (f"; the result's cutoff is {_fmt(cut)} rows" if cut is not None else "")
                       + "; name the small groups the result marks instead")
            break
    out += check_trend(text, struct)
    out += check_extremes(text, struct, answer.get("chart"))
    out += explain_facts_checks(text, struct if struct is not None else _as_struct(result))
    conv = re.search(r"['\"]converted['\"]\s*:\s*(\d+)", result)
    if conv and float(conv.group(1)) not in numbers_in(text, split=False) and not refusal:
        out.append(f"conversion_counts: say how many rows were converted ({conv.group(1)})"
                   + (f" and how many could not be read ({lost.group(1)})" if lost and int(lost.group(1)) else ""))
    return out



# ------------------------------------------------------------------ demo run 8: what the explainer must be told
def _records(x):
    """every table of a result as (columns, rows): DataFrames (to_struct) and lists of dicts
    (stats.to_dict(orient="records"))"""
    if _is_table(x):
        yield [str(c) for c in x["_table"]], x["rows"]
    elif isinstance(x, dict):
        for v in x.values():
            yield from _records(v)
    elif isinstance(x, list):
        if len(x) >= 2 and all(isinstance(i, dict) for i in x):
            cols = list(dict.fromkeys(k for i in x for k in i))
            yield cols, [[i.get(c) for c in cols] for i in x]
        else:
            for v in x:
                yield from _records(v)


def _parse_checks(x):
    """the parse_check dicts of a result ({rows, converted, lost, lost_examples...})"""
    if isinstance(x, dict):
        if "lost" in x and "converted" in x:
            yield x
        for v in x.values():
            yield from _parse_checks(v)
    elif isinstance(x, list):
        for v in x:
            yield from _parse_checks(v)


GAP_POINTS = 5  # compared groups that lose shares of rows this far apart must say so


_STAT_COL = re.compile(r"^(n|n_rows|count|size|mean|median|sum|std|min|max|share_?%?|pct|percent|rate_?%?|few_rows|"
                       r"ci_.*|n_with.*|.*_n|.*_count|.*_mean|.*_median|.*_%|p_value)$", re.IGNORECASE)


def group_col(cols, rows, skip=()) -> int:
    """the column that NAMES the groups of a result table, one rule for every fixed sentence: never a
    True/False column (few_rows) or a statistic (n, median, share_%); text first, else the first other column
    (a number of months is a group name too). Demo run 11, Q4: "True 48% (11 of 23)" used few_rows."""
    ok = [i for i in range(len(cols)) if i not in skip and not _STAT_COL.match(str(cols[i]))
          and not any(isinstance(r[i], bool) for r in rows[:5])]
    text = [i for i in ok if not _num(rows[0][i])]
    return (text or ok or [0])[0]


def _dur_col(name) -> bool:
    from helpers import is_duration_col
    return is_duration_col(name)


def group_name(v, col, words: bool = True) -> str:
    """a group's name as a person reads it: 0.2308 months -> "1 week", 6.0 -> "6", text unchanged"""
    from helpers import duration_label, is_duration_col
    if _num(v) and not isinstance(v, bool):
        return duration_label(v, words=words) if is_duration_col(col) else _fmt(v)
    return str(v)


def group_losses(struct) -> list:
    """for each table with n_rows and n per group: [(label, lost, n_rows, share %)] when the share of rows
    without a value differs by GAP_POINTS or more between groups (demo run 8, Q3: Work from home lost 13%,
    mostly unpaid; the others 2%: the medians compare different kinds of internships)"""
    out = []
    for cols, rows in _records(struct):
        if "n_rows" not in cols or "n" not in cols or not rows:
            continue
        i_all, i_n = cols.index("n_rows"), cols.index("n")
        label = group_col(cols, rows, skip=(i_all, i_n))
        name = lambda v: group_name(v, cols[label])
        pts = [(name(r[label]), r[i_all] - r[i_n], r[i_all], 100.0 * (r[i_all] - r[i_n]) / r[i_all])
               for r in rows if _num(r[i_all]) and _num(r[i_n]) and r[i_all] > 0]
        if len(pts) >= 2 and max(p[3] for p in pts) - min(p[3] for p in pts) >= GAP_POINTS:
            out.append(sorted(pts, key=lambda p: -p[3]))
    return out


def left_out_lines(struct) -> list:
    """plain facts the explanation must state (a fixed step, read from the result's structure):
    which kinds of values were left out of the numbers, and groups that lost very different shares"""
    lines = []
    for pc in _parse_checks(struct):
        lost, ex = pc.get("lost"), pc.get("lost_examples") or {}
        if _num(lost) and lost > 0:
            shown = list(ex.items())[:4] if isinstance(ex, dict) else []
            kinds = [f"{k} {_fmt(v, True)}" for k, v in shown]
            other = lost - sum(v for _, v in shown if _num(v))
            if kinds and other > 0:  # the named kinds must add up to the total (demo run 10: 336 named of 419)
                kinds.append(f"{_fmt(other, True)} other")
            lines.append(f"{_fmt(lost, True)} of {_fmt(pc.get('rows'), True)} have no number and are left out"
                         + (f" ({', '.join(kinds)})" if kinds else ""))
    for pts in group_losses(struct):
        parts = ", ".join(f"{p[0]}: {p[3]:.0f}% ({_fmt(p[1], True)} of {_fmt(p[2], True)})" for p in pts[:6])
        lines.append(f"The compared groups lose different shares to missing values: {parts}")
    lines += stat_lines(struct) + tie_lines(struct)
    return lines


def _compare_dicts(x):
    """compare_two results anywhere in a result"""
    if isinstance(x, dict):
        if "p_value" in x and "groups" in x:
            yield x
        for v in x.values():
            yield from _compare_dicts(v)
    elif isinstance(x, list):
        for v in x:
            yield from _compare_dicts(v)


def stat_lines(struct) -> list:
    """a two-group comparison with a p-value (compare_two): whether the gap is more than chance (fix 4)"""
    out = []
    for c in _compare_dicts(struct):
        p, g = c.get("p_value"), c.get("groups") or []
        if not _num(p) or len(g) != 2:
            continue
        if p < 0.05:
            out.append(f"The gap between {g[0]} and {g[1]} is statistically clear (p {'< 0.001' if p < 0.001 else '= ' + _fmt(p)}): "
                       "unlikely to be chance")
        else:
            out.append(f"The gap between {g[0]} and {g[1]} could be chance (p = {_fmt(p)})")
    return out[:2]


def tie_lines(struct) -> list:
    """the top value of a ranked table is shared (demo run 10: "Content has the highest median" at 10,000,
    the same as other fields): say it is a tie (fix 11)"""
    cutoff = small_cutoff_of(struct)
    for t in _tables(struct):
        cols = [str(c) for c in t["_table"]]
        stat = next((i for i, c in enumerate(cols) if _STAT_TOKEN.search(c) and not c.startswith("ci_")), None)
        if stat is None or len(t["rows"]) < 2 or stat == 0:
            continue
        big, _ = split_small(t, cutoff)
        vals = sorted(((r[stat], r[0]) for r in big if _num(r[stat])), key=lambda v: -v[0])
        if len(vals) >= 2 and vals[0][0] == vals[1][0]:
            tied = [str(v[1]) for v in vals if v[0] == vals[0][0]]
            return [f"{', '.join(tied[:5])} tie at {_fmt(vals[0][0], True)} ({cols[stat]}): none of them is highest alone"]
    return []


_CURRENCY = re.compile(r"[₹$€£]|\bEGP\b|\bSAR\b|\bINR\b|\bUSD\b")


def money_unit(code: str = "", df: pd.DataFrame = None) -> str:
    """the currency of the money in this answer: unit= of a chart helper, else the symbol written in the
    data column that to_number converted ("₹ 10,000 /month" -> "₹"); "" when there is none"""
    m = re.search(r"unit\s*=\s*['\"]([₹$€£]|EGP ?|SAR ?)['\"]", code or "")
    if m:
        return m.group(1).strip()
    if df is not None:
        for col in re.findall(r"to_number\(\s*\w+\[\s*['\"]([^'\"]+)['\"]", code or ""):
            if col in df.columns:
                try:
                    from helpers import currency_mix
                    if currency_mix(df[col]):
                        return ""  # amounts in 2+ currencies: no one sign fits them all
                except ImportError:
                    pass
                found = df[col].dropna().astype(str).head(2000).str.extract(f"({_CURRENCY.pattern})")[0].dropna()
                if len(found):
                    sym = found.mode().iloc[0]
                    return {"INR": "₹", "USD": "$"}.get(sym, sym)
    return ""


_CANNOT_KEY = re.compile(r"^cannot_answer$|_possible$|^possible$|^can_answer$|^answerable$", re.IGNORECASE)
_CANNOT_SAID = re.compile(r"cannot|can't|can not|not possible|impossible|unable|no way to|not enough|insufficient|"
                          r"does not (?:allow|support|contain|have)|لا يمكن|لا تسمح|غير ممكن|لا تكفي|لا يكفي|"
                          r"لا تحتوي|لا يتوفر|لا تتوفر|يتعذر|تعذر", re.IGNORECASE)


def says_cannot(struct) -> bool:
    """the result says the question cannot be answered: a cannot_answer key, or forecast_possible=False"""
    if isinstance(struct, dict):
        for k, v in struct.items():
            if _CANNOT_KEY.search(str(k)) and (str(k).lower() == "cannot_answer" and v not in (None, False, "")
                                               or str(k).lower() != "cannot_answer" and v is False):
                return True
        return any(says_cannot(v) for v in struct.values())
    return False


def explain_facts_checks(text: str, struct) -> list:
    """the facts of left_out_lines and a cannot-answer result must reach the reader"""
    out = []
    if struct is None or not (text or "").strip():
        return out
    said = numbers_in(text, split=False)
    low = text.lower()
    for pc in ([] if says_cannot(struct) else _parse_checks(struct)):  # a refusal stays short
        ex = pc.get("lost_examples") or {}
        if _num(pc.get("lost")) and pc["lost"] > 0 and isinstance(ex, dict) and ex:
            top, n = next(iter(ex.items()))
            if str(top).lower() not in low and not (_num(n) and float(n) in said):
                out.append(f"left_out_kinds: say which values were left out and how many (the largest: {top} "
                           f"{_fmt(n, True)}), in plain words; they are real values, not unreadable ones")
                break
    for pts in group_losses(struct):
        nums = {round(p[3]) for p in pts} | {float(p[1]) for p in pts}
        if not (said & {float(x) for x in nums}):
            parts = ", ".join(f"{p[0]}: {p[3]:.0f}%" for p in pts[:3])
            out.append(f"group_loss_gap: the compared groups lose different shares of their rows ({parts}); "
                       "say so in one sentence")
            break
    if says_cannot(struct):
        first = (_sentences(text) or [""])[0]
        if not _CANNOT_SAID.search(first):
            out.append("refusal_first: the result says this question cannot be answered from the data: say so in the "
                       "FIRST sentence, then why, then what was measured instead")
    return out


def live_checks(answer: dict, columns=(), rows: int = None) -> list:
    """fast checks for every answer inside the agent (no data needed beyond column names and row count)"""
    if answer.get("type") != "analysis" or answer.get("status") != "OK":
        return []
    return (check_invented_dates(answer.get("code")) + check_leaked_keys(answer, columns)
            + check_file_paths(answer) + check_impossible_percent(answer) + check_arabic_variants(answer)
            + check_text_under_count(answer) + wording_checks(answer, rows))


def all_checks(answer: dict, df_raw: pd.DataFrame = None) -> list:
    """every answer-level check, for eval.py"""
    if answer.get("type") != "analysis" or answer.get("status") != "OK":
        return []
    columns = list(df_raw.columns) if df_raw is not None else []
    data_text = df_raw.head(50).to_string() if df_raw is not None else ""
    return (live_checks(answer, columns, len(df_raw) if df_raw is not None else None) + check_missing_n(answer) + check_helper_bypass(answer.get("code"))
            + check_unsplit_list(answer, df_raw)
            + check_numbers_supported(answer, rows=len(df_raw) if df_raw is not None else None) + check_dollar_added(answer, data_text)
            + check_arabic_digits(answer, df_raw) + check_arabic_chart_labels(answer))


def cleaning_checks(raw: pd.DataFrame, clean: pd.DataFrame, code: str = "") -> list:
    """checks for the one-time cleaning step"""
    problems = check_case_changed(raw, clean) + check_relative_dates_in_clean(raw, clean)
    problems += check_arabic_spelling_changed(raw, clean) + check_arabic_digits_lost(raw, clean)
    problems += check_invented_dates(code)
    dups = int(raw.duplicated().sum())
    if len(raw) - len(clean) > max(dups * 2, dups + 0.01 * len(raw)):
        problems.append(f"rows_dropped: cleaning removed {len(raw) - len(clean)} rows but the data has only "
                        f"{dups} exact duplicates")
    return problems


# ================== values written in the code, checked against the data (fix run 11, 1) ==================
# Before the code runs: every quoted value used in a comparison ("== 'x'", isin, has_item, contains, query...)
# is looked up in the real values of the data. Different capital letters or spaces are fixed in the code
# itself (no model call); a value that is not in the data but close to one becomes a hint for the one retry.
_COMPARE_LINE = re.compile(r"==|!=|\.isin\(|has_item\(|\.contains\(|\.query\(|\.eq\(|\.ne\(|\.startswith\(|"
                           r"\.endswith\(|\.replace\(|\.isin\b|\bin\s*\[|\bin\s*\(|\bin\s*\{|value_counts\(\)\.get\(|\.get\(")
_NOT_VALUES = {"count", "mean", "median", "sum", "size", "min", "max", "std", "first", "last", "index", "columns",
               "left", "right", "inner", "outer", "rows", "all", "any", "coerce", "ignore", "raise", "records", "none",
               "true", "false", "nan", "other", "others", "rest", "total", "unknown", "yes", "no"}


def value_index(df: pd.DataFrame, max_unique: int = 20000) -> dict:
    """{normalised value: the most common way the data writes it} over the text columns, list items included
    ("Delhi, Work from home" gives both). Built once per data (the agent caches it)."""
    out, counts = {}, {}
    for c in df.columns:
        s = df[c]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)
                or isinstance(s.dtype, pd.CategoricalDtype)):
            continue
        vals = s.dropna().astype(str)
        if vals.nunique() > max_unique:
            continue
        items = vals.str.split(",").explode() if vals.str.contains(",", regex=False).mean() > 0.1 else vals
        for v, n in pd.concat([vals, items]).map(lambda x: re.sub(r"\s+", " ", x).strip()).value_counts().items():
            if not v:
                continue
            k = v.lower()
            if n > counts.get(k, 0):
                out[k], counts[k] = v, n
    return out


def value_literal_fixes(code: str, index: dict, columns=()) -> tuple:
    """(code with case/space fixes, notes on what was fixed, hints for values that are not in the data)"""
    import ast
    import difflib
    import io
    import tokenize
    if not code or not index:
        return code, [], []
    exact = set(index.values())
    cols = {str(c).strip().lower() for c in columns}
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return code, [], []
    lines = code.splitlines()
    edits, notes, hints, seen = [], [], [], set()
    for t in toks:
        if t.type != tokenize.STRING or re.match(r"(?i)^[rbu]*f", t.string):
            continue
        try:
            v = ast.literal_eval(t.string)
        except Exception:
            continue
        if not isinstance(v, str):
            continue
        key = re.sub(r"\s+", " ", v).strip().lower()
        line = lines[t.start[0] - 1] if t.start[0] - 1 < len(lines) else ""
        before = line[:t.start[1]]
        fold = list(re.finditer(r"\.str\.(lower|upper|casefold)\(\)", before))
        between = before[fold[-1].end():] if fold else ""
        # the literal belongs to THAT lowered column: nothing in between starts another condition or column
        folded = [fold[-1].group(1)] if fold and not re.search(r"[&|]|\w\s*\[\s*['\"]", between) else []
        if folded and _COMPARE_LINE.search(line) and "case=False" not in line.replace(" ", "") and \
                not re.search(r"[\\^$*+?{}\[\]|]", v):
            # .str.lower() == 'Chicken Bowl' can never match: the column is lowercase now (Chipotle cp05)
            want = v.upper() if folded[-1] == "upper" else v.lower()
            if want != v:
                edits.append((t.start, t.end, repr(want)))
                if key not in seen:
                    notes.append(f"`{v}` is compared with text made {'upper' if want == v.upper() else 'lower'}case "
                                 f"by .str.{folded[-1]}(): the code now uses `{want}`")
                seen.add(key)
            continue
        if (len(key) < 3 or key in _NOT_VALUES or key in cols or v in exact or not _COMPARE_LINE.search(line)
                or re.search(r"[\\^$*+?{}\[\]|]", v)):
            continue
        contains = ".contains(" in line or "startswith(" in line or "endswith(" in line
        if key in index:
            real = index[key]
            if contains and "case=False" in line.replace(" ", ""):
                continue
            edits.append((t.start, t.end, repr(real)))
            if key not in seen:
                notes.append(f"`{v}` is written `{real}` in the data: the code now uses `{real}`")
        elif contains:
            if any(key in k for k in index):
                if "case=False" not in line.replace(" ", "") and not any(v in real for real in exact):
                    hints.append(f"`{v}` appears in the data only with other capital letters: add case=False "
                                 "to .str.contains")
            else:
                near = difflib.get_close_matches(key, list(index), n=3, cutoff=0.75)
                if near and key not in seen:
                    hints.append(f"`{v}` is not in the data; the closest real values are "
                                 + ", ".join(f"`{index[k]}`" for k in near) + ". Use the real value")
        elif key not in seen:
            near = difflib.get_close_matches(key, list(index), n=3, cutoff=0.75)
            near += [k for k in index if key in k and k not in near][:3 - len(near)]
            if near:
                hints.append(f"`{v}` is not a value of the data; the closest real values are "
                             + ", ".join(f"`{index[k]}`" for k in near) + ". Use the real value (or several of them)")
        seen.add(key)
    if edits:
        out = lines[:]
        for (r0, c0), (r1, c1), new in sorted(edits, reverse=True):
            if r0 == r1:
                out[r0 - 1] = out[r0 - 1][:c0] + new + out[r0 - 1][c1:]
        code = "\n".join(out) + ("\n" if code.endswith("\n") else "")
    return code, notes, hints


def zero_match_hints(warnings_list) -> list:
    """helpers.has_item and friends warn "ZeroMatch: 'x' matched no row. Closest values..." : a filter that
    matched nothing is almost always a value written differently from the data.
    The helpers' other run warnings come back the same way: LossyParse (a conversion blanked >20% of the filled
    values) and MixedUnits (amounts in 2+ currencies turned into one number column)."""
    out = []
    for w in warnings_list or []:
        m = re.search(r"(ZeroMatch|LossyParse|MixedUnits|ConstantColumn): (.*)", str(w), re.DOTALL)
        if m and m.group(1) == "ZeroMatch":
            out.append(m.group(2).strip() + " A filter that matches nothing makes every share 0: use the value as the "
                       "data writes it")
        elif m:
            out.append(m.group(2).strip())
    return list(dict.fromkeys(out))[:4]


# ================== values of another kind in a column (fix run 11b, A) ==================
# "Work from home" among cities, "Europe" among countries, "Shipping fee" among products, a "Total" row...
# Real data, never deleted: found ONCE per data (a fixed list here + one optional cached model call in the
# agent), written as a data note, left out of a ranking of the column's kind only when the question does not
# name it, and the answer says so in one fixed sentence.
_ODD_KINDS = [
    ("a work mode", re.compile(r"^(work(ing)? from home|wfh|remote(ly)?|online|virtual|hybrid|anywhere|pan[- ]india|"
                               r"world ?wide|global|in[- ]office|on[- ]site|onsite|العمل من المنزل|من المنزل|عن بعد|"
                               r"عن بُعد|أونلاين|اونلاين|هجين)$", re.IGNORECASE)),
    ("a catch-all value", re.compile(r"^(unknown|not specified|unspecified|not provided|not available|not disclosed|"
                                     r"other|others|misc|miscellaneous|various|multiple|mixed|tbd|tba|"
                                     r"multiple (locations|cities|countries)|various (locations|cities)|"
                                     r"غير محدد|غير معروف|أخرى|اخرى|متنوع|متعدد)$", re.IGNORECASE)),
    ("a total", re.compile(r"^(total|grand total|sub ?total|all|overall|الإجمالي|الاجمالي|المجموع|الكل)$", re.IGNORECASE)),
]
try:  # the one "no value" list lives in helpers (find_data_issues reports these)
    from helpers import _MISSING as _MISSING_WORDS
except ImportError:
    _MISSING_WORDS = {"", "?", "-", "na", "n/a", "nan", "null", "none", "missing"}


def _text_values(s: pd.Series) -> pd.Series:
    """the values of a text column as people read them; list columns ("Delhi, Work from home") item by item"""
    vals = s.dropna().astype(str).map(lambda x: re.sub(r"\s+", " ", x).strip())
    if vals.str.contains(",", regex=False).mean() > 0.1:
        vals = vals.str.split(",").explode().str.strip()
    return vals[vals != ""]


def odd_candidate_columns(df: pd.DataFrame, max_unique: int = 5000) -> dict:
    """{column: value counts} for the text columns whose values NAME groups (3+ distinct values, not numbers
    or dates written as text, not free text)"""
    out = {}
    for c in df.columns:
        s = df[c]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)
                or isinstance(s.dtype, pd.CategoricalDtype)):
            continue
        vals = _text_values(s)
        if vals.empty:
            continue
        if pd.to_numeric(vals.str.replace(r"[^\d.\-]", "", regex=True), errors="coerce").notna().mean() > 0.5:
            continue  # numbers written as text (Stipend "5000 /month"): their words are handled by to_number
        if vals.str.len().median() > 40:
            continue  # free text (reviews, descriptions)
        counts = vals.value_counts()
        if 3 <= len(counts) <= max_unique:
            out[str(c)] = counts
    return out


def _code_like(s: pd.Series) -> bool:
    """a column of short codes that mostly carry digits (StockCode "85123A", "22423"): 20+ distinct values"""
    if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return False
    v = s.dropna().astype(str).str.strip()
    v = v[v != ""]
    return len(v) > 0 and v.nunique() >= 10 and v.str.len().median() <= 12 and v.str.contains(r"\d").mean() >= 0.9


def code_shape_odd(df: pd.DataFrame, max_share: float = 0.05, pair: float = 0.8) -> dict:
    """E: in a column of codes that carry digits, the codes with NO digit (POST, DOT, M, BANK CHARGES, AMAZONFEE)
    are lines of another kind: fees, postage, adjustments, not items. E+: when such a code always comes with one
    value of another text column (POST <-> "POSTAGE"), that value is flagged too, so grouping by the name column
    leaves it out as well. Same shape as find_odd_values."""
    out = {}
    rows = len(df)
    if not rows:
        return out
    texts = [c for c in df.columns if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])]
    for c in texts:
        s = df[c]
        if not _code_like(s):
            continue
        v = s.astype(str).str.strip()
        odd_mask = s.notna() & ~v.str.contains(r"\d") & ~v.str.lower().isin(_MISSING_WORDS)
        if not odd_mask.any() or odd_mask.mean() > max_share:
            continue
        counts = v[odd_mask].value_counts()
        names_cols = [p for p in texts if p != c and not _code_like(df[p])]  # names, never another code / id
        kind = "a code with no digits (a fee, postage or adjustment line), not an item"
        for code, n in list(counts.items())[:30]:
            out.setdefault(c, []).append({"value": code, "n": int(n), "share": float(round(100.0 * n / rows, 1)),
                                          "is": kind, "others_are": f"item codes in `{c}`", "kind": "code"})
            here = v == code
            for p in names_cols:
                names = df.loc[here, p].dropna().astype(str).str.strip()
                if names.empty:
                    continue
                top = names.mode().iloc[0]
                if top.lower() in _MISSING_WORDS or (names == top).mean() < pair:
                    continue
                back = df[p].astype(str).str.strip() == top
                if (v[back] == code).mean() < pair:
                    continue
                out.setdefault(p, []).append({"value": top, "n": int(back.sum()),
                                              "share": float(round(100.0 * back.sum() / rows, 1)),
                                              "is": f"the `{c}` `{code}` line (a fee, postage or adjustment, not an item)",
                                              "others_are": "items", "kind": "code"})
    return out


def find_odd_values(df: pd.DataFrame) -> dict:
    """the fixed list: {column: [{"value", "n", "share", "is", "others_are"}]} for values of another kind that a
    whole column of groups holds (a value that is most of the column is the column's kind, not an odd one)"""
    out = {}
    rows = len(df)
    for c, counts in odd_candidate_columns(df).items():
        total = counts.sum()
        for v, n in counts.items():
            low = v.lower()
            if low in _MISSING_WORDS or n / total > 0.6:
                continue
            kind = next((k for k, pat in _ODD_KINDS if pat.match(v)), None)
            if kind:
                out.setdefault(c, []).append({"value": v, "n": int(n), "share": float(round(100.0 * n / rows, 1)) if rows else 0.0,
                                              "is": kind, "others_are": f"`{c}` values"})
    for c, items in code_shape_odd(df).items():
        have = {i["value"].lower() for i in out.get(c, [])}
        out.setdefault(c, []).extend(i for i in items if i["value"].lower() not in have)
    return out


def odd_value_notes(odd: dict) -> list:
    """the data notes for the code writer and the page"""
    notes = []
    for c, items in (odd or {}).items():
        codes = [it for it in items if it.get("kind") == "code"]
        if codes:  # one note per column: every non-item line, so a product question leaves out all of them
            shown = ", ".join(f"`{it['value']}` ({it['n']:,})" for it in codes[:10]) + (" ..." if len(codes) > 10 else "")
            notes.append(f"'{c}': {len(codes)} values are fee, postage or adjustment lines, not items: {shown}. A "
                         f"question about products / items (top, best-selling, revenue per item) leaves them all out "
                         f"(d[~d['{c}'].isin([...])]) and the answer says so; a question about fees or postage keeps them.")
        for it in [it for it in items if it.get("kind") != "code"][:3]:
            notes.append(f"'{c}': `{it['value']}` ({it['n']:,} rows, {it['share']}%) is {it['is']}, not one of the "
                         f"{it['others_are']}. A question that ranks or compares the {it['others_are']} leaves it out "
                         f"(the answer says so); a question that names `{it['value']}` keeps it.")
    return notes


def _named(value: str, question: str) -> bool:
    """the question names this value (any case, any spacing): then it stays"""
    norm = lambda t: re.sub(r"[\s\-_]+", " ", str(t)).strip().lower()
    return norm(value) in norm(question)


def _group_values(struct):
    """(table columns, the group column's values) for every result table"""
    for cols, rows in _records(struct):
        if rows:
            g = group_col(cols, rows)
            yield cols, [str(r[g]) for r in rows if g < len(r)]


def _groups_column(have: set, c: str, seen: dict) -> bool:
    """the result table groups column c: at least 2 of its other groups are values of c (so a made-up label
    "Other" in a two-group comparison is never taken for the data's "Other")"""
    return len(have & {x.lower() for x in (seen or {}).get(c, set())}) >= 2


def _code_uses(c: str, code) -> bool:
    """the code names column c (by="Location", d["Location"], count_by(d, "Location")): a result table is matched to a
    column only then. Matching by values alone took a Yes/No Churn table for every Yes/No column (eval tc08)."""
    return code is None or bool(re.search(r"['\"]" + re.escape(str(c)) + r"['\"]", code))


def odd_value_hints(question: str, struct, odd: dict, seen: dict = None, code: str = None) -> list:
    """after the run: a value of another kind is among the groups and the question did not name it"""
    out = []
    if struct is None or not odd:
        return out
    for _, values in _group_values(struct):
        have = {v.strip().lower(): v for v in values}
        for c, items in odd.items():
            if not _code_uses(c, code) or not _groups_column(set(have) - {i["value"].lower() for i in items}, c, seen):
                continue
            for it in items:
                v = it["value"]
                if v.lower() in have and not _named(v, question):
                    out.append(f"`{v}` is {it['is']}, not one of the {it['others_are']}, and the question does not "
                               f"name it: leave it out of the groups (filter it before ranking, so the top N are all "
                               f"{it['others_are']})")
    return list(dict.fromkeys(out))


def odd_value_lines(question: str, struct, odd: dict, seen: dict = None, code: str = None) -> list:
    """the fixed sentence for the answer: a value of another kind was left out of groups of its column"""
    out = []
    if struct is None or not odd:
        return out
    for _, values in _group_values(struct):
        have = {v.strip().lower() for v in values}
        for c, items in odd.items():
            if not items or not _code_uses(c, code) or not _groups_column(have, c, seen):
                continue
            for it in items:
                v = it["value"]
                if v.lower() not in have and not _named(v, question):
                    out.append(f"`{v}` ({it['n']:,} rows) is left out: it is {it['is']}, not one of the {it['others_are']}")
    return list(dict.fromkeys(out))


def column_values(df: pd.DataFrame, top: int = 200) -> dict:
    """{column: its most common values} for the columns that name groups (the agent keeps it per data, so a
    table of results can be matched to the column it groups)"""
    out = {c: set(counts.index[:top]) for c, counts in odd_candidate_columns(df).items()}
    for c in df.columns:  # code columns (StockCode) are matched to result tables too
        if c not in out and _code_like(df[c]):
            out[str(c)] = set(df[c].dropna().astype(str).str.strip().value_counts().index[:top])
    return out


# ================== p values and group sizes (fix run 11b, B and C) ==================
_P_KEY = re.compile(r"(^|_)p(_?val(ue)?)?$|p[_ ]?value", re.IGNORECASE)


def p_text(v) -> str:
    """a p value as a statistician writes it: below 0.001 is "< 0.001", never "0" """
    return "< 0.001" if _num(v) and v < 0.001 else _fmt(v)


def group_n_hints(struct) -> list:
    """the n next to each median/mean counts ALL rows of the groups (they add up to every row), while some rows
    have no number (demo run 11b, Q3: Work from home n=2,046 counted the unpaid ones; the median used fewer)"""
    if struct is None:
        return []
    lost = [pc for pc in _parse_checks(struct) if _num(pc.get("lost")) and pc["lost"] > 0 and _num(pc.get("rows"))]
    if not lost:
        return []
    sums = []

    def walk(x):
        if isinstance(x, dict):
            subs = [v for v in x.values() if isinstance(v, dict) and "n" in v and ("median" in v or "mean" in v)]
            if len(subs) >= 2 and all(_num(v["n"]) for v in subs):
                sums.append(sum(v["n"] for v in subs))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(struct)
    for cols, rows in _records(struct):
        if "n" in cols and "n_rows" not in cols and any(c in cols for c in ("median", "mean")) and len(rows) >= 2:
            i = cols.index("n")
            if all(_num(r[i]) for r in rows):
                sums.append(sum(r[i] for r in rows))
    for pc in lost:
        if any(s == pc["rows"] for s in sums):
            return [f"the n of each group adds up to all {pc['rows']:,} rows, but {pc['lost']:,} rows have no number: "
                    "the median/mean uses fewer rows than n says. Report n = rows WITH a value (group_stats / "
                    "compare_two give n and n_rows), e.g. d.groupby(g)[col].count()"]
    return []


def partial_periods(struct) -> list:
    """the periods a result marks partial=True (over_time: the data starts or stops inside them)"""
    out = []
    for cols, rows in _records(struct):
        if "partial" not in cols:
            continue
        i_p = cols.index("partial")
        i_l = cols.index("period") if "period" in cols else 0
        out += [str(r[i_l]) for r in rows if i_p < len(r) and r[i_p] is True]
    return list(dict.fromkeys(out))


def partial_lines(struct) -> list:
    """L: the fixed fact for a partial first / last period"""
    parts = partial_periods(struct) if struct is not None else []
    if not parts:
        return []
    return [f"{', '.join(parts)} is a partial period (the data starts or stops inside it): say its total is not "
            f"comparable with full periods; never call it a drop or a rise"]


def _find_key(x, key):
    if isinstance(x, dict):
        if key in x:
            return x[key]
        for v in x.values():
            got = _find_key(v, key)
            if got is not None:
                return got
    return None


def forecast_lines(struct) -> list:
    """K: a forecast(...) result: the answer gives the range per period and says the limit"""
    limit = _find_key(struct, "limit") if struct is not None else None
    if not limit or _find_key(struct, "full_periods") is None:
        return []
    return ["Give the forecast as a range per period, low to high, as written in the result (never one exact "
            "number, never cents); you may add the two scenarios (trend continues / last year repeats)",
            f"Say this limit in plain words: {limit}"]


_DROP_WORDS = re.compile(r"\b(?:drop|dropp|fall|fell|declin|decreas|plung|slump|lower|down)\w*|انخفض|انخفاض|هبط|هبوط|تراجع", re.I)
_PARTIAL_SAID = re.compile(r"partial|only \d+ (?:of \d+ )?days|incomplete|not comparable|not a full|جزئي|غير مكتمل|ليس شهر", re.I)


def check_partial_wording(answer: dict) -> list:
    """L: the explanation reads a partial last period as a fall ("drops to 433,668 in 2011-12")"""
    struct = answer.get("struct")
    parts = partial_periods(struct) if struct is not None else []
    text = answer.get("explanation") or ""
    for s in _sentences(text):
        for p in parts:
            if p in s and _DROP_WORDS.search(s) and not _PARTIAL_SAID.search(text):
                return [f"partial_period: \"{_DROP_WORDS.search(s).group(0)}\" for {p}, a partial period; say it is "
                        f"partial and not comparable, not a fall"]
    return []


def share_base_lines(struct, total_rows: int = None) -> list:
    """the fixed fact on what a share_% is OF: count_by / rate_by give shares of the rows they were given; after a
    filter that is not all rows (eval in09: "17.3% of all internships" was 17.3% of the 3,858 single-city ones,
    10.1% of all 6,610)"""
    out = []
    if struct is None or not total_rows:
        return out
    for cols, rows in _records(struct):
        if "share_%" not in cols or "n" not in cols:
            continue
        i_s, i_n = cols.index("share_%"), cols.index("n")
        r = next((r for r in rows if _num(r[i_s]) and r[i_s] > 0 and _num(r[i_n])), None)
        if r is None:
            continue
        base = round(r[i_n] * 100.0 / r[i_s])
        if abs(base - total_rows) / total_rows > 0.01:
            out.append(f"The shares (%) are of the {base:,} rows that were counted (after the filter), not of all "
                       f"{total_rows:,} rows: write e.g. \"{_fmt(r[i_s])}% of the {base:,} counted\", never \"of all\"")
            break
    return out



# ================== a price that already includes the quantity (Chipotle cp01, 2026-12-07) ==================
# Column names are read in English AND Arabic (column_words): Saudi sa01 multiplied السعر (the whole deal's
# price) by عدد العقارات (properties in the deal) because these checks only knew "price" and "quantity".
from column_words import says as _says


def _is_qty(c) -> bool:
    return _says("qty", c)


def _is_count(c) -> bool:  # any "number of" column: protects a price from being multiplied, never "the quantity"
    return _says("qty", c) or _says("count", c)


def _is_price(c) -> bool:
    return _says("price", c) or _says("total", c) or _says("unit", c)


def _is_item(c) -> bool:
    return _says("item", c) or bool(re.search(r"\bname\b|\btitle\b|^اسم\b", str(c), re.I))


def _money(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    return pd.to_numeric(s.astype(str).str.replace(r"[^\d.\-]", "", regex=True), errors="coerce")


def price_kind(df: pd.DataFrame, tol: float = 0.15, min_lines: int = 20) -> dict:
    """once per data, no model: is the price column a LINE total (quantity included) or the price of ONE item?
    The usual one-item price of each item = its median price on quantity == 1 lines. On quantity > 1 lines a
    price near quantity x that is a line total; a price near that itself is a unit price. The majority decides.
    None when the data has no quantity + price pair."""
    cols = [c for c in df.columns]
    num = lambda c: pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    # a real quantity first; else any "number of" column (عدد العقارات, number_of_rooms): a price next to it may
    # or may not be per one of them, and multiplying without proof is the sa01 mistake
    qty = next((c for c in cols if _is_qty(c) and num(c)), None) or \
        next((c for c in cols if _is_count(c) and num(c) and not _is_price(c)), None)
    if qty is None:
        return None
    prices = [c for c in cols if c != qty and _is_price(c) and not _is_count(c) and _money(df[c]).notna().mean() > 0.8]
    prices.sort(key=lambda c: (not _says("price", c), _says("total", c)))
    if not prices:
        return None
    price = prices[0]
    item = next((c for c in cols if c not in (qty, price) and _is_item(c) and not num(c)
                 and 2 <= df[c].nunique() <= max(len(df) // 2, 2)), None)
    info = {"price": str(price), "qty": str(qty), "item": None if item is None else str(item), "kind": "unclear",
            "n_checked": 0, "n_total": 0, "n_unit": 0, "qty_is_count": not _is_qty(qty)}
    q, p = pd.to_numeric(df[qty], errors="coerce"), _money(df[price])
    if not ((q > 1) & p.notna()).any():
        return None  # never more than one per row: nothing to multiply
    if item is None:
        # the name may still say it: "unit price", "سعر الوحدة" = one item; "line total", "الاجمالي" = the row
        if _says("unit", price):
            info.update(kind="unit", by_name=True)
        elif _says("total", price) and not _says("price", price):
            info.update(kind="line_total", by_name=True)
        else:
            info["why"] = (f"no item column to learn the one-item price from, and '{qty}' counts things on the row"
                           if info["qty_is_count"] else "no item column to learn the one-item price from")
        return info
    unit = p[q == 1].groupby(df.loc[q == 1, item]).median()
    many = (q > 1) & p.notna() & (p > 0)
    u = df.loc[many, item].map(unit)
    ok = u.notna() & (u > 0)
    qq, pp, uu = q[many][ok], p[many][ok], u[ok]
    info["n_checked"] = int(len(pp))
    if len(pp) < min_lines:
        info["why"] = f"only {len(pp)} lines with {qty} > 1 to compare"
        return info
    total = ((pp / (qq * uu)) - 1).abs() <= tol
    one = ((pp / uu) - 1).abs() <= tol
    info["n_total"], info["n_unit"] = int(total.sum()), int(one.sum())
    if info["n_total"] >= 0.6 * len(pp) and info["n_total"] > 3 * info["n_unit"]:
        info["kind"] = "line_total"
    elif info["n_unit"] >= 0.6 * len(pp) and info["n_unit"] > 3 * info["n_total"]:
        info["kind"] = "unit"
    else:
        info["why"] = f"{info['n_total']} lines look like totals and {info['n_unit']} like one-item prices"
    return info


def price_note(info: dict) -> str:
    """the data note for the code writer (and the page)"""
    P, Q = info["price"], info["qty"]
    if info.get("by_name"):
        if info["kind"] == "unit":
            return (f"'{P}' is the price of ONE (its name says so): a total = '{Q}' x '{P}', summed; say in the answer "
                    f"that the total multiplies '{P}' by '{Q}'.")
        return (f"'{P}' is the amount of the whole row (its name says so): a total = the sum of '{P}', never x '{Q}'.")
    if info["kind"] == "line_total":
        return (f"'{P}' is a LINE total (the quantity is already included): on {info['n_total']:,} of "
                f"{info['n_checked']:,} lines with '{Q}' > 1, '{P}' is about '{Q}' x the usual one-item price. Revenue "
                f"= the sum of '{P}', never x '{Q}'; the price of one item = '{P}' / '{Q}'.")
    if info["kind"] == "unit":
        return (f"'{P}' is the price of ONE item: on {info['n_unit']:,} of {info['n_checked']:,} lines with '{Q}' > 1 it "
                f"equals the one-item price. Revenue = '{Q}' x '{P}', summed; never the sum of '{P}' alone.")
    return (f"Nothing in the data shows that '{P}' is the price of ONE of '{Q}' ({info.get('why', 'no clear majority')}): "
            f"it may be the amount of the whole row. Never multiply '{P}' by '{Q}' on your own: a total = the sum of "
            f"'{P}'. Say in the answer that '{P}' was taken as the whole row's amount, and that the total would be "
            f"different if it were per one. Only if the question says '{P}' is per one, multiply, and say so.")


def _derived(code: str, col: str) -> set:
    """the column and every name the code builds from it (d["p"] = to_number(d["item_price"]); price = ...)"""
    names = {col}
    for _ in range(2):
        for line in code.splitlines():
            if any(re.search(r"['\"]" + re.escape(n) + r"['\"]|\b" + re.escape(n) + r"\b", line) for n in names) and "=" in line:
                m = re.match(r"\s*(?:\w+\s*\[\s*['\"]([^'\"]+)['\"]\s*\]|(\w+))\s*=(?!=)", line)
                if m:
                    names.add(m.group(1) or m.group(2))
    return names


_MULT = re.compile(r"(?<![*])\*(?![*=])|\.mul\(|\.multiply\(|\.prod\(|np\.multiply\(")


def multiplied_columns(code: str, cols) -> list:
    """[(a, b)]: two data columns the code multiplies (on one line, or through names built from them). The
    explanation must say so (a total made by multiplying is a claim about the data: sa01)"""
    if not code or not _MULT.search(code):
        return []
    lines = [l.split("#")[0] for l in code.splitlines()]
    used = [str(c) for c in cols if re.search(r"['\"]" + re.escape(str(c)) + r"['\"]", code)]
    names = {c: _derived(code, c) for c in used}
    ref = lambda line, ns: any(re.search(r"['\"]" + re.escape(n) + r"['\"]|\b" + re.escape(n) + r"\b", line) for n in ns)
    out = []
    for i, a in enumerate(used):
        for b in used[i + 1:]:
            if any(_MULT.search(l) and ref(l, names[a]) and ref(l, names[b]) and not re.search(r"\*\s*100\b", l)
                   for l in lines) and (a, b) not in out:
                out.append((a, b))
    return out[:3]


def multiply_lines(code: str, cols) -> list:
    """facts for the explainer: each multiplication of two data columns"""
    return [f"The total multiplies `{a}` by `{b}` on each row before adding up: say this in one sentence, in plain "
            f"words (e.g. \"the total is {a} x {b}, summed over the rows\")." for a, b in multiplied_columns(code, cols)]


_SAYS_MULT = re.compile(r"multipl|\btimes\b|×|(?<=\s)[x*](?=\s)|\bproduct of\b|ضرب|مضروب|في عدد", re.I)


def check_multiplication_said(answer: dict, cols) -> list:
    """the code multiplied two data columns but the explanation never says so"""
    pairs = multiplied_columns(answer.get("code") or "", cols)
    text = answer.get("explanation") or ""
    if not pairs or not text.strip() or _SAYS_MULT.search(text):
        return []
    a, b = pairs[0]
    return [f"multiply_unsaid: the result multiplies `{a}` by `{b}`; say so in one sentence (the reader must know the "
            f"total is {a} x {b}, not the sum of one column)"]


def price_total_used(code: str, info: dict) -> bool:
    """the code adds up (or multiplies) the price column: only then does 'per one or per row' change the answer.
    An average or a median price per group is the same under both readings."""
    if not info or not code or not re.search(r"['\"]" + re.escape(info["price"]) + r"['\"]", code):
        return False
    names, qnames = _derived(code, info["price"]), _derived(code, info["qty"])
    ref = lambda line, ns: any(re.search(r"['\"]" + re.escape(n) + r"['\"]|\b" + re.escape(n) + r"\b", line) for n in ns)
    lines = [l.split("#")[0] for l in code.splitlines()]
    return any(ref(l, names) and (re.search(r"\.sum\(|\bsum\(|['\"]sum['\"]|\.cumsum\(", l)
                                  or (_MULT.search(l) and ref(l, qnames))) for l in lines)


def price_hints(code: str, info: dict) -> list:
    """after the run: a line total multiplied by the quantity (double counting), or one-item prices summed
    without the quantity. One retry with the data note."""
    if not info or info.get("kind") not in ("line_total", "unit", "unclear") or not code:
        return []
    P, Q = info["price"], info["qty"]
    if not re.search(r"['\"]" + re.escape(P) + r"['\"]", code):
        return []
    names, qnames = _derived(code, P), _derived(code, Q)
    ref = lambda line, ns: any(re.search(r"['\"]" + re.escape(n) + r"['\"]|\b" + re.escape(n) + r"\b", line) for n in ns)
    mult = [l for l in code.splitlines() if _MULT.search(l) and ref(l, qnames) and ref(l, names)]
    if info["kind"] == "unclear":
        if mult:  # sa01: السعر x عدد العقارات = 111 billion; the sum of السعر = 70.6 billion
            return [f"Nothing in the data shows that '{P}' is the price of ONE of '{Q}'; it may be the amount of the "
                    f"whole row, and multiplying would count it '{Q}' times. Use the sum of '{P}' unless the question "
                    f"says '{P}' is per one, and say in the answer which reading you used."]
        return []
    if info["kind"] == "line_total" and mult:
        return [f"'{P}' is already the LINE total (quantity included): do not multiply it by '{Q}' (that counts "
                f"those lines twice). Revenue = the sum of '{P}'; one item's price = '{P}' / '{Q}'."]
    if info["kind"] == "unit" and not mult and any(ref(l, names) and ".sum(" in l for l in code.splitlines()):
        return [f"'{P}' is the price of ONE item: revenue = '{Q}' x '{P}', then summed (summing '{P}' alone "
                f"ignores the quantity)."]
    return []


# ================== one role per column (ID / measure / date / category / free text) ==================
# Every column note reads this ONE decision, so two notes can never disagree about a column (a date called an ID,
# a price called an ID, an ID told to become a number). Clear cases are fixed rules; columns the rules cannot
# decide are marked sure=False (the agent asks the model once per data; until then they lean to ID, the safer
# mistake: averaging an ID is worse than not averaging an amount).
_ID_NAME = re.compile(r"[a-z](ID|Id|No|Code|Number|Num)$")
_ID_NAME_LOW = re.compile(r"#|(^|_|\s)(id|code|number|no|zip|zipcode|zip_code|postcode|postal_code|phone|mobile|tel|"
                          r"iban|ssn|sku|isbn|ean|upc)$|(^|_|\s)id(_|\s)|order_?(id|no|number)|"
                          r"(phone|mobile|account)_?(no|number|num)$")
# a COUNT whose name ends like an ID: visitsNumber, items_no, number_of_orders, n_children, num_rooms
_COUNT_NAME = re.compile(r"(^|_|\s)(number|num|no|n)_?of(_|\s)|^(n|num|nb)_|^count|_count$|count$|"
                         r"(?<![su])s(Number|No|Num)$|(?<![su])s[_\s](number|no|num)$", re.IGNORECASE)
_MEASURE_LOOK = re.compile(r"[$€£₹¥%]|\d,\d{3}(?!\d)|\d\.\d|\b(?:USD|EUR|GBP|EGP|SAR|AED)\b|^-\d")
_PHONE_LOOK = re.compile(r"^\+?[\d\s()\-]{8,}$")


def column_roles(d: pd.DataFrame, rows: int = 5000) -> dict:
    """{column: {"role": "id"|"measure"|"date"|"category"|"text", "why": short reason, "sure": bool,
    "unique": every filled value different}}. Fixed rules only; no model call."""
    import warnings
    try:
        from helpers import code_marker, is_missing
    except ImportError:  # the checks run without the helpers too
        code_marker = lambda s: {}
        is_missing = lambda s: s.isna()
    out = {}
    for col in d.columns:
        s = d[col]
        name = str(col).strip()
        low = name.lower()
        filled = s[~is_missing(s)] if len(s) else s
        unique = bool(len(filled)) and filled.nunique() == len(filled) and len(filled) == len(s)
        countname = bool(_COUNT_NAME.search(name)) or _says("count", name)  # English or Arabic (عدد الغرف)
        idname = bool(_ID_NAME.search(name) or _ID_NAME_LOW.search(low)) or (_says("id", name) and not countname)
        r = {"unique": unique}
        if pd.api.types.is_datetime64_any_dtype(s):
            r.update(role="date", why="dates", sure=True)
        elif pd.api.types.is_bool_dtype(s):
            r.update(role="category", why="yes/no values", sure=True)
        elif pd.api.types.is_numeric_dtype(s):
            if idname and not countname:
                r.update(role="id", why="the name says it is an ID", sure=True)
            else:
                r.update(role="measure", why="a count" if countname else "numbers", sure=True)
        else:
            v = filled.astype(str).str.strip().head(rows)
            v = v[v != ""]
            if v.empty:
                r.update(role="category", why="no values", sure=True)
            elif code_marker(v):
                r.update(role="id", why="a code with a letter marker on some rows", sure=True)
            else:
                digits_only = v.str.fullmatch(r"\d+")
                measure_look = v.str.contains(_MEASURE_LOOK, regex=True).mean()
                as_num = pd.to_numeric(v.str.replace(r"[$€£₹¥%,\s]|\b(?:USD|EUR|GBP|EGP|SAR|AED)\b", "", regex=True),
                                       errors="coerce").notna().mean()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        dated = (v.str.contains(r"\d").mean() > 0.9 and
                                 pd.to_datetime(v, errors="coerce", format="mixed").notna().mean() > 0.9)
                    except (TypeError, ValueError):
                        dated = False
                years = digits_only.all() and v.str.len().eq(4).all() and v.astype(int).between(1800, 2100).all()
                if years:
                    r.update(role="measure", why="years written as text", sure=True)
                elif digits_only.mean() > 0.9 and (idname and not countname or v.str.match(r"0\d").any()):
                    r.update(role="id", why="digits with a leading zero" if v.str.match(r"0\d").any()
                             else "the name says it is an ID", sure=True)
                elif dated and not digits_only.all():
                    r.update(role="date", why="dates written as text", sure=True)
                elif v.str.fullmatch(_PHONE_LOOK).mean() > 0.9 and v.str.contains(r"\s|\+|-").mean() > 0.5 \
                        and measure_look < 0.5:
                    r.update(role="id", why="phone numbers", sure=True)
                elif as_num > 0.9 and measure_look >= 0.5:
                    r.update(role="measure", why="amounts written as text ($, %, 1,000 or decimals)", sure=True)
                elif as_num > 0.9 and digits_only.mean() > 0.9:
                    if countname:
                        r.update(role="measure", why="a count written as text", sure=True)
                    elif unique or (v.str.len().nunique() == 1 and v.str.len().iloc[0] >= 5):
                        r.update(role="id", why="plain digits, could be an ID or an amount", sure=False)
                    else:
                        r.update(role="measure", why="numbers written as text", sure=True)
                elif as_num > 0.9:
                    r.update(role="measure", why="numbers written as text", sure=True)
                elif idname and not countname and v.nunique() > 2:
                    r.update(role="id", why="the name says it is an ID", sure=True)
                elif unique and (v.str.len().mean() > 30 or v.str.count(r"\s+").mean() >= 3):
                    r.update(role="text", why="free text (long, different on every row)", sure=True)
                elif unique:
                    r.update(role="id", why="different on every row", sure=True)
                else:
                    r.update(role="category", why="text values", sure=True)
        out[col] = r
    return out


# ================== items vs rows (Chipotle cp05 / cp06) ==================
# One row can hold several items (quantity 2 = two bowls): "how many bowls" or "share of bowls with guacamole"
# counts ITEMS, the sum of the quantity, not rows (cp05: 282 of 726 rows = 38.84%, really 294 of 761 bowls =
# 38.63%; cp06: 134 rows, really 159 cans). A data note at load, and one hint after a run that ignored it.
_QTY_COL = re.compile(r"quantit|(^|_|\s)qty($|_|\s)|^qty|^units?$|_units?$|pieces|pcs", re.IGNORECASE)
_ITEM_COUNT_Q = re.compile(r"how many|number of|\bcount\b|share|percent|%|proportion|fraction|ratio|كم|عدد|نسبة",
                           re.IGNORECASE)
_NOT_ITEMS_Q = re.compile(r"\b(orders?|customers?|invoices?|transactions?|rows?|lines?|records?|baskets?|visits?|"
                          r"revenue|sales|spend|spent|money|amount|price|cost|value)\b|طلب|عميل|فاتور|إيراد|مبيعات",
                          re.IGNORECASE)


def quantity_info(d: pd.DataFrame) -> dict:
    """the quantity column when some rows hold 2+ items: {"col", "multi_rows", "rows", "items"}; {} otherwise"""
    for c in d.columns:
        s = d[c]
        if not (_QTY_COL.search(str(c)) or _is_qty(c)) or not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        v = s.dropna()
        if v.empty or not (v == v.round()).all():
            continue  # a weight or a price, not a count of items
        multi = int((v > 1).sum())
        if multi >= max(1, 0.01 * len(v)):
            pos = v[v > 0]
            return {"col": str(c), "multi_rows": multi, "rows": int((v > 0).sum()), "items": int(pos.sum())}
    return {}


def quantity_note(info: dict) -> str:
    c = info["col"]
    return (f"'{c}' is the number of items on a row: {info['multi_rows']:,} rows hold 2 or more ({info['items']:,} items "
            f"on {info['rows']:,} rows). 'How many <item>' or a share of items counts ITEMS = d['{c}'].sum() (share = "
            f"items with X / all items of that kind), not rows; counting rows counts order lines. Say which one the "
            f"answer counts.")


def units_hints(question: str, code: str, info: dict) -> list:
    """after the run: an item count or share whose code never used the quantity column (it counted rows)"""
    if not info or not _ITEM_COUNT_Q.search(question or "") or _NOT_ITEMS_Q.search(question or ""):
        return []
    c = info["col"]
    if re.search(rf"""['"]{re.escape(c)}['"]|\.{re.escape(c)}\b""", code or ""):
        return []  # the code uses the quantity (or says why not)
    return [f"`{c}`: one row can hold several items ({info['multi_rows']:,} rows hold 2 or more). The code counted rows; "
            f"a count or share of items uses d['{c}'].sum() (share = items with X / all items of that kind). If rows "
            f"(order lines) are really meant, use d['{c}'] anyway to show both numbers, and say which one answers."]


# ================== a statistic called by another statistic's name (Saudi sa01 re-run, 2026-12-23) ==================
# The result said 'median': 453750 and the explanation wrote "متوسط القيمة 453,750" (the average is ~1,195,000).
# Every number the explanation names as an average / median / total / minimum / maximum / count is compared with
# the label it has in the result, in English and Arabic. A number is judged only when every place it appears in
# the result has a known statistic label (453750 under 'median' only); the same value under two labels (mean ==
# median, min == max) passes with either name. Words inside `backticks` (column names) are never read as names.
_SN_KEY = [  # a result key -> the statistic it holds (key words, normalised by column_words.norm)
    ("median", r"median|\bp50\b|\bq2\b|وسيط"),
    ("mean", r"\bmean|\bavg\b|average|متوسط|معدل"),
    ("min", r"\bmin\b|minimum|lowest|smallest|اقل|ادني"),
    ("max", r"\bmax\b|maximum|highest|largest|biggest|اعلي|اكبر|اقصي"),
    ("sum", r"\bsum\b|\btotal\b|اجمالي|مجموع"),
    ("count", r"\bcount\b|^n$|\bn ?rows\b|^rows$|number of|\bsize\b|عدد"),
]
# the words in the TEXT (original spelling: hamza, alif maqsura and ta marbuta variants accepted)
_SN_WORD = [
    ("median", r"\bmedian\b|\bmiddle value\b|(?:ال)?وسيط\b"),
    ("mean", r"\bmean\b|\baverages?\b|\bavg\b|(?:ال)?متوسط(?![ةه])\b|(?:ال)?معدل\b"),
    ("min", r"\bminimum\b|\bmin\b|\blowest\b|\bsmallest\b|(?:ال)?[اأ]قل\b|(?:ال)?[اأ]دن[ىي]\b"),
    ("max", r"\bmaximum\b|\bmax\b|\bhighest\b|\blargest\b|\bbiggest\b|(?:ال)?[اأ]عل[ىي]\b|(?:ال)?[اأ]كبر\b|(?:ال)?[اأ]قص[ىي]\b"),
    ("sum", r"\btotal\b|\bsum\b|(?:ال)?[اإ]جمال[يى]\b|(?:ال)?مجموع\b"),
    ("count", r"\bcount\b|\bnumber of\b|(?:ال)?عدد\b"),
]
_SN_RX = [(k, re.compile(p, re.I)) for k, p in _SN_WORD]
_SN_NAME = {"English": {"median": "median", "mean": "average", "min": "minimum", "max": "maximum", "sum": "total",
                          "count": "count"},
              "Arabic": {"median": "وسيط", "mean": "متوسط", "min": "أدنى", "max": "أعلى", "sum": "إجمالي", "count": "عدد"}}
_SN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٬٫", "0123456789,.")


def _stat_of_key(key) -> str:
    from column_words import norm
    k = norm(key)
    for kind, p in _SN_KEY:
        if re.search(p, k):
            return kind
    return None


def _stat_leaves(struct, keys=()) -> list:
    """[(value, kind or None, key)] for every number in the result; the kind comes from the nearest key that names one"""
    out = []
    if isinstance(struct, dict) and isinstance(struct.get("_table"), list) and isinstance(struct.get("rows"), list):
        cols = [str(c) for c in struct["_table"]]  # a table in the result: each value under its column's name
        for row in struct["rows"]:
            if isinstance(row, (list, tuple)):
                for c, v in zip(cols, row):
                    out += _stat_leaves(v, keys + (c,))
    elif isinstance(struct, dict):
        for k, v in struct.items():
            out += _stat_leaves(v, keys + (str(k),))
    elif isinstance(struct, (list, tuple)):
        for v in struct:
            out += _stat_leaves(v, keys)
    elif isinstance(struct, (int, float)) and not isinstance(struct, bool) and math.isfinite(struct):
        kind = next((s for s in (_stat_of_key(k) for k in reversed(keys)) if s), None) if keys else None
        out.append((float(struct), kind, keys[-1] if keys else ""))
    return out


def _same_number(written: float, value: float, decimals: int) -> bool:
    return abs(written - value) <= max(0.5 * 10 ** -decimals + 1e-9, 0.005 * abs(value)) if value else written == 0


def stat_name_errors(answer: dict) -> list:
    """[{"start", "end", "word", "said", "is", "key", "number"}]: a number named as one statistic in the explanation that
    the result holds under another statistic's label"""
    struct = answer.get("struct")
    if struct is None:
        struct = _as_struct(answer.get("result"))
    text = answer.get("explanation") or ""
    if struct is None or not text.strip():
        return []
    leaves = _stat_leaves(struct)
    if not any(k for _, k, _ in leaves):
        return []
    plain = text.translate(_SN_DIGITS)
    masked = re.sub(r"`[^`\n]*`", lambda m: " " * len(m.group(0)), plain)  # column names never count as names
    out = []
    for m in re.finditer(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\d%])", masked):
        tok = m.group(0)
        try:
            x = float(tok.replace(",", ""))
        except ValueError:
            continue
        if abs(x) < 1 and x != 0 and "." not in tok:
            continue
        dec = len(tok.split(".")[1]) if "." in tok else 0
        if re.match(r"\s*(?:million|billion|thousand|[kKmMbB]\b|مليون|مليار|ألف|الف)", masked[m.end():m.end() + 12]):
            continue  # "1.2 million": a rounded figure, not compared
        kinds = {k for v, k, _ in leaves if _same_number(x, v, dec)}
        if not kinds or None in kinds:
            continue  # not in the result, or also under a label that names no statistic: nothing to judge
        left = masked[:m.start()]
        cut = max(left.rfind(c) for c in ".;:!?؛\n،,")
        clause = left[cut + 1:]
        clause = clause[max(0, len(clause) - 45):]
        after = re.match(r"\s*\(([^)]{1,30})\)", masked[m.end():])
        found = None
        for kind, rx in _SN_RX:  # the word nearest to the number
            for w in rx.finditer(clause):
                if found is None or w.start() > found[1]:
                    found = (kind, w.start(), w)
        if after:
            for kind, rx in _SN_RX:
                w = rx.search(after.group(1))
                if w:
                    found = (kind, None, w)
                    break
        if not found:
            continue
        said, _, w = found
        if said in kinds or (said == "sum" and "count" in kinds) or (said == "count" and "sum" in kinds):
            continue  # "a total of 59,099 rows" is a count
        if found[1] is None:
            start = m.end() + after.start(1) + w.start()
        else:
            start = len(left) - len(clause) + w.start()
        key = next(k for v, k2, k in leaves if k2 in kinds and _same_number(x, v, dec))
        out.append({"start": start, "end": start + len(w.group(0)), "word": text[start:start + len(w.group(0))],
                    "said": said, "is": sorted(kinds)[0], "key": key, "number": tok})
    return out


def check_stat_names(answer: dict) -> list:
    """wording problem lines for stat_name_errors (the explanation is sent back once)"""
    out = []
    for e in stat_name_errors(answer):
        out.append(f"stat_name: {e['number']} is the {e['is']} in the result (`{e['key']}`), but the explanation calls "
                   f"it \"{e['word']}\" ({e['said']}); name it as the result does ({_SN_NAME['English'][e['is']]} / "
                   f"{_SN_NAME['Arabic'][e['is']]})")
    return out


def fix_stat_names(answer: dict) -> str:
    """the explanation with each wrong statistic word replaced by the result's name, same language and article
    (no model call: used when the rewrite still has the wrong name)"""
    text = answer.get("explanation") or ""
    for e in sorted(stat_name_errors(answer), key=lambda e: -e["start"]):
        word = e["word"]
        arabic = bool(re.search(r"[\u0600-\u06FF]", word))
        new = _SN_NAME["Arabic" if arabic else "English"][e["is"]]
        if arabic and word.startswith("ال"):
            new = "ال" + new
        elif not arabic:
            if word.lower() in ("averages",):
                new += "s"
            if word[:1].isupper():
                new = new[:1].upper() + new[1:]
        text = text[:e["start"]] + new + text[e["end"]:]
    return text


# ================== rows that fall out of the groups, and the runner-up (multi-table test B, 2026-12-23) ==================
# "Which city has the highest total amount?" -> "Mansoura, 11,560 ... All 100 rows were considered": 2 orders had no
# City (their customer was not in the customers file) and were in no group. pandas groupby drops a missing group
# silently, so this is read from the DATA, not from what the code printed: the group column and the value column
# of the code's grouping, the rows whose group is missing (blank, placeholder or no match in a join) or whose value
# cannot be read, and their total value. A ranking answer also names the runner-up, when our own grouping gives the
# same winner as the result (else nothing is said: the code may have filtered or converted differently).
_AGG_WORDS = r"sum|mean|median|count|size|nunique|max|min"
_TOP_Q = re.compile(r"\b(highest|largest|biggest|most|top|best|leading|lowest|smallest|least|fewest|worst|max(?:imum)?|"
                    r"min(?:imum)?)\b|أعلى|اعلى|أكبر|اكبر|أكثر|اكثر|الأفضل|أقل|اقل|أدنى|ادنى|أصغر|اصغر|الأسوأ", re.I)
_LOW_Q = re.compile(r"\b(lowest|smallest|least|fewest|worst|min(?:imum)?)\b|أقل|اقل|أدنى|ادنى|أصغر|اصغر|الأسوأ", re.I)


def group_plan(code: str, df: pd.DataFrame) -> dict:
    """{"by", "value" (or None), "agg"} of the code's grouping by ONE data column; {} when there is none"""
    if not code or df is None:
        return {}
    cols = [str(c) for c in df.columns]
    q = r"['\"]([^'\"]+)['\"]"
    for line in code.splitlines():
        line = line.split("#")[0]
        m = re.search(r"\.groupby\(\s*(?:by\s*=\s*)?\[?\s*" + q + r"\s*\]?\s*[,)]", line)
        if m and m.group(1) in cols and not re.search(r"\.groupby\(\s*\[\s*['\"][^'\"]+['\"]\s*,", line):
            by = m.group(1)
            v = re.search(r"\.groupby\([^)]*\)\s*\[\s*\[?\s*" + q, line)
            agg = re.search(r"\.(" + _AGG_WORDS + r")\(|\.agg\(\s*['\"](" + _AGG_WORDS + r")['\"]", line[m.end():])
            value = v.group(1) if v and v.group(1) in cols else None
            if value is None:  # .agg(total=("Amount", "sum"))
                a = re.search(r"\(\s*" + q + r"\s*,\s*['\"](" + _AGG_WORDS + r")['\"]\s*\)", line)
                if a and a.group(1) in cols:
                    value, agg = a.group(1), a
            if agg is None and value is None:
                continue
            how = next((g for g in (agg.groups() if agg else ()) if g and g in _AGG_WORDS.split("|")), "count")
            return {"by": by, "value": value, "agg": "count" if value is None else how}
        m = re.search(r"\b(count_by|group_stats|rate_by)\(\s*\w+\s*,\s*(?:by\s*=\s*)?" + q + r"(?:\s*,\s*" + q + r")?", line)
        if m and m.group(2) in cols:
            value = m.group(3) if m.group(1) != "count_by" and m.group(3) in cols else None
            return {"by": m.group(2), "value": value,
                    "agg": {"count_by": "count", "group_stats": "median", "rate_by": "mean"}[m.group(1)]}
    return {}


def _numbers_of(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    try:
        from helpers import to_number
        return to_number(s)
    except Exception:
        return _money(s)


def _missing_of(s: pd.Series) -> pd.Series:
    try:
        from helpers import is_missing
        return is_missing(s)
    except ImportError:
        return s.isna() | s.astype(str).str.strip().eq("")


def group_leftout(code: str, df: pd.DataFrame, joins: list = None, tables: dict = None) -> dict:
    """rows the code's grouping cannot place: {"by", "value", "rows", "left_out", "no_group", "no_value",
    "value_left_out", "why", "filtered"}; {} when every row is in a group"""
    plan = group_plan(code, df)
    if not plan:
        return {}
    by, value = plan["by"], plan["value"]
    no_group = _missing_of(df[by])
    no_value = pd.Series(False, index=df.index)
    vals = None
    if value is not None and plan["agg"] not in ("count", "size", "nunique"):
        vals = _numbers_of(df[value])
        no_value = vals.isna() & ~no_group
    out_rows = no_group | no_value
    if not out_rows.any():
        return {}
    # a filter that only drops empty rows (notna, dropna, != "") is the leaving-out itself, not a question's filter
    kept = "\n".join(l for l in code.splitlines()
                     if not re.search(r"notna\(|notnull\(|dropna\(|is_missing\(|isna\(|isnull\(|!=\s*['\"]{2}|"
                                      r"str\.len\(\)|str\.strip\(\)\s*!=", l))
    info = {"by": by, "value": value, "rows": int(len(df)), "left_out": int(out_rows.sum()),
            "no_group": int(no_group.sum()), "no_value": int(no_value.sum()), "value_left_out": None, "why": "",
            "filtered": bool(text_filters(kept)) or bool(re.search(r"\.query\(|\.loc\[|\w\[\s*\(?\s*\w+\[['\"]", kept))}
    if value is not None and no_group.any():
        v = vals if vals is not None else _numbers_of(df[value])
        if v[no_group].notna().any():
            info["value_left_out"] = float(v[no_group].sum())
    for j in joins or []:  # the group column came from a joined table: its missing rows had no match there
        t = (tables or {}).get(j.get("table"))
        if j.get("unmatched") and t is not None and by in [str(c) for c in t.columns]:
            info["why"] = (f"their {j.get('left')} is not in '{j.get('table')}'")
            break
    return info


def leftout_lines(info: dict) -> list:
    """the fact the explanation must state"""
    if not info:
        return []
    by, n, out = info["by"], info["rows"], info["left_out"]
    parts = []
    if info["no_group"]:
        parts.append(f"{_fmt(info['no_group'], True)} have no `{by}`" + (f" ({info['why']})" if info["why"] else ""))
    if info["no_value"]:
        parts.append(f"{_fmt(info['no_value'], True)} have no readable `{info['value']}`")
    worth = (f"; the rows with no `{by}` add up to {_fmt(info['value_left_out'], True)} of `{info['value']}`"
             if info["value_left_out"] else "")
    base = (f"In the whole data, {_fmt(out, True)} of {_fmt(n, True)} rows are in no group" if info["filtered"] else
            f"These figures use {_fmt(n - out, True)} of {_fmt(n, True)} rows: {_fmt(out, True)} are left out")
    return [f"{base} ({'; '.join(parts)}){worth}. Say the rows used, the rows left out and why, and their value if "
            f"given; never write 'all rows' or 'all {_fmt(n, True)}'."]


_ALL_ROWS = re.compile(r"\ball(?: of the| the)?\s+(?:[\d,]+\s+)?(?:rows|records|orders|lines|entries|transactions)\b|"
                       r"\bevery (?:row|record|order|line)\b|\bthe (?:whole|entire|full) (?:data ?set|data|table|file)\b|"
                       r"(?:جميع|كل)\s+(?:ال)?(?:[\d,٠-٩٬]+\s+)?(?:صفوف|الصفوف|صف|سجلات|السجلات|طلبات|الطلبات|بيانات|البيانات)|"
                       r"(?:البيانات|الملف) (?:كاملة|كامل|بالكامل)", re.I)


def check_leftout_said(answer: dict, info: dict) -> list:
    """rows were left out of the groups but the explanation says 'all rows', or never gives the count"""
    text = (answer.get("explanation") or "").translate(_SN_DIGITS)
    if not info or not text.strip() or info["filtered"]:
        return []  # under the question's own filter the counts of the whole data are not the answer's counts
    out = []
    n, left = info["rows"], info["left_out"]
    m = _ALL_ROWS.search(text)
    if m:
        out.append(f"all_rows_but_left_out: the explanation says \"{m.group(0)}\", but {left:,} of {n:,} rows are in "
                   f"no group; say {n - left:,} of {n:,} were used and why {left:,} were left out")
    said = numbers_in(text)
    if not ({float(left), float(n - left)} & said):
        out.append(f"left_out_unsaid: {left:,} of {n:,} rows are in no group (no `{info['by']}`"
                   + (f" or no `{info['value']}`" if info["no_value"] else "") + "); give the count used and left out")
    return out


def runner_up_lines(question: str, code: str, df: pd.DataFrame, struct) -> list:
    """a 'highest / lowest' answer: the runner-up and the gap, from our own grouping, only when it gives the same
    winner value as the result; a tie is named as a tie; one group says there is nothing to compare"""
    if not question or not _TOP_Q.search(question) or df is None:
        return []
    plan = group_plan(code, df)
    if not plan:
        return []
    by, value, agg = plan["by"], plan["value"], plan["agg"]
    keys = df[by].where(~_missing_of(df[by]))
    keys = keys.astype("string").str.strip() if not pd.api.types.is_numeric_dtype(keys) else keys
    try:
        if value is None or agg in ("count", "size"):
            g = keys.groupby(keys).size()
        elif agg == "nunique":
            g = df[value].groupby(keys).nunique()
        else:
            g = _numbers_of(df[value]).groupby(keys).agg(agg)
        n = keys.groupby(keys).size()
    except Exception:
        return []
    g = g.dropna()
    if g.empty:
        return []
    g = g.sort_values(ascending=bool(_LOW_Q.search(question)))
    leaves = {round(v, 2) for v, _, _ in _stat_leaves(struct)} if struct is not None else set()
    if round(float(g.iloc[0]), 2) not in leaves:
        return []  # our grouping does not give the result's winner: the code did something else, say nothing
    if len(g) == 1:
        return [f"Only one `{by}` group has data ({g.index[0]}), so there is nothing to rank it against: say so."]
    first, second = g.index[0], g.index[1]
    v1, v2 = float(g.iloc[0]), float(g.iloc[1])
    word = "sum" if agg == "sum" else ("count" if agg in ("count", "size") else agg)
    if v1 == v2:
        tied = [str(k) for k, v in g.items() if v == v1]
        return [f"{', '.join(tied[:5])} tie at {_fmt(v1, True)}: none of them is first alone; say it is a tie."]
    rows = (f" from {_fmt(int(n[first]), True)} rows, against {_fmt(int(n[second]), True)}"
            if agg in ("sum", "mean", "median") else "")
    gap = (f", {v1 / v2:.1f} times as much" if v2 > 0 and v1 / v2 >= 1.5 else "")
    return [f"Runner-up: {second} with {_fmt(v2, True)} ({word} of `{value or by}`), after {first} with "
            f"{_fmt(v1, True)}{rows}{gap}. Name the runner-up and the gap in one sentence."]
