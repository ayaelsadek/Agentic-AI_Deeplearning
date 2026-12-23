# Tested helper functions for the analysis code the model writes.
#
# Why: a prompt rule can be ignored or forgotten during a retry (Netflix nf10 crashed 3 times on the
# same pandas trap). A tested function gives the same correct output every time, and the prompt
# only needs one short line: "use count_by(...)".
#
# The sandbox (sandbox.py) and the cleaning step load every function in __all__ before the model's
# code runs, so the code calls them directly, with no import.
#
#   count_by(d, "country", sep=",", top=3)   -> DataFrame [country, n, share_%]
#   has_item(d["Skills"], "C++")             -> True/False per row (list columns)
#   to_number(d["Stipend"])                  -> float: "₹ 10,000 - 15,000 /month" -> 12500.0
#   to_dates(d["date_added"])                -> datetime: strips " August 4, 2017" first
#   days_ago(d["Posted"])                    -> float: "3 days ago" -> 3, "Today" -> 0
#   to_months(d["Duration"])                 -> float months: "6 Weeks" -> 1.38, "1 Year" -> 12, "45 days" -> 1.48
#   months_group(m)                          -> ordered groups: "<1", "1", "1-2", "2", ... (never a fake "0")
#   date_coverage(dates)                     -> {"start", "end", "days", "n_dates"}
#   small_cutoff(d)                          -> the "small group" size (rule 13)
#   group_stats(d, "City", "stipend")        -> DataFrame [City, n_rows, n, median, mean, few_rows]
#   top_bottom(table)                        -> top 10 + bottom 10 + totals when a table is long
#   categorize(d["Title"], {"IT": ["it", "software"]})  -> whole-word keyword categories
#   tidy_text(s), merge_case_variants(s)     -> cleaning helpers
#   leakage_columns(d, "Churn")              -> columns computed from the target
#   best_threshold(y, proba), binary_metrics(...), shap_importance(...)  -> model helpers
#
#   analyst toolkit (optional: the model calls them when the question needs them)
#   rate_by(d, "Contract", "Churn", "Yes")  -> [Contract, n, n_Yes, rate_%, ci_low_%, ci_high_%, few_rows]
#   compare_two(d, "gender", "Charges")     -> n, median, mean per group, gaps, Mann-Whitney p-value
#   crosstab_share(d, row, col), pivot_totals(d, index, columns, values, agg)
#   pareto(d, "product", "revenue"), top_correlations(d)
#   over_time(d, "date", "sales", freq="M"), growth(t, col, periods), cohort_retention(d, user, date)
#   outliers_iqr(s), cap_outliers(s), bin_numeric(s, bins), check_key(d, cols), safe_div(a, b)
#   bar_chart(t, label, value)              -> bars with n on each bar, small groups grey
#   forecast(over_time(...), value, periods=3) -> a RANGE per future period (partial periods left out,
#                                              the limit of the history said), drawn as a band
#
# Tests: python test_helpers.py   (also runs inside  python eval.py --selftest)
import math
import re

import numpy as np
import pandas as pd

__all__ = ["count_by", "looks_like_list", "is_missing", "parse_check", "has_item", "to_number", "to_dates", "days_ago", "to_months",
           "months_group", "date_coverage",
           "small_cutoff", "group_stats", "top_bottom", "categorize", "tidy_text",
           "merge_case_variants", "leakage_columns", "best_threshold", "binary_metrics",
           "shap_importance",
           # analyst toolkit (optional tools)
           "check_key", "safe_div", "outliers_iqr", "cap_outliers", "bin_numeric", "rate_by", "crosstab_share", "pivot_totals",
           "compare_two", "pareto", "top_correlations", "over_time", "growth", "cohort_retention", "bar_chart",
           "line_chart", "scatter_chart", "hist_chart", "forecast"]

VERSION = "2026-12-23.1"
_SMALL = {"cutoff": None}  # this data's small-group cutoff, set by the sandbox before the model's code runs


def set_small_cutoff(n) -> None:
    """the sandbox calls this with small_cutoff(df): bar_chart / line_chart then grey every group whose n is
    below it, also in a table made by hand (no few_rows column). Not for the model's code."""
    _SMALL["cutoff"] = n


_MONEY = {"currency": None}  # the currency symbols written in this data, set by the sandbox (None = not known)
_CUR = re.compile(r"(?:NZ|HK|[CASR])\$|[₹$€£¥₺]|\b(?:USD|EUR|GBP|INR|EGP|SAR|CAD|AUD|JPY|CNY|RMB|CHF|NZD|HKD|SGD|"
                  r"MXN|BRL|ZAR|AED|TRY|KWD|QAR|PKR)\b|\bRs\.?(?=\s*\d)|ج\.م|ر\.س|د\.إ")
_CUR_NAME = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹", "JPY": "¥", "CNY": "CN¥", "RMB": "CN¥", "TRY": "₺",
             "CAD": "C$", "AUD": "A$", "NZD": "NZ$", "HKD": "HK$", "SGD": "S$", "BRL": "R$", "Rs": "₹", "Rs.": "₹",
             "ج.م": "EGP", "ر.س": "SAR", "د.إ": "AED"}


def data_currency(d: pd.DataFrame, rows: int = 2000) -> set:
    """the currency symbols the data itself writes (in text values or column names): a chart or an answer
    may only use these. Not for the model's code."""
    found = set()
    for c in d.columns:
        found |= set(_CUR.findall(str(c)))
        s = d[c]
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            found |= set(s.dropna().astype(str).head(rows).str.extract(f"({_CUR.pattern})")[0].dropna())
    return {_CUR_NAME.get(x, x) for x in found}


def currency_mix(s: pd.Series, rows: int = 20000) -> dict:
    """{sign: number of values} when ONE text column writes amounts in 2+ currencies ("$1,200", "£950",
    "1200 EUR"): their sum or mean means nothing. {} when there is one currency or none. Not for the model's code."""
    if pd.api.types.is_numeric_dtype(s):
        return {}
    v = s.dropna().astype(str).head(rows)
    v = v[v.str.contains(r"\d", regex=True)]
    if len(v) < 5:
        return {}
    signs = v.str.extract(f"({_CUR.pattern})")[0].dropna().map(lambda x: _CUR_NAME.get(x, x))
    counts = signs.value_counts()
    counts = counts[counts >= max(2, 0.01 * len(v))]
    return {k: int(n) for k, n in counts.items()} if len(counts) >= 2 else {}


def set_currency(symbols) -> None:
    """the sandbox calls this with data_currency(df): a chart unit that is a currency the data does not use is
    dropped (Online Retail: the model wrote unit="£" and later "$" on data that names no currency)"""
    _MONEY["currency"] = None if symbols is None else set(symbols)


def _unit(unit: str) -> str:
    u = (unit or "").strip()
    known = _MONEY["currency"]
    if known is not None and u in ("₹", "$", "€", "£", "EGP", "SAR", "USD", "EUR", "GBP", "INR") and \
            {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹"}.get(u, u) not in known:
        return ""
    return unit or ""


def code_marker(s: pd.Series, most: float = 0.8) -> dict:
    """{prefix: count} when a column of numbers written as text has a few values with a LETTER prefix on the same
    digits ("C536379" among "536365", "536366"): a marker (often a cancellation or credit note), not a broken
    number. Such a column is a code and stays text: converting it would blank exactly the marked rows."""
    if not (s.dtype == object or pd.api.types.is_string_dtype(s)):
        return {}
    v = s.dropna().astype(str).str.strip()
    v = v[v != ""]
    if v.empty:
        return {}
    plain = v.str.fullmatch(r"\d+")
    if plain.mean() < most:
        return {}
    other = v[~plain]
    if other.empty:
        return {}
    m = other.str.extract(r"^([A-Za-z]{1,3})\d+$")[0]
    if m.notna().mean() < 0.8:
        return {}
    return {str(k): int(n) for k, n in m.dropna().value_counts().items()}


def _short(v: float) -> str:
    """1460000 -> "1.46M", 250000 -> "250K", 950 -> "950" (axis ticks)"""
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:.3g}B"
    if a >= 1e6:
        return f"{v / 1e6:.3g}M"
    if a >= 1e4:
        return f"{v / 1e3:.3g}K"
    return f"{v:,.0f}" if float(v).is_integer() else f"{v:,.2f}".rstrip("0").rstrip(".")


def readable_ticks(fig=None) -> list:
    """every numeric axis that reaches 10,000 shows 1.4M / 250K instead of 1e6 (any chart, also one the model
    drew by hand). Returns what was changed, for the log."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, ScalarFormatter
    fig = fig or (plt.gcf() if plt.get_fignums() else None)
    changed = []
    if fig is None:
        return changed
    for ax in fig.axes:
        for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            if not isinstance(axis.get_major_formatter(), ScalarFormatter):
                continue  # categories, dates, a formatter the code chose
            lo, hi = (ax.get_xlim() if name == "x" else ax.get_ylim())
            if max(abs(lo), abs(hi)) >= 1e4:
                axis.set_major_formatter(FuncFormatter(lambda v, _p: _short(v)))
                changed.append(f"{name} axis in K / M")
    return changed


def _few(t: pd.DataFrame, few_col: str, nc, value=None) -> pd.Series:
    """small groups of a table: its few_rows column, else n below this data's cutoff (n is not the value)"""
    if few_col in t.columns:
        return t[few_col].fillna(False).astype(bool)
    cut = _SMALL["cutoff"]
    if cut and nc is not None and nc != value and nc in t.columns:
        return pd.to_numeric(t[nc], errors="coerce").lt(cut).fillna(False)
    return pd.Series(False, index=t.index)  # must match data_analyst_agent.CHECKS_VERSION

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")


def _text(s: pd.Series) -> pd.Series:
    """text with Arabic-Indic digits as 0-9, spaces trimmed and collapsed; NaN stays NaN"""
    out = s.astype("string").str.translate(_DIGITS).str.replace(r"\s+", " ", regex=True).str.strip()
    return out.where(s.notna())


_COUNT_PREFIX = re.compile(r"^\s*(\d+)\s*[-–:]\s*")


def _strip_count(s: pd.Series, sep: str = ",") -> pd.Series:
    """a list written after its own item count ("4- B,S,C,L", chocolate ingredients): the "4-" is dropped, so
    the first item is "B", not "4- B". Only when 80%+ of the values start that way AND the number is the
    item count on 80%+ of them; any other column comes back unchanged."""
    if not (s.dtype == object or pd.api.types.is_string_dtype(s)):
        return s
    v = s.dropna().astype(str)
    if v.empty:
        return s
    n = v.str.extract(_COUNT_PREFIX)[0]
    if n.notna().mean() < 0.8:
        return s
    body = v.str.replace(_COUNT_PREFIX, "", regex=True)
    items = body.str.split(re.escape(sep), regex=True).apply(lambda L: len([x for x in L if x.strip()]))
    if (n.dropna().astype(int) == items[n.notna()]).mean() < 0.8:
        return s
    return s.where(s.isna(), s.astype(str).str.replace(_COUNT_PREFIX, "", regex=True))


def _items(s: pd.Series, sep: str) -> pd.Series:
    """'A, B, A' -> one row per distinct item (index kept), empty items dropped; "4- B,S" -> B, S"""
    x = _strip_count(s, sep).dropna().astype(str).str.split(re.escape(sep), regex=True)
    x = x.apply(lambda L: list(dict.fromkeys(i.strip() for i in L if i.strip())))
    return x.explode().dropna()


def code_list(s: pd.Series, sep: str = ",", most_codes: int = 40) -> dict:
    """a list column of SHORT CODES ("4- B,S,C,L", "S*", "Sa"): {"codes": {code: rows that list it}, "listed": rows
    with 1+ code, "empty": rows with no code (blank, placeholder or nothing after the count), "count_prefix": the
    values start with their item count, "example": one value}. {} for any other column. Not for the model's code."""
    if not (s.dtype == object or pd.api.types.is_string_dtype(s)) or not looks_like_list(s, sep):
        return {}
    body = _strip_count(s, sep)
    prefix = body is not s
    items = _items(body[~is_missing(body)], sep)
    if items.empty:
        return {}
    short = items.str.replace(r"[*+^°']", "", regex=True).str.len().le(3)
    codes = items.value_counts()
    if short.mean() < 0.9 or len(codes) > most_codes:
        return {}
    listed = int(items.index.nunique())
    return {"codes": {str(k): int(v) for k, v in codes.items()}, "listed": listed, "empty": int(len(s) - listed),
            "count_prefix": bool(prefix), "example": str(s.dropna().astype(str).iloc[0])}


# ------------------------------------------------------------------ counting
LIST_SHARE = 0.05  # a text column where 5%+ of values hold "a, b" is treated as a list column


def looks_like_list(s: pd.Series, sep: str = ",", share: float = LIST_SHARE) -> float:
    """share of text values that hold `sep` between words ("Raúl Campos, Jan Suter"), or 0.0 when
    it is below `share`. Numbers such as "10,000" do not count."""
    if not (s.dtype == object or pd.api.types.is_string_dtype(s)):
        return 0.0
    v = s.dropna().astype(str)
    if v.empty:
        return 0.0
    found = float(v.str.contains(re.escape(sep) + r"\s*[^\d\s]", regex=True).mean())
    return round(found, 4) if found >= share else 0.0


def _check_list(d: pd.DataFrame, cols: list, sep, fn: str) -> None:
    """count_by / group_stats without sep on a list column would count "A, B" as one group (nf10)"""
    if sep is not None:
        return
    for c in cols:
        found = looks_like_list(d[c])
        if found:
            raise ValueError(
                f"{fn}: column '{c}' looks like a list ({100 * found:.1f}% of its values hold ', ', "
                f"e.g. {d[c].dropna().astype(str)[d[c].dropna().astype(str).str.contains(',')].iloc[0]!r}). "
                f"Pass sep=',' to count each item, or sep=False to keep each whole value as one group.")
def count_by(d: pd.DataFrame, col, sep: str = None, top: int = None, dropna: bool = True) -> pd.DataFrame:
    """rows per value, ALWAYS with the columns [col, "n", "share_%"] (never "index"/"count"),
    sorted by n (largest first). share_% is out of ALL rows of d.
    col  : a column name, or a list of names (counts each combination)
    sep  : the column holds lists ("United States, India"): split on sep, strip, and count each
           item once per row. Left out on a column where 5%+ of values look like "A, B", count_by
           raises ValueError (so "Raúl Campos, Jan Suter" is never one director); sep=False keeps
           whole values on purpose
    top  : keep only the first `top` rows
    Text values are trimmed first, so "Mumbai " and "Mumbai" are one group."""
    cols = [col] if isinstance(col, str) else list(col)
    _check_list(d, cols, sep, "count_by")
    if sep:
        if len(cols) != 1:
            raise ValueError("count_by: sep works with one column only")
        vals = _items(d[cols[0]], sep).to_frame(cols[0])
    else:
        vals = d[cols].copy()
        for c in cols:
            if vals[c].dtype == object or pd.api.types.is_string_dtype(vals[c]):
                vals[c] = vals[c].where(vals[c].isna(), vals[c].astype(str).str.strip())
    out = vals.groupby(cols, dropna=dropna, sort=False).size().reset_index(name="n")
    out = out.sort_values(["n"] + cols, ascending=[False] + [True] * len(cols), kind="stable")
    out["share_%"] = (100 * out["n"] / max(len(d), 1)).round(2)
    out = out.reset_index(drop=True)
    return out.head(top) if top else out


def _norm_item(x, case: bool = False) -> str:
    """one list item compared the way a person reads it: no outer spaces, single inner spaces, any case, and no
    brackets or quotes around it, so nested lists work ("[Rice, Cheese, Guacamole]]" -> "guacamole", Chipotle cp05)"""
    t = re.sub(r"\s+", " ", str(x)).strip().strip("[]'\"` ").strip()
    return t if case else t.lower()


def has_item(s: pd.Series, item: str, sep: str = ",", case: bool = False) -> pd.Series:
    """True where the list in s ("A, B, C") contains item. Safe for names with ( ) + .
    such as "C++" or "English Proficiency (Spoken)", where a \\b regex matches nothing.
    Capital letters and extra spaces are ignored ("Work From Home" finds "Work from home"); case=True
    compares them exactly. Matching nothing gives a ZeroMatch warning with the closest real items, which
    the agent's checks send back to the code (demo run 11, Q3: 0% work from home, really about 31%)."""
    want = _norm_item(item, case)
    lists = _strip_count(s, sep).fillna("").astype(str).str.split(re.escape(sep), regex=True)
    out = lists.apply(lambda L: want in {_norm_item(x, case) for x in L})
    if want and not out.any():
        _zero_match(item, [x for L in lists for x in L])
    return out


def _zero_match(item, values) -> None:
    """warns that a filter value matched no row, naming the closest values that are really in the data"""
    import difflib
    import warnings
    real = pd.Series([_norm_item(x, True) for x in values if str(x).strip()]).value_counts()
    low = {}
    for v in real.index:
        low.setdefault(v.lower(), v)
    near = difflib.get_close_matches(_norm_item(item), list(low), n=3, cutoff=0.6)
    near += [k for k in low if _norm_item(item) in k and k not in near][:3 - len(near)]
    warnings.warn(f"ZeroMatch: {item!r} matched no row." + (
        " Closest values in the data: " + ", ".join(repr(low[k]) for k in near) if near else ""))


_TEXT_FILTERS = ("contains", "startswith", "endswith", "match", "fullmatch")


def _zero_text(method: str, pat: str, s: pd.Series, case: bool) -> None:
    """a plain text filter (.str.contains...) matched no row: say why, the way has_item does (Chipotle cp05:
    .str.lower().str.contains('Guacamole') -> 0% guacamole, really about 39%)"""
    import difflib
    import warnings
    v = s.dropna().astype(str)
    why = ""
    if case and v.str.lower().str.contains(re.escape(pat.lower()), regex=True).any():
        lower = bool(len(v)) and (v == v.str.lower()).all()
        why = (" The text is all lowercase here (after .str.lower()), but the pattern has capitals: write it in "
               "lowercase or use case=False." if lower else " It matches when case is ignored: use case=False.")
    items = pd.Series([_norm_item(x, True) for x in v.head(5000).str.split(r"[,;|]").explode().dropna() if str(x).strip()])
    low = {}
    for x in items.value_counts().index:
        low.setdefault(x.lower(), x)
    near = difflib.get_close_matches(pat.lower(), list(low), n=3, cutoff=0.6)
    near += [k for k in low if pat.lower() in k and k not in near][:3 - len(near)]
    warnings.warn(f"ZeroMatch: .str.{method}({pat!r}) matched no row.{why}" +
                  (" Closest values in the data: " + ", ".join(repr(low[k]) for k in near) + "." if near else "") +
                  " If 0 is really the answer, keep it and say so.")


def watch_text_filters():
    """the sandbox calls this before the model's code runs: every .str.contains / startswith / endswith /
    match IN THE MODEL'S CODE whose pattern has 3+ letters and matches NO row warns ZeroMatch (the checks send that back once).
    Returns a function that undoes it. Not for the model's code."""
    from pandas.core.strings.accessor import StringMethods
    saved = {m: getattr(StringMethods, m) for m in _TEXT_FILTERS}

    def wrap(name, orig):
        def call(self, pat, *a, **k):
            out = orig(self, pat, *a, **k)
            import sys
            if sys._getframe(1).f_code.co_filename != "<analysis>":
                return out  # only the model's own filters; the helpers' internal checks stay silent
            try:
                s = getattr(self, "_data", None)
                if isinstance(pat, str) and len(re.findall(r"[^\W\d_]", pat)) >= 3 and isinstance(s, pd.Series) \
                        and s.notna().any() and len(out) and not out.fillna(False).astype(bool).any():
                    case = k.get("case", a[0] if a and name == "contains" else True)
                    _zero_text(name, pat, s, case is not False)
            except Exception:
                pass  # a check must never break the analysis
            return out
        call.__name__, call.__doc__ = orig.__name__, orig.__doc__
        return call

    for m, orig in saved.items():
        setattr(StringMethods, m, wrap(m, orig))

    def wrap_parse(name, orig):  # pd.to_datetime / pd.to_numeric with errors="coerce" in the model's code
        def call(arg, *a, **k):
            out = orig(arg, *a, **k)
            if k.get("errors") == "coerce" and _from_analysis():
                _lossy_warn(arg, out, f"pd.{name}")
                if name == "to_numeric":
                    _mixed_warn(arg, "pd.to_numeric")
            return out
        call.__name__, call.__doc__ = orig.__name__, orig.__doc__
        return call

    parse_saved = {m: getattr(pd, m) for m in ("to_datetime", "to_numeric")}
    for m, orig in parse_saved.items():
        setattr(pd, m, wrap_parse(m, orig))

    def undo():
        for m, orig in saved.items():
            setattr(StringMethods, m, orig)
        for m, orig in parse_saved.items():
            setattr(pd, m, orig)
    return undo


# ------------------------------------------------------------------ text -> numbers and dates
_NUM = re.compile(r"\d+(?:\.\d+)?")
_RANGE = re.compile(r"\d\s*(?:-|–|—|to|إلى|الى)\s*\d", re.IGNORECASE)


def to_number(s: pd.Series, range: str = "mid") -> pd.Series:
    """numbers written as text -> float, NaN where there is no clear number.
    - "10,000" is ten thousand (thousands separators are removed before reading digits)
    - a decimal comma is read when the COLUMN writes it so: "0,90 €" -> 0.9, "1.234,50" -> 1234.5
    - Arabic-Indic digits work: "٢٥٠" -> 250
    - currency and units are ignored: "₹ 8,000 /month" -> 8000, "3 Months" -> 3, "42%" -> 42
    - a range gives its midpoint ("10,000 - 15,000" -> 12500); range="low" or "high" for an end
    - number WORDS when there is no digit: Arabic "ليلة واحدة" -> 1, the dual "ليلتين" / "يومان" -> 2,
      "ثلاث ليال" -> 3 (one to ten), English "one" to "ten", "twice" -> 2
    - labels with no digits or number words ("Unpaid", "Not provided", "-") -> NaN, never 0
    - two numbers that are not a range ("2 weeks 3 days") -> NaN (ambiguous)
    It does NOT convert units: check the unit yourself (e.g. /week vs /month)."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").astype(float)
    out = _to_number(s, range)
    if _from_analysis():
        _lossy_warn(s, out, "to_number")
        _mixed_warn(s, "to_number")
    return out


def decimal_comma(t: pd.Series) -> bool:
    """the column writes the comma as the DECIMAL point ("0,90 €", "1.234,50", "12,5%"), decided from the whole
    column, never one value: "1,200" alone is ambiguous. True when most values with a comma have 1-2 digits after
    it (or the "1.234,50" form) and none uses the "1,234.50" form."""
    v = t.dropna().astype(str)
    v = v[v.str.contains(r"\d,\d", regex=True)]
    if v.empty or v.str.contains(r"\d,\d{3}\.\d", regex=True).any():
        return False
    euro = v.str.contains(r"\d,\d{1,2}(?!\d)|\d\.\d{3},\d", regex=True)
    return bool(euro.mean() >= 0.5)


def _to_number(s: pd.Series, range: str = "mid") -> pd.Series:
    t = _text(s).fillna("")
    if decimal_comma(t[t != ""]):  # "1.234,50 €" -> "1234.50"
        t = t.str.replace(r"(?<=\d)\.(?=\d{3}(?!\d))", "", regex=True).str.replace(r"(?<=\d),(?=\d)", ".", regex=True)
    t = t.str.replace(r"(?<=\d),(?=\d{3}(?!\d))", "", regex=True)

    def one(x: str) -> float:
        nums = [float(v) for v in _NUM.findall(x)]
        if not nums:
            return _number_word(x)
        if len(nums) == 1:
            return -nums[0] if re.match(r"^\s*[-−]\s*\d", x) else nums[0]
        if len(nums) == 2 and _RANGE.search(x):
            return {"low": min(nums), "high": max(nums)}.get(range, sum(nums) / 2)
        return np.nan
    return t.map(one).astype(float)


# Arabic number words 1-10 (masculine and feminine, with or without ال), English one-ten
_AR_WORDS = [(1, r"واحد|واحدة|وحيد|وحيدة"), (2, r"اثنان|اثنين|اثنتان|اثنتين|إثنان|إثنين|ثنتين"),
             (3, r"ثلاث|ثلاثة"), (4, r"أربع|أربعة|اربع|اربعة"), (5, r"خمس|خمسة"), (6, r"ست|ستة"),
             (7, r"سبع|سبعة"), (8, r"ثمان|ثماني|ثمانية"), (9, r"تسع|تسعة"), (10, r"عشر|عشرة")]
_EN_WORDS = {"one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10}
# the Arabic dual of a counted noun means 2 with no number word: ليلتين, يومين, أسبوعين, شهرين, سنتين...
_AR_DUAL = r"(?:ليلت|يوم|أسبوع|اسبوع|شهر|سنت|عام|ساعت|مرت|غرفت|شخص|فرد|طفل|أسبوع)(?:ين|ان)"


def _number_word(x: str) -> float:
    """one number written as a word ("ليلة واحدة", "ليلتين", "three nights"), else NaN"""
    w = r"(?<![\w\u0600-\u06FF])(?:ال)?(?:{})(?![\w\u0600-\u06FF])"
    found = [n for n, words in _AR_WORDS if re.search(w.format(words), x)]
    found += [n for word, n in _EN_WORDS.items() if re.search(r"\b" + word + r"\b", x, re.IGNORECASE)]
    if re.search(w.format(_AR_DUAL), x):
        found.append(2)
    return float(found[0]) if len(set(found)) == 1 else np.nan


# the ONE list of words that mean "no value" (is_missing, the data notes and the odd-value checks all use it).
# Words that are a real value in some columns ("pending", "other", "0") are left out on purpose.
_MISSING = {"", "-", "--", "—", "–", "?", "na", "n/a", "n.a.", "n.a", "#n/a", "nan", "none", "null", "nil", "missing",
            "unknown", "not known", "not available", "not provided", "not specified", "not applicable", "no data",
            "not rated", "unrated", "no rating", "tbd", "tba", "undisclosed",
            "غير معروف", "غير محدد", "غير متوفر", "لا يوجد", "بدون", "غير مصنف", "لا ينطبق"}


def is_missing(s: pd.Series) -> pd.Series:
    """True for real NaN AND for text placeholders that pandas does not count as missing:
    "-", "N/A", "?", "", "null", "unknown", "غير معروف"... Use it instead of .isna() on text columns."""
    t = s.astype("string").str.strip().str.lower()
    return (s.isna() | t.isin(_MISSING)).fillna(True).astype(bool)


def parse_check(raw: pd.Series, parsed: pd.Series, examples: int = 3) -> dict:
    """what a conversion kept and lost, for result["parsed_check"]: rows, converted, missing (placeholders),
    lost (had text but became NaN), min/median/max, and the most common values that were lost"""
    miss = is_missing(raw)
    lost = parsed.isna() & ~miss
    v = pd.to_numeric(parsed, errors="coerce") if not pd.api.types.is_datetime64_any_dtype(parsed) else parsed
    out = {"rows": int(len(raw)), "converted": int(parsed.notna().sum()), "missing": int(miss.sum()),
           "lost": int(lost.sum())}
    if v.notna().any():
        out.update({"min": v.min(), "median": v.median(), "max": v.max()})
        out = {k: (str(x) if isinstance(x, pd.Timestamp) else (round(float(x), 2) if isinstance(x, (float, np.floating)) else x))
               for k, x in out.items()}
    if lost.any():
        out["lost_examples"] = raw[lost].astype(str).str.strip().value_counts().head(examples).to_dict()
    return out


def _from_analysis(depth: int = 2) -> bool:
    """True when the function `depth` frames up was called by the model's own code (the sandbox compiles it
    as "<analysis>"), so a helper's internal use stays silent"""
    import sys
    try:
        return sys._getframe(depth).f_code.co_filename == "<analysis>"
    except ValueError:
        return False


def _lossy_warn(raw, parsed, how: str) -> None:
    """LossyParse when a conversion in the model's code turns more than 20% of the FILLED values (not the
    placeholders) into NaN/NaT: those rows silently fall out of every count, sum and chart"""
    import warnings
    try:
        if not isinstance(raw, pd.Series) or not isinstance(parsed, pd.Series) or len(raw) != len(parsed):
            return
        if pd.api.types.is_numeric_dtype(raw) or pd.api.types.is_datetime64_any_dtype(raw):
            return
        filled = ~is_missing(raw)
        lost = parsed.isna().to_numpy() & filled.to_numpy()
        n, k = int(filled.sum()), int(lost.sum())
        if n >= 5 and k / n > 0.2:
            ex = raw[lost].astype(str).str.strip().value_counts().head(3)
            warnings.warn(f"LossyParse: {how} on `{raw.name}` could not read {k} of {n} filled values "
                          f"({k / n:.0%}), e.g. " + ", ".join(repr(x) for x in ex.index) + ". Those rows drop out "
                          "of every count and sum. " + {"pd.to_datetime": "Use to_dates(), which reads mixed date formats.",
                                                        "pd.to_numeric": "Use to_number(), which reads '1,200' and '$5' text."
                                                        }.get(how, "Look at these values: read them if they can be read.")
                          + " Rows that really cannot be read: keep the count and say how many were left out.")
    except Exception:
        pass  # a check must never break the analysis


def _mixed_warn(raw, how: str) -> None:
    """MixedUnits when the model's code turns a column of amounts in 2+ currencies into one number column"""
    import warnings
    try:
        mix = currency_mix(raw) if isinstance(raw, pd.Series) else {}
        if mix:
            warnings.warn(f"MixedUnits: `{raw.name}` writes amounts in {len(mix)} currencies ("
                          + ", ".join(f"{k} {n}" for k, n in mix.items()) + f") and {how} drops the sign. Never add, "
                          "average or rank across currencies: filter to one currency (or group by it) and say which.")
    except Exception:
        pass


_RELATIVE = r"\bago\b|\btoday\b|\byesterday\b|just now|اليوم|أمس|امس|منذ"


def to_dates(s: pd.Series, format: str = None, dayfirst: bool = False) -> pd.Series:
    """text -> datetime. Trims spaces FIRST (" August 4, 2017" would otherwise become NaT) and reads
    Arabic-Indic digits. Values that cannot be read become NaT.
    Raises ValueError for relative times ("3 days ago", "Today"): the day the data was collected is
    unknown, so they are not dates. Use days_ago() for them."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    t = _text(s)
    filled = t.dropna()
    if len(filled) and filled.str.contains(_RELATIVE, case=False, regex=True).mean() > 0.2:
        raise ValueError("to_dates: these are relative times ('x days ago'), not dates; use days_ago()")
    if format:
        out = pd.to_datetime(t, format=format, errors="coerce")
    else:
        try:
            out = pd.to_datetime(t, format="mixed", dayfirst=dayfirst, errors="coerce")
        except (TypeError, ValueError):
            out = pd.to_datetime(t, dayfirst=dayfirst, errors="coerce")
    if _from_analysis():
        _lossy_warn(s, out, "to_dates")
    return out


_UNIT_DAYS = [(r"minute|min|hour|hr|second|دقيقة|دقائق|ساعة|ساعات", 0), (r"week|wk|أسبوع|اسبوع|أسابيع|اسابيع", 7),
              (r"month|شهر|أشهر|اشهر|شهور", 30), (r"year|yr|سنة|سنوات|عام|أعوام", 365), (r"day|يوم|أيام|ايام", 1)]


def days_ago(s: pd.Series) -> pd.Series:
    """relative times -> days before the (unknown) collection day, as float.
    "Today" / "Just now" / "اليوم" -> 0, "Yesterday" -> 1, "3 days ago" -> 3, "2 weeks ago" -> 14,
    "1 month ago" -> 30, "5 hours ago" -> 0, "30+ days ago" -> 30, "منذ 3 أيام" -> 3. Anything else -> NaN.
    Never add these to today's date: the collection day is unknown."""
    t = _text(s).fillna("").str.lower()

    def one(x: str) -> float:
        if re.search(r"today|just now|اليوم|الآن|الان", x):
            return 0.0
        if re.search(r"yesterday|أمس|امس", x):
            return 1.0
        m = _NUM.search(x)
        if not m:
            m_word = re.search(r"\b(a|an|one|few)\b|منذ", x)
            if not m_word:
                return np.nan
            n = 1.0
        else:
            n = float(m.group())
        for pattern, days in _UNIT_DAYS:
            if re.search(pattern, x):
                return n * days
        return np.nan
    return t.map(one).astype(float)


_UNIT_MONTHS = [(r"y(?:ea)?rs?|yrs?|سنة|سنوات|عام|أعوام", 12.0), (r"months?|mons?|mos?|شهر|شهور|أشهر", 1.0),
                (r"w(?:ee)?ks?|أسبوع|أسابيع", 12 / 52.0), (r"days?|يوم|أيام", 12 / 365.25)]


def to_months(s: pd.Series) -> pd.Series:
    """durations written as text -> months (float): "6 Months" -> 6, "6 Weeks" -> 1.38, "1 Year" -> 12,
    "45 days" -> 1.48, "2-3 months" -> 2.5 (midpoint). No unit or no number -> NaN (report it with
    parse_check). Use months_group() to group the result: never round weeks to 0 months."""
    def one(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return np.nan
        if isinstance(v, (int, float, np.integer, np.floating)):
            return float(v)
        t = str(v).translate(_DIGITS).lower().strip()
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", t)]
        if not nums:
            return np.nan
        n = sum(nums[:2]) / len(nums[:2]) if re.search(r"\d\s*(?:-|–|to|الى|إلى)\s*\d", t) else nums[0]
        for pattern, factor in _UNIT_MONTHS:
            if re.search(r"(?<![a-z])(?:" + pattern + r")(?![a-z])", t):
                return round(n * factor, 4)
        return np.nan
    return pd.Series([one(v) for v in s], index=s.index, dtype=float)


def months_group(m: pd.Series) -> pd.Series:
    """months (to_months) -> ordered groups for a table or a chart: under one month is "<1" (never "0"),
    whole months stay as they are ("3"), anything between is "1-2", "2-3"... Sorted in month order."""
    def label(v):
        if pd.isna(v):
            return None
        if v < 1:
            return "<1"
        if abs(v - round(v)) < 0.05:
            return str(int(round(v)))
        lo = int(math.floor(v))
        return f"{lo}-{lo + 1}"

    def key(lab):
        if lab == "<1":
            return (0.0, 0)
        if "-" in lab:
            return (float(lab.split("-")[0]) + 0.5, 1)
        return (float(lab), 0)
    labels = [label(v) for v in m]
    order = sorted({x for x in labels if x is not None}, key=key)
    return pd.Series(pd.Categorical(labels, categories=order, ordered=True), index=m.index)


def date_coverage(dates: pd.Series) -> dict:
    """how much time the data covers (rule 11, before any trend or forecast)"""
    v = pd.to_datetime(dates, errors="coerce").dropna()
    if v.empty:
        return {"start": None, "end": None, "days": 0, "n_dates": 0}
    return {"start": str(v.min().date()), "end": str(v.max().date()),
            "days": int((v.max() - v.min()).days), "n_dates": int(len(v))}


# ------------------------------------------------------------------ comparing groups
def small_cutoff(d) -> int:
    """the ONE "small group" size for this data (rule 13): max(30, 1% of rows), or 10 under 1000 rows"""
    n = len(d) if hasattr(d, "__len__") and not isinstance(d, (int, float)) else int(d)
    return 10 if n < 1000 else max(30, round(0.01 * n))


def group_stats(d: pd.DataFrame, by, col: str, sep: str = None, small: int = None,
                stats=("median", "mean")) -> pd.DataFrame:
    """one row per group with the columns [by..., n_rows, n, median, mean, few_rows]:
    n_rows   = all rows of the group (use it for "how many / most")
    n        = rows that HAVE a value in `col` (the base of the median and mean)
    few_rows = True when n is below the small-group cutoff (small_cutoff(d) unless `small` is given)
    `col` must already be numeric (use to_number first). `sep` splits a list column in `by`.
    Sorted by the first statistic, largest first; numbers rounded to 2 decimals."""
    by = [by] if isinstance(by, str) else list(by)
    _check_list(d, by, sep, "group_stats")
    if not pd.api.types.is_numeric_dtype(d[col]):
        raise TypeError(f"group_stats: '{col}' is not numeric; convert it with to_number() first")
    x = d[by + [col]].copy()
    if sep:
        if len(by) != 1:
            raise ValueError("group_stats: sep works with one `by` column only")
        items = _items(d[by[0]], sep)
        x = x.drop(columns=by).join(items.rename(by[0]), how="inner")
    else:
        for c in by:
            if x[c].dtype == object or pd.api.types.is_string_dtype(x[c]):
                x[c] = x[c].where(x[c].isna(), x[c].astype(str).str.strip())
    g = x.groupby(by)[col]
    out = g.agg(["size", "count", *stats]).rename(columns={"size": "n_rows", "count": "n"})
    cutoff = small if small is not None else small_cutoff(d)
    out["few_rows"] = out["n"] < cutoff
    out = out.sort_values(stats[0] if stats else "n", ascending=False).reset_index()
    out[list(stats)] = out[list(stats)].round(2)
    return out


def top_bottom(t: pd.DataFrame, k: int = 10, n_col: str = "n") -> dict:
    """a long table -> {"top": first k rows, "bottom": last k rows, "total_groups",
    "groups_with_1_or_2_rows_%"}; a table of at most 2k rows comes back whole under "rows".
    Sort the table the way it should be ranked BEFORE calling this."""
    total = len(t)
    few = round(100 * float((t[n_col] <= 2).mean()), 2) if n_col in t.columns and total else None
    if total <= 2 * k:
        out = {"rows": t.to_dict("records"), "total_groups": total}
    else:
        out = {"top": t.head(k).to_dict("records"), "bottom": t.tail(k).to_dict("records"),
               "total_groups": total}
    if few is not None:
        out["groups_with_1_or_2_rows_%"] = few
    return out


def categorize(s: pd.Series, keywords: dict, other: str = "Other") -> pd.Series:
    """keyword categories with WHOLE-WORD, case-insensitive matching ("it" does not match
    "digital" or "editing"). keywords = {"IT": ["it", "software"], "Marketing": ["marketing", "seo"]};
    the first category that matches wins; no match -> `other`, never a named category."""
    text = s.fillna("").astype(str)
    out = pd.Series(other, index=s.index, dtype=object)
    done = pd.Series(False, index=s.index)
    for cat, words in keywords.items():
        words = [words] if isinstance(words, str) else words
        pat = r"(?<![\w])(?:" + "|".join(re.escape(w) for w in words) + r")(?![\w])"
        hit = text.str.contains(pat, case=False, regex=True) & ~done
        out[hit] = cat
        done |= hit
    return out


# ------------------------------------------------------------------ cleaning
def tidy_text(s: pd.Series) -> pd.Series:
    """trim and collapse spaces in text values; letter case is never changed; NaN stays NaN"""
    if not (s.dtype == object or pd.api.types.is_string_dtype(s)):
        return s
    t = s.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return t.where(s.notna(), s)


def merge_case_variants(s: pd.Series) -> pd.Series:
    """values that differ only by letter case or spaces ("united states", "United States ") become
    their most common spelling AS WRITTEN in the data. Other values are not touched, so acronyms
    like "MS-Excel" or "SEO" keep their case."""
    t = tidy_text(s)
    if not (t.dtype == object or pd.api.types.is_string_dtype(t)):
        return t
    counts = t.dropna().value_counts()
    best = {}
    for value in counts.index:  # most common first
        best.setdefault(str(value).casefold(), value)
    return t.map(lambda v: best.get(str(v).casefold(), v) if pd.notna(v) else v)


# ------------------------------------------------------------------ models
def leakage_columns(d: pd.DataFrame, target: str, limit: float = 0.95) -> dict:
    """numeric columns computed from the target, to drop before a model:
    {"column": reason}. Two kinds: |correlation with the target| >= limit, and the target equal to
    the sum, difference or product of two other columns (e.g. Revenue = Cost + Profit)."""
    y = d[target]
    if not pd.api.types.is_numeric_dtype(y):
        codes = y.astype("category").cat.codes
        y = codes.where(y.notna()).astype(float)
    num = [c for c in d.select_dtypes("number").columns if c != target]
    out = {}
    for c in num:
        r = d[c].corr(y)
        if pd.notna(r) and abs(r) >= limit:
            out[c] = f"correlation {r:.2f} with {target}"
    yv = y.to_numpy(dtype=float)
    ok = ~np.isnan(yv)
    for i, a in enumerate(num):
        for b in num[i + 1:]:
            av, bv = d[a].to_numpy(dtype=float), d[b].to_numpy(dtype=float)
            m = ok & ~np.isnan(av) & ~np.isnan(bv)
            if m.sum() < 10:
                continue
            for name, val in ((f"{a} + {b}", av + bv), (f"{a} - {b}", av - bv), (f"{b} - {a}", bv - av),
                              (f"{a} x {b}", av * bv)):
                if np.allclose(val[m], yv[m], rtol=1e-6, atol=1e-6):
                    for c in (a, b):
                        out.setdefault(c, f"{target} = {name}")
    return out


def best_threshold(y_true, proba) -> float:
    """the probability cut-off that maximizes F1 (use it on a VALIDATION split, not the test set)"""
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return round(float(t[int(np.argmax(f1))]), 4) if len(t) else 0.5


def binary_metrics(y_test, proba, threshold: float, y_train=None) -> dict:
    """every key the model `result` must have (rule 6), as plain numbers, percentages rounded:
    class_balance_%, threshold, accuracy_%, roc_auc, precision_%, recall_%, f1_%, recall_per_class_%"""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    y_test = np.asarray(y_test)
    pred = (np.asarray(proba) >= threshold).astype(int)
    base = np.asarray(y_train) if y_train is not None else y_test
    pct = lambda v: round(100 * float(v), 2)
    return {
        "class_balance_%": {str(k): pct(v) for k, v in pd.Series(base).value_counts(normalize=True).sort_index().items()},
        "threshold": round(float(threshold), 4),
        "accuracy_%": pct(accuracy_score(y_test, pred)),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "precision_%": pct(precision_score(y_test, pred, zero_division=0)),
        "recall_%": pct(recall_score(y_test, pred, zero_division=0)),
        "f1_%": pct(f1_score(y_test, pred, zero_division=0)),
        "recall_per_class_%": {str(k): pct(recall_score(y_test == k, pred == k, zero_division=0))
                               for k in sorted(set(y_test.tolist()))},
    }


def shap_importance(model, X: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """SHAP feature ranking for a tree model (rule 5): [feature, mean_abs_shap, direction].
    direction = correlation between the feature's values and its SHAP values: positive means a
    higher value pushes toward the positive class (or a higher prediction). Use the TEST set."""
    import shap
    values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(values, list):          # older shap: one array per class
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:                  # (rows, features, classes)
        values = values[:, :, -1]
    rows = []
    for i, f in enumerate(X.columns):
        x = pd.to_numeric(X[f], errors="coerce")
        r = pd.Series(values[:, i]).corr(pd.Series(x.to_numpy()))
        rows.append({"feature": f, "mean_abs_shap": round(float(np.abs(values[:, i]).mean()), 4),
                     "direction": round(float(r), 2) if pd.notna(r) else None})
    out = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return out.head(top) if top else out


# ------------------------------------------------------------------ analyst toolkit (optional tools)
# Everyday analyst functions the model MAY call when the question needs them (moved here from
# analyst_toolkit.py). The fixed data check that always runs lives in data_analyst_agent.py.
def _is_text(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def _r(x, nd=2):
    """plain rounded float, or None for NaN (JSON and reports both like it)"""
    if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x):
        return None
    return round(float(x), nd)


def safe_div(a, b):
    """a / b that gives NaN where b is 0 or missing (never inf). Works on numbers and Series."""
    if isinstance(a, pd.Series) or isinstance(b, pd.Series):
        b = pd.Series(b) if not isinstance(b, pd.Series) else b
        return (a / b.where(b != 0)).astype(float)
    if b is None or pd.isna(b) or b == 0:
        return np.nan
    return a / b


def check_key(d: pd.DataFrame, cols) -> dict:
    """is `cols` a unique id for each row? {"unique", "missing", "repeated_keys", "examples"}.
    Run it on the join key BEFORE a merge: a repeated key multiplies rows."""
    cols = [cols] if isinstance(cols, str) else list(cols)
    k = d[cols]
    missing = int(k.isna().any(axis=1).sum())
    counts = k.dropna().value_counts()
    rep = counts[counts > 1]
    out = {"unique": missing == 0 and rep.empty, "missing": missing, "repeated_keys": int(len(rep))}
    if len(rep):
        out["examples"] = {(" | ".join(map(str, i)) if isinstance(i, tuple) else str(i)): int(v)
                           for i, v in rep.head(3).items()}
    return out


def outliers_iqr(s: pd.Series, k: float = 1.5) -> dict:
    """Tukey's rule: below Q1 - k*IQR or above Q3 + k*IQR.
    {"n", "q1", "q3", "low", "high", "n_below", "n_above", "outlier_%"}. Outliers are a question for
    the data owner, not something to delete silently: report them, then decide."""
    v = pd.to_numeric(s, errors="coerce").dropna()
    if v.empty:
        return {"n": 0}
    q1, q3 = v.quantile(0.25), v.quantile(0.75)
    lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    nb, na = int((v < lo).sum()), int((v > hi).sum())
    return {"n": int(len(v)), "q1": _r(q1), "q3": _r(q3), "low": _r(lo), "high": _r(hi),
            "n_below": nb, "n_above": na, "outlier_%": _r(100 * (nb + na) / len(v))}


def cap_outliers(s: pd.Series, k: float = 1.5) -> pd.Series:
    """values clipped to the IQR bounds (winsorizing). Rows are kept; NaN stays NaN."""
    b = outliers_iqr(s, k)
    if not b.get("n"):
        return s
    return pd.to_numeric(s, errors="coerce").clip(b["low"], b["high"])


def bin_numeric(s: pd.Series, bins=4, labels=None) -> pd.Series:
    """numbers -> ordered bands. bins=int splits into equal-COUNT groups (quantiles), so every band
    has enough rows to compare; bins=[0, 12, 24, 72] uses those edges. Labels default to the range,
    e.g. "1–9", "10–29". Tied values never split across bands (repeated edges are dropped)."""
    v = pd.to_numeric(s, errors="coerce")
    if isinstance(bins, int):
        cut, edges = pd.qcut(v, q=bins, retbins=True, duplicates="drop")
    else:
        cut, edges = pd.cut(v, bins=bins, retbins=True, include_lowest=True)
    if labels is None:
        fmt = lambda x: f"{x:g}" if abs(x) < 1e6 else f"{x:.3g}"
        labels = [f"{fmt(a)}–{fmt(b)}" for a, b in zip(edges[:-1], edges[1:])]
    return cut.cat.rename_categories(labels[:len(cut.cat.categories)])


def _wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def rate_by(d: pd.DataFrame, by, flag: str, positive=True, small: int = None) -> pd.DataFrame:
    """the share of rows where `flag` == positive, per group: churn rate, conversion rate, default
    rate... Columns: [by..., n, n_<positive>, rate_%, ci_low_%, ci_high_%, few_rows], highest rate first.
    n counts rows where the flag is known (missing flags are left out of the base).
    ci_low/high = 95% Wilson interval: if two groups' intervals overlap, do not call one "higher".
    few_rows uses the same small-group cutoff as group_stats (small_cutoff(d))."""
    by = [by] if isinstance(by, str) else list(by)
    x = d[by + [flag]].dropna(subset=[flag]).copy()
    for c in by:
        if _is_text(x[c]):
            x[c] = x[c].where(x[c].isna(), x[c].astype(str).str.strip())
    f = x[flag].astype(str).str.strip() if _is_text(x[flag]) else x[flag]
    pos = positive.strip() if isinstance(positive, str) else positive
    x["_hit"] = (f == pos).astype(int)
    g = x.groupby(by)["_hit"].agg(["size", "sum"]).rename(columns={"size": "n", "sum": f"n_{positive}"})
    k = g[f"n_{positive}"]
    g["rate_%"] = (100 * k / g["n"]).round(2)
    ci = [_wilson(int(a), int(b)) for a, b in zip(k, g["n"])]
    g["ci_low_%"] = [round(100 * c[0], 2) for c in ci]
    g["ci_high_%"] = [round(100 * c[1], 2) for c in ci]
    g["few_rows"] = g["n"] < (small if small is not None else small_cutoff(d))
    return g.sort_values("rate_%", ascending=False).reset_index()


def crosstab_share(d: pd.DataFrame, row: str, col: str, normalize: str = "index") -> pd.DataFrame:
    """a crosstab in % with the counts beside it. normalize="index": each ROW sums to 100 (e.g. the
    churn split inside each contract type); "columns": each column sums to 100; "all": the table does.
    The last column, n, is the row count, so a 100% from 3 rows is visible."""
    t = pd.crosstab(d[row], d[col])
    if normalize == "index":
        p = t.div(t.sum(axis=1), axis=0)
    elif normalize == "columns":
        p = t.div(t.sum(axis=0), axis=1)
    else:
        p = t / t.values.sum()
    p = (100 * p).round(2)
    p.columns = [f"{c}_%" for c in p.columns]
    p["n"] = t.sum(axis=1)
    return p.reset_index()


def pivot_totals(d: pd.DataFrame, index, columns, values: str, agg: str = "sum") -> pd.DataFrame:
    """pivot table with a "Total" row and column computed from the RAW rows (so a Total of a mean is
    the real overall mean, not the mean of the means). agg: "sum", "mean", "median", "count"."""
    return d.pivot_table(index=index, columns=columns, values=values, aggfunc=agg, margins=True,
                         margins_name="Total", observed=True).round(2)


def compare_two(d: pd.DataFrame, by: str, col: str, a=None, b=None) -> dict:
    """is `col` different between two groups of `by`? (a, b default to the two groups when there are
    exactly two.) Returns n, median and mean per group, the gaps, and a Mann-Whitney U p-value
    (no normal-distribution assumption). p < 0.05 = unlikely to be chance; it says nothing about
    WHY. Needs scipy for the p-value; without it p_value is None."""
    x = d[[by, col]].dropna()
    groups = list(x[by].unique()) if a is None else [a, b]
    if len(groups) != 2:
        raise ValueError(f"compare_two: '{by}' has {len(groups)} groups; pass a= and b=")
    va = pd.to_numeric(x.loc[x[by] == groups[0], col], errors="coerce").dropna()
    vb = pd.to_numeric(x.loc[x[by] == groups[1], col], errors="coerce").dropna()
    p = None
    try:
        from scipy.stats import mannwhitneyu
        if len(va) and len(vb):
            p = _r(mannwhitneyu(va, vb, alternative="two-sided").pvalue, 4)
    except ImportError:
        pass
    return {"groups": [str(groups[0]), str(groups[1])], "n": [int(len(va)), int(len(vb))],
            "median": [_r(va.median()), _r(vb.median())], "mean": [_r(va.mean()), _r(vb.mean())],
            "median_gap": _r(va.median() - vb.median()), "mean_gap": _r(va.mean() - vb.mean()),
            "mean_gap_%": _r(100 * safe_div(va.mean() - vb.mean(), vb.mean())), "p_value": p,
            "significant": None if p is None else bool(p < 0.05)}


def pareto(d: pd.DataFrame, col: str, value: str = None, cut: float = 80.0) -> pd.DataFrame:
    """the 80/20 table: [col, total, share_%, cum_share_%, in_top]. With value, totals are the sum of
    `value` per item (revenue per product); without it, row counts. in_top marks the items that
    together reach `cut`% (the item that crosses the line is included)."""
    t = (d.groupby(col)[value].sum() if value else d.groupby(col).size()).sort_values(ascending=False)
    out = t.rename("total").reset_index()
    out["share_%"] = (100 * out["total"] / out["total"].sum()).round(2)
    cum = 100 * out["total"].cumsum() / out["total"].sum()
    out["cum_share_%"] = cum.round(2)
    out["in_top"] = cum.shift(fill_value=0) < cut
    return out


def top_correlations(d: pd.DataFrame, top: int = 10, method: str = "spearman", min_n: int = 10) -> pd.DataFrame:
    """strongest numeric pairs: [a, b, r, n, direction]. Spearman by default (robust to outliers and
    curves). n = rows where both are present. Correlation is not cause; check for leakage too."""
    num = d.select_dtypes("number").loc[:, lambda x: x.nunique() > 1]
    cols = list(num.columns)
    rows = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            m = num[[a, b]].dropna()
            if len(m) < min_n:
                continue
            r = m[a].corr(m[b], method=method)
            if pd.notna(r):
                rows.append({"a": a, "b": b, "r": round(float(r), 3), "n": int(len(m)),
                             "direction": "same" if r > 0 else "opposite"})
    out = pd.DataFrame(rows, columns=["a", "b", "r", "n", "direction"])
    out = out.reindex(out["r"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return out.head(top) if top else out


def growth(t: pd.DataFrame, col: str, periods: int = 1, order: str = None) -> pd.DataFrame:
    """adds change and change_% to a table already in time order (or sorted by `order`).
    periods=1: period over period; periods=12 on monthly data (or 4 on quarterly): year over year.
    change_% is NaN when the base is 0 or missing, never inf."""
    out = t.sort_values(order).reset_index(drop=True) if order else t.reset_index(drop=True).copy()
    base = out[col].shift(periods)
    out["change"] = (out[col] - base).round(2)
    out["change_%"] = (100 * safe_div(out[col] - base, base.abs())).round(2)
    return out


def over_time(d: pd.DataFrame, date_col: str, value: str = None, freq: str = "M", agg: str = "sum",
              yoy: bool = False) -> pd.DataFrame:
    """one row per period: [period, n, <value or "rows">, change, change_%, partial].
    freq: "D", "W", "M", "Q", "Y". Empty periods are kept as 0 rows (a gap is information).
    partial=True on the first / last period when the data starts or stops inside it: do not read a
    drop in the last month as a real fall. yoy=True compares with the same period last year."""
    dates = to_dates(d[date_col]) if not pd.api.types.is_datetime64_any_dtype(d[date_col]) else d[date_col]
    x = pd.DataFrame({"_d": dates}).assign(_v=(pd.to_numeric(d[value], errors="coerce") if value else 1)).dropna(subset=["_d"])
    if x.empty:
        return pd.DataFrame(columns=["period", "n", value or "rows", "change", "change_%", "partial"])
    per = x["_d"].dt.to_period(freq)
    g = x.groupby(per)["_v"]
    out = pd.DataFrame({"n": g.size(), (value or "rows"): (g.agg(agg) if value else g.size())})
    full = pd.period_range(per.min(), per.max(), freq=per.dt.freq)
    out = out.reindex(full, fill_value=0)
    out.index.name = "period"
    out = out.reset_index()
    first, last = x["_d"].min(), x["_d"].max()
    out["partial"] = False
    out.loc[0, "partial"] = first.normalize() > out.loc[0, "period"].start_time.normalize()
    out.loc[len(out) - 1, "partial"] = (out.loc[len(out) - 1, "partial"] or
                                        last.normalize() < out.loc[len(out) - 1, "period"].end_time.normalize())
    steps = {"M": 12, "Q": 4, "W": 52, "D": 365, "Y": 1}.get(str(freq).upper()[0], 1) if yoy else 1
    out = growth(out, value or "rows", periods=steps)
    out["period"] = out["period"].astype(str)
    return out[["period", "n", value or "rows", "change", "change_%", "partial"]]


def cohort_retention(d: pd.DataFrame, user: str, date_col: str, freq: str = "M", max_periods: int = 12) -> pd.DataFrame:
    """classic cohort table: one row per first-activity period (the cohort), [cohort, size, 0, 1, 2 ...]
    where column k = % of the cohort active k periods after their first one (column 0 is always 100).
    Late cohorts have fewer columns filled: those are not zeros, they are not observed yet (NaN)."""
    dates = to_dates(d[date_col]) if not pd.api.types.is_datetime64_any_dtype(d[date_col]) else d[date_col]
    x = pd.DataFrame({"u": d[user], "p": dates.dt.to_period(freq)}).dropna().drop_duplicates()
    x["cohort"] = x.groupby("u")["p"].transform("min")
    x["k"] = (x["p"] - x["cohort"]).apply(lambda o: o.n)
    x = x[x["k"] <= max_periods]
    counts = x.groupby(["cohort", "k"])["u"].nunique().unstack("k")
    size = counts[0]
    pct = (100 * counts.div(size, axis=0)).round(1)
    last = x["p"].max()
    for coh in pct.index:  # periods after the end of the data are unobserved, not 0
        seen = (last - coh).n
        pct.loc[coh, [k for k in pct.columns if k > seen]] = np.nan
        pct.loc[coh, [k for k in pct.columns if k <= seen]] = pct.loc[coh, [k for k in pct.columns if k <= seen]].fillna(0)
    pct.insert(0, "size", size.astype(int))
    pct.index = pct.index.astype(str)
    pct.index.name = "cohort"
    pct.columns = ["size"] + [int(c) for c in pct.columns[1:]]
    return pct.reset_index()


def _find_n(t: pd.DataFrame, n_col: str):
    """the column that holds the rows behind each bar: n_col, else n, n_with_*, *_n, n_rows, count"""
    for c in [n_col, "n"] + [c for c in t.columns if str(c).startswith("n_with")] + \
             [c for c in t.columns if str(c).endswith("_n")] + ["n_rows", "count", "internships"]:
        if c in t.columns and pd.api.types.is_numeric_dtype(t[c]):
            return c
    return None


def _tick(v) -> str:
    """6.0 -> "6", 1.39 -> "1.39", text stays text"""
    if isinstance(v, (int, float, np.integer, np.floating)) and pd.notna(v):
        return f"{int(v)}" if float(v).is_integer() else f"{v:.2f}".rstrip("0").rstrip(".")
    return str(v)


_DURATION_COL = re.compile(r"month|شهر|أشهر|اشهر|شهور", re.IGNORECASE)  # a column of months (to_months)


def duration_label(v, words: bool = False) -> str:
    """months from to_months in words a person uses: 6 -> "6", 0.2308 -> "1 week", 1.3846 -> "6 weeks",
    1.48 -> "45 days" (a part of a month is never "0.23"); other numbers as _tick"""
    if not isinstance(v, (int, float, np.integer, np.floating)) or pd.isna(v) or float(v * 2).is_integer():
        if words and isinstance(v, (int, float, np.integer, np.floating)) and pd.notna(v):
            return f"{_tick(v)} month" + ("" if float(v) == 1 else "s")
        return _tick(v)  # whole and half months (a "2-3 months" midpoint) stay numbers
    for per_month, one, many in ((52 / 12, "week", "weeks"), (30.4375, "day", "days"), (30, "day", "days")):
        n = float(v) * per_month
        if abs(n - round(n)) < 0.03 and round(n) >= 1:
            return f"{round(n)} {one if round(n) == 1 else many}"
    return _tick(v)


def is_duration_col(name) -> bool:
    """a column of months (duration_months, Duration, months...): its fractions read as weeks or days"""
    return bool(_DURATION_COL.search(str(name)))


def fix_chart_order(fig=None) -> list:
    """after the code ran, before the chart is saved: a horizontal bar chart whose bars are in value order
    keeps the largest bar on TOP (demo run 11, Q2: the code called invert_yaxis() after bar_chart, which had
    already put the largest on top, so the chart came out upside down). bar_chart's own order (numbers in
    number order) is restored when the code flipped it. Returns what was changed, for the log."""
    import matplotlib.pyplot as plt
    from matplotlib.container import BarContainer
    fig = fig or (plt.gcf() if plt.get_fignums() else None)
    changed = []
    if fig is None:
        return changed
    changed += readable_ticks(fig)
    for ax in fig.axes:
        bars = [b for c in ax.containers if isinstance(c, BarContainer) and getattr(c, "orientation", None) == "horizontal"
                for b in c]
        if len(bars) < 3:
            continue
        if getattr(ax, "_bar_chart", None):  # drawn by bar_chart: its order is the right one
            if ax.yaxis_inverted():
                ax.invert_yaxis()
                changed.append("restored bar_chart's order (the code had flipped it)")
            continue
        bars = sorted(bars, key=lambda b: b.get_y())  # bottom to top in data order
        w = [b.get_width() for b in bars]
        top_first = w[::-1] if not ax.yaxis_inverted() else w  # as a person reads it, top to bottom
        if all(a <= b for a, b in zip(top_first, top_first[1:])) and top_first[0] < top_first[-1]:
            ax.invert_yaxis()
            changed.append("put the largest bar on top")
    return changed


def bar_chart(t: pd.DataFrame, label: str, value: str, n_col: str = "n", few_col: str = "few_rows",
              title: str = None, path: str = None, ci: tuple = None, unit: str = "", top: int = 15,
              sort: bool = None, value_label: str = None, label_title: str = None):
    """horizontal bar chart that answers honestly (use it for EVERY bar chart of groups):
    - every bar carries its value AND its n ("27.4%  (n=1,655)"); n comes from n_col, or is found
      (n, n_with_..., ..._n, n_rows) when the table renamed it
    - groups flagged few_rows are drawn grey and say "small group" in the legend
    - ci=("ci_low_%", "ci_high_%") draws error bars (use with rate_by)
    - order: numeric labels (months, age) in number order; other labels largest at the top.
      sort=True forces value order, sort=False keeps the table order. At most `top` bars.
    - unit: "%" goes after the number, a currency ("₹", "$") before it
    - axis titles are set HERE (value_label for the value axis, label_title for the group axis), so do
      not call plt.xlabel / plt.ylabel afterwards: on a horizontal chart they land on the wrong axis
    Saves to `path` (PNG, 150 dpi) when given; returns the matplotlib Figure."""
    import matplotlib
    if path:
        matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    unit = _unit(unit)
    numeric_labels = pd.api.types.is_numeric_dtype(t[label])
    ordered = isinstance(t[label].dtype, pd.CategoricalDtype) and t[label].dtype.ordered  # months_group
    if sort is None:
        sort = not (numeric_labels or ordered)
    if sort:
        x = t.sort_values(value, ascending=False)
    elif numeric_labels or ordered:
        x = t.sort_values(label, ascending=False)
    else:
        x = t
    x = x.head(top).iloc[::-1]
    few = _few(x, few_col, _find_n(x, n_col), value)
    colors = np.where(few, "#B8B8B8", "#2F6DB5")
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(x) + 1.4))
    tick = duration_label if numeric_labels and is_duration_col(label) else _tick
    labels = [tick(v) for v in x[label]]
    ax.barh(labels, x[value], color=colors)
    ax._bar_chart = True  # fix_chart_order keeps this order even if the code flips the axis afterwards
    if ci:
        lo, hi = x[ci[0]].to_numpy(float), x[ci[1]].to_numpy(float)
        v = x[value].to_numpy(float)
        ax.errorbar(v, labels, xerr=[v - lo, hi - v], fmt="none", ecolor="#444", capsize=3, lw=1)
    vmax = float(np.nanmax(x[ci[1]] if ci else x[value])) if len(x) else 1
    nc = _find_n(x, n_col)
    if nc == value:  # the bars ARE the counts: "1,826 (n=1,826)" says the same thing twice
        nc = None
    for i, (v, n) in enumerate(zip(x[value], x[nc] if nc else [None] * len(x))):
        num = f"{v:,.0f}" if float(v).is_integer() or abs(v) >= 1000 else f"{v:,.1f}"
        word = unit.strip() and unit.strip()[0].isalpha() and unit.strip() not in ("EGP", "SAR")
        txt = (f"{unit}{num}" if unit in ("₹", "$", "€", "£", "EGP ", "SAR ") else
               f"{num} {unit.strip()}" if word else f"{num}{unit}") \
            + (f"  (n={int(n):,})" if n is not None and pd.notna(n) else "")
        ax.text((float(np.nanmax([v, 0])) if not ci else float(x[ci[1]].iloc[i])) + vmax * 0.01, i, txt,
                va="center", fontsize=9)
    ax.set_xlim(0, vmax * 1.3 if vmax > 0 else 1)
    default = _readable(value)
    ax.set_xlabel(value_label or (f"{default} ({unit.strip()})" if unit.strip() and unit.strip() != "%" else default))
    ax.set_ylabel(label_title or _readable(label))
    ax.spines[["top", "right"]].set_visible(False)
    if few.any():
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color="#B8B8B8", label="small group (read with care)")],
                  loc="lower right", frameon=False, fontsize=8)
    if title:
        ax.set_title(title, loc="left", fontsize=12)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


# ------------------------------------------------------------------ more charts, with bar_chart's rules
# Same rules for every chart: the n behind each point is on the chart (only when it is not the plotted
# value itself), small groups / partial periods are grey, axis titles are plain words (median_stipend ->
# "median stipend"), set through the arguments (never plt.xlabel afterwards), and `result` holds what
# was plotted: the table passed in (line_chart) or the summary the function returns (scatter / hist).
def _readable(name) -> str:
    """an axis title in plain words: n / count -> "number of rows", snake_case -> words"""
    name = str(name)
    if name in ("n", "count", "n_rows", "size"):
        return "number of rows"
    return name.replace("_", " ").strip() if "_" in name else name


def _plt(path):
    import matplotlib
    if path:
        matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    return plt


def line_chart(t: pd.DataFrame, x: str, y, n_col: str = "n", few_col: str = "few_rows", title: str = None,
               unit: str = "", value_label: str = None, x_title: str = None, path: str = None):
    """a trend: one line per y column (y = a name or a list of at most 4), points in x order. Use it on an
    AGGREGATED table (over_time, groupby), one row per period or group, never on raw rows.
    - each point says its n when the table has one and it is not the plotted value ("(n=312)", up to 15 points)
    - rows flagged few_rows or partial (first / last period of over_time) are drawn as grey hollow points
    Returns the matplotlib Figure; put the same table in `result`."""
    plt = _plt(path)
    unit = _unit(unit)
    ys = [y] if isinstance(y, str) else list(y)[:4]
    d = t.sort_values(x) if (pd.api.types.is_numeric_dtype(t[x]) or pd.api.types.is_datetime64_any_dtype(t[x])) else t
    xs = [_tick(v) if not pd.api.types.is_datetime64_any_dtype(d[x]) else v for v in d[x]]
    flag = _few(d, few_col, _find_n(d, n_col), ys[0] if len(ys) == 1 else None)
    if "partial" in d.columns:
        flag = flag | d["partial"].fillna(False).astype(bool)
    fig, ax = plt.subplots(figsize=(10, 5))
    for col in ys:
        ax.plot(xs, d[col], marker="o", lw=2, label=_readable(col))
        if flag.any():
            pos = [i for i, f in enumerate(flag) if f]
            ax.plot([xs[i] for i in pos], d[col].iloc[pos], "o", mfc="white", mec="#999", ms=8, zorder=3,
                    label="small group / partial period (read with care)" if col == ys[0] else None)
    nc = _find_n(d, n_col)
    if nc is not None and nc not in ys and len(d) <= 15:
        for xv, yv, n in zip(xs, d[ys[0]], d[nc]):
            if pd.notna(yv) and pd.notna(n):
                ax.annotate(f"n={int(n):,}", (xv, yv), textcoords="offset points", xytext=(0, 7), ha="center",
                            fontsize=8, color="#555")
    unit_txt = f" ({unit.strip()})" if unit.strip() and unit.strip() != "%" else (" (%)" if unit.strip() == "%" else "")
    ax.set_ylabel(value_label or (_readable(ys[0]) + unit_txt if len(ys) == 1 else unit_txt.strip(" ()") or "value"))
    ax.set_xlabel(x_title or _readable(x))
    if len(ys) > 1 or flag.any():
        ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    if len(xs) > 8:
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    if title:
        ax.set_title(title, loc="left", fontsize=12)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def scatter_chart(d: pd.DataFrame, x: str, y: str, title: str = None, x_title: str = None, y_title: str = None,
                  max_points: int = 5000, path: str = None) -> dict:
    """the relationship between two numeric columns. Only rows with BOTH values count; the title states
    n and the Spearman r (no strength words). Draws at most max_points (a fixed random sample, said on the
    chart), but n and r use every row. Returns {"n", "spearman_r", "drawn"}: put it in `result`."""
    plt = _plt(path)
    both = d[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    n = int(len(both))
    r = round(float(both[x].corr(both[y], method="spearman")), 2) if n >= 3 else None
    drawn = both.sample(max_points, random_state=42) if n > max_points else both
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(drawn[x], drawn[y], s=12, alpha=0.4 if len(drawn) > 500 else 0.8, color="#2F6DB5", lw=0)
    ax.set_xlabel(x_title or _readable(x))
    ax.set_ylabel(y_title or _readable(y))
    note = f"n = {n:,} rows with both values" + (f", Spearman r = {r}" if r is not None else "") + \
        (f" ({len(drawn):,} drawn)" if len(drawn) < n else "")
    ax.set_title((title + "\n" if title else "") + note, loc="left", fontsize=11 if title else 10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return {"n": n, "spearman_r": r, "drawn": int(len(drawn))}


def hist_chart(s: pd.Series, bins: int = 20, title: str = None, value_label: str = None, unit: str = "",
               path: str = None) -> dict:
    """the distribution of one numeric column: empty values left out (and counted), the median drawn as
    a line, n in the title. Returns {"n", "missing", "min", "q1", "median", "q3", "max"}: put it in `result`
    (never a sample of raw rows)."""
    plt = _plt(path)
    unit = _unit(unit)
    v = pd.to_numeric(s, errors="coerce")
    ok = v.dropna()
    summary = {"n": int(len(ok)), "missing": int(v.isna().sum())}
    if len(ok):
        summary.update({k: _r(float(f(ok))) for k, f in [("min", np.min), ("q1", lambda a: a.quantile(0.25)),
                                                            ("median", np.median), ("q3", lambda a: a.quantile(0.75)),
                                                            ("max", np.max)]})
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(ok, bins=bins, color="#2F6DB5", edgecolor="white")
    if len(ok):
        ax.axvline(summary["median"], color="#C0392B", lw=1.5, ls="--")
        ax.annotate(f"median {_tick(summary['median'])}", (summary["median"], ax.get_ylim()[1] * 0.95),
                    xytext=(4, 0), textcoords="offset points", fontsize=9, color="#C0392B")
    name = s.name if s.name is not None else "value"
    unit_txt = f" ({unit.strip()})" if unit.strip() else ""
    ax.set_xlabel(value_label or _readable(name) + unit_txt)
    ax.set_ylabel("number of rows")
    note = f"n = {summary['n']:,}" + (f", {summary['missing']:,} empty values left out" if summary["missing"] else "")
    ax.set_title((title + "\n" if title else "") + note, loc="left", fontsize=11 if title else 10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return summary


# ------------------------------------------------------------------ forecast: a range, never a fake exact number
_SEASON = {"M": 12, "Q": 4, "W": 52, "D": 7}
_FREQ_WORD = {"M": "month", "Q": "quarter", "W": "week", "D": "day", "Y": "year"}


def _guess_freq(labels) -> str:
    s = str(labels.iloc[0])
    if re.fullmatch(r"\d{4}-\d{2}", s):
        return "M"
    if re.fullmatch(r"\d{4}Q\d", s):
        return "Q"
    if "/" in s:
        return "W"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return "D"
    if re.fullmatch(r"\d{4}", s):
        return "Y"
    return "M"


def _round_to(x, step):
    return None if x is None or pd.isna(x) else float(round(x / step) * step)


def forecast(t: pd.DataFrame, value: str, periods: int = 3, period: str = "period", freq: str = None,
             chart: bool = True, title: str = None, unit: str = "", value_label: str = None, path: str = None) -> dict:
    """the ONLY way to forecast: a RANGE per future period, from a table with one row per period (over_time).
    - partial periods (partial=True: the data starts or stops inside them) are left out of the fit
    - two scenarios per future period: `trend` (the straight-line trend continues) and
      `same_period_last_year` (the season repeats); low / high cover both plus how much the history wobbles
    - numbers are rounded to 3 significant digits: a forecast is never exact to the cent
    - `limit` says in words how far the history can be trusted (e.g. only 12 full months: a yearly season
      cannot be measured); the answer must give the range and say the limit
    Returns {"forecast": DataFrame[period, low, high, trend, same_period_last_year], "full_periods",
    "left_out_partial", "method", "limit", "reliable"}; draws history + a shaded band when chart=True.
    Fewer than 4 full periods: {"cannot_answer": ..., "data_covers": ...}."""
    d = t.copy()
    if period not in d.columns:
        raise ValueError(f"forecast: no '{period}' column; pass the table from over_time(...)")
    freq = (freq or _guess_freq(d[period])).upper()[0]
    per = pd.PeriodIndex(d[period].astype(str), freq=freq)
    d = d.assign(_p=per).sort_values("_p").reset_index(drop=True)
    part = d["partial"].fillna(False).astype(bool) if "partial" in d.columns else pd.Series(False, index=d.index)
    full = d[~part & pd.to_numeric(d[value], errors="coerce").notna()]
    left_out = [str(p) for p in d.loc[part, "_p"]]
    word = _FREQ_WORD.get(freq, "period")
    if len(full) < 4:
        return {"cannot_answer": f"only {len(full)} full {word}s of history: too few to forecast",
                "data_covers": f"{d['_p'].iloc[0]} to {d['_p'].iloc[-1]}"}
    y = full[value].astype(float).to_numpy()
    first = full["_p"].iloc[0]
    x = np.array([(p - first).n for p in full["_p"]], dtype=float)
    n = len(y)
    slope, icpt = np.polyfit(x, y, 1)
    resid = y - (icpt + slope * x)
    sd = float(np.sqrt((resid ** 2).sum() / max(n - 2, 1)))
    xbar, sxx = x.mean(), ((x - x.mean()) ** 2).sum()
    season = _SEASON.get(freq)
    hist = dict(zip(full["_p"], y))
    last = d["_p"].iloc[-1]
    step = 10 ** max(int(np.floor(np.log10(max(np.abs(y).max(), 1)))) - 2, 0)
    rows = []
    for k in range(1, periods + 1):
        p = last + k
        xf = float((p - first).n)
        trend = icpt + slope * xf
        half = 1.96 * sd * np.sqrt(1 + 1 / n + (xf - xbar) ** 2 / sxx) if sxx else 1.96 * sd
        ly = hist.get(p - season) if season else None
        cands = [trend - half, trend + half] + ([ly] if ly is not None else [])
        low, high = min(cands), max(cands)
        if (y >= 0).all():
            low = max(low, 0.0)
        rows.append({"period": str(p), "low": _round_to(low, step), "high": _round_to(high, step),
                     "trend": _round_to(trend, step), "same_period_last_year": _round_to(ly, step)})
    out = pd.DataFrame(rows)
    reliable = bool(season) and n >= 2 * season
    if season and n < 2 * season:
        limit = (f"only {n} full {word}s of history: a yearly season cannot be measured (that needs {2 * season}+ "
                 f"{word}s), so the range is wide; it covers both a continued trend and a repeat of last year")
    else:
        limit = f"based on {n} full {word}s; the range is a 95% band from how much the history varied around the trend"
    if left_out:
        limit += f"; {', '.join(left_out)} left out (partial {word}: the data starts or stops inside it)"
    res = {"forecast": out, "full_periods": int(n), "left_out_partial": left_out,
           "method": "straight-line trend with a 95% band, plus the same period last year", "limit": limit,
           "reliable": reliable}
    if chart:
        plt = _plt(path)
        unit = _unit(unit)
        fig, ax = plt.subplots(figsize=(10, 5))
        hx = [str(p) for p in d["_p"]]
        ax.plot([str(p) for p in full["_p"]], y, marker="o", lw=2, color="#2F6DB5", label="history (full periods)")
        if part.any():
            ax.plot([hx[i] for i in np.where(part)[0]], d.loc[part, value].astype(float), "o", mfc="white",
                    mec="#999", ms=8, label="partial period (left out)")
        fx = list(out["period"])
        ax.fill_between(fx, out["low"].astype(float), out["high"].astype(float), color="#2F6DB5", alpha=0.18,
                        label="forecast range (low to high)")
        ax.plot(fx, out["trend"].astype(float), "--", color="#2F6DB5", lw=1.5, label="if the trend continues")
        if out["same_period_last_year"].notna().any():
            ax.plot(fx, out["same_period_last_year"].astype(float), ":", color="#C0504D", lw=1.8,
                    label="if last year repeats")
        u = unit.strip()
        ax.set_ylabel(value_label or (_readable(value) + (f" ({u})" if u else "")))
        ax.set_xlabel(word)
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        if len(hx) + len(fx) > 8:
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        ax.set_title(title or f"{_readable(value)}: history and a forecast range", loc="left", fontsize=12)
        readable_ticks(fig)
        fig.tight_layout()
        if path:
            fig.savefig(path, dpi=150)
            plt.close(fig)
    return res
