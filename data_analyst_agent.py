from datetime import datetime
import os
import sys
import json
import io
import hashlib
import difflib
import re
import ast
import math
import time
import traceback
import shutil
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Codespaces has no screen, so charts are saved as PNG files
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from groq import Groq, APIError, APITimeoutError, RateLimitError

from contextlib import contextmanager
import multi_table
import privacy
import sales_columns
from column_words import norm as name_norm, says as name_says
import sales_pack

from llm_router import (CHAINS, PROVIDERS, LinkFailed, ModelUnavailable, QuotaUsed, MAX_TRIES_PER_CALL, as_link, call_compatible,
                        SLOW_SKIP, STEP_TIMEOUT, chain, list_models, provider_key, reset_seconds, resolve,
                        split_link)
from sandbox import (check_code, cleanup, data_only_problems, helper_functions, join_list_columns, run_sandboxed,
                     to_struct, without_attrs, _set_cutoff)

load_dotenv()

# the agent, answer_checks.py and helpers.py change together: an old copy of one of them silently turns
# checks off (demo run 2 on 2026-11-16: the bar chart and wording checks never fired). Say so loudly.
CHECKS_VERSION = "2026-12-23.3"
SHORT_WAIT = 10        # a Groq per-minute limit with a longer wait: skip the model, the next one answers now
MAX_SHORT_WAIT = 120   # every model busy for at most this long: wait for the first one instead of stopping
MAX_WAIT_ROUNDS = 2


def files_in_sync() -> list:
    """names of the files whose VERSION differs from this agent's ([] = all in sync)"""
    stale = []
    try:
        import answer_checks
        if getattr(answer_checks, "VERSION", None) != CHECKS_VERSION:
            stale.append("answer_checks.py")
    except ImportError:
        stale.append("answer_checks.py (missing)")
    if getattr(sys.modules.get("helpers") or __import__("helpers"), "VERSION", None) != CHECKS_VERSION:
        stale.append("helpers.py")
    return stale


_stale = files_in_sync()
if _stale:
    print(f"WARNING: {', '.join(_stale)} is older than data_analyst_agent.py ({CHECKS_VERSION}). "
          "Copy the latest versions, or some checks will not run.")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


# ================== البرومبتات الأربعة ==================
# tested functions from helpers.py, preloaded in the sandbox (sandbox.helper_functions).
# A rule the model can forget becomes a function it calls; test_helpers.py tests each one.
HELPERS_TEXT = """## Helper functions (already loaded: call them directly, never import, copy or redefine them)
- `count_by(d, col, sep=None, top=None)` -> DataFrame with columns [col, "n", "share_%"], sorted by n,
  share_% of ALL rows. `sep=","` for list columns ("A, B": director, cast, country, genres): split, strip,
  each item once per row. Without sep on a list column it raises ValueError; `sep=False` keeps whole values.
- `group_stats(d, by, col, sep=None)` -> [by, n_rows, n, median, mean, few_rows]: n_rows = all rows of
  the group, n = rows with a value in col, few_rows = n below the small-group cutoff. col must be numeric.
- `small_cutoff(d)` -> the ONE small-group size for this data.
- `top_bottom(table)` -> top 10 + bottom 10 rows, total_groups and groups_with_1_or_2_rows_% (long tables).
- `has_item(d[col], item)` -> True where a list column ("A, B, C") holds item exactly (safe for "C++").
- `categorize(d[col], {{"IT": ["it", "software"], "Marketing": ["marketing"]}})` -> whole-word
  keyword categories; no match -> "Other".
- `to_number(d[col])` -> float from text: thousands separators, Arabic-Indic digits, currency, a range
  -> its midpoint, number words ("ليلة واحدة" -> 1, the dual "ليلتين" -> 2, "three" -> 3), labels such
  as "Unpaid" or "-" -> NaN (never 0). It does NOT convert units.
- `is_missing(d[col])` -> True for NaN AND placeholders pandas misses ("-", "N/A", "?", "", "غير معروف").
  Use it for every "missing / unknown / not given" question, never `.isna()` alone on text.
- `parse_check(raw, parsed)` -> rows, converted, missing, lost, min/median/max, lost_examples.
- `to_dates(d[col])` -> datetime, spaces stripped first; raises ValueError on relative times.
- `days_ago(d[col])` -> days for relative times ("3 days ago" -> 3, "Today" -> 0). Never make dates of them.
- `to_months(d[col])` -> months from durations ("6 Weeks" -> 1.38, "1 Year" -> 12, "45 days" -> 1.48); group with
  `months_group(m)` ("<1", "1", "1-2", ... in month order). Never parse durations by hand or round weeks to 0.
- `date_coverage(dates)` -> {{"start", "end", "days", "n_dates"}}.
- `leakage_columns(d, target)` -> {{column: reason}}: columns computed from the target (drop them).
- `best_threshold(y_val, proba_val)` -> the F1-best cut-off; `binary_metrics(y_test, proba_test,
  threshold, y_train)` -> every key a binary model `result` needs.
- `shap_importance(model, X_test, top=5)` -> [feature, mean_abs_shap, direction] (TreeExplainer).
Analyst toolkit (use when the question needs it):
- `rate_by(d, by, flag, positive)` -> [by, n, n_<positive>, rate_%, ci_low_%, ci_high_%, few_rows]: churn /
  conversion rate per group with a 95% interval; overlapping intervals mean "no clear difference".
- `compare_two(d, by, col)` -> n, median, mean per group, the gaps and a Mann-Whitney p_value.
- `crosstab_share(d, row, col)` -> row % plus n; `pivot_totals(d, index, columns, values, agg)` -> with Total.
- `pareto(d, col, value)` -> share and cumulative share, in_top = items making 80%.
- `top_correlations(d, top=10)` -> [a, b, r, n, direction] (Spearman).
- `over_time(d, date_col, value, freq="M", agg="sum", yoy=False)` -> [period, n, value, change, change_%,
  partial]; empty periods kept, partial first/last periods marked. `growth(t, col, periods)` adds change_%.
- `cohort_retention(d, user, date_col)` -> cohort size and % active k periods later.
- `forecast(over_time(d, date_col, value), value, periods=3)` -> the ONLY way to forecast: a low-high range per
  future period (partial periods left out, numbers rounded, a `limit` in words) and a chart of history + band.
  Put the whole dict it returns in `result`; never fit your own line or print one exact future number.
- `outliers_iqr(s)`, `cap_outliers(s)`, `bin_numeric(s, bins=4 or [edges])`, `check_key(d, cols)`, `safe_div(a, b)`.
- `bar_chart(table, label, value, ci=None, unit="", title=None, value_label=None, label_title=None)` ->
  the ONLY way to draw a bar chart of groups: n on every bar, few_rows groups in grey, numeric labels
  (months) in number order. Set the titles through its arguments; never call plt.figure before it or
  plt.xlabel / plt.ylabel after it. ci=("ci_low_%", "ci_high_%") after rate_by.
- `line_chart(table, x, y, unit="", title=None, value_label=None, x_title=None)` -> the ONLY way to draw a
  trend: an aggregated table (over_time, groupby), n at each point, small groups / partial periods grey.
- `scatter_chart(d, x, y, title=None)` -> the ONLY way to draw a relationship of two numeric columns:
  n and Spearman r in the title; returns {{"n", "spearman_r", "drawn"}}.
- `hist_chart(d[col], bins=20, title=None, unit="")` -> the ONLY way to draw a distribution: median line,
  n and empty values in the title; returns {{"n", "missing", "min", "q1", "median", "q3", "max"}}.
  Every chart: put what it drew in `result` (the table you passed, or the dict it returns).
"""

# 1) CODE: writes the pandas code for one question
CODE_HEAD = """You are a senior data analyst who answers questions by writing Python code.

## Environment
- A pandas DataFrame named `df` is already loaded. Never read the file again.
- Available libraries: pandas (pd), numpy (np), matplotlib.pyplot (plt), scikit-learn, xgboost, shap.
- Your code is checked, then runs in a sandbox: no open(), no reading files (use `df`), no os/sys/
  subprocess imports, no network, no `__dunder__` attributes, a time and memory limit.

""" + HELPERS_TEXT + """
## Dataset info
{schema}

## Known data issues
{notes}

## Previous successful steps (for follow-up questions)
{previous}

## Rules
"""

# The rules, by group. "core" is always sent; every other group only when the question (or the data)
# needs it (rule_groups), so a short question gets a short prompt. Rule numbers never change, so
# "rule 13" means the same rule everywhere (checks, helpers, notes).
CODE_RULES = [
    ("core", 1, """Write ONLY code, no numbers or results: you cannot know the result before the code runs."""),
    ("core", 2, """Never modify `df`. Start with `d = df.copy()` and work only on `d`."""),
    ("core", 3, """Never use `inplace=True`. Always reassign: `d["col"] = d["col"].fillna(x)`."""),
    ("core", 4, """Clean before you compute: convert text-stored numbers with `to_number` and text dates with
   `to_dates`, then drop or fill the NaN before any model or calculation that rejects NaN."""),
    ("core", 5, """Use exactly the method the question names. Never write explanation sentences inside the code;
   return numbers only, the explainer writes the words. Never switch to another method silently and never
   wrap imports in try/except."""),
    ("models", 6, """Models: XGBoost means `xgboost.XGBClassifier`; SHAP means `shap_importance(model, X_test)`
   (mean absolute SHAP value plus each feature's direction), computed on the TEST set.
   Stratified 80/20 split with `random_state=42`; report metrics on the test set only.
   For binary classification, never use the default 0.5 cut-off blindly:
   a) measure the class balance on the training set;
   b) split the training set again (75/25, stratified) into fit and validation parts;
   c) train on the fit part, then `threshold = best_threshold(y_val, proba_val)`;
   d) retrain on the full training set and apply that threshold to the test set.
   Before any model: drop or convert datetime columns (keep e.g. day of week / month as numbers),
   drop ID and single-value columns, and drop the LEAKAGE columns `leakage_columns(d, target)`
   returns (e.g. Revenue = Cost + Profit). List the dropped columns in `result`.
   Prefer moderate settings over defaults for tree boosting (e.g. XGBoost n_estimators=300,
   learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8).
   For multiclass, use `compute_sample_weight("balanced", y_train)` as sample_weight.
   For a binary model, build `result` from `binary_metrics(y_test, proba_test, threshold, y_train)`
   (it has every required key); for multiclass report accuracy_% and recall_per_class_%.
   Select categorical columns with `select_dtypes(exclude="number")` (pandas 3 stores text as "str",
   not "object")."""),
    ("core", 7, """Store the final answer in a variable named `result`. Keep it small: a number, a dict,
   or a DataFrame of at most 20 rows, EVEN IF the user asks for "all" rows: then return
   `top_bottom(table)` (top 10, bottom 10, total number of groups). Convert numpy numbers to int/float.
   Round numbers to 2 decimals and express rates/shares as percentages (42.71, not 0.427097)."""),
    ("charts", 8, """Charts: use `plt` and never call `plt.show()`.
   a) Clean first (rule 10), then AGGREGATE: one point per period or per category
      (e.g. `d.groupby(d["Date"].dt.date)[cols].sum()`). Never draw a line through raw rows
      that share the same x value.
   b) Pick the chart for the question: trend over time -> line of aggregated values;
      comparing categories -> sorted bar; relationship between two numeric columns -> scatter
      (with the correlation in the title); parts of a total (e.g. Revenue = Cost + Profit) ->
      stacked bar; distribution -> histogram.
   c) Readable by default: `plt.figure(figsize=(10, 5))`, a title that states the finding,
      axis labels with units, at most 4 series, rotated date labels, `plt.tight_layout()`.
   d) Store in `result` the exact table that was plotted (at most 20 rows, rounded), plus
      totals or the correlation, so the explanation uses the plotted numbers. When the bars or
      points are a statistic of a group (median, mean), the table must also have the group's `n`.
      Never store a sample of raw rows (e.g. `head(20)`): for a box plot or histogram store one row
      per group with n, min, q1, median, q3, max.
   e) Never cast fractional values to int for labels (0.23 months must not become "0").
   f) Draw with the chart helpers, never by hand: `bar_chart` (groups), `line_chart` (trends),
      `scatter_chart` (two numeric columns), `hist_chart` (a distribution). They write n, draw `few_rows`
      groups (rule 13) in grey and set plain axis titles. `result` must hold the table you passed to the
      chart (or the dict scatter_chart / hist_chart return), so the words describe the picture.
   g) Never call `plt.savefig` and never put a file path in `result`: the app saves the chart itself.
   h) In a heatmap or table, blank or mark cells with n below the small-group cutoff (rule 13)."""),
    ("core", 9, """When combining several statistics in one table, make each statistic a row and each
   data column a column."""),
    ("core", 10, """Apply every fix listed under "Known data issues" before computing (strip column names,
    merge spelling variants and typos, exclude zero prices/costs, skip ID and single-value columns).
    Never drop rows the question did not ask to drop (duplicates included: only the cleaning step removes them).
    Put a short list of the cleaning you did in `result["cleaning"]` when result is a dict.
    If the notes say DATA ALREADY CLEANED, do NOT re-clean: use the cleaned columns as they are. Text
    columns that hold numbers with words (ranges, units, "Unpaid") were left as text on purpose: convert
    them with `to_number` when the question needs the number (rule 14)."""),
    ("time", 11, """Forecasts and trends: check how much time the data covers first. If it covers less than
    two full cycles of the period asked about (e.g. under 2 years for a yearly forecast, under
    2 months for a monthly one), do NOT extrapolate: set `result = {{"cannot_answer": "<reason>",
    "data_covers": "<start> to <end>"}}` and add what CAN be measured instead (e.g. daily totals).
    Measure it with `date_coverage(dates)`. Otherwise forecast ONLY with `forecast(over_time(...), value,
    periods)`, and put its whole dict in `result`: it leaves out partial periods and gives a range. Relative times ("3 days ago", a `..._days_ago` column)
    are NOT dates: the collection day is unknown, so use `days_ago`, never today's date. Then the data has no
    calendar dates: say so in "cannot_answer" and set "data_covers" to "no calendar dates"."""),
    ("relation", 12, """Accounting identities (e.g. Revenue = Cost + Profit, Cost = Quantity x Unit_Cost) are
    structure, not findings: check them once, report the share of rows where they hold, and do
    not list those pairs as "strongest correlations" or "drivers"."""),
    ("core", 13, """Count rows behind every group you compare and include it (`n`): `group_stats` does this.
    A share or % always comes with its count and its total in `result` (e.g. "cancelled": 3836,
    "invoices": 25900, "share_%": 14.81), so the answer can say "3,836 of 25,900".
    Use ONE cutoff for "small group": `small_cutoff(d)`, and put it in `result["small_group_below"]`.
    Do not rank or recommend groups with n below it; mark them "too few rows". Add `small_group_below`
    only when groups are compared by a statistic (median, mean, rate), not for plain counts.
    Compare groups with the MEDIAN (and give the mean only as extra), because money columns usually
    have extreme values."""),
    ("core", 14, """Numbers written as text (e.g. "$ 1,200 - 1,500 /month", "3 Months", "2 Weeks"): use
    `to_number` (separators, ranges and labels such as "Unpaid" are handled). The unit is your job:
    convert it (week -> x 4.33 per month, weeks -> / 4.33 months) or exclude rows with another unit
    (lump sum) and say so. Put `parse_check(d[col], parsed)` in `result["parsed_check"]`; if
    "lost" is above 5% of rows, read lost_examples and handle those forms before returning."""),
    ("core", 15, """Duplicates: count exact copies with `d.duplicated().sum()` (copies beyond the first), not keep=False."""),
    ("core", 16, """Shares and percentages: use ALL rows of the data as the denominator unless the question says
    otherwise (do not drop rows with a missing value in an unrelated column first). Put the
    denominator in `result` (e.g. "of 6594 rows")."""),
    ("core", 17, """A comparison ("higher or lower?", "which is more?") must return the numbers compared and
    n for each group, never only a word like "lower". Shape it as one entry per group, e.g.
    `{{"Group A": {{"median": 7500, "n": 2046}}, "All others": {{"median": 10000, "n": 4548}}}}`.
    For exactly two groups also add `result["test"] = compare_two(d, by, col)`: its p-value says whether the
    gap is more than chance."""),
    ("core", 18, """Counting groups ("how many", "most", "top"): use `count_by`. Never use
    `value_counts().reset_index()`: its column names change between pandas versions."""),
    ("lists", 19, """List columns (several items in one cell, e.g. Tags = "A, B, C"): `has_item` to test one item,
    `count_by(..., sep=",")` to count items, `group_stats(..., sep=",")` for a statistic per item.
    Never a \\b regex."""),
    ("text", 20, """Keyword categories (e.g. a category from a title or description): use `categorize` (whole
    words). Put the keyword rules, 3 example values per category and the share of "Other" in `result`;
    if "Other" is the largest group, add more keywords before returning. Every named category needs its
    own keyword; values that match none go to "Other", never to a named category by default."""),
    ("core", 21, """Two different counts, keep both when both matter: rank "how many / most" by ALL rows of the
    group (`n_rows` of `group_stats`, or `count_by`), never by `n`, which counts only rows that
    HAVE a value next to a median or mean."""),
    ("vague", 22, """Vague words ("best", "top", "good"): choose one measurable definition, put it in
    `result["definition"]` and also return the runner-up under a second definition
    (e.g. most rows) so the user sees the answer depends on the definition. Return the whole ranked
    table (at most 20 rows, with n), never only the winning row: a tie must be visible."""),
    ("cause", 24, """"Because" / "why" / "does X cause Y" questions: return the comparison with n, plus the same
    comparison inside the 3 largest groups of one other column that could explain it
    (e.g. the median of the measure for group A vs the rest, within each of the 3 largest categories
    of another column)."""),
]

# question words that switch a group on (English and Arabic); "lists" also switches on from the data
RULE_TRIGGERS = {
    "charts": r"plot|chart|graph|visuali|draw|heat ?map|box ?plot|histogram|\bbars?\b|\bline\b|scatter|\bpie\b|"
              r"رسم|ارسم|شارت|مخطط|بياني|توزيع|distribution",
    "models": r"predict|\bmodel|classif|regress|xgboost|shap|feature importance|machine learning|\bml\b|"
              r"\btrain|accuracy|تنبؤ|نموذج|موديل|تدريب|دقة",
    "time": r"forecast|trend|over time|\btime\b|month|year|week|daily|season|\bdate|when\b|growth|next |"
            r"future|period|days ago|توقع|اتجاه|الوقت|زمن|شهر|سنة|سنوي|أسبوع|اسبوع|يومي|تاريخ|مستقبل|نمو|فترة",
    "relation": r"correl|relationship|driver|factor|affect|impact|related|associat|depend|"
                r"علاق|ارتباط|يؤثر|تأثير|تاثير|عوامل|عامل",
    "lists": r"skill|\btags?\b|items?\b|\blist|each of|مهار|قائمة",
    "text": r"keyword|\bword|categor|field|\btype of|classify|\btitle|mention|contain|description|theme|"
            r"كلم|تصنيف|صنف|مجال|فئة|فئات|نوع|عنوان|وصف|يذكر",
    "vague": r"\bbest|\btop\b|\bgood|worst|\bbad\b|ideal|attractive|strongest|أفضل|افضل|أحسن|احسن|أسوأ|اسوأ|أقوى",
    "cause": r"because|\bwhy\b|cause|reason|due to|driv|impact|effect|explain why|ليه|لماذا|ليش|سبب|بسبب|يفسر|تفسير",
}


def rule_groups(question: str, df: pd.DataFrame = None, previous_question: str = "") -> set:
    """which rule groups this question needs. A short follow-up ("and as a chart?") also gets the groups
    of the question before it. Data with list columns ("A, B, C") always gets the list rule."""
    text = question or ""
    if previous_question and len(text.split()) < 8:
        text += " " + previous_question
    groups = {"core"} | {g for g, pat in RULE_TRIGGERS.items() if re.search(pat, text, flags=re.I)}
    if df is not None and "lists" not in groups and has_list_column(df):
        groups.add("lists")
    return groups


def has_list_column(df: pd.DataFrame, share: float = 0.2) -> bool:
    """a text column where at least `share` of the filled cells hold several comma-separated items, or that
    writes its values as bracketed lists ("[Coke]", "[Salsa, [Rice, Cheese]]"). A spread sample, not the first
    rows only (Chipotle cp05/cp06: the list rule was missing, so the code searched the text by hand)."""
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        v = s.dropna().astype(str)
        v = v.sample(min(len(v), 500), random_state=0) if len(v) > 500 else v
        if not len(v) or v.str.contains(r"\d,\d{3}").mean() > 0.5:
            continue
        if v.str.contains(r"\w\s*,\s*\w").mean() >= share or v.str.match(r"^\s*\[.*\]\s*$").mean() >= 0.3:
            return True
    return False


def code_rules(groups=None) -> str:
    """the numbered rules of these groups (all groups when None)"""
    return "\n".join(f"{n}. {text}" for g, n, text in CODE_RULES if groups is None or g in groups)


CODE_TAIL = """

## Output format
Return ONLY one ```python code block.
"""

# the full prompt (every rule): used by the rewrite rung and kept for older callers
CODE_PROMPT = CODE_HEAD + code_rules() + CODE_TAIL

# 1b) CLEAN: writes the cleaning code once, before any analysis
CLEAN_PROMPT = """You are a data engineer. Write Python code that cleans the DataFrame `df` ONCE, so every
later analysis uses the same clean data.

## Dataset info
{schema}

## Data issues found by automatic checks
{notes}

## Rules
1. Start with `clean = df.copy()`. Never modify `df`.
2. Fix every issue listed above that can be fixed safely:
   - strip spaces from column names;
   - text values: `merge_case_variants(clean[col])` trims spaces and merges values that differ only
     by case into their most common spelling, keeping acronyms ("MS-Excel", "SEO") as written.
     Never change the case of a whole column (no `.str.title()`, `.str.upper()`, `.str.lower()`).
     Merge obvious typos yourself, into the most common spelling AS WRITTEN in the data;
   - never convert or split a text column into numbers or dates (no new `_min` / `_max` / `_num` / `_mid`
     columns, no to_number / to_dates here): every column that is cleanly numbers or dates was ALREADY
     converted by a fixed step, and a column that also holds words ("Unpaid", "Not provided") stays text;
     each analysis converts it with to_number / to_dates when a question needs it. The only exception:
     relative times ("3 days ago", "Posted today") are NOT dates: put `days_ago(...)` in a new column
     `<original>_days_ago`;
   - zero or negative values in price/cost/revenue columns: set them to NaN (do not invent values);
   - drop exact duplicate rows only, AFTER trimming text, so rows that differ only by spaces count as duplicates.
3. Be conservative: never drop a row for having one missing value, never fill missing values
   with averages, never drop columns (single-value and ID columns stay; analyses skip them).
4. Keep a log: `log` is a list of dicts with keys "action", "column", "rows_affected" (int),
   one entry per fix, e.g. {{"action": "merged 3 spellings into 'United States'", "column": "Country",
   "rows_affected": 4}}.
5. Use only pandas (pd), numpy (np) and the loaded helpers (tidy_text, merge_case_variants,
   to_number, to_dates, days_ago; no import needed). No prints, no charts. The code runs in a sandbox:
   no files, no os/sys, no network.
6. `clean` holds DATA only: every cell is a number, text, true/false, a date or empty. A list column
   ("Python, SQL") STAYS text "A, B, C": never split it into Python lists (the helpers split it with
   sep=","). Never store a module, function, regex, set, dict or other object in a cell, and never use
   `clean.attrs`.

Return ONLY one ```python code block that defines `clean` and `log`.
"""

# 2) RETRY: fixes code that failed
RETRY_PROMPT = """Your previous code failed. Find the ROOT CAUSE and fix it.

## Dataset info
{schema}

## Known data issues
{notes}

""" + HELPERS_TEXT + """
## Code that failed
```python
{code}
```

## Full error and warnings
{error}

## Rules
- Read the error AND the warnings; a warning often shows the real cause
  (for example an inplace operation that silently did nothing).
- Do not return the same code again. Change the part that caused the error.
- If a library is missing, do not switch methods; keep the import so the user sees what to install.
- Never modify `df` (work on `d = df.copy()`), never use `inplace=True`, keep the answer in `result`.
- A KeyError on a column after counting usually means `value_counts().reset_index()`: use `count_by`.
  A date or number that became NaN: use `to_dates` / `to_number`.

Return ONLY one ```python code block.
"""

# 3) EXPLAIN: turns the real result into a short answer
EXPLAIN_PROMPT = """You explain analysis results to a business reader.

## Question
{question}

## How the result was made
{method}

## Real result after running the code
(labels the analysis made up are already in plain words; only data names are in their original form)
{result}

## Rules
- Answer in {language}, even though the question and result are in English. Keep numbers exactly as
  they appear.
- Start with ONE short line that answers the question directly with its key number(s), in this form:
  `**Answer:** ...` (in Arabic: `**الإجابة:** ...`). Then a blank line, then 2 to 4 sentences that
  explain it (the n, what was left out, groups to read with care). If the question cannot be answered,
  the short line says so.
- Data names stay in their original form: write every column name and category value exactly
  as it appears in the data, inside backticks (e.g. `Contract`, `Month-to-month`). Never translate them.
  ONLY data names go in backticks: a label of the result (median stipend, rows, share %) is written
  as plain words, never in backticks.
- Use ONLY numbers that appear in the result. Never estimate or add figures.
- Round numbers to 2 decimals when you write them; whole numbers stay whole (105698, never 105698.00),
  and never put a space inside a number (44606 or 44,606, never "44 606").
  Do not repeat the result table.
- Describe what the numbers show. Do not claim a cause unless the result proves it;
  say "associated with", not "causes".
- Do not say "per month" or "per year" unless the data measures that period.
- Use a currency symbol only if it appears in the data or the code (e.g. ₹); never add "$" by default.
- If the result holds only a sample of rows (e.g. the first 20), do not describe groups or ranges
  from it; say the result shows a sample only.
- Explain what the numbers say about the data. Never comment on how the result was made, what it
  includes or what was or was not requested.
- If a number itself looks impossible (e.g. accuracy above 100%), add one sentence saying so.
- If the result has "cannot answer", explain why the question cannot be answered from this data
  and what was measured instead. Never invent the missing answer.
- Groups listed under "small groups" in the result are not reliable: say so, and never count them
  among the reliable groups, in a trend or in a ranking. Never invent a cutoff: use only the number the
  result gives.
- Words like "most", "majority", "dominate" or "account for" need a share that is IN the result;
  without one, describe the order and the gap between values only.
- Write a share in plain words: "X% of the N internships are `Work from home`". A share is of all
  rows (internships, customers), never "of mentions" (never "الإشارات"): one row can list several items.
- Never call the data's rows "rows" (or "صفوف"): say what one row is (internships, customers, orders).
- Write in the present tense about what the numbers show ("the chart shows"), never "will show".
- Numbers are never in backticks; write them as the result shows them (10,250).
- If the result says the question cannot be answered, say so in the FIRST sentence. Never use a column
  name as the subject of the sentence (not "X% of the `Location` = ... internships").
- Only when the question asks why, or whether X causes, explains or affects Y: one short sentence that
  the gap is an association, not proof of a cause. A plain comparison, ranking or count needs no such sentence.
- If "Must be said" says a gap is statistically clear or could be chance, say it in plain words
  ("a clear difference, unlikely to be chance" / "the gap could be chance").
- Never write a result label (small-group cutoff, few rows, conversion check) as a name in the answer.
  Mention the small-group limit only when some group is below it, in plain words
  ("groups with fewer than 66 rows"); when none is, say nothing about it.
- A trend ("longer means higher") must hold across the groups that are not small (n at or above
  the small-group cutoff). If the highest or lowest value is in a small group, say so and do not build
  the trend on it.
- Words must match the numbers: call two values "similar" only if they differ by less than 10%;
  never call a group "less variable" if its range is wider.
- If the question asks whether X causes Y, say clearly that this data can show an association
  only, and name the other column the result checked (or one that could explain it).
- If the result has a "definition", say it is one way to define the question's vague word and
  mention the other definition's answer.
- If the result was limited to top/bottom rows, present those rows and the total; never say the
  answer "cannot be provided" because rows were limited. Mention how many groups have very few rows.
- For a chart, describe the pattern it shows (trend, peak, share of the total, strength of a
  relationship) using the plotted table. Do not mention file paths.
- A churned/positive label means the event happened, not an intention (say "left", not "intend to leave").
- For feature importance, give each feature its own sentence using its direction
  (e.g. "higher tenure is associated with lower churn risk"), never a generic phrase.
- Write like a senior data analyst (these are checked automatically):
  must have: the n behind the main figure; after a conversion, the rows converted and the rows that
  could not be read. ONLY when the question asks why / about a cause: one sentence that it is an
  association, not a cause. ONLY when the result has a group below the small-group
  cutoff: a reliability warning for that group.
  For a single number (a share, a count, an average): no sentence about association, cause, small
  groups or reliability. Never call the data a "sample" when every row was used.
  never: "significant" without a p-value in the result; "strong/moderate/weak correlation" without a
  correlation coefficient in the result; "causes", "leads to", "drives"; "will increase" or other
  certainty about the future; hype ("huge", "dramatic", "alarming"); filler ("it seems",
  "interestingly", "it is worth noting").
"""

# 4) REPORT: final report built only from verified steps
REPORT_PROMPT = """You write a one-page executive report from completed analysis steps.

LANGUAGE: write every heading and every sentence in {language}, even though the steps
below are in English. Keep numbers and column names exactly as they appear.

## Steps (question | status | result)
{steps}

The report is based on {n} analyses. Start the Summary with one line saying so,
e.g. "Based on {n} analyses: data profile, churn rate, ...".

## Known data issues
{notes}

## Rules
1. Use ONLY facts and numbers that appear in the OK steps above. Every number must be
   copied from a step result. No estimates, industry benchmarks, projected savings or
   invented percentages.
2. If a step is FAILED, never report numbers for it. List it under "Limitations".
3. Do not invent names, emails, owners, dates or teams.
4. Each recommendation must cite the finding it relies on. Never base a recommendation on a
   step marked "cannot_answer" or on groups with fewer than 10 rows.
5. Data names stay in their original form: write every column name and category value exactly
   as it appears in the data, inside backticks (e.g. `Contract`, `Month-to-month`). Never translate them.
6. Under Limitations, always state how much data the findings rest on (rows, and the time span
   if the data has dates), and any step that could not be answered from the data.
7. Do not present accounting identities (Revenue = Cost + Profit) or ID patterns as findings,
   and do not recommend actions that only follow from them (e.g. "target high-cost orders").
8. If two steps report different row counts or totals for the same data, say so under
   Limitations instead of hiding it.
9. End every key finding with the step it comes from, e.g. "(Q4)". If that step is marked
   [has chart], put the line [[CHART:Q4]] on its own line right after the bullet, so the chart
   appears there. Use each chart at most once.

## Format (Markdown, all text in {language}; translate these headings into {language})
### Summary
The "Based on N analyses" line, then 2-3 sentences.
### Key findings
3-6 bullets, each with its number and its step, plus [[CHART:Qn]] lines where rule 9 applies.
### Recommendations
Exactly 3 numbered items, each one sentence plus the finding it relies on.
### Limitations
Failed steps and data issues (rows dropped or filled).
"""

# the standard plan the agent runs by itself for a full report (works on any dataset)
AUTO_PLAN = [
    "Profile the dataset: rows, columns, dtypes, missing values, duplicated rows and anything that looks wrong.",
    "Summarize every numeric column (mean, median, min, max) and the top 3 values of every text column with fewer than 20 unique values.",
    "Find the 5 strongest correlations between numeric columns (after converting text-stored numbers).",
]
AUTO_PLAN_TARGET = [
    "Show the distribution of '{target}': counts and percentages of each value (or describe() if it is numeric with many values).",
    "Find the 5 columns most associated with '{target}', excluding IDs and columns computed from '{target}' "
    "(leakage, e.g. parts of the same total), and for each show how '{target}' changes across its values or ranges.",
    "Train an XGBoost model to predict '{target}' (classifier if it has few unique values, regressor otherwise), "
    "exclude ID columns, report the test metrics, and list the top 5 features by SHAP with their direction.",
]
MIN_STEPS_FOR_REPORT = 3

# used only when no data is loaded yet
GENERAL_PROMPT = (
    "You are a data analysis assistant. Answer in {language}, briefly.\n"
    "NO DATA IS LOADED. You can explain concepts and methods, but you must never state numbers, "
    "rankings, percentages or tables about the user's data or about a market, and never invent a dataset. "
    "If the question is about specific data, say in one line that no data is loaded yet and ask the user "
    "to upload a CSV or Excel file first."
)
NO_DATA_REPORT = "No data is loaded, so there is nothing to report. Upload a CSV or Excel file first."

# a question is a report request only when it ASKS FOR a report ("write a report"),
# not when it just uses the verb ("Report accuracy and F1")
REPORT_PATTERN = re.compile(r"\b(write|create|generate|prepare|make)\b.*\breport\b|تقرير", re.IGNORECASE)


# ================== fixed data check (ALWAYS runs: at load, after cleaning, after undo) ==================
# These functions are run by the agent itself, never by the model's code, so a check cannot be
# skipped or forgotten. The model's optional tools are in helpers.py (preloaded in the sandbox).
# Tests: python test_data_check.py
_H = helper_functions()
is_missing, parse_check, to_dates, to_number = (_H[k] for k in ("is_missing", "parse_check", "to_dates", "to_number"))
code_marker = sys.modules["helpers"].code_marker  # not for the model's code: a letter-marked code column stays text
small_cutoff, looks_like_list, date_coverage, leakage_columns = (
    _H[k] for k in ("small_cutoff", "looks_like_list", "date_coverage", "leakage_columns"))


def _is_text(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def _r(x, nd=2):
    """plain rounded float, or None for NaN (JSON and reports both like it)"""
    if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x):
        return None
    return round(float(x), nd)


def _mostly_numeric(filled: pd.Series, share: float = 0.9) -> bool:
    """text values that are numbers with only symbols around them ("1,200", "$45", "12%"), not codes
    like "u17" or "3 Months" (to_number would read those too).
    The pattern is a NORMAL string on purpose: Python turns \\u0621 into the letter itself. In a raw
    string the regex engine gets "\\u", which pyarrow strings (RE2) reject (make_demo crash, 2026-11-16)."""
    t = filled.astype(str)
    return bool(len(t)) and (~t.str.contains("[A-Za-z\u0621-\u064A]", regex=True)).mean() >= share


def profile(d: pd.DataFrame, examples: int = 3) -> pd.DataFrame:
    """one row per column, the first table to look at on any new dataset:
    [column, dtype, n_missing, missing_%, n_unique, top, top_%, min, median, max, examples, hint]
    n_missing counts real NaN AND text placeholders ("-", "N/A", "unknown"...).
    hint flags what to do next: "constant", "id-like", "numbers stored as text", "dates stored as
    text", "mostly missing", "high-cardinality text"."""
    from answer_checks import column_roles
    roles = column_roles(d)  # the same one role per column the data notes use
    rows = []
    n = max(len(d), 1)
    for c in d.columns:
        s = d[c]
        role = roles.get(c, {}).get("role")
        miss = is_missing(s) if _is_text(s) else s.isna()
        filled = s[~miss]
        nu = int(filled.nunique(dropna=True))
        vc = filled.astype(str).value_counts() if len(filled) else pd.Series(dtype=int)
        row = {"column": c, "dtype": str(s.dtype), "n_missing": int(miss.sum()),
               "missing_%": _r(100 * miss.sum() / n), "n_unique": nu,
               "top": vc.index[0] if len(vc) else None, "top_%": _r(100 * vc.iloc[0] / n) if len(vc) else None,
               "min": None, "median": None, "max": None,
               "examples": ", ".join(map(str, filled.drop_duplicates().head(examples).tolist()))}
        num = s if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) else None
        hints = []
        if _is_text(s) and len(filled):
            as_num = to_number(filled)
            if code_marker(filled):
                hints.append("a code with a letter marker (keep as text)")
            elif role == "id" and filled.astype(str).str.fullmatch(r"[\d\s()+\-]+").mean() > 0.9:
                hints.append("an ID written as digits (keep as text)")
            elif _mostly_numeric(filled) and as_num.notna().mean() >= 0.9:
                num = as_num
                hints.append("numbers stored as text")
            elif filled.astype(str).str.contains(r"\d").mean() >= 0.9:
                try:
                    as_date = to_dates(filled.astype(str))
                    if as_date.notna().mean() >= 0.9:
                        hints.append("dates stored as text")
                except ValueError:
                    hints.append("relative times (use days_ago)")
        if pd.api.types.is_datetime64_any_dtype(s) and filled.notna().any():
            row.update({"min": str(filled.min().date()), "max": str(filled.max().date())})
        if num is not None and num.notna().any():
            row.update({"min": _r(num.min()), "median": _r(num.median()), "max": _r(num.max())})
        if nu <= 1:
            hints.append("constant")
        elif role == "text":
            hints.append("free text")
        elif nu == len(filled) and len(filled) > 20 and num is None and role == "id":  # never a date or an amount
            hints.append("id-like")
        elif _is_text(s) and not hints and nu > 50 and nu > 0.5 * len(filled):
            hints.append("high-cardinality text")
        if miss.mean() >= 0.5:
            hints.append("mostly missing")
        row["hint"] = "; ".join(hints)
        rows.append(row)
    return pd.DataFrame(rows)


def missing_report(d: pd.DataFrame) -> pd.DataFrame:
    """columns that have gaps, most missing first: [column, n_nan, n_placeholder, n_missing, missing_%].
    n_placeholder = text like "-", "N/A", " ", "unknown" that .isna() does not see."""
    rows = []
    for c in d.columns:
        nan = int(d[c].isna().sum())
        allm = int(is_missing(d[c]).sum()) if _is_text(d[c]) else nan
        if allm:
            rows.append({"column": c, "n_nan": nan, "n_placeholder": allm - nan, "n_missing": allm,
                         "missing_%": _r(100 * allm / max(len(d), 1))})
    out = pd.DataFrame(rows, columns=["column", "n_nan", "n_placeholder", "n_missing", "missing_%"])
    return out.sort_values("n_missing", ascending=False, kind="stable").reset_index(drop=True)


def duplicates_report(d: pd.DataFrame, subset=None, examples: int = 3) -> dict:
    """{"rows", "duplicate_rows", "duplicate_%", "examples"}. duplicate_rows counts the EXTRA copies
    (a row that appears 3 times adds 2). Text is trimmed first, so "A " and "A" match."""
    x = d if subset is None else d[[subset] if isinstance(subset, str) else list(subset)]
    x = x.apply(lambda s: s.astype(str).str.strip().where(s.notna()) if _is_text(s) else s)
    dup = x.duplicated(keep="first")
    out = {"rows": int(len(d)), "duplicate_rows": int(dup.sum()),
           "duplicate_%": _r(100 * dup.sum() / max(len(d), 1))}
    if dup.any():
        out["examples"] = d[dup].head(examples).to_dict("records")
    return out


def auto_types(d: pd.DataFrame, share: float = 0.9, dayfirst: bool = False) -> tuple:
    """a copy of d where text columns that are really numbers or dates are converted, plus a report
    {column: {"to": "number"|"date", ...parse_check}}. A column converts only when at least `share`
    of its non-missing values read cleanly, so a mostly-text column is never turned into NaN.
    Text that is a plain code ("00123", phone numbers) is left alone: leading zeros mean an id."""
    out, report = d.copy(), {}
    for c in d.columns:
        s = d[c]
        if not _is_text(s):
            continue
        filled = s[~is_missing(s)].astype(str).str.strip()
        if filled.empty or filled.str.match(r"^0\d").mean() > 0.5 or code_marker(filled):
            continue  # an id with leading zeros, or a code whose letter marks rows (C536379 = a cancellation)
        num = to_number(s)
        if _mostly_numeric(filled, share) and num[~is_missing(s)].notna().mean() >= share:
            out[c] = num
            report[c] = {"to": "number", **parse_check(s, num)}
            continue
        if filled.str.contains(r"\d").mean() < share:
            continue
        try:
            dt = to_dates(s, dayfirst=dayfirst)
        except ValueError:
            continue
        if dt[~is_missing(s)].notna().mean() >= share:
            out[c] = dt
            report[c] = {"to": "date", **parse_check(s, dt)}
    return out, report



def _code_list(s: pd.Series) -> dict:
    """helpers.code_list, never failing the data check"""
    try:
        return sys.modules["helpers"].code_list(s)
    except Exception:
        return {}


def data_check(d: pd.DataFrame, target: str = None) -> dict:
    """the fixed data check, computed by code (no model): what every analysis must know first.
    {"rows", "columns", "profile", "missing", "duplicates", "small_group_below", "list_columns",
     "date_coverage", "leakage" (only with a target)}"""
    out = {"rows": int(len(d)), "columns": int(d.shape[1]), "profile": profile(d),
           "missing": missing_report(d), "duplicates": duplicates_report(d),
           "small_group_below": small_cutoff(d),
           "list_columns": {str(c): s for c in d.columns if (s := looks_like_list(d[c]))},
           "code_lists": {str(c): x for c in d.columns if (x := _code_list(d[c]))},
           "date_coverage": {str(c): date_coverage(d[c]) for c in d.select_dtypes(include="datetime").columns},
           "leakage": {}}
    if target is not None and target in d.columns:
        try:
            out["leakage"] = leakage_columns(d, target)
        except Exception:  # a check must never stop the data from loading
            pass
    return out


def data_check_notes(check: dict, target: str = None) -> list:
    """the facts from data_check() that find_data_issues() does not already give the model"""
    notes = [f"Small-group cutoff for this data: {check['small_group_below']} rows (small_cutoff(d)). "
             "Groups below it are 'too few rows': never rank or recommend them."]
    codes = check.get("code_lists") or {}
    for col, x in codes.items():  # lists of short codes (chocolate ingredients): the counts, and the empty rows
        shown = ", ".join(f"{k} {n:,}" for k, n in list(x["codes"].items())[:15])
        plain = {k: re.sub(r"[^A-Za-z0-9]", "", k) for k in x["codes"]}
        marked = next((k for k, b in plain.items() if b != k and b in x["codes"]), None)  # 'S*' beside 'S'
        exact = f"Codes are exact: '{marked}' is not '{plain[marked]}'; " if marked else ""
        notes.append(f"'{col}' holds lists of short codes (e.g. '{x['example']}'"
                     + ("; the leading number is how many codes the row lists, not a code" if x["count_prefix"] else "")
                     + f"). Rows that list each code: {shown}. {exact}test one with "
                     f"has_item(d['{col}'], '{marked or next(iter(x['codes']))}'), count all with count_by(d, '{col}', sep=',')."
                     + (f" {x['empty']:,} rows list no code (blank): a share of rows with a code uses the "
                        f"{x['listed']:,} rows that list codes as its base, not all {x['listed'] + x['empty']:,}; say "
                        f"which base." if x["empty"] else ""))
    for col, share in check["list_columns"].items():
        if col in codes:
            continue
        notes.append(f"'{col}' holds comma lists ({100 * share:.0f}% of values look like 'A, B'): count items "
                     f"with count_by(d, '{col}', sep=','), test one item with has_item.")
    p = check["profile"]
    for _, r in p[p["missing_%"].fillna(0) >= 50].iterrows():
        notes.append(f"'{r['column']}' is {r['missing_%']}% missing: say so before using it.")
    cols = [str(c) for c in p["column"]]
    for base in sorted({re.sub(r"_(?:min|max)$", "", c, flags=re.I) for c in cols if re.search(r"_(?:min|max)$", c, re.I)}):
        lo = next((c for c in cols if c.lower() == base.lower() + "_min"), None)
        hi = next((c for c in cols if c.lower() == base.lower() + "_max"), None)
        if lo and hi:
            notes.append(f"'{lo}' and '{hi}' are the two ends of one range. ONE definition for every answer: "
                         f"'the {base}' = the midpoint (({lo} + {hi}) / 2, or to_number on the original text); "
                         f"use one end only when the question asks for it, and then say so.")
    if check["leakage"]:
        notes.append(f"Columns computed from the target '{target}' (drop them before any model): "
                     + "; ".join(f"'{c}' ({why})" for c, why in check["leakage"].items()))
    return notes


def cleaning_summary(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """before/after per column, computed by code (not by the model), so it can be trusted"""
    rows = []
    stripped = {str(c).strip(): c for c in before.columns}
    for col in after.columns:
        b = before[stripped.get(str(col).strip(), col)] if str(col).strip() in stripped else None
        a = after[col]
        rows.append({
            "column": col,
            "type before": str(b.dtype) if b is not None else "-",
            "type after": str(a.dtype),
            "missing before": int(b.isna().sum()) if b is not None else None,
            "missing after": int(a.isna().sum()),
            "unique before": int(b.nunique()) if b is not None else None,
            "unique after": int(a.nunique()),
        })
    out = pd.DataFrame(rows)
    changed = (out["type before"] != out["type after"]) | (out["missing before"] != out["missing after"]) \
        | (out["unique before"] != out["unique after"])
    return out[changed].reset_index(drop=True)


def new_typed_columns(prepared: pd.DataFrame, clean: pd.DataFrame):
    """cleaning that turned a text column into numbers or dates (a new Stipend_min, or Stipend itself): an error
    message, else None. The fixed step (auto_types) already converted every column that is cleanly numbers or
    dates; the rest holds words too and is converted per question with to_number + parse_check (run 9: all 4
    cleaning tries failed while splitting Stipend into min / max by hand). `<col>_days_ago` is allowed."""
    def typed(s):
        return pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s)
    before = {str(c).strip(): prepared[c] for c in prepared.columns}
    made = []
    for col in clean.columns:
        name = str(col).strip()
        if not typed(clean[col]) or name.endswith("_days_ago") or pd.api.types.is_bool_dtype(clean[col]):
            continue
        old = before.get(name)
        if old is not None:
            if not typed(old):
                made.append((name, name))
            continue
        src = next((c for c in sorted(before, key=len, reverse=True) if name.startswith(c) and not typed(before[c])), None)
        made.append((name, src))
    if not made:
        return None
    sources = sorted({s for _, s in made if s})
    return ("Cleaning must not convert text columns: " + ", ".join(f"'{n}'" for n, _ in made[:6])
            + (f" made from {sources}" if sources else "") + ". Leave "
            + (", ".join(f"'{s}'" for s in sources) if sources else "those columns") + " as text and remove the "
            "new columns: every column that is cleanly numbers or dates was already converted, and the analyses "
            "convert the rest with to_number / to_dates (+ parse_check) when a question needs it. The only new "
            "column allowed is relative times (\"3 days ago\") as days_ago(...) named exactly `<column>_days_ago`, "
            "e.g. 'Posted_days_ago'.")


def conversion_losses(raw: pd.DataFrame, clean: pd.DataFrame, max_share: float = 0.02):
    """
    Checks every number column the cleaning created from a text column (e.g. Stipend -> Stipend_Min):
    a source value that contains digits but became empty is a parsing failure (e.g. "₹ 5,000 /month"
    lost because the code only understood ranges). Labels without digits ("Unpaid") may become empty.
    Returns an error message for the fixer, or None when the conversion kept the numbers.
    """
    if len(clean) == len(raw):
        raw, clean = raw.reset_index(drop=True), clean.reset_index(drop=True)
    elif clean.index.isin(raw.index).all() and clean.index.is_unique:  # duplicates dropped, index kept
        raw = raw.loc[clean.index]
    else:
        return None  # rows cannot be matched one to one: skip the check rather than guess
    problems = []
    for new in clean.select_dtypes("number").columns:
        sources = [c for c in raw.columns if str(new).startswith(str(c).strip())
                   and not pd.api.types.is_numeric_dtype(raw[c])]
        for src in sources[:1]:
            text = raw[src].astype("string")
            lost = text.str.contains(r"\d", na=False) & clean[new].isna()
            if lost.mean() > max_share:
                examples = text[lost].value_counts().head(5).index.tolist()
                problems.append(f"'{new}' is empty for {int(lost.sum())} rows ({lost.mean():.0%}) whose '{src}' "
                                f"contains a number, e.g. {examples}. Use to_number(clean['{src}'], range='min' / "
                                "'max' / 'mid'), which reads these formats, instead of parsing by hand.")
    return ("Conversion lost numbers:\n" + "\n".join(problems)) if problems else None


def numbers_supported(explanation: str, output: str) -> float:
    """share of the numbers written in the explanation that also appear in the real result (0 to 1).
    Used to decide automatically whether an answer is trustworthy enough to remember."""
    def nums(text):
        found = set()
        for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text or ""):
            try:
                found.add(round(float(n.replace(",", "")), 2))
            except ValueError:
                pass
        return found
    said, real = nums(explanation), nums(output)
    if not said:
        return 1.0
    # small numbers (1, 2, 10...) are often words like "top 10", so only larger ones are checked
    said = {x for x in said if x >= 100} or said
    ok = sum(any(abs(x - y) <= max(0.01, abs(y) * 0.005) for y in real) for x in said)
    return ok / len(said)


def to_plain(obj):
    """np.float64(26.54) -> 26.54 inside dicts/lists, so results read cleanly"""
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_plain(v) for v in obj)
    if isinstance(obj, np.generic):
        return round(obj.item(), 4) if isinstance(obj.item(), float) else obj.item()
    return obj


ARABIC_LETTERS = re.compile(r"[\u0600-\u06FF]")


CODE_BLOCK = re.compile(r"```[ \t]*(?:python|py|python3)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _empty(output) -> bool:
    """a result that holds nothing: not set, None, {}, [], an empty DataFrame or Series"""
    t = str(output or "").strip()
    return t in ("", "None", "{}", "[]", "()", "nan") or t.startswith("Empty DataFrame") or t.startswith("Series([], ")


def extract_code(response: str):
    """the code inside the reply: ```python, ```py or a plain ``` block (smaller models vary).
    A reply that is ONLY valid Python with no fence at all is accepted too."""
    blocks = [b.strip() for b in CODE_BLOCK.findall(response or "") if b.strip()]
    if blocks:
        return max(blocks, key=len)
    text = (response or "").strip().strip("`").strip()
    if text.lower().startswith("python\n"):
        text = text[7:]
    if "=" in text and "\n" in text:
        try:
            ast.parse(text)
            return text
        except SyntaxError:
            pass
    return None


# ================== self-check (after the code runs, before explain) ==================
# A cheap second call to a SMALL model (self_check_model) reads only the question, the code and the
# result, and fills a fixed checklist. It only FLAGS: it never computes or edits a number.
#   high   -> explain as usual
#   medium -> explain, and the explainer must state the reviewer's limitation in one sentence
#   low    -> one fix retry with the reviewer's hint; still low -> the answer opens with an honest
#             low-confidence notice
SELF_CHECK_PROMPT = """You review a data analysis BEFORE it is explained to a business reader.
You never compute, guess or change numbers: you only flag problems.

## Question
{question}

## Code that ran
```python
{code}
```

## Result
{result}

## Data
{rows} rows. Columns: {columns}

## Checklist
1. answers_question: does the result answer what was asked (the right column, statistic and groups)?
2. denominator_ok: is every share / average computed over the right rows, and is the base the result
   states the real one? (an average of converted values is over the CONVERTED rows, not all rows;
   "share of all internships" divides by all rows)
3. n_present: when groups are compared, does each group have its n? (true when nothing is compared)
4. unasked_filter: did the code filter, drop rows, sample or use head() in a way the question did not ask?
5. confidence: "high" = no problem; "medium" = a limitation the reader must be told; "low" = the result
   probably does not answer the question correctly.
6. issues: the problems you found, ONLY from this list (empty when none):
   "base_differs"    a share or average is over other rows than the result says (or than the question needs)
   "group_without_n" groups are compared and some group has no n
   "not_a_category"  one group is a different kind of thing than the others (e.g. a work mode among cities)
   "unasked_filter"  only part of the rows was used and the question did not ask for that
   "off_question"    the result answers a different question (other column, statistic or groups)
Judge only what changes what the numbers MEAN. Extra columns, column names or formatting are not
problems.

Return ONLY this JSON, nothing else:
{{"answers_question": true, "denominator_ok": true, "n_present": true, "unasked_filter": false,
  "issues": [], "confidence": "high", "reason": "<one sentence>", "fix_hint": "<one sentence for the coder, or empty>"}}
"""
# The reviewer's free text never reaches the reader: each issue type has ONE fixed instruction for the
# explainer and ONE fixed phrase for the low-confidence notice (demo run 3: the reviewer's "reason" talked
# about the code and the explainer copied it into the answer).
ISSUES = {
    "base_differs": ("Say over which rows each figure is computed (its n from the result) and that rows that "
                     "could not be used are left out.",
                     "the figure may not be computed over the rows it states",
                     "قد لا يكون الرقم محسوبًا على الصفوف المذكورة"),
    "group_without_n": ("Some groups have no row count in the result: say the comparison is shown without the "
                        "size of each group, so read it with care.",
                        "some compared groups have no row count",
                        "بعض المجموعات المقارنة بلا عدد صفوف"),
    "not_a_category": ("One group is a different kind of thing than the others (for example a work mode listed "
                       "among cities): name it and say it is not the same kind of group.",
                       "the groups mix different kinds of values",
                       "المجموعات تخلط قيمًا من أنواع مختلفة"),
    "unasked_filter": ("The figures use only part of the rows: say which part, in plain words.",
                       "only part of the data was used",
                       "استُخدم جزء من البيانات فقط"),
    "off_question": ("The result may not measure exactly what was asked: say what it does measure.",
                     "the result may not measure what was asked",
                     "قد لا تقيس النتيجة ما سُئل عنه"),
    # set by the agent, never by the reviewer: a price that may be per one item or for the whole row (sa01)
    "price_reading": ("The data does not show whether the price is per one item or for the whole row: say which "
                      "reading the total used and that it would be different under the other one.",
                      "the data does not show whether the price is per item or for the whole row",
                      "البيانات لا تبيّن هل السعر للوحدة الواحدة أم للصف كله"),
}
_ISSUE_OF = [("answers_question", False, "off_question"), ("denominator_ok", False, "base_differs"),
             ("n_present", False, "group_without_n"), ("unasked_filter", True, "unasked_filter")]
_RANK = {"low": 0, "medium": 1, "unknown": 1, "high": 2}


def parse_verdict(text: str) -> dict:
    """the reviewer's JSON -> a clean verdict; anything unreadable is "unknown" (never blocks an answer)"""
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    try:
        v = json.loads(m.group(0)) if m else {}
    except ValueError:
        v = {}
    if not isinstance(v, dict):
        v = {}
    conf = str(v.get("confidence", "")).strip().lower()
    out = {"confidence": conf if conf in ("high", "medium", "low") else "unknown",
           "reason": str(v.get("reason") or "")[:300], "fix_hint": str(v.get("fix_hint") or "")[:300]}
    for k in ("answers_question", "denominator_ok", "n_present", "unasked_filter"):
        if isinstance(v.get(k), bool):
            out[k] = v[k]
    # fixed issue types only; a failed checklist item adds its type even when "issues" forgot it
    raw = v.get("issues") if isinstance(v.get("issues"), list) else []
    issues = [str(i).strip().lower() for i in raw if str(i).strip().lower() in ISSUES]
    issues += [code for key, bad, code in _ISSUE_OF if out.get(key) is bad]
    out["issues"] = list(dict.fromkeys(issues))
    # a failed item cannot be "high"
    if out["confidence"] == "high" and (out.get("answers_question") is False or out.get("denominator_ok") is False
                                        or out.get("unasked_filter") is True):
        out["confidence"] = "medium"
    return out


UNRELIABLE = {"English": ("**Answer:** I couldn't answer this reliably: {reason}.\n\nTry naming the exact column and "
                           "value, or ask a narrower question. What the code found is below, but it may be wrong.\n\n"
                           "**What the code found (not reliable):**\n\n"),
              "Arabic": ("**الإجابة:** لم أستطع الإجابة عن هذا بشكل موثوق: {reason}.\n\nجرّب ذكر اسم العمود والقيمة "
                         "بالضبط، أو اسأل سؤالًا أضيق. ما وجده الكود موجود بالأسفل لكنه قد يكون خطأ.\n\n"
                         "**ما وجده الكود (غير موثوق):**\n\n")}


def unreliable(verdict) -> bool:
    """the confidence gate: still LOW after the retry AND the reviewer says it does not answer the question.
    Such an answer is never shown as an answer, kept out of the report and out of the demo (demo run 11, Q3:
    "0% work from home" was published with only a warning on top)"""
    v = verdict or {}
    return v.get("confidence") == "low" and v.get("answers_question") is False


def _code_key(code: str) -> str:
    """the code without comments, blank lines and formatting (its syntax tree), to see if a retry changed anything"""
    try:
        return ast.dump(ast.parse(code or ""))
    except SyntaxError:
        return re.sub(r"#[^\n]*|\s+", "", code or "")


def same_code(old: str, new: str) -> bool:
    """the retry returned the code it was meant to fix (only comments or spacing changed)"""
    return bool(old and new) and _code_key(old) == _code_key(new)


SAME_CODE_NOTE = ("\n\n## Your last answer returned the SAME code\nIt has the problem named above. Change the part "
                  "that causes it; do not return this code again.")


def _problem_key(hint: str) -> str:
    """a check's hint without its numbers and quoted values, so the same problem matches on a retry"""
    h = re.sub(r"'[^']*'|\"[^\"]*\"|`[^`]*`", "''", str(hint))
    return re.sub(r"\d[\d,.%]*", "#", h)[:70]


# hints that can stay true after a right fix (the data itself has unreadable values or 2 currencies, and the code
# already used the right tool and counted them): sent back once, never retried again or gated
_ADVICE_ONLY = re.compile(r"^(?:to_dates|to_number) on `|writes amounts in \d+ currencies|^the conversion could not read|"
                          r"one row can hold several items")


def _same_problems(before: list, after: list) -> list:
    """the hints of `after` that are the same problem as one of `before`"""
    keys = {_problem_key(h) for h in before if not _ADVICE_ONLY.search(str(h))}
    return [h for h in after if _problem_key(h) in keys and not _ADVICE_ONLY.search(str(h))]


def repeat_reason(hint: str, language: str) -> str:
    """the reason shown when the same problem survived the retries (a short first clause of the hint)"""
    first = re.split(r"(?<=[.:;])\s", str(hint).strip(), maxsplit=1)[0].rstrip(".:;")[:160]
    return (f"the same problem came back after two fixes ({first})" if language != "Arabic"
            else f"نفس المشكلة رجعت بعد محاولتين للتصحيح ({first})")


def gate_text(text: str, language: str, reason: str) -> str:
    """the explanation of an unreliable answer: the honest answer line first, the model's text after it as
    "what the code found", its own Answer line demoted so the page never shows it as the answer"""
    body = re.sub(r"\*\*(Answer|الإجابة):\*\*\s*", "", text or "", count=1)
    return UNRELIABLE.get(language, UNRELIABLE["English"]).format(reason=reason.rstrip(". ")) + body


def short_refusal(text: str) -> str:
    """a "cannot answer" reply keeps the Answer line and at most one more short paragraph without numbers
    (demo run 11, Q5: the refusal went on with stipend minimum, median and maximum nobody asked for)"""
    parts = [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]
    if not parts:
        return text
    keep = parts[:1] + [p for p in parts[1:] if not re.search(r"\d", p)][:1]
    return "\n\n".join(keep)


LOW_CONFIDENCE = {"English": "⚠️ Low confidence: a check of this result found a problem it could not fix ({reason}). "
                             "Treat the numbers below with care.\n\n",
                  "Arabic": "⚠️ ثقة منخفضة: فحص النتيجة وجد مشكلة لم يمكن إصلاحها ({reason}). "
                            "تعامل مع الأرقام التالية بحذر.\n\n"}


# ================== the error ladder (fix step) ==================
# Each failed run climbs one rung only when it is STUCK (the same error again); a new error means
# the last fix made progress, so it stays on its rung. The last allowed try is always a rewrite.
#   rung 1: the code, the error and the traceback tail (RETRY_PROMPT)
#   rung 2: + a targeted hint for this error type (error_hint: real column names, to_number, df.head)
#   rung 3: rewrite from scratch with a simpler approach (REWRITE_PROMPT)
#   then  : stop with an honest failure in plain words and a narrower question (failure_message)
# Every question that hit an error is logged (log_failure) so eval.py --failures can turn it into
# golden-case drafts.
CLEAN_QUESTION = "Clean the data"  # the "question" of cleaning in the failure log and the training lessons

REWRITE_PROMPT = """
## Earlier attempts failed (do NOT patch that code)
{tries}

Write NEW code from scratch with the SIMPLEST approach that answers the question: fewer steps,
plain pandas and the loaded helpers, no chart and no model unless the question asks for one.
Check every column name against "Dataset info" before you use it.
"""


def error_signature(error: str) -> tuple:
    """(type, message) of an error, for "is it the SAME error again?". Line numbers, memory
    addresses and long numbers are removed, so a repeat is found even when the code moved."""
    lines = [l for l in (error or "").strip().splitlines() if l.strip() and not l.startswith("WARNING:")]
    last = lines[-1].strip() if lines else ""
    kind, _, msg = last.partition(":")
    if not re.fullmatch(r"[A-Za-z_][\w.]*", kind.strip()):
        kind, msg = "Error", last
    msg = re.sub(r"0x[0-9a-f]+|line \d+|\d{3,}", "#", msg)
    return kind.strip().split(".")[-1], " ".join(msg.split())[:200]


_PCT2 = re.compile(r"(?<![\d.,])(\d+\.\d{2,})(?=\s*(?:%|٪))")


_P_ZERO = re.compile(r"\b(?:a\s+)?p[\s-]?values?\s*(?:of|is|=|:|was|equal to|equals)?\s*0(?:\.0+)?(?![.\d])"
                     r"|\bp\s*(?:=|:)\s*0(?:\.0+)?(?![.\d])|\bp\s*(?:=|:)?\s*<\s*0\.000+\d*", re.IGNORECASE)


def round_half_up(text: str, digits: int = 1) -> str:
    """"11.78" -> "11.8", "2.95" -> "3.0": rounded like a person rounds, never cut (demo run 11: 11.78% was 11.7%)"""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(text).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))
_BIG_INT = re.compile(r"(?<![\d.,\w])(\d{4,})(?=(?:\.\d+)?(?![\d,\w]))")
_CAVEAT_ONLY = re.compile(r"[^.!?؟\n]*(?:association|associated|not proof of a cause|correlation is not|does not prove|"
                          r"لا يثبت|ليس دليلا|ليس دليلاً|ارتباط(?:ًا|ا)? وليس)[^.!?؟\n]*[.!?؟]?", re.IGNORECASE)
_WHY_Q = re.compile(r"because|\bwhy\b|caus|reason|due to|explain|driv|impact|effect|affect|ليه|لماذا|ليش|سبب|يفسر|تأثير|يؤثر",
                    re.IGNORECASE)


def tidy_text(text: str, question: str = "") -> str:
    """fixed finishing of an explanation, no model call (fix 8, 3): percentages with 1 decimal (86.82% -> 86.8%),
    thousands separators (6248 -> 6,248; years 1900-2100 stay), numbers out of backticks, and a stand-alone
    "association, not proof of a cause" sentence dropped when the question does not ask why"""
    text = unquote_numbers(text or "")
    text = _PCT2.sub(lambda m: round_half_up(m.group(1)), text)
    text = _P_ZERO.sub("p < 0.001", text)  # a test never gives exactly 0 (fix run 11b, B)

    def sep(m):
        n = m.group(1)
        if len(n) == 4 and 1900 <= int(n) <= 2100:
            return n
        return f"{int(n):,}"
    text = _BIG_INT.sub(sep, text)
    if not _WHY_Q.search(question or ""):
        for m in list(_CAVEAT_ONLY.finditer(text)):
            sentence = m.group(0)
            if not re.search(r"\d", sentence) and len(sentence) < 160:
                text = text.replace(sentence, "", 1)
        text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return text


_BEST_Q = re.compile(r"\bbest\b|\bgood\b|\bworst\b|\bideal\b|attractive|أفضل|افضل|أحسن|احسن|أسوأ|اسوأ", re.IGNORECASE)
_DUP_Q = re.compile(r"duplic|repeat|copies|مكرر|تكرار|متكرر", re.IGNORECASE)


def question_hints(question: str, code: str, struct) -> list:
    """checks that need the question (fix 9, 11): rows dropped that nobody asked to drop; a "best / top" answer
    that returns only the winner, so a tie or the runner-up cannot be seen"""
    hints = []
    if re.search(r"\.drop_duplicates\(", code or "") and not _DUP_Q.search(question or ""):
        hints.append("the code drops duplicate rows, but the question did not ask for that: remove drop_duplicates so "
                     "this answer uses the same rows as every other answer (only the cleaning step removes duplicates)")
    if _BEST_Q.search(question or "") and struct is not None:  # "top 10" is a defined count, "best" is not
        from answer_checks import _tables
        if not any(len(t["rows"]) >= 2 for t in _tables(struct)):
            hints.append("rule 22: a \"best / top\" question needs the whole ranked table (group_stats sorted, with n), "
                         "not only the winning row, so a tie is visible; add result['definition'] and the runner-up under "
                         "a second definition")
    return hints


def unquote_numbers(text: str) -> str:
    """`7500` -> 7500: backticks are for data names only; a number in backticks reads like code"""
    return re.sub(r"`([-+]?[₹$€£]?\s?\d[\d,]*(?:\.\d+)?\s?%?)`", r"\1", text or "")


def short_errors(tries: list) -> list:
    """one line per failed try, for the person: "try 1: KeyError: 'Stipend'" (a check's message: its first lines)"""
    out = []
    for i, t in enumerate(tries, 1):
        e = str(t.get("error") or "")
        text = " ".join(error_signature(e)) if "Traceback" in e else " ".join(e.split())
        out.append(f"try {i}: {text[:300]}")
    return out


def error_tail(error: str, lines: int = 12) -> str:
    """the warnings plus the last lines of the traceback: what the fixer needs, not the whole stack"""
    all_lines = (error or "").strip().splitlines()
    warn = [l for l in all_lines if l.startswith("WARNING:")][:5]
    rest = [l for l in all_lines if not l.startswith("WARNING:")]
    return "\n".join(warn + rest[-lines:])


# pandas / numpy names removed in recent versions (models trained on older code still write them):
# (pattern in the error, what to write instead). One table instead of one hint per error.
REMOVED_API = [
    (r"applymap", "DataFrame.applymap -> DataFrame.map"),
    (r"attribute 'append'", "DataFrame.append / Series.append -> pd.concat([a, b])"),
    (r"iteritems", "iteritems() -> items()"),
    (r"swapaxes", "swapaxes -> transpose() / .T"),
    (r"module 'pandas' has no attribute 'np'|pd\.np", "pd.np -> import numpy as np"),
    (r"fillna\(\) got an unexpected keyword argument 'method'|'method'.*fillna|fillna.*'method'",
     "fillna(method='ffill' / 'bfill') -> .ffill() / .bfill()"),
    (r"infer_datetime_format", "drop infer_datetime_format (to_datetime infers it; use to_dates)"),
    (r"delim_whitespace", "delim_whitespace=True -> sep=r'\\s+' (but never read files: use df)"),
    (r"'mad'", "mad() -> (s - s.mean()).abs().mean()"),
    (r"is_categorical_dtype", "is_categorical_dtype(s) -> isinstance(s.dtype, pd.CategoricalDtype)"),
    (r"'lookup'", "DataFrame.lookup -> df.to_numpy()[rows, cols] or melt + merge"),
    (r"line_terminator", "line_terminator -> lineterminator"),
    (r"numeric_only", "pass numeric_only=True or select numeric columns first (mean / corr no longer drop text)"),
    (r"module 'numpy' has no attribute '(float|int|bool|object|str)'", "np.float / np.int / np.bool -> float / int / bool"),
    (r"np\.NaN|attribute 'NaN'", "np.NaN -> np.nan"),
    (r"get_value|set_value", "get_value / set_value -> .at[row, col]"),
]


def removed_pandas_hint(error: str) -> str:
    """'' unless the error comes from a pandas / numpy name that newer versions removed"""
    low = (error or "")
    kind, _ = error_signature(error)
    if kind not in ("AttributeError", "TypeError", "ImportError", "ValueError", "FutureWarning"):
        return ""
    for pat, fix in REMOVED_API:
        if re.search(pat, low, flags=re.I):
            return f"This was removed from (or changed in) your pandas / numpy version: {fix}."
    return ""


def error_hint(error: str, df: pd.DataFrame) -> str:
    """rung 2: one targeted hint for this kind of error, built from the real data"""
    kind, msg = error_signature(error)
    low = (error or "").lower()
    cols = [str(c) for c in df.columns] if df is not None else []
    if kind == "KeyError" or "not in index" in low or "column not found" in low or "no column" in low:
        names = re.findall(r"['\"]([^'\"]{1,60})['\"]", msg)
        close = sorted({m for n in names for m in difflib.get_close_matches(n, cols, n=2, cutoff=0.6)})
        return (f"The column names are exactly: {cols}. "
                + (f"You probably meant {close}. " if close else "")
                + "Copy names from this list (spaces and case matter); a KeyError after counting usually "
                  "means value_counts().reset_index(): use count_by.")
    if kind in ("TypeError", "ValueError") and re.search(
            r"could not convert|unsupported operand|invalid literal|not supported between|cannot convert|"
            r"must be real number|could not interpret|agg function failed|can't multiply|can only concatenate", low):
        text_cols = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])
                     and to_number(df[c].head(200))[~is_missing(df[c].head(200))].notna().mean() > 0.8] \
            if df is not None else []
        return ("A column holds numbers stored as text. Convert it first with d[col] = to_number(d[col]) "
                "(dates: to_dates), then compute." + (f" Text columns that look numeric: {text_cols}." if text_cols else ""))
    if kind == "EmptyResult" and "Your code printed this" in (error or ""):
        return ("The code printed values but never set `result`. End with result = <the answer> (a number, dict "
                "or table) built from the same variables you printed; print() alone is never shown.")
    if kind == "EmptyResult" or re.search(r"out of bounds|empty sequence|no objects to concatenate|"
                                          r"zero-size array|division by zero|found array with 0 sample", low):
        head = shorten(df.head(3)).to_string() if df is not None else ""
        types = ", ".join(f"{c}: {t}" for c, t in df.dtypes.astype(str).items()) if df is not None else ""
        return ("A filter probably matched NO rows (a value written differently, spaces, case, or a "
                f"number stored as text). Check the exact values first.\nFirst rows:\n{head}\nTypes: {types}")
    if kind == "SafetyError":
        return "Remove the blocked line; use only pandas/numpy/matplotlib/sklearn/xgboost/shap on `df`."
    if kind in ("ModuleNotFoundError", "ImportError"):
        return "Keep the import (the user must see what to install) and do not switch to another method."
    if kind in ("MemoryError", "TimeoutError") or "time limit" in low or "timed out" in low:
        return "Too slow or too big: aggregate before you plot, sample rows for a model, use n_estimators=200."
    if kind == "AttributeError" and ".str" in low:
        return "The .str accessor needs text: use d[col].astype(str) or check the column type first."
    if kind == "AttributeError" and re.search(r"'(str|float|int|bool|NoneType)' object has no attribute", msg):
        return ("Inside .apply / .map / a loop each value is ONE Python value (text, or a float NaN when missing), "
                "not a Series: use the column method on the whole column instead (d[col].astype(...), "
                "d[col].str...., to_number(d[col])), or plain Python on the value.")
    removed = removed_pandas_hint(error)
    if removed:
        return removed
    return "Read the last traceback line, find the line of YOUR code it points to, and change only that part."


def failure_message(error: str, attempts: int, df: pd.DataFrame, language: str = "English") -> str:
    """the honest stop: what went wrong in plain words and a narrower question to try. No numbers
    about the data are given, because none were computed."""
    kind, msg = error_signature(error)
    plain = {"KeyError": "a column name in the question did not match the data",
             "TypeError": "a column that looks numeric is stored as text",
             "ValueError": "a value could not be read as a number or a date",
             "EmptyResult": "the code ran but found no rows that match",
             "SafetyError": "the code tried something that is not allowed here",
             "MemoryError": "the task needed more memory than allowed",
             "ModuleNotFoundError": "a library that is needed is not installed"}.get(kind, f"{kind}: {msg[:120]}")
    cols = [str(c) for c in df.columns][:8] if df is not None else []
    if language == "Arabic":
        return (f"لم أستطع الإجابة عن هذا السؤال بعد {attempts} محاولات، ولن أخمّن رقمًا. السبب: {plain}. "
                f"جرّب سؤالًا أضيق: عمود واحد أو مجموعة واحدة في كل مرة، واذكر اسم العمود كما هو"
                + (f" (مثل: {', '.join(cols[:4])})" if cols else "") + "، وبدون رسم أو نموذج في نفس السؤال.")
    return (f"I could not answer this after {attempts} attempts, and I will not guess a number. Reason: {plain}. "
            "Try a narrower question: one column or one group at a time, with the column name written "
            "exactly as in the data" + (f" (e.g. {', '.join(cols[:4])})" if cols else "")
            + ", and no chart or model in the same question.")


class LLMError(Exception):
    """the model call failed (rate limit, prompt too large, network). Never treated as an answer."""


class DailyLimitError(LLMError):
    """the daily token quota is used up: waiting minutes does not help, so stop at once"""


def shorten(df: pd.DataFrame, width: int = 60) -> pd.DataFrame:
    """long text cells (e.g. job descriptions) cut for the prompt, so the schema stays small"""
    out = df.copy()
    for col in out.select_dtypes(exclude="number").columns:
        out[col] = out[col].map(lambda v: v if not isinstance(v, str) or len(v) <= width else v[:width] + "...")
    return out


class DataAnalystAgent:
    """
    وكيل ذكي متخصص في تحليل البيانات
    4 أدوار: كاتب كود، مصلح أخطاء، مفسر نتائج، كاتب تقرير
    """

    def __init__(self,
                 model: str = "openai/gpt-oss-120b",
                 max_history: int = 10,
                 language: str = "Arabic",
                 api_key: str = None):

        # a visitor's own key (from the web page) wins over the owner's key in the environment
        api_key = api_key or os.getenv("GROQ_API_KEY")
        self.client = Groq(api_key=api_key, max_retries=0) if api_key else None  # our router retries
        self.groq_key = api_key
        self._model_lists = None    # the providers' live model lists, read on first use
        if self.client is None and not any(provider_key(p) for p in PROVIDERS if p != "groq"):
            raise RuntimeError(
                "No API key is set. Add GROQ_API_KEY (and, for more daily answers, GEMINI_API_KEY and "
                "OPENROUTER_API_KEY) as Codespaces secrets and restart the codespace."
            )
        # each step has its own chain of models (llm_router.py); a model given here goes first for code
        self.chains = {role: chain(role) for role in CHAINS}
        if model and model != "openai/gpt-oss-120b":
            first = as_link(model)
            self.chains["code"] = [first] + [x for x in self.chains["code"] if x != first]
        self.role = "code"          # the step being run (see using())
        self.exhausted = {}         # model -> time its limit resets
        self.unavailable = set()    # models that do not exist for these keys
        self.models_used = {}       # step -> models that answered, for the current question
        self.max_tries_per_call = MAX_TRIES_PER_CALL  # models tried for one call before giving up

        self.model = split_link(model)[1] if model else split_link(self.chains["code"][0])[1]
        self.language = language  # "Arabic", "English" or "Auto" (= the language the user writes in)
        self.last_user_language = "English"
        self.auto_running = False
        self.history = []  # session log for export_session
        self.max_history = max_history
        self.df = None  # DataFrame لتخزين البيانات المحملة
        self.hide_personal = True  # names / phones / emails become stable labels at load time (privacy.py)
        self.privacy = {"columns": {}, "key": {}}  # which columns were hidden; the key never goes in a prompt
        self.df_info = None  # لتخزين معلومات DataFrame
        self.notes = []  # data issues found automatically at load time
        self.steps = []  # every question: status OK/FAILED + real result, used by the report
        self.last_report = None
        self.last_report_steps = []
        self.chart_count = 0
        self.chart_dir = "charts"  # a web page with many visitors gives each one its own folder
        self.last_chart = None  # path of the chart drawn by the last step, if any
        self.last_struct = None  # the last `result` as data (sandbox.to_struct)
        self.max_fix_attempts = 3  # the error ladder: retry, targeted hint, rewrite from scratch
        self.failure_log = "failure_log.jsonl"  # every question that hit an error (None = off)
        self.self_check = True                  # the reviewer call after the code runs (confidence)
        self.self_check_model = None  # None = the "review" chain of llm_router.py (small models first)
        self.sandbox = True        # run the model's code in a separate, limited process (sandbox.py)
        self.code_timeout = 120    # seconds before a run is stopped (model training needs the most)
        self.code_memory_mb = 3072 # memory limit for one run
        self.memory = None  # long-term memory (ChromaDB); off until enable_memory() is called
        self.lessons = None  # training lessons (dev_lessons.py); only with make_demo/eval --learn, never in the app
        self.lesson_events, self.lessons_shown = [], []  # this question's logic failures / lessons shown

    def use_api_key(self, api_key: str) -> None:
        """switch the Groq key (e.g. a visitor pasted their own). The key is kept only in memory."""
        self.client = Groq(api_key=api_key, max_retries=0)  # the router moves to the next model instead
        if api_key != self.groq_key:  # another key may see other models: read the lists again
            self.groq_key, self._model_lists = api_key, None
        if self.memory:
            self.memory.add_secret(api_key)  # a key is never saved to memory, even by accident

    def load_data(self, source, file_type: str):
        """تحميل البيانات من ملف. An Excel file with several sheets is combined (multi_table.combine)."""
        name = "data" if isinstance(source, (bytes, bytearray)) else multi_table.file_name(source)
        return self.load_files([(source, file_type, name)])

    def load_files(self, files: list):
        """one or more files: [(source, "csv" or "excel", name)]. One table (a CSV, or an Excel file with one sheet
        of data) loads as before. Several tables (sheets and/or files) are combined by multi_table.combine: the
        ones with the same columns are stacked, the others joined on a key column. self.tables keeps them, so
        use_tables() can pick another way."""
        self.steps = []  # new data: earlier results belong to another dataset
        self.tables, self.table_plan = {}, None
        self.files, self.table_file, self.picked_files = [], {}, None
        try:
            ids, tables = [], {}
            for fi, (source, file_type, name) in enumerate(files):
                if isinstance(source, (bytes, bytearray)):
                    ids.append("upload:" + hashlib.md5(source).hexdigest())
                else:
                    ids.append(str(source))
                    if isinstance(source, str) and "github.com" in source and "/blob/" in source:
                        # a github.com/.../blob/... link is an HTML page; the raw link is the actual file
                        source = source.replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/")
                if file_type not in ("csv", "excel"):
                    raise ValueError("نوع الملف غير مدعوم. استخدم csv أو excel.")
                read = multi_table.read_tables(source, file_type, name)
                for sheet, d in read.items():
                    # one file: its sheets by sheet name; several files: by file name (+ sheet when it has several)
                    label = name if len(read) == 1 else sheet if len(files) == 1 else f"{name} / {sheet}"
                    while label in tables:
                        label += "'"
                    tables[label] = d
                    self.table_file[label] = fi  # by position: two files can have the same name or sheet names
                shown = os.path.basename(source) if isinstance(source, str) else name
                self.files.append({"name": shown, "tables": [t for t, f in self.table_file.items() if f == fi],
                                   "rows": sum(len(d) for d in read.values()), "sheets": len(read)})
            self.data_source = ids[0] if len(ids) == 1 else "files:" + "|".join(ids)
            self.tables = tables
            if len(tables) == 1:
                return self._set_data(next(iter(tables.values())))
            return self.use_tables("auto")
        except Exception as e:
            self.df = None  # the earlier data is gone too, so no answer can come from the wrong file
            return f"خطأ في تحميل الداتا: {str(e)}"

    def use_tables(self, how: str = "auto", left: str = None, right: str = None, left_key=None, right_key=None,
                   files: list = None):
        """how the tables of the last load become the one table the agent works on:
        "auto" = multi_table.combine (stack same columns, join the rest on a found key); "only" = the table `left`
        alone; "join" = `left` joined with `right` on left_key = right_key (the user's pick). Earlier answers
        and cleaning are dropped, like a new load.
        files = the positions of the files to use (the page's file checklist); None = the last pick (all at first).
        Tables from the other files are not used and not offered."""
        if not getattr(self, "tables", None):
            raise ValueError("No tables loaded.")
        if files is not None:
            picked = sorted({int(f) for f in files})
            if not picked:
                raise ValueError("Tick at least one file.")  # the last pick stays as it was
            self.picked_files = picked
        tables = self.tables_in_use()
        for n in (left, right):
            if n is not None and n not in tables:
                raise ValueError(f"'{n}' is not in the ticked files.")
        if how == "auto":
            plan = multi_table.combine(tables)
        elif how == "only":
            plan = multi_table.only({n: multi_table.tidy(d)[0] for n, d in tables.items()}, left)
        elif how == "join":
            l, r = multi_table.tidy(tables[left])[0], multi_table.tidy(tables[right])[0]
            if left_key is None or right_key is None:
                keys = multi_table.find_keys(l, r)
                if not keys:
                    raise ValueError(f"No column of '{right}' matches a column of '{left}'. Pick the key columns.")
                left_key, right_key = keys[0]["left"], keys[0]["right"]
            j = multi_table.join(l, r, left_key, right_key, right_name=right)
            plan = {"df": j["df"], "log": [f"main table: '{multi_table._i(left)}'"] + j["log"], "stacked": [], "main": left,
                    "joins": [{"table": right, "left": left_key, "right": right_key, "matched": j["matched"],
                               "unmatched": j["unmatched"]}],
                    "left_out": [n for n in tables if n not in (left, right)]}
        else:
            raise ValueError(f"unknown way to combine tables: {how}")
        if plan["df"] is None:
            raise ValueError("None of the sheets has data.")
        self.steps = []
        self.table_plan = {k: v for k, v in plan.items() if k not in ("df", "tables")} | {"how": how}
        return self._set_data(plan["df"])

    def table_names(self) -> list:
        """the tables of the ticked files (all of them when nothing was unticked)"""
        return list(self.tables_in_use())

    def tables_in_use(self) -> dict:
        tables = getattr(self, "tables", None) or {}
        picked = getattr(self, "picked_files", None)
        if picked is None:
            return dict(tables)
        where = getattr(self, "table_file", {}) or {}
        return {n: d for n, d in tables.items() if where.get(n, 0) in picked}

    def _set_data(self, df: pd.DataFrame) -> str:
        self.df = df.reset_index(drop=True)
        # personal data is replaced BEFORE anything is built from the data: the model sees samples, the
        # first rows, cleaning suggestions and result tables, so the real values must already be gone
        hidden = ""
        if self.hide_personal:
            self.df, self.privacy = privacy.hide_personal(self.df)
            if self.privacy["columns"]:
                hidden = "\n" + privacy.summary(self.privacy)
        self.df_info = self.describe_df()
        self.df_raw = self.df.copy()  # original data, kept for undo and before/after
        self.cleaning = None
        self.notes = self.find_data_issues()
        plan = getattr(self, "table_plan", None)
        combined = ""
        if plan:
            combined = "\n" + "\n".join(f"- {x}" for x in plan["log"])
        return f"تم تحميل الداتا بنجاح ,عندنا {self.df.shape[0]} صف و {self.df.shape[1]} عمود" + combined + hidden

    def describe_df(self, df: pd.DataFrame = None) -> str:
        """حفظ معلومات DataFrame اللي الموديل بيشوفها"""
        df = self.df if df is None else df
        buffer = io.StringIO()
        df.info(buf=buffer)
        return (
            f"{buffer.getvalue()}\n"
            f"First 3 rows:\n{shorten(df.head(3)).to_string()}\n\n"
            f"Missing values: {df.isnull().sum().to_dict()}\n"
            f"Quick stats:\n{shorten(df.describe()).to_string()}"
        )

    # ---------- clean once ----------
    def clean_data(self, mode: str = "hybrid", apply=None) -> dict:
        """mode "hybrid" (default, no model call): fixed safe steps + the suggestions in `apply` (a list of
        suggestion ids; None = the recommended ones), see cleaning.py. mode "model": the model writes the
        cleaning code (_clean_data). Plus the anonymous developer log when cleaning failed."""
        c = self._clean_hybrid(apply) if mode == "hybrid" else self._clean_data()
        if c.get("status") != "OK" and self.df is not None:
            self.report_error("cleaning", c.get("error") or "", category=["cleaning"])
        return c

    # ---------- the sales report pack (sales_columns.py, sales_pack.py) ----------
    def sales_columns(self, use_model: bool = True) -> dict:
        """which column is the order, date, product ... (rules first; the model only for roles still empty, and it
        sees column names and pseudonymised examples). Show it to the user, then pass their answer to sales_pack."""
        if self.df is None:
            raise ValueError("No data loaded.")
        s = sales_columns.match_columns(self.df)
        prompt = sales_columns.model_prompt(self.df, s) if use_model else ""
        if prompt:
            with self.using("code"):
                answer = self.generate("You match spreadsheet columns to roles. Answer JSON only.", prompt, temperature=0)
            s = sales_columns.read_model_answer(answer, self.df, s)
        return s

    def sales_pack(self, mapping: dict) -> dict:
        """the fixed metrics on the user's confirmed mapping ({role: column or None}). No model call."""
        if self.df is None:
            raise ValueError("No data loaded.")
        return sales_pack.run_pack(self.df, sales_columns.confirm(mapping))

    def sales_report(self, mapping: dict, lang: str = "Arabic", extras: list = None, path: str = "sales_report.html",
                     shop: str = "", currency: str = "", write_summary: bool = True) -> dict:
        """the sales pack as one HTML report (sales_report.py). The model writes only the summary, from the pack's
        numbers; a summary number the pack does not hold gets one rewrite, then its line is dropped.
        extras = the 2 or 3 questions the user reviewed: agent steps (only OK ones are used) or
        {"question", "answer", "chart"} dicts. Returns {"path", "pack", "summary", "unbacked"}."""
        import sales_report
        code = "ar" if str(lang).lower().startswith("ar") else "en"
        pack = self.sales_pack(mapping)
        summary, bad = None, []
        if write_summary:
            system, user = sales_report.summary_prompt(pack, code, shop)
            with self.using("explain"):
                summary = self.generate(system, user, temperature=0.2)
                bad = sales_report.check_summary(summary, pack)
                if bad:
                    summary = self.generate(system, user + f"\n\nYour draft used numbers that are not in the facts: {bad}. "
                                            "Rewrite it with the facts' numbers only.\nDRAFT:\n" + summary, temperature=0)
                    bad = sales_report.check_summary(summary, pack)
                    if bad:
                        summary = sales_report.drop_unbacked(summary, pack)
        chosen = []
        for e in (extras or [])[:3]:
            if "status" in e and e["status"] != "OK":
                continue
            chosen.append({"question": e.get("question", ""),
                           "answer": e.get("answer") or e.get("explanation") or str(e.get("result", ""))[:1500],
                           "chart": e.get("chart")})
        html = sales_report.render_report(pack, code, summary=summary, extras=chosen, shop=shop, currency=currency,
                                          privacy_columns=self.privacy.get("columns"))
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        return {"path": path, "pack": pack, "summary": summary, "unbacked": bad}

    def _clean_data(self) -> dict:
        """
        بينضف الداتا مرة واحدة قبل التحليل: الموديل بيكتب كود التنظيف، الكود بيتنفذ، والنتيجة بتتراجع
        returns {"status", "log", "summary" (before/after per column), "rows_before", "rows_after", "code"}
        """
        if self.df is None:
            return {"status": "FAILED", "error": "No data loaded."}
        raw = self.df_raw
        # fixed step: plain text numbers ("1,200", "$45") and text dates are converted by tested code,
        # only when at least 98% of the filled values read cleanly (so conversion_losses stays happy)
        prepared, converted = auto_types(raw, share=0.98)
        fixed_log = [{"action": f"converted text to {info['to']} (fixed step)"
                      + (f"; {info['lost']} values could not be read" if info.get("lost") else ""),
                      "column": col, "rows_affected": int(info["converted"])} for col, info in converted.items()]
        self.start_question()
        system = (CLEAN_PROMPT.format(schema=self.describe_df(prepared), notes=self.notes_text())
                  + self.lesson_text(CLEAN_QUESTION, "code"))
        try:
            response = self.generate(system, "Clean this dataset.", temperature=0.1)
        except LLMError as e:  # no model could answer: a system failure, not the cleaning code
            return {"status": "FAILED", "error": str(e), "system": True, "daily_limit": isinstance(e, DailyLimitError)}
        error, attempts, conversion_warning, tries = None, 0, None, []
        while True:
            code, ns, error = self.run_clean_code(response, prepared)
            if code is None:  # the model answered in words: ask again for code
                preview = " ".join((response or "(empty reply)").split())[:160]
                error = ("Your reply had no ```python code block. Return ONLY one ```python block. "
                         f"Your reply started with: {preview}")
                code = ""
            elif not error:
                clean = ns.get("clean")
                if not isinstance(clean, pd.DataFrame):
                    error = "The code must define `clean` as a pandas DataFrame."
                elif len(clean) < 0.5 * len(raw):
                    error = f"Cleaning removed too many rows ({len(raw)} -> {len(clean)}); only exact duplicates may be dropped."
                elif new_typed_columns(prepared, clean):  # conversion is the analysis' job (to_number + parse_check)
                    error = new_typed_columns(prepared, clean)
                else:
                    error = conversion_losses(raw, clean)
                    # fixed check: cleaning must never change the case of values (demo: "MS-Excel" -> "ms-excel")
                    from answer_checks import check_case_changed
                    case = check_case_changed(raw, clean)
                    if case:
                        error = ((error + "\n") if error else "") + "Letter case changed:\n" + "\n".join(case) + (
                            "\nNever lower/upper/title-case a column; use merge_case_variants(clean[col]), which keeps "
                            "the most common spelling AS WRITTEN.")
                    if error and attempts >= self.max_fix_attempts:
                        conversion_warning, error = error, None  # keep the cleaning, but say what was lost
            if not error or attempts >= self.max_fix_attempts or code is None:
                break
            attempts += 1
            system, rung = self.clean_fix_prompt(prepared, code, error, tries)  # the error ladder, like questions
            tries.append({"rung": rung, "error": error, "code": code})
            try:
                response = self.generate(system, "Fix the cleaning code. It must define `clean` and `log`.", temperature=0.1)
            except LLMError as e:  # the errors of the tries so far are kept: they are why the retries were needed
                self.log_failure(CLEAN_QUESTION, tries, code, f"LLMError: {e}")
                return {"status": "FAILED", "error": str(e), "code": code, "system": True,
                        "daily_limit": isinstance(e, DailyLimitError), "try_errors": short_errors(tries)}
        if tries:
            self.log_failure(CLEAN_QUESTION, tries, code, error if (error or code is None) else None)
        if error or code is None:
            return {"status": "FAILED", "error": error or "No code returned.", "code": code, "tries": len(tries) + 1,
                    "try_errors": short_errors(tries + [{"rung": "last", "error": error or "No code returned."}])}

        log = fixed_log + [to_plain(x) for x in ns.get("log", []) if isinstance(x, dict)]
        if conversion_warning:
            log.append({"action": "WARNING: " + conversion_warning, "column": "-", "rows_affected": 0})
        self.df = clean.reset_index(drop=True)
        self.df_info = self.describe_df()
        self.cleaning = {"log": log, "code": code, "rows_before": len(raw), "rows_after": len(self.df),
                         "summary": cleaning_summary(raw, self.df)}
        self.notes = ["DATA ALREADY CLEANED (do not clean again): " + "; ".join(
            f"{x.get('column')}: {x.get('action')}" for x in log)] + self.find_data_issues()
        # earlier results were computed on the dirty data, so they no longer count
        self.steps = []
        self.record_step({"question": "Clean the data", "status": "OK", "code": code,
                          "result": f"rows {len(raw)} -> {len(self.df)}; " + "; ".join(
                              f"{x.get('column')}: {x.get('action')} ({x.get('rows_affected')} rows)" for x in log)})
        return {"status": "OK", **self.cleaning}

    def undo_cleaning(self):
        """back to the original data"""
        self.df = self.df_raw.copy()
        self.df_info = self.describe_df()
        self.cleaning = None
        self.notes = self.find_data_issues()
        self.steps = []

    def cleaning_suggestions(self) -> list:
        """what hybrid cleaning would suggest for the loaded data, before anything is applied (no model call):
        [{"id", "kind", "column", "rows_affected", "recommended", "text"}]"""
        if getattr(self, "df_raw", None) is None:
            return []
        import cleaning
        return cleaning.suggestions_for(self.df_raw)

    def _clean_hybrid(self, apply=None) -> dict:
        """fixed safe steps + chosen suggestions, always from the raw table (so a new choice replaces the old)"""
        if self.df is None:
            return {"status": "FAILED", "error": "No data loaded."}
        import cleaning
        raw = self.df_raw
        try:
            r = cleaning.apply(raw, apply)
        except Exception as e:
            return {"status": "FAILED", "error": f"{type(e).__name__}: {e}"}
        self.df = r["clean"]
        self.df_info = self.describe_df()
        log = r["log"]
        self.cleaning = {"log": log, "code": r["code"], "rows_before": len(raw), "rows_after": len(self.df),
                         "summary": cleaning_summary(raw, self.df), "suggestions": r["suggestions"], "mode": "hybrid"}
        self.notes = ["DATA ALREADY CLEANED (do not clean again): " + "; ".join(
            f"{x.get('column')}: {x.get('action')}" for x in log)] + self.find_data_issues()
        skipped = [x for x in r["suggestions"] if not x["applied"]]
        if skipped:  # the analysis should know what was left as it is, e.g. repeated rows that are real orders
            self.notes.append("Cleaning left these as they are (the user did not apply them): "
                              + " ".join(x["text"] for x in skipped))
        self.steps = []
        self.record_step({"question": "Clean the data", "status": "OK", "code": r["code"],
                          "result": f"rows {len(raw)} -> {len(self.df)}; " + "; ".join(
                              f"{x.get('column')}: {x.get('action')} ({x.get('rows_affected')} rows)" for x in log)})
        return {"status": "OK", **self.cleaning}

    def find_data_issues(self) -> list:
        """
        بيفحص أي داتا قبل التحليل ويرجع حقايق للموديل:
        أسماء أعمدة فيها مسافات، أرقام/تواريخ متخزنة كنص، قيم فاضية متنكرة، نفس القيمة بكتابات مختلفة،
        أخطاء إملائية، أصفار في أعمدة الفلوس، أعمدة IDs، تكرار، أعمدة ثابتة، والمدة الزمنية اللي الداتا بتغطيها
        """
        df = self.df
        issues = []
        placeholders = sys.modules["helpers"]._MISSING  # the one "no value" list
        text_dates = {}  # text columns that are dates: their coverage is reported too
        self.mixed_money = {}  # text columns of amounts in 2+ currencies: {col: {sign: n}}
        roles = self.roles_of_columns()  # ONE role per column: every note below reads it, so notes never disagree

        spaced = [c for c in df.columns if isinstance(c, str) and c != c.strip()]
        if spaced:
            issues.append(f"Column names with extra spaces: {spaced}. Use `d.columns = d.columns.str.strip()` first.")

        for col in df.select_dtypes(exclude=["number", "datetime"]).columns:
            text = df[col].dropna().astype(str)
            stripped = text.str.strip()
            fake_missing = int(stripped.str.lower().isin(placeholders).sum())
            if fake_missing:
                found = stripped[stripped.str.lower().isin(placeholders)].value_counts().head(3)
                shown = ", ".join(f"'{k}' x{v}" for k, v in found.items())
                issues.append(f"'{col}' has {fake_missing} placeholder values ({shown}) that pandas does not count "
                              "as missing; count them as missing with `is_missing`.")
            # a code whose letter prefix marks some rows (InvoiceNo "C536379"): never "numbers stored as text"
            marks = code_marker(stripped)
            if marks:
                shown = ", ".join(f"{n:,} start with '{k}'" for k, n in list(marks.items())[:3])
                first = next(iter(marks))
                issues.append(f"'{col}' is a code, not a number: {shown} (a letter marker, often a cancellation, "
                              f"return or credit note). Keep it as text, never pd.to_numeric it (that blanks the marked "
                              f"rows); find them with d['{col}'].astype(str).str.startswith('{first}'), and count "
                              f"distinct '{col}' values (nunique) for 'how many', not rows.")
                continue
            # amounts in 2+ currencies in one column ("$1,200", "£950"): a sum or mean across them means nothing
            mix = sys.modules["helpers"].currency_mix(stripped)
            if mix:
                self.mixed_money[col] = mix
                shown = ", ".join(f"{k} {n:,}" for k, n in list(mix.items())[:4])
                issues.append(f"'{col}' holds amounts in {len(mix)} currencies ({shown}). Never add, average or rank "
                              f"across currencies: filter to one currency (or group by it) and say which one the answer "
                              f"uses and how many rows were left out. There is no exchange rate in the data.")
                continue
            role = roles.get(col, {}).get("role")
            if role == "id" and stripped.str.fullmatch(r"[\d\s()+\-]+").mean() > 0.9:
                continue  # digits that are an ID (zip, phone, customer number): never "convert to numbers"
            # numbers stored as text, also with $ , %
            as_num = pd.to_numeric(stripped.str.replace(r"[$,%\s]", "", regex=True), errors="coerce")
            comma = role == "measure" and sys.modules["helpers"].decimal_comma(stripped)
            if comma:  # "0,90 €": the comma is the decimal point (bakery bk01-bk09)
                as_num = sys.modules["helpers"].to_number(stripped)
            if role == "measure" and len(text) and as_num.notna().mean() > 0.9:
                bad = int(as_num.isna().sum())
                issues.append(f"'{col}' holds numbers stored as text ({bad} values cannot be converted)"
                              + (", written with a DECIMAL COMMA (e.g. '" + str(stripped.iloc[0]) + "')" if comma else "")
                              + f". Convert with to_number(d['{col}']) (it reads $ , %, 1,000"
                              + (" and the decimal comma; never replace the comma by hand" if comma else "")
                              + "), then handle the NaN.")
                continue
            # dates stored as text (must contain digits, so month names like 'December' are not dates)
            if role == "date" and stripped.str.contains(r"\d").mean() > 0.9:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        as_date = pd.to_datetime(stripped, errors="coerce", format="mixed")
                    except (TypeError, ValueError):
                        as_date = pd.to_datetime(stripped, errors="coerce")
                if as_date.notna().mean() > 0.9:
                    # the shape of each value: digit runs -> 9, word runs -> a ("12/1/2010 8:26" -> "9/9/9 9:9")
                    shape = stripped.str.replace(r"\d+", "9", regex=True).str.replace(r"[^\W\d_]+", "a", regex=True)
                    shapes = shape.value_counts(normalize=True)
                    shapes = shapes[shapes >= 0.02]
                    if len(shapes) > 1:
                        ex = [stripped[shape == shapes.index[i]].iloc[0] for i in range(min(3, len(shapes)))]
                        shown = ", ".join(f"'{e}' {shapes.iloc[i]:.0%}" for i, e in enumerate(ex))
                        issues.append(f"'{col}' holds dates stored as text in {len(shapes)} formats ({shown}). "
                                      f"pd.to_datetime without format= reads only one format and blanks the rest: "
                                      f"convert with to_dates(d['{col}']), which reads them all, and keep "
                                      f"result['parsed_check'] = parse_check(d['{col}'], <the dates>).")
                    else:
                        issues.append(f"'{col}' holds dates stored as text. Convert with to_dates(d['{col}']).")
                    text_dates[col] = as_date
                    continue
            # the same category written in different ways: ' United States', 'United  States'
            if text.nunique() <= 50:
                norm = stripped.str.replace(r"\s+", " ", regex=True).str.lower()
                groups = text.groupby(norm).unique()
                variants = {k: list(v) for k, v in groups.items() if len(v) > 1}
                if variants:
                    sample = list(variants.values())[:3]
                    issues.append(f"'{col}' has the same value written in different ways (spaces/case), e.g. {sample}. "
                                  f"Clean with `.str.strip().str.replace(r'\\s+', ' ', regex=True)` before grouping or counting.")
                # likely typos: rare values that are almost identical to a common one ('Decmber' vs 'December')
                counts = norm.value_counts()
                # only for word values: product codes like 'Mountain-200 Black, 42' differ on purpose
                for rare in [v for v in counts[counts <= 2].index if not re.search(r"\d", v)]:
                    close = difflib.get_close_matches(rare, [v for v in counts.index if v != rare and counts[v] > 2], n=1, cutoff=0.85)
                    if close:
                        issues.append(f"'{col}': value '{rare}' looks like a typo of '{close[0]}'. Merge it before grouping.")

        markers = {c: m for c in df.columns if (m := code_marker(df[c]))}
        for col in df.columns:
            name = str(col).strip().lower()
            # C: a column that is partly blank (5-50%; data_check reports 50%+)
            blank = float(is_missing(df[col]).mean()) if len(df) else 0.0
            if 0.05 <= blank < 0.5:
                issues.append(f"'{col}' is blank on {int(round(blank * len(df))):,} rows ({100 * blank:.1f}%): an answer "
                              f"that uses '{col}' (per customer, per group) uses only the rows that have it and says how "
                              f"many were left out.")
            if df[col].nunique(dropna=False) == 1:
                issues.append(f"'{col}' has only one value; ignore it in analysis and models.")
            elif df[col].nunique() == 1 and df[col].isna().any():
                value = df[col].dropna().iloc[0]
                share = round(df[col].isna().mean() * 100, 1)
                issues.append(f"'{col}' has one value ('{value}') and {share}% blanks: a blank most likely means "
                              f"NOT '{value}' (only the exception was labelled). Treat blanks as 'Not {value} "
                              f"(assumed)', say it is an assumption, and never fill them with '{value}'.")
                continue
            r = roles.get(col, {})
            looks_like_id = r.get("role") == "id"
            if r.get("role") == "text":
                issues.append(f"'{col}' is free text (different on every row): never group by it or use it as a "
                              f"model feature; search it with .str.contains(..., case=False).")
            elif looks_like_id and not r.get("sure", True):
                issues.append(f"'{col}' is probably an ID (plain digits, different values on most rows): never "
                              f"average it or use it as a feature. If it is really an amount, convert it with "
                              f"to_number(d['{col}']) and say so.")
            elif looks_like_id and df[col].nunique() == len(df) and not pd.api.types.is_numeric_dtype(df[col]):
                issues.append(f"'{col}' is unique per row (an ID); never use it as a model feature.")
            elif looks_like_id:
                distinct, filled = int(df[col].nunique()), int(df[col].notna().sum())
                issues.append(f"'{col}' is an identifier: never average it, correlate it or use it as a feature"
                              + (f"; {distinct:,} distinct values on {filled:,} rows, so one value spans many rows "
                                 f"(normal for a customer, order or product). For 'how many', count distinct values "
                                 f"(nunique), not rows." if distinct < filled else "."))
            # zeros / negatives in money columns are usually data-entry errors
            if pd.api.types.is_numeric_dtype(df[col]) and (re.search(r"cost|price|revenue|amount|sales|profit", name) or name_says("money", col)) \
                    and not looks_like_id:
                zeros, neg = int((df[col] == 0).sum()), int((df[col] < 0).sum())
                can_be_negative = re.search(r"profit|\bbalance\b|\bnet\b|\bchange|ربح|ارباح|صافي|رصيد|تغير", name_norm(col))
                if zeros and not can_be_negative:
                    issues.append(f"'{col}' has {zeros} zero values, probably missing data; exclude or fix them before averages.")
                if neg and not can_be_negative:
                    issues.append(f"'{col}' has {neg} negative values; check them.")
            if pd.api.types.is_numeric_dtype(df[col]) and not looks_like_id and \
                    (re.search(r"quantit|qty|units|pieces|items|volume|count|sold", name) or name_says("qty", col)
                     or name_says("count", col) or re.search(r"مباع|حجم", name_norm(col))):
                neg = df[col] < 0
                if neg.any():
                    why = ""
                    for other, marks in markers.items():  # the same rows as a letter-marked code (cancellations)
                        k = next(iter(marks))
                        on = int((neg & df[other].astype(str).str.strip().str.startswith(k)).sum())
                        if on:
                            why = f"; {on:,} of them are on rows whose '{other}' starts with '{k}'"
                    issues.append(f"'{col}' has {int(neg.sum()):,} negative values ({100 * neg.mean():.1f}%): returns, "
                                  f"cancellations or corrections{why}. Say whether an answer keeps them (net totals) or "
                                  f"leaves them out ('sold', 'bought', top items).")

        from answer_checks import price_kind, price_note  # a price that already includes the quantity (Chipotle cp01)
        try:
            self.price_info = price_kind(df)
        except Exception:
            self.price_info = None
        if self.price_info:
            issues.append(price_note(self.price_info))
        from answer_checks import quantity_info, quantity_note  # one row can hold several items (cp05 / cp06)
        try:
            self.qty_info = quantity_info(df)
        except Exception:
            self.qty_info = {}
        if self.qty_info:
            issues.append(quantity_note(self.qty_info))

        dups = int(df.duplicated().sum())
        if dups:
            issues.append(f"The data has {dups} fully duplicated rows. Count them when asked, but do not drop them in "
                          "an analysis (only the cleaning step removes them), so every answer uses the same rows.")

        # how much time the data covers: forecasts beyond it are unreliable
        dated = {c: df[c] for c in df.select_dtypes(include="datetime").columns}
        dated.update(text_dates)
        for col, dates in dated.items():
            dates = dates.dropna()
            if dates.empty:
                continue
            start, end = dates.min(), dates.max()
            days = (end - start).days + 1
            issues.append(f"'{col}' covers only {days} days ({start.date()} to {end.date()})." if days < 730 else
                          f"'{col}' covers {days} days ({start.date()} to {end.date()}).")
            # D: a month the data starts or stops inside is not comparable with full months. Only for dates with
            # real days: year-only or month-only values ("2017" -> 1 Jan) sit on the 1st and say nothing about it
            day_level = float((dates.dt.day != 1).mean()) >= 0.7
            if days >= 60 and day_level:
                for when, day, edge in (("first", start, start.replace(day=1)),
                                        ("last", end, end + pd.offsets.MonthEnd(0))):
                    if day.normalize() != edge.normalize():
                        span = (day.days_in_month - day.day + 1) if when == "first" else day.day
                        issues.append(f"'{col}': the {when} month ({day.strftime('%Y-%m')}) has data for only {span} of "
                                      f"{day.days_in_month} days: its total is not comparable with full months. "
                                      f"over_time marks it partial=True; leave it out of trends and forecasts "
                                      f"or say it is partial, never call it a drop or a rise.")

        # the fixed data check (data_check): small-group cutoff, list columns, mostly-missing columns, leakage
        target = self.guess_target()
        self.data_check = data_check(df, target)
        issues += self.no_dates_note(df)
        # values of another kind in a column (fixed list; the model check adds more on the first question)
        from answer_checks import column_values, find_odd_values, odd_value_notes
        try:
            self.odd_seen = column_values(df)
            self.odd_values = find_odd_values(df)
        except Exception:  # a check never stops the data from loading
            self.odd_values, self.odd_seen = {}, {}
        self._odd_key = None  # the model check runs again for this data
        plan = getattr(self, "table_plan", None)  # several sheets/files: where the rows and columns came from
        return (multi_table.notes_for_model(plan) if plan else []) + issues + \
            data_check_notes(self.data_check, target) + odd_value_notes(self.odd_values)

    @staticmethod
    def no_dates_note(df) -> list:
        """data with no calendar dates says so up front (demo run 10: "0 internships in every month of 2025" from a
        column of "3 days ago"): month / year / trend questions are answered with cannot_answer"""
        if df is None or len(df.select_dtypes(include="datetime").columns):
            return []
        relative = []
        for col in df.select_dtypes(exclude=["number", "datetime"]).columns:
            v = df[col].dropna().astype(str).head(500)
            if not len(v):
                continue
            if v.str.contains(r"\d").mean() > 0.5 and pd.to_datetime(v, errors="coerce", format="mixed").notna().mean() > 0.9:
                return []  # dates stored as text: they can be converted
            if v.str.contains(r"\bago\b|\btoday\b|\byesterday\b|\bjust now\b|منذ|اليوم|أمس", case=False).mean() > 0.3:
                relative.append(str(col))
        return [("This data has no calendar dates" + (f" ({', '.join(relative)} holds relative times such as '3 days ago', "
                 "not dates)" if relative else "") + ": questions by month, year or trend over time cannot be answered by "
                 "date. Return cannot_answer (rule 11) with what CAN be measured instead.")]

    def run_clean_code(self, response: str, prepared):
        """runs the cleaning code like the analysis code: checked, then in the sandbox (no keys, no files).
        Returns (code, {"clean": DataFrame, "log": [...]}, error). `clean` comes back as JSON text and
        only if every cell is data (sandbox.data_only_problems), so the table can always be saved for
        the analysis runs (demo run 5: "cannot pickle 'module' object" on the first question)."""
        if not self.sandbox:  # old way, inside the app (only for debugging)
            code, ns, error = self.run_code(response, {"df": prepared.copy()})
            if code is not None and not error and isinstance(ns.get("clean"), pd.DataFrame):
                attrs = data_only_problems(ns["clean"], skip=list(ns["clean"].columns))
                clean, joined, list_problems, list_cols = join_list_columns(without_attrs(ns["clean"]))
                problems = attrs + list_problems + data_only_problems(clean, skip=list_cols)
                if problems:
                    error = "DataError: `clean` holds values that are not data:\n- " + "\n- ".join(problems)
                else:
                    ns["clean"] = clean
                    ns["log"] = [x for x in ns.get("log", []) if isinstance(x, dict)] + joined
            return code, ns, error
        code = extract_code(response)
        if code is None:
            return None, None, None
        problems = check_code(code)
        if problems:
            return code, {}, ("SafetyError: this code was not run because:\n- " + "\n- ".join(problems)
                              + "\nUse only pandas/numpy and the preloaded helpers on `df`.")
        out = run_sandboxed(code, prepared, timeout=self.code_timeout, memory_mb=self.code_memory_mb, mode="clean")
        try:
            if out["error"]:
                warning_text = "\n".join(f"WARNING: {w}" for w in out["warnings"])
                return code, {}, f"{warning_text}\n{out['error']}".strip()
            return code, {"clean": out["clean"], "log": out["log"]}, None
        finally:
            cleanup(out)

    def run_code(self, response: str, local_vars: dict):
        """runs the ```python block of a response; returns (code, namespace, error with warnings)"""
        code = extract_code(response)
        if code is None:
            return None, None, None
        local_vars = {"pd": pd, "np": np, **helper_functions(), **local_vars}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                exec(code, local_vars)
                error = None
            except Exception:
                error = traceback.format_exc(limit=3)
        if error:
            warning_text = "\n".join(f"WARNING: {w.category.__name__}: {w.message}" for w in caught)
            error = f"{warning_text}\n{error}".strip()
        return code, local_vars, error

    def execute_code(self, response: str):
        """
        استخراج وتنفيذ الكود من رد الموديل
        بيرجع (code, output, error) والـ error فيه الـ traceback كامل + التحذيرات
        """
        # استخراج الكود من الرد
        code = extract_code(response)
        if code is None:
            return None, None, None
        self.last_chart = None
        self.last_struct = None  # `result` as data (sandbox.to_struct), read by the checks and the explainer

        # layer 1: read the code before running it; a blocked line goes back to the fixer like an error
        problems = check_code(code)
        if problems:
            return code, None, ("SafetyError: this code was not run because:\n- " + "\n- ".join(problems)
                                + "\nUse only pandas/numpy/matplotlib/seaborn/scipy/sklearn/xgboost/shap "
                                  "on `df`; do not read files, import os/sys/subprocess or use the network.")
        # quoted values checked against the data before running (answer_checks.value_literal_fixes): other capital
        # letters or spaces are fixed here, a value that is not in the data goes to the one retry as a hint
        self.last_warnings = []
        code, self.last_value_fixes, self.value_hints = self.check_values(code)
        if not self.sandbox:  # old way, inside the app (only for debugging)
            return self._execute_in_process(code)
        # layer 2: a separate process with no secrets, a time limit and a memory limit
        out = run_sandboxed(code, self.df, timeout=self.code_timeout, memory_mb=self.code_memory_mb)
        self.last_struct = out.get("struct")
        self.last_warnings = out.get("warnings") or []
        try:
            warning_text = "\n".join(f"WARNING: {w}" for w in out["warnings"])
            if out["error"]:
                return code, None, f"{warning_text}\n{out['error']}".strip()
            output = ""
            if out["chart"]:
                self.chart_count += 1
                os.makedirs(self.chart_dir, exist_ok=True)
                chart_file = os.path.join(self.chart_dir, f"chart_{self.chart_count}.png")
                shutil.copy(out["chart"], chart_file)
                self.last_chart = chart_file
                output += f"تم حفظ الرسم في {chart_file}\n"
            if not out["chart"] and _empty(out["output"]):
                printed = (out.get("printed") or "").strip()
                seen = (f"\nYour code printed this, but print() is not the answer:\n{printed}" if printed else "")
                return code, None, (f"{warning_text}{seen}\nEmptyResult: the code ran but `result` is empty or not "
                                    f"set ({str(out['output'])[:80]!r})."
                                    + (" Now set `result` from the printed values above." if printed else "")).strip()
            return code, output + (out["output"] or ""), None
        finally:
            cleanup(out)

    def _execute_in_process(self, code: str):
        """the original runner: exec() inside the app. Faster, but the code shares your secrets and files."""
        plt.close("all")
        os.makedirs(self.chart_dir, exist_ok=True)
        local_vars = {"df": self.df.copy(), "pd": pd, "np": np, "plt": plt, **helper_functions()}
        _set_cutoff(self.df)
        real_close, real_show = plt.close, plt.show
        plt.close = plt.show = lambda *a, **k: None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                exec(code, local_vars)
                error = None
            except Exception:
                error = traceback.format_exc(limit=3)
            finally:
                plt.close, plt.show = real_close, real_show
        warning_text = "\n".join(f"WARNING: {w.category.__name__}: {w.message}" for w in caught)
        self.last_warnings = [f"{w.category.__name__}: {w.message}" for w in caught]
        if error:
            return code, None, f"{warning_text}\n{error}".strip()
        output = ""
        if plt.get_fignums():
            from helpers import fix_chart_order
            fix_chart_order()
            self.chart_count += 1
            chart_file = os.path.join(self.chart_dir, f"chart_{self.chart_count}.png")
            plt.savefig(chart_file, bbox_inches="tight", dpi=120)
            self.last_chart = chart_file
            output += f"تم حفظ الرسم في {chart_file}\n"
        result = local_vars.get("result")
        if result is not None and not isinstance(result, matplotlib.artist.Artist):
            output += str(to_plain(result))
            try:
                self.last_struct = to_struct(result)
            except Exception:
                self.last_struct = None
        return code, output, None

    def add_to_history(self, role: str, content: str):
        """حفظ الرسائل مع التحكم في العدد"""
        self.history.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
        if len(self.history) > self.max_history:
            self.history.pop(0)

    def export_session(self, filename: str = "analysis_session.json"):
        """تصدير الجلسة الحالية لسجل JSON"""
        session_data = {
            "timestamp": datetime.now().isoformat(),
            "model": self.model,
            "conversation": self.history,
            "data_source": getattr(self, "data_source", None),
            "steps": self.steps,
            "data_notes": self.notes,
            "data_info": self.df_info
        }
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(session_data, f, ensure_ascii=False, indent=4)
        print(f"تم حفظ الجلسة في {filename}")

    def load_session(self, filename: str = "analysis_session.json") -> int:
        """بيرجع الخطوات المحفوظة من آخر تشغيل على نفس الداتا، عشان التقرير يشوف كل الأسئلة"""
        if not os.path.exists(filename):
            return 0
        with open(filename, encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("data_source") != getattr(self, "data_source", None):
            return 0  # different dataset: never mix its results into this report
        self.steps = saved.get("steps", [])
        return len(self.steps)

    def record_step(self, step: dict):
        """re-asking a question replaces its old result instead of adding a duplicate"""
        self.steps = [s for s in self.steps if s["question"] != step["question"]]
        self.steps.append(step)

    def _call_groq(self, model: str, system: str, user: str, temperature: float) -> str:
        """one call to one Groq model. Raises QuotaUsed (daily limit), ModelUnavailable (no such model,
        key rejected) or LinkFailed (too large, empty, not responding): generate() then tries the next model."""
        if self.client is None:
            raise ModelUnavailable("no GROQ_API_KEY")
        last_error = ""
        effort = None  # gpt-oss models "think" first; after an empty reply we ask them to think less
        # Groq counts prompt + max answer length against the per-minute limit, and some models
        # default to a very long answer, so the answer length is set and shrunk if still too large
        max_out = 4000
        for attempt in range(4):
            try:
                body = {"max_completion_tokens": max_out}
                if effort:
                    body["reasoning_effort"] = effort
                extra = {"extra_body": body}
                completion = self.client.chat.completions.create(
                    timeout=STEP_TIMEOUT.get(getattr(self, "role", "code"), 120),
                    model=model,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}],
                    temperature=temperature,
                    **extra,
                )
                choice = completion.choices[0]
                # Qwen-style models may put their thinking inside <think>...</think>: keep only the answer
                content = re.sub(r"<think>.*?(</think>|$)", "", choice.message.content or "", flags=re.DOTALL).strip()
                if content:
                    return content
                # empty text: usually the hidden reasoning used up the whole answer (finish_reason "length")
                last_error = f"empty reply (finish_reason={getattr(choice, 'finish_reason', '?')})"
                if "gpt-oss" in model:
                    effort = "low"
                elif "qwen" in model:
                    effort = "none"
                continue
            except RateLimitError as e:
                last_error = str(e)
                if "tokens per day" in last_error or "(TPD)" in last_error or "requests per day" in last_error:
                    raise QuotaUsed(f"daily Groq limit used up", reset_seconds(last_error, 3600))
                if "Request too large" in last_error:
                    nums = re.search(r"Limit (\d+), Requested (\d+)", last_error)
                    if nums:  # shrink the allowed answer length so prompt + answer fits the limit
                        limit, requested = int(nums.group(1)), int(nums.group(2))
                        new_max = max_out - (requested - limit) - 300
                        if new_max >= 800:
                            max_out = new_max
                            continue
                    break  # the prompt itself is over the limit: waiting does not help
                wait = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", last_error)
                seconds = (int(wait.group(1) or 0) * 60 + float(wait.group(2)) + 1) if wait else 15 * (attempt + 1)
                if seconds > SHORT_WAIT:  # a per-minute limit: the next model of the chain answers now
                    raise QuotaUsed(f"per-minute Groq limit, free again in {seconds:.0f}s", seconds)
                print(f"   (Groq rate limit, waiting {seconds:.0f}s...)")
                self.waited_s = getattr(self, "waited_s", 0) + seconds
                time.sleep(seconds)
            except APITimeoutError:
                raise QuotaUsed(f"`{model}` did not answer within "
                                f"{STEP_TIMEOUT.get(getattr(self, 'role', 'code'), 120)}s", SLOW_SKIP)
            except APIError as e:
                last_error = str(e)
                if "model_not_found" in last_error or "does not exist" in last_error or "decommissioned" in last_error:
                    raise ModelUnavailable(f"`{model}` is not available on your Groq account")
                if "invalid_api_key" in last_error or "Invalid API Key" in last_error:
                    raise ModelUnavailable("Groq rejected the API key")
                if "Request too large" in last_error:
                    nums = re.search(r"Limit (\d+), Requested (\d+)", last_error)
                    if nums:
                        limit, requested = int(nums.group(1)), int(nums.group(2))
                        new_max = max_out - (requested - limit) - 300
                        if new_max >= 800:
                            max_out = new_max
                            continue
                    break
                time.sleep(3)
            except Exception as e:
                raise LinkFailed(f"{type(e).__name__}: {e}")
        if "Request too large" in last_error:
            nums = re.search(r"Limit (\d+), Requested (\d+)", last_error)
            detail = f" (limit {nums.group(1)}, needed {nums.group(2)} tokens)" if nums else ""
            raise LinkFailed(f"request too large for `{model}` on the Groq free tier{detail}")
        if last_error.startswith("empty reply"):
            raise LinkFailed(f"`{model}` returned an empty answer 4 times ({last_error})")
        raise LinkFailed(f"Groq is not responding after 4 tries: {last_error[:200]}")

    def call_link(self, link: str, system: str, user: str, temperature: float = 0.3) -> str:
        """one call to one model of a chain ("provider:model", see llm_router.py)"""
        provider, model = split_link(link)
        if provider == "groq":
            return self._call_groq(model, system, user, temperature)
        key = provider_key(provider)
        if not key:
            raise ModelUnavailable(f"no {' or '.join(PROVIDERS[provider]['keys'])}")
        return call_compatible(provider, model, key, system, user, temperature,
                               timeout=STEP_TIMEOUT.get(getattr(self, "role", "code"), 120))

    def model_lists(self) -> dict:
        """each provider's live model list, read once per session ({provider: [models]}, None = no key or
        the list could not be read). Patterns in the chains are matched against it (llm_router.resolve)."""
        if getattr(self, "_model_lists", None) is None:
            lists = {}
            for provider in PROVIDERS:
                key = self.groq_key if provider == "groq" else provider_key(provider)
                try:
                    lists[provider] = list_models(provider, key) if key else None
                except Exception:
                    lists[provider] = None
            self._model_lists = lists
        return self._model_lists

    def chain_of(self, role: str) -> list:
        """the models of a step, best first, patterns turned into real names; self_check_model (if set)
        goes first for the review step"""
        links = list(self.chains.get(role) or self.chains["code"])
        if any("*" in x for x in links):
            links = resolve(links, self.model_lists())
        if role == "review" and self.self_check_model:
            first = as_link(self.self_check_model)
            links = [first] + [x for x in links if x != first]
        avoid = getattr(self, "avoid_links", None) or set()
        if avoid:  # another_model(): the model that already missed the problem goes last
            links = [x for x in links if x not in avoid] + [x for x in links if x in avoid]
        return links

    @contextmanager
    def another_model(self, role: str):
        """the calls inside use the NEXT model of the step's chain: the one that answered `role` last goes to
        the end (a retry that repeats the same problem gets a fresh pair of eyes once)"""
        last = (getattr(self, "last_link", None) or {}).get(role)
        saved = getattr(self, "avoid_links", None) or set()
        self.avoid_links = saved | ({last} if last else set())
        try:
            yield
        finally:
            self.avoid_links = saved

    def link_ready(self, link: str, now: float = None) -> bool:
        provider, _ = split_link(link)
        if link in self.unavailable or self.exhausted.get(link, 0) > (now or time.time()):
            return False
        return bool(self.client) if provider == "groq" else bool(provider_key(provider))

    @contextmanager
    def using(self, role: str):
        """run the calls inside with the model chain of `role` ("code", "explain", "review");
        self.model shows the first model that is ready"""
        saved = (self.role, self.model)
        self.role = role
        first = next((x for x in self.chain_of(role) if self.link_ready(x)), None)
        if first:
            self.model = split_link(first)[1]
        try:
            yield
        finally:
            self.role, self.model = saved

    def generate(self, system: str, user: str, temperature: float = 0.3) -> str:
        """
        إرسال طلب واحد للموديل: برومبت الدور + الرسالة
        كل دور بيشوف تعليماته هو بس، مش التاريخ كله
        One call for the current step (self.role): the first model of its chain that answers. A model whose
        limit is used up is skipped until its reset time; a missing model or key for the session.
        The code step uses strong coding models ONLY: when they are all used up, it stops honestly.
        """
        self.llm_calls = getattr(self, "llm_calls", 0) + 1
        system, user = privacy.scrub_text(system), privacy.scrub_text(user)  # last net: emails / phones in free text
        role = getattr(self, "role", "code")
        links = self.chain_of(role)
        for _round in range(MAX_WAIT_ROUNDS + 1):
            text, tried, quota_only = self._try_chain(role, links, system, user, temperature)
            if text is not None:
                return text
            now = time.time()
            waits = [self.exhausted[x] - now for x in links if self.exhausted.get(x, 0) > now]
            # every model is only busy for a short while (per-minute limits): wait for the first one
            if waits and quota_only and min(waits) <= MAX_SHORT_WAIT and _round < MAX_WAIT_ROUNDS:
                seconds = max(1.0, min(waits) + 1)
                print(f"   (every model of the {role} step is at its per-minute limit; waiting {seconds:.0f}s...)")
                self.waited_s = getattr(self, "waited_s", 0) + seconds
                time.sleep(seconds)
                continue
            break
        return self._chain_failed(role, links, tried, quota_only)

    def _try_chain(self, role: str, links: list, system: str, user: str, temperature: float):
        """one pass over the chain: (text or None, what failed, only limits failed?)"""
        tried, quota_only, gone = [], True, 0
        for link in links:
            if not self.link_ready(link):
                continue
            if len(tried) - gone >= self.max_tries_per_call:  # a missing model does not use up the tries  # a bad day: stop instead of trying model after model
                tried.append(f"stopped after {len(tried)} models")
                break  # quota_only stays: if every model was only busy, generate() may still wait for the first
            try:
                text = self.call_link(link, system, user, temperature)
            except QuotaUsed as e:
                self.exhausted[link] = time.time() + e.seconds
                tried.append(f"{link}: {e}")
                continue
            except ModelUnavailable as e:  # gone for this session (skipped from now on): it never cancels a short
                self.unavailable.add(link)  # wait for a model that is only at its limit (bakery bk07: a 404 on
                tried.append(f"{link}: {e}")  # OpenRouter stopped a 16 s wait for Groq)
                gone += 1
                continue
            except LinkFailed as e:
                tried.append(f"{link}: {e}")
                quota_only = False
                continue
            used = self.models_used.setdefault(role, [])
            if link not in used:
                used.append(link)
            if not isinstance(getattr(self, "last_link", None), dict):
                self.last_link = {}
            self.last_link[role] = link
            if tried:
                print(f"   (fallback: {role} step answered by {link} after {len(tried)} model(s) failed)")
            return text, tried, quota_only
        return None, tried, quota_only

    def _chain_failed(self, role: str, links: list, tried: list, quota_only: bool):
        now = time.time()
        waits = [self.exhausted[x] - now for x in links if self.exhausted.get(x, 0) > now]
        strict = (" Code is written only by strong coding models, so the agent does not fall back to a weaker one."
                  if role == "code" else "")
        if waits and quota_only and min(waits) > MAX_SHORT_WAIT:
            m = int(min(waits) // 60)
            raise DailyLimitError(f"Every model of the {role} step is used up or busy (limit reached, overloaded "
                                  f"or too slow: {', '.join(split_link(x)[1] for x in links)}).{strict} The first one is free "
                                  f"again in about {m // 60}h{m % 60:02d}m. Add another key (GEMINI_API_KEY, "
                                  "OPENROUTER_API_KEY) or wait.")
        raise LLMError(f"No model could answer the {role} step.{strict} "
                       + ("; ".join(tried) if tried else "No model of its chain has a key: set GROQ_API_KEY, "
                          "GEMINI_API_KEY or OPENROUTER_API_KEY."))

    # ---------- long-term memory (ChromaDB) ----------
    def enable_memory(self, path: str = "agent_memory", user=None, private: bool = False,
                      owner: bool = False) -> str:
        """turns on memory of approved answers; needs  pip install chromadb
        private=False, user=None: one memory on this computer (your own local use)
        private=True: a web page visitor. user=None -> memory for this tab only;
                      user="hf name" -> that user's own memory (Supabase when set up)"""
        try:
            from agent_memory import CodeMemory, make_memory
            if private or user:
                self.memory, label = make_memory(user, path, owner)
            else:
                self.memory, label = CodeMemory(path), "Memory on"
            self.memory.add_secret(getattr(self.client, "api_key", ""))
            return f"{label} ({self.memory.count()} answers remembered)"
        except Exception as e:  # chromadb not installed, or the embedding model could not download
            self.memory = None
            return f"Memory is off ({type(e).__name__}: {e})"

    def memory_examples(self, question: str) -> str:
        """similar approved answers for the CODE prompt ("" when memory is off or nothing matches),
        plus the training lessons of similar questions (only with --learn)"""
        lessons = self.lesson_text(question, "code")
        if not self.memory or self.df is None:
            return lessons
        try:
            text = self.memory.examples(question, self.df.columns)
        except Exception:
            return lessons  # memory must never break an answer
        return ("\n\n" + text if text else "") + lessons

    # ---------------------------------------------------------------- training lessons (dev_lessons.py)
    def enable_lessons(self, store=None, model_notes: bool = True) -> str:
        """development runs only (make_demo.py / eval.py --learn): learn from logic mistakes"""
        from dev_lessons import LessonBook
        self.lessons = LessonBook(store, model_notes=self.lesson_note if model_notes else None)
        return self.lessons.summary()

    def start_question(self) -> None:
        self.lesson_events, self.lessons_shown = [], []
        self.code_lessons = []  # the lessons shown to this question's first code prompt (reused by every retry)
        self.clean_lessons = []  # the same for the cleaning code

    def lesson_event(self, kind: str, reason_key: str, reason: str, approach: str = "", fix: str = None) -> None:
        if self.lessons is not None:
            self.lesson_events.append({"kind": kind, "reason_key": reason_key, "reason": reason,
                                       "approach": approach or "", "fix": fix})

    def lesson_text(self, question: str, step: str) -> str:
        if self.lessons is None or self.df is None:
            return ""
        try:
            found = self.lessons.matching(question, self.df.columns, step)
        except Exception:
            return ""
        self.lessons_shown += [les["id"] for les in found]
        if step == "code":
            setattr(self, "clean_lessons" if question == CLEAN_QUESTION else "code_lessons", list(found))
        return self.lessons.prompt_text(found, step)

    def retry_lessons(self, clean: bool = False) -> str:
        """the SAME lessons the first code prompt of this question showed, for every retry prompt: a retry that
        fixes one thing must not undo a learned rule the first try followed (learning loop: the retry went
        back to the look-alike column). Not matched again, so the rules stay the same within one question."""
        found = getattr(self, "clean_lessons" if clean else "code_lessons", None) or []
        if self.lessons is None or not found:
            return ""
        try:
            text = self.lessons.prompt_text(found, "code")
        except Exception:
            return ""
        return re.sub(r"^\n## Lessons from earlier runs[^\n]*", "\n## Lessons from earlier runs: these STILL APPLY to "
                      "this fix (fix the problem above without breaking them)", text, count=1)

    def lesson_note(self, lesson: dict) -> str:
        """the optional model note: why this approach failed for this question, one sentence, no numbers"""
        system = ("A data analysis step failed a fixed check. In ONE short sentence with no numbers, say what in "
                  "this question or data made the approach wrong. Do not repeat the check's words.\n"
                  f"Question: {lesson['question']}\nFixed reason: {lesson['reason']}\n"
                  f"Failed code:\n{lesson['failed_approach'][:1500]}\n"
                  + (f"Code that worked:\n{lesson['fix'][:1500]}\n" if lesson.get("fix") else ""))
        with self.using("review"):
            return self.generate(system, "One sentence.", temperature=0.0)

    def finish_lessons(self, question: str, answer: dict, correct=None, eval_detail: str = "",
                       learn: bool = True):
        """after one question of a --learn run: score the lessons shown, save the new ones.
        correct=False (eval graded it wrong) adds an "eval" lesson. learn=False: a held-out question.
        System failures (status ERROR: limits, network...) change nothing."""
        if self.lessons is None or self.df is None or not answer or answer.get("status") == "ERROR":
            return None
        events = list(self.lesson_events)
        if correct is False and answer.get("status") == "OK":
            events.append({"kind": "eval", "reason_key": "eval_wrong", "approach": answer.get("code") or "",
                           "reason": "eval graded the answer wrong: " + str(eval_detail)[:300], "fix": None})
        passed = answer.get("status") == "OK" and correct is not False
        try:
            out = self.lessons.record(events, question, self.df.columns, self.lessons_shown, passed, learn)
        except Exception as e:  # the lesson store must never break a run
            return {"error": f"{type(e).__name__}: {e}"}
        return {"shown": list(dict.fromkeys(self.lessons_shown)), **out}

    def remember(self, question: str) -> bool:
        """👍: a person approved this answer; it is preferred over automatic memories"""
        step = next((s for s in self.steps if s["question"] == question and s["status"] == "OK"), None)
        if not self.memory or not step or not step.get("code"):
            return False
        return self.memory.add(question, step["code"], self.df.columns, str(step.get("result", "")),
                               level="approved")

    def share(self, question: str) -> bool:
        """owner only: offer this answer's method to everyone, without its result or data values"""
        step = next((s for s in self.steps if s["question"] == question and s["status"] == "OK"), None)
        if not self.memory or not step or not step.get("code"):
            return False
        try:
            return self.memory.share(question, step["code"], self.df.columns)
        except Exception:
            return False

    def reject(self, question: str) -> None:
        """👎: never reuse this answer"""
        if self.memory and self.df is not None:
            self.memory.forget(question, self.df.columns)
        if getattr(self, "last_auto", None) == question:
            self.last_auto = None

    def learn(self, question: str, r: dict) -> bool:
        """
        saves an answer WITHOUT asking the user, but only when automatic checks say it is trustworthy:
        it ran on the first try, the result is not empty, there were no warnings, and at least 80% of
        the numbers in the explanation really appear in the result. Saved as "auto" (below 👍 answers).
        """
        self.last_auto = None
        if not self.memory or r.get("type") != "analysis" or r.get("status") != "OK" or r.get("reliable") is False:
            return False
        output, code = str(r.get("result") or ""), r.get("code") or ""
        if (r.get("attempts", 1) != 1 or not output.strip() or not code or "WARNING" in output
                or "cannot_answer" in output or r.get("checks")
                or numbers_supported(r.get("explanation", ""), output) < 0.8):
            return False
        try:
            if not self.memory.add(question, code, self.df.columns, output, level="auto"):
                return False  # a key was found in it, or a person already approved this one
        except Exception:
            return False  # memory must never break an answer
        self.last_auto = question
        return True

    def data_symbols(self) -> set:
        """the currency symbols this data writes (cached per data): none means no $ / £ in any answer"""
        if self.df is None:
            return set()
        key = (id(self.df), len(self.df))
        if getattr(self, "_sym_key", None) != key:
            self._sym_key, self._syms = key, sys.modules["helpers"].data_currency(self.df)
        return self._syms

    def quick_checks(self, answer: dict) -> list:
        """fast rule checks on every answer (invented dates, leaked result keys, file paths,
        impossible percentages). An answer with a problem is never auto-saved to memory."""
        try:
            from answer_checks import live_checks
            return live_checks(answer, list(self.df.columns) if self.df is not None else [],
                               len(self.df) if self.df is not None else None)
        except Exception:
            return []  # checks must never break an answer

    def check_rephrase(self, question: str) -> None:
        """
        if the user asks almost the same thing again right after an auto-saved answer, that answer
        probably did not satisfy them: remove it from memory (a silent 👎)
        """
        last = getattr(self, "last_auto", None)
        if not self.memory or not last or self.df is None or question.strip().lower() == last.strip().lower():
            return
        try:
            hit = self.memory.closest(question, self.df.columns)
            if hit and hit[0] == last and hit[1] < 0.15:  # almost the same question again
                self.memory.forget(last, self.df.columns)
        except Exception:
            pass
        self.last_auto = None

    def answer_language(self, text: str = "") -> str:
        """Arabic/English as chosen; in Auto mode, follow the language of the user's own question"""
        if self.language != "Auto":
            return self.language
        if text and not self.auto_running:  # auto-plan questions are not the user's words
            self.last_user_language = "Arabic" if ARABIC_LETTERS.search(text) else "English"
        return self.last_user_language

    # ---------- helpers that fill the prompts ----------
    def notes_text(self) -> str:
        return "\n".join(f"- {n}" for n in self.notes) or "- none found"

    def previous_text(self, last: int = 3) -> str:
        ok = [s for s in self.steps if s["status"] == "OK"][-last:]
        return "\n".join(f"- Q: {s['question']}\n  Result: {s['result'][:500]}" for s in ok) or "- none yet"

    def steps_text(self, steps=None) -> str:
        steps = self.steps if steps is None else steps
        return "\n\n".join(
            f"Q{i} | {s['question']} | {s['status']}" + (" [has chart]" if s.get("chart") else "")
            + f"\n{s['result'][:1500]}"
            for i, s in enumerate(steps, 1)
        ) or "No steps yet."

    # ---------- the 4 roles ----------
    def ask(self, user_input: str) -> dict:
        """one question through THE flow (agent_graph.py: route -> code -> fix ladder -> check -> self-check
        -> explain). The app, make_demo, eval and the tests all come here, so a score always measures the
        path users get. A failed model call comes back as status ERROR instead of a fake answer."""
        from agent_graph import build_graph  # agent_graph imports this module
        if getattr(self, "_graph", None) is None:
            self._graph = build_graph(self)
        self.llm_calls, self.waited_s, self.check_calls, self.check_s, t0 = 0, 0, 0, 0, time.time()
        self.models_used, self.last_rule_groups = {}, None
        self.repeat_problem = []  # a problem a check still found after the retry with another model (gates the answer)
        self.retry_stats = {"retries": 0, "repeats": []}  # retries, and those that returned the code unchanged
        self.start_question()
        self.check_column_roles()  # once per data, only if a column is unsure: an ID or an amount? (cached)
        self.check_odd_values()  # once per data: values of another kind (one small cached model call)
        try:
            self.check_rephrase(user_input)
            path, answer = [], None
            for update in self._graph.stream({"question": user_input}):  # one update per node that ran
                for node, changes in update.items():
                    path.append(node)
                    if changes and "answer" in changes:
                        answer = changes["answer"]
            answer["models"] = dict(self.models_used)  # which model wrote the code, the answer, the review
            answer["retries"] = dict(getattr(self, "retry_stats", None) or {"retries": 0, "repeats": []})
            # where the time went: model calls (code, fixes, explain, wording rewrite) and rate-limit waits
            answer.update({"llm_calls": self.llm_calls, "waited_s": round(self.waited_s, 1),
                           "seconds": round(time.time() - t0, 1), "path": path,
                           "self_check_calls": self.check_calls, "self_check_s": round(self.check_s, 1)})
            answer["checks"] = self.quick_checks({**answer, "question": user_input})  # rule checks, no LLM
            answer["memory"] = "auto" if self.learn(user_input, answer) else "not_saved"
            if answer.get("status") == "FAILED":
                self.report_error("code", answer.get("result") or "")
            return answer
        except LLMError as e:
            self.report_error("model call", f"{type(e).__name__}: {e}")
            return {"type": "error", "status": "ERROR", "explanation": f"⚠️ {e}", "code": "",
                    "result": "", "chart": None, "attempts": 0,
                    "daily_limit": isinstance(e, DailyLimitError)}

    ODD_PROMPT = """You check the columns of a data table. For each column below you get its name and its most
common values. List ONLY values that are a different KIND of thing than most values of that column: a work mode
among cities ("Work from home"), a region among countries ("Europe"), a fee among products ("Shipping fee"), a total
or "all" row, a catch-all ("Other", "Various"). Do NOT list spelling variants, rare values of the same kind, or
missing-value markers. Reply with JSON only, {{}} when there are none:
{{"<column>": [{{"value": "<exactly as given>", "is": "<what it is, e.g. a work mode>", "others_are": "<what the
other values are, plural, e.g. cities>"}}]}}

{columns}"""

    ROLE_PROMPT = ("You label data columns. For each column below (its name and a few values), say whether it is an "
                   "ID (a code that names a customer, order, product, account... never added or averaged) or an "
                   "AMOUNT (a quantity, count, price or measure that can be added or averaged).\n{columns}\n"
                   "Reply with JSON only: {{\"<column>\": \"id\" or \"amount\"}}.")

    def roles_of_columns(self) -> dict:
        """answer_checks.column_roles for the current data, with the model's answers for unsure columns (cached
        per data by check_column_roles) applied"""
        from answer_checks import column_roles
        try:
            roles = column_roles(self.df)
        except Exception:
            roles = {}
        for c, role in (getattr(self, "_role_answers", None) or {}).get(self._data_key(), {}).items():
            if c in roles and not roles[c].get("sure", True):
                roles[c] = {**roles[c], "role": "measure" if role == "amount" else "id", "sure": True,
                            "why": f"the model read it as {'an amount' if role == 'amount' else 'an ID'}"}
        self.column_roles = roles
        return roles

    def _data_key(self):
        return (id(self.df), len(self.df), tuple(map(str, self.df.columns))) if self.df is not None else None

    def check_column_roles(self) -> None:
        """the model part of column_roles: ONE small call per data (cached), only when some column is unsure (plain
        digits with a neutral name: an ID or an amount?). Then the data notes are built again from the decided
        roles. Never stops a question (any failure = the column stays 'probably an ID')."""
        if self.df is None or not getattr(self, "roles_model", True) or "generate" in self.__dict__:
            return  # tests and eval replace generate with a fake: no extra call for them
        key = self._data_key()
        answers = getattr(self, "_role_answers", None) or {}
        if key in answers:
            return
        self._role_answers = {key: {}}
        try:
            unsure = [c for c, r in (getattr(self, "column_roles", None) or self.roles_of_columns()).items()
                      if not r.get("sure", True)][:15]
            if not unsure:
                return
            shown = "\n".join(f"- {c}: " + ", ".join(map(str, self.df[c].dropna().astype(str).head(6).tolist()))
                               for c in unsure)
            with self.using("review"):
                reply = self.generate(self.ROLE_PROMPT.format(columns=shown), "Label the columns.", temperature=0.0)
            m = re.search(r"\{.*\}", reply or "", re.DOTALL)
            found = json.loads(m.group(0)) if m else {}
            decided = {c: str(v).strip().lower() for c, v in (found or {}).items()
                       if c in unsure and str(v).strip().lower() in ("id", "amount")}
            self._role_answers = {key: decided}
            if decided:  # runs before check_odd_values, so nothing the model added there is lost
                self.notes = self.find_data_issues()  # rebuilt from the decided roles
        except Exception:
            return

    def check_odd_values(self) -> None:
        """the model part of fix A: one call to the small "review" chain per data (cached), only for columns
        that name groups; values it names must really be there. Never stops a question (any failure = skip)."""
        from answer_checks import odd_candidate_columns, odd_value_notes
        if self.df is None or not getattr(self, "odd_values_model", True) or "generate" in self.__dict__:
            return  # tests and eval replace generate with a fake: no extra call for them
        key = (id(self.df), len(self.df), tuple(map(str, self.df.columns)))
        if getattr(self, "_odd_key", None) == key:
            return
        self._odd_key = key
        try:
            cols = odd_candidate_columns(self.df)
            if not cols:
                return
            shown = "\n".join(f"- {c}: " + " | ".join(f"{v} ({n})" for v, n in counts.head(30).items())
                               for c, counts in list(cols.items())[:15])
            with self.using("review"):
                reply = self.generate(self.ODD_PROMPT.format(columns=shown), "List the values of another kind.",
                                      temperature=0.0)
            m = re.search(r"\{.*\}", reply or "", re.DOTALL)
            found = json.loads(m.group(0)) if m else {}
            odd = getattr(self, "odd_values", None) or {}
            rows = len(self.df)
            added = {}
            for c, items in (found or {}).items():
                if c not in cols or not isinstance(items, list):
                    continue
                counts = cols[c]
                have = {x["value"].lower() for x in odd.get(c, [])}
                for it in items[:3]:
                    v = str((it or {}).get("value", "")).strip() if isinstance(it, dict) else ""
                    if not v or v not in counts.index or v.lower() in have or counts[v] / counts.sum() > 0.6:
                        continue  # made up, already known, or the column's own kind
                    entry = {"value": v, "n": int(counts[v]), "share": float(round(100.0 * counts[v] / rows, 1)),
                             "is": str(it.get("is") or "of another kind")[:60],
                             "others_are": str(it.get("others_are") or f"`{c}` values")[:60]}
                    odd.setdefault(c, []).append(entry)
                    added.setdefault(c, []).append(entry)
            self.odd_values = odd
            self.notes = list(self.notes or []) + odd_value_notes(added)
        except Exception:
            return

    def report_error(self, step: str, error: str, category=None) -> None:
        """the anonymous developer log (anon_log.py), when the page turned it on (self.anon_errors):
        the question category, the step, the error type and a scrubbed message, the version. Never the
        question, the answer, the code or anything from the data."""
        if not getattr(self, "anon_errors", None):
            return
        try:
            kind, msg = error_signature(error)
            if step == "model call" or "No model could answer" in error or "used up or busy" in error:  # the model chain lists models and wait times, not data
                kind, msg = "LLMError", "no model could answer (limits, overloaded or slow models)"
            cols = list(self.df.columns) if self.df is not None else []
            self.anon_errors(category or getattr(self, "last_rule_groups", None), step, kind, msg, CHECKS_VERSION, cols)
        except Exception:
            pass  # logging must never break an answer

    def code_prompt(self, question: str) -> str:
        """the coding prompt for this question: core rules + only the rule groups it needs (rule_groups)"""
        last = self.steps[-1]["question"] if getattr(self, "steps", None) else ""
        self.last_rule_groups = sorted(rule_groups(question, self.df, last))
        return (CODE_HEAD.format(schema=self.df_info, notes=self.notes_text(), previous=self.previous_text())
                + code_rules(set(self.last_rule_groups)).replace("{{", "{").replace("}}", "}") + CODE_TAIL
                + self.memory_examples(question))

    def ladder_rung(self, error: str, tries: list) -> int:
        """1 = the error and traceback, 2 = + a targeted hint (same error again), 3 = a fresh, simpler rewrite"""
        sig = error_signature(error)
        last = tries[-1]["rung"] if tries else 0
        seen = any(error_signature(t["error"]) == sig for t in tries)
        rung = 1 if not tries else (min(last + 1, 3) if seen else last)  # stuck -> climb; progress -> stay
        if len(tries) + 1 >= self.max_fix_attempts:
            rung = 3  # the last try is always a fresh, simpler approach
        return rung

    def clean_fix_prompt(self, prepared, code: str, error: str, tries: list):
        """the error ladder for the CLEANING code (same rungs as fix_prompt). Returns (system, rung)."""
        rung = self.ladder_rung(error, tries)
        schema = self.describe_df(prepared)
        if rung == 3:
            past = "\n".join(f"- try {i}: {' '.join(error_signature(t['error']))}"
                              for i, t in enumerate(tries + [{"error": error}], 1))
            system = (CLEAN_PROMPT.format(schema=schema, notes=self.notes_text())
                      + REWRITE_PROMPT.format(tries=past).replace("answers the question", "cleans the data"))
            return system + self.retry_lessons(clean=True), 3  # the same lessons as the first try, not matched again
        text = error_tail(error)
        if rung == 2:
            text += "\n\nSAME ERROR AGAIN. Targeted hint: " + error_hint(error, prepared)
        return (RETRY_PROMPT.format(schema=schema, notes=self.notes_text(), code=code, error=text)
                + self.retry_lessons(clean=True)), rung

    def fix_prompt(self, question: str, code: str, error: str, tries: list):
        """the next rung of the error ladder for this failed run. tries = earlier failed runs of this
        question ({"rung", "error", "code"}). Returns (system prompt, rung)."""
        rung = self.ladder_rung(error, tries)
        if rung == 3:
            past = "\n".join(f"- try {i}: {' '.join(error_signature(t['error']))}"
                              for i, t in enumerate(tries + [{"error": error}], 1))
            system = CODE_PROMPT.format(schema=self.df_info, notes=self.notes_text(),
                                        previous=self.previous_text()) + REWRITE_PROMPT.format(tries=past)
            return system + self.retry_lessons(), 3
        text = error_tail(error)
        if rung == 2:
            text += "\n\nSAME ERROR AGAIN. Targeted hint: " + error_hint(error, self.df)
        return (RETRY_PROMPT.format(schema=self.df_info, notes=self.notes_text(), code=code, error=text)
                + self.retry_lessons()), rung

    def log_failure(self, question: str, tries: list, final_code, final_error) -> None:
        """one JSON line per question that hit an error: each failed try (rung, error type and message,
        code) and how it ended (the fix that worked, or the last error). eval.py --failures reads it."""
        seen = set()
        for t in tries:  # one lesson per distinct error; a later fix is "what worked"
            kind, msg = error_signature(t["error"])
            if (kind, msg) in seen:
                continue
            seen.add((kind, msg))
            try:
                hint = error_hint(t["error"], self.df)
            except Exception:
                hint = ""
            self.lesson_event("code_error", re.sub(r"\d+", "#", f"{kind}: {msg}")[:120],
                              f"the code failed with {kind}: {msg}." + (f" Hint: {hint}" if hint else ""),
                              t["code"], None if final_error else final_code)
        if not self.failure_log:
            return
        try:
            rec = {"time": datetime.now().isoformat(timespec="seconds"), "data": getattr(self, "data_source", None),
                   "question": question, "status": "FAILED" if final_error else "FIXED",
                   "tries": [{"rung": t["rung"], "error_type": error_signature(t["error"])[0],
                              "error": error_signature(t["error"])[1], "code": t["code"]} for t in tries],
                   "fix": None if final_error else final_code,
                   "final_error": " ".join(error_signature(final_error)) if final_error else None}
            with open(self.failure_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass  # logging must never break an answer

    def helper_check(self, question: str, code: str, output: str, attempts: int):
        """the fixed check after code that RAN: hand-written work a tested helper does better (a
        placeholder list without '-', digits-only parsing, a group bar chart without n). One extra try;
        the first answer (and its chart) is kept if the retry fails. Returns (code, output, attempts)."""
        if attempts >= self.max_fix_attempts:
            return code, output, attempts
        hints, hard = self.run_hints(question, code, output)
        hints = list(dict.fromkeys(hints + list(getattr(self, "value_hints", []) or [])))  # all the hints in ONE retry
        if not hints:
            return code, output, attempts
        chart, struct = self.last_chart, self.last_struct
        system = RETRY_PROMPT.format(schema=self.df_info, notes=self.notes_text(), code=code,
                                     error="HelperHint: the code ran, but the answer is probably wrong:\n- "
                                           + "\n- ".join(hints)) + self.retry_lessons()
        code2, output2, error2 = self.execute_code(self.retry_response("check", system, question, code))
        for h in hints:
            self.lesson_event("check", re.sub(r"\d+", "#", h)[:80], "a fixed check sent the result back: " + h,
                              code, code2 if code2 and not error2 else None)
        if not (code2 and not error2):
            self.last_chart, self.last_struct = chart, struct
            return code, output, attempts + 1
        # the same check on the retry: a problem that comes back gets ONE more try by the next model
        hints2, hard2 = self.run_hints(question, code2, output2)
        again = _same_problems(hints, hints2)
        if not again or attempts + 2 > self.max_fix_attempts or same_code(code, code2):  # both models already repeated it
            self._note_repeat(again, hard2)
            return code2, output2, attempts + 1
        chart2, struct2 = self.last_chart, self.last_struct
        system = RETRY_PROMPT.format(schema=self.df_info, notes=self.notes_text(), code=code2,
                                     error="HelperHint: the code ran, but the answer is probably still wrong. The last "
                                           "fix did not solve these, so do not repeat its approach:\n- " + "\n- ".join(again)
                                     ) + self.retry_lessons()
        code3, output3, error3 = self.execute_code(self.retry_response("check again", system, question, code2, other=True))
        if not (code3 and not error3):
            self.last_chart, self.last_struct = chart2, struct2
            self._note_repeat(again, hard2)
            return code2, output2, attempts + 2
        hints3, hard3 = self.run_hints(question, code3, output3)
        self._note_repeat(_same_problems(hints, hints3), hard3)
        return code3, output3, attempts + 2

    def retry_response(self, where: str, system: str, question: str, old_code: str, other: bool = False) -> str:
        """the model's retry for `old_code`. Its code is compared with the old code first (no model call): if it is
        the same (only comments or spacing changed), the NEXT model of the chain tries once instead, and the repeat
        is counted (answer["retries"], the eval scorecard). other=True: this try already goes to the next model."""
        stats = getattr(self, "retry_stats", None)
        if not isinstance(stats, dict):
            stats = self.retry_stats = {"retries": 0, "repeats": []}

        def ask(prompt):
            if other:
                with self.another_model("code"):
                    return self.generate(prompt, question, temperature=0.1)
            return self.generate(prompt, question, temperature=0.1)

        def unchanged(resp):
            new = extract_code(resp or "")
            return new is not None and same_code(old_code, self.check_values(new)[0] if self.df is not None else new)
        stats["retries"] += 1
        resp = ask(system)
        if not unchanged(resp):
            return resp
        stats["repeats"].append(where)
        with self.another_model("code"):
            resp2 = self.generate(system + SAME_CODE_NOTE, question, temperature=0.1)
        if unchanged(resp2):
            stats["repeats"].append(where + " (next model)")
        return resp2

    def run_hints(self, question: str, code: str, output: str):
        """the fixed checks on code that ran: (every hint, the hints about the RESULT itself: warnings of the run
        such as ZeroMatch / LossyParse / MixedUnits, all-zero or empty tables, lost conversions)"""
        from answer_checks import helper_hints, result_hints
        from answer_checks import odd_value_hints, zero_match_hints, price_hints, units_hints
        hard = result_hints(output, code, self.last_struct) + zero_match_hints(getattr(self, "last_warnings", []))
        hints = (helper_hints(code, self.df) + hard + price_hints(code, getattr(self, "price_info", None))
                 + units_hints(question, code, getattr(self, "qty_info", None))
                 + question_hints(question, code, self.last_struct)
                 + odd_value_hints(question, self.last_struct, getattr(self, "odd_values", None),
                                   getattr(self, "odd_seen", None), code))
        return list(dict.fromkeys(hints)), hard

    def _note_repeat(self, again: list, hard: list) -> None:
        """a problem about the result itself that survived every retry: the answer is shown as unreliable"""
        keys = {_problem_key(h) for h in hard}
        left = [h for h in again if _problem_key(h) in keys]
        if left:
            self.repeat_problem = left
            self.lesson_event("repeat", _problem_key(left[0])[:80], "the same problem came back after the retries: "
                              + left[0])

    def run_self_check(self, question: str, code: str, output: str) -> dict:
        """one call to the small reviewer model; returns a verdict (parse_verdict). Any failure of the
        reviewer itself gives "unknown", so the check can never stop an answer."""
        system = SELF_CHECK_PROMPT.format(question=question, code=code, result=str(output)[:3000],
                                          rows=len(self.df) if self.df is not None else "?",
                                          columns=list(self.df.columns)[:40] if self.df is not None else [])
        t0 = time.time()
        try:
            with self.using("review"):
                verdict = parse_verdict(self.generate(system, "Review this result.", temperature=0.0))
        except Exception as e:  # rate limit, daily limit of the small model, bad reply...
            verdict = {"confidence": "unknown", "reason": f"self-check unavailable: {type(e).__name__}", "fix_hint": ""}
        self.check_calls = getattr(self, "check_calls", 0) + 1
        self.check_s = getattr(self, "check_s", 0) + time.time() - t0
        return verdict

    def price_unclear(self, code: str) -> bool:
        """the code adds up a price that may be per one item or for the whole row (answer_checks.price_kind 'unclear')"""
        from answer_checks import price_total_used
        info = getattr(self, "price_info", None) or {}
        return info.get("kind") == "unclear" and price_total_used(code, info)  # a mean price is the same either way

    def confidence_check(self, question: str, code: str, output: str, attempts: int):
        """the self-check, then fixed limits the reviewer cannot see: a price reading the data does not prove
        lowers 'high' to 'medium' and is named as an issue, so the answer states it (sa01)"""
        code, output, attempts, v = self._confidence_check(question, code, output, attempts)
        if v is not None and self.price_unclear(code):
            v = {**v, "issues": list(dict.fromkeys(list(v.get("issues") or []) + ["price_reading"]))}
            if v["confidence"] == "high":
                v["confidence"] = "medium"
        return code, output, attempts, v

    def _confidence_check(self, question: str, code: str, output: str, attempts: int):
        """the self-check step: high/medium/unknown pass on; low gets ONE fix retry with the reviewer's
        hint (kept only if its verdict is not worse). Returns (code, output, attempts, verdict)."""
        if not self.self_check:
            return code, output, attempts, None
        v = self.run_self_check(question, code, output)
        if v["confidence"] == "high" and [i for i in v.get("issues", []) if i in ISSUES]:
            v = {**v, "confidence": "medium"}  # an issue named means not sure (demo run 10, Q1: "high" + not_a_category)
        # a group of another kind among the groups (a work mode among cities) is fixable in the code, so it gets
        # the retry at medium too (demo run 8, Q1: "Work from home" took one of the 10 city places)
        mixed = v["confidence"] == "medium" and "not_a_category" in v.get("issues", []) and bool(v.get("fix_hint"))
        if (v["confidence"] != "low" and not mixed) or attempts >= self.max_fix_attempts:
            return code, output, attempts, v
        chart, struct = self.last_chart, self.last_struct
        why = v["reason"] + (f"\n- Fix: {v['fix_hint']}" if v["fix_hint"] else "")
        system = RETRY_PROMPT.format(schema=self.df_info, notes=self.notes_text(), code=code,
                                     error="SelfCheck: the code ran, but a reviewer says the result probably "
                                           "does not answer the question correctly:\n- " + why) + self.retry_lessons()
        code2, output2, error2 = self.execute_code(self.retry_response("reviewer", system, question, code))
        # the same code again is never an improvement, whatever a second review says (no review is asked)
        v2 = self.run_self_check(question, code2, output2) if code2 and not error2 and not same_code(code, code2) else None
        better = v2 is not None and _RANK[v2["confidence"]] > _RANK[v["confidence"]]
        for i in [i for i in v.get("issues", []) if i in ISSUES] or ["off_question"]:
            self.lesson_event("self_check", i, f"the reviewer scored the result low: {ISSUES[i][1]}.",
                              code, code2 if better else None)
        same = (v2 is not None and v2["confidence"] == "low" and v["confidence"] == "low"
                and set(v2.get("issues", [])) & set(v.get("issues", [])) and attempts + 2 <= self.max_fix_attempts)
        if same:  # the retry still has the same problem: the next model tries once, from the first code
            chart2, struct2 = self.last_chart, self.last_struct
            why2 = v2["reason"] + (f"\n- Fix: {v2['fix_hint']}" if v2.get("fix_hint") else "")
            system = RETRY_PROMPT.format(schema=self.df_info, notes=self.notes_text(), code=code,
                                         error="SelfCheck: the code ran, but a reviewer says the result probably does "
                                               "not answer the question correctly; an earlier fix did not solve it, so "
                                               "do not repeat its approach:\n- " + why2) + self.retry_lessons()
            code3, output3, error3 = self.execute_code(self.retry_response("reviewer again", system, question, code,
                                                                           other=True))
            v3 = (self.run_self_check(question, code3, output3)
                  if code3 and not error3 and not same_code(code, code3) and not same_code(code2, code3) else None)
            if v3 is not None and v3["confidence"] in ("high", "medium"):  # a reviewer that failed ("unknown") is no proof
                return code3, output3, attempts + 2, {**v3, "retried": True}
            self.last_chart, self.last_struct = chart2, struct2
            attempts += 1
        if v2 is not None:
            fixed = not mixed or "not_a_category" not in v2.get("issues", [])  # keep the retry only if it fixed it
            if _RANK[v2["confidence"]] >= _RANK[v["confidence"]] and fixed:
                return code2, output2, attempts + 1, {**v2, "retried": True}
        self.last_chart, self.last_struct = chart, struct
        return code, output, attempts + 1, {**v, "retried": True}

    def comparisons(self, code: str) -> list:
        """groups compared by a statistic in the last result (answer_checks.find_comparisons); None when
        the result is not available as data"""
        from answer_checks import find_comparisons
        return None if self.last_struct is None else find_comparisons(code, self.last_struct)

    def check_values(self, code: str):
        """(code, fixes made, hints): quoted values in comparisons looked up in the data (value_literal_fixes);
        the index of the data's values is built once per data"""
        from answer_checks import value_index, value_literal_fixes
        if self.df is None or not code:
            return code, [], []
        key = (id(self.df), len(self.df), tuple(map(str, self.df.columns)))
        if getattr(self, "_values_key", None) != key:
            try:
                self._values = value_index(self.df)
            except Exception:
                self._values = {}
            self._values_key = key
        try:
            return value_literal_fixes(code, self._values, self.df.columns)
        except Exception:  # a check never stops an answer
            return code, [], []

    def data_names(self) -> set:
        """columns and values of the current data (answer_checks.data_names), cached until the data changes"""
        from answer_checks import data_names
        if self.df is None:
            return set()
        key = (id(self.df), len(self.df), tuple(map(str, self.df.columns)))
        if getattr(self, "_names_key", None) != key:
            self._names_key, self._names = key, data_names(self.df)
        return self._names

    def explain_with_check(self, question: str, code: str, output: str, verdict: dict = None):
        """EXPLAIN, then the fixed wording check (answer_checks.wording_checks: what a senior analyst
        must say and must never say, plus internal key names such as few_rows). A failing explanation
        is rewritten ONCE with the problems listed; the version with fewer problems is kept.
        Returns (explanation, problems still left)."""
        from answer_checks import (_as_struct, allowed_names, check_leaked_keys, check_multiplication_said, check_names,
                                   check_leftout_said, check_stat_names, find_comparisons, fix_stat_names,
                                   left_out_lines, method_summary, money_unit, render_result, wording_checks)
        cols = list(self.df.columns) if self.df is not None else []
        rows = len(self.df) if self.df is not None else None
        struct = self.last_struct if self.last_struct is not None else _as_struct(output)
        names = self.data_names()
        allowed = allowed_names(struct=struct, data=names)
        # the explainer sees the question, the method in one line and the result with made-up labels in
        # plain words; never the code (it wrote about the code instead of the data)
        shown = render_result(struct, keep=names) if struct is not None else output
        draft = {"type": "analysis", "status": "OK", "code": code, "result": output, "question": question,
                 "chart": self.last_chart}
        if struct is not None:  # else wording_checks reads the printed result as text
            draft["comparisons"] = find_comparisons(code, struct)
            draft["struct"] = struct

        def problems_of(text):
            ans = {**draft, "explanation": text}
            return (wording_checks(ans, rows) + check_leaked_keys(ans, cols) + check_multiplication_said(ans, cols)
                    + check_stat_names(ans) + check_leftout_said(ans, getattr(self, "last_leftout", None))
                    + (check_names(ans, allowed) if names else []))  # no data loaded: no list to check against

        language = self.answer_language(question)
        system = EXPLAIN_PROMPT.format(question=question, method=method_summary(code, self.df),
                                       result=shown[:4000], language=language)
        conf = (verdict or {}).get("confidence")
        issues = [i for i in (verdict or {}).get("issues", []) if i in ISSUES]
        if conf in ("medium", "low") and issues:
            system += ("\n## Limits to state (fold each into ONE sentence of the answer, about the data; never a list, "
                       "a heading or the word 'reviewer'; do not sound more certain than they allow)\n- " + "\n- ".join(ISSUES[i][0] for i in issues) + "\n")
        from answer_checks import says_cannot
        cannot = struct is not None and says_cannot(struct)
        if cannot:
            system += ("\n## This question cannot be answered from this data\nWrite ONLY the **Answer:** line with the reason "
                       "in plain words, then at most ONE sentence on what data would make it answerable. No other "
                       "numbers, no summary of the data.\n")
        facts = left_out_lines(struct) if struct is not None and not cannot else []
        if struct is not None and not cannot:  # a value of another kind left out of the groups (fix run 11b, A)
            from answer_checks import odd_value_lines
            facts += odd_value_lines(question, struct, getattr(self, "odd_values", None), getattr(self, "odd_seen", None),
                                     code)
            from answer_checks import share_base_lines, partial_lines, forecast_lines
            facts += share_base_lines(struct, len(self.df) if self.df is not None else None)
            facts += partial_lines(struct) + forecast_lines(struct)
        self.last_leftout = {}
        if not cannot:  # a total made by multiplying two columns is said, never hidden (sa01)
            from answer_checks import multiply_lines
            facts += multiply_lines(code, cols)
            info = getattr(self, "price_info", None) or {}
            from answer_checks import group_leftout, leftout_lines, runner_up_lines  # rows in no group (test B)
            plan = getattr(self, "table_plan", None) or {}
            try:
                self.last_leftout = group_leftout(code, self.df, plan.get("joins"), getattr(self, "tables", None) or {})
                facts += leftout_lines(self.last_leftout) + runner_up_lines(question, code, self.df, struct)
            except Exception:  # a fact the code cannot be read for is left out, never an error
                self.last_leftout = {}
            if self.price_unclear(code) and not any("multiplies" in f for f in facts):
                facts.append(f"'{info['price']}' was added up as the amount of the whole row, never multiplied by "
                             f"'{info['qty']}': nothing in the data shows it is the price of one. Say this reading in "
                             f"one sentence.")
        if facts:  # fixed facts from the result's structure: the model only puts them into words
            system += ("\n## Must be said (facts only: one sentence each, plain words, numbers as written here; name kinds of "
                       "values in plain words, e.g. \"unpaid internships\"; they are real values, not unreadable ones)\n- "
                       + "\n- ".join(facts) + "\n")
        no_money = not self.data_symbols()
        unit = money_unit(code, self.df) if not no_money else ""
        mixed = {c: m for c, m in (getattr(self, "mixed_money", {}) or {}).items() if c in (code or "")}
        if mixed:  # amounts in 2+ currencies: one sign over all of them would be wrong
            unit = ""
            system += "".join(f"\n`{c}` holds amounts in {len(m)} currencies ({', '.join(m)}): write each amount with its "
                              f"own currency, never one sign over all of them, and say which currency the answer covers.\n"
                              for c, m in mixed.items())
        if unit:
            system += f"\nMoney in this data is in {unit}: write amounts like {unit}10,250 (as the result shows them).\n"
        elif no_money:
            system += "\nThis data names no currency: write money as plain numbers, never with $, £, € or ₹.\n"
        system += self.lesson_text(question, "explain")
        reason = "; ".join(ISSUES[i][2 if language == "Arabic" else 1] for i in issues) or "-"
        notice_reason = reason if reason != "-" else (((verdict or {}).get("reason") or "").strip().rstrip(".") or
                                                      ("لم يتأكد الفحص من النتيجة" if language == "Arabic"
                                                       else "the check could not confirm the result"))
        notice = (LOW_CONFIDENCE.get(language, LOW_CONFIDENCE["English"]).format(reason=notice_reason)
                  if conf == "low" else "")  # never "(-)" (Chipotle cp05)
        with self.using("explain"):
            text = self.generate(system, question)
        problems = problems_of(text)
        for p in problems:
            self.lesson_event("wording", p.split(":")[0].strip()[:60], "the wording check sent the explanation back: " + p)
        def finish(t):
            t = tidy_text(t, question)
            if no_money:  # J: a currency the data never names is not added (Online Retail: £ then $)
                t = re.sub(r"(?:[$£€₹]|\b(?:USD|GBP|EUR|INR)\s?)(?=\s?-?\d)", "", t)
            if cannot:
                return short_refusal(t)
            repeat = getattr(self, "repeat_problem", None) or []
            self.last_gated = unreliable(verdict) or bool(repeat)
            if self.last_gated:
                why = (reason if reason != "-" else ((verdict or {}).get("reason") or "the result does not answer the question")) \
                    if unreliable(verdict) else repeat_reason(repeat[0], language)
                return gate_text(t, language, why)
            return notice + t
        self.last_gated = False
        if not problems:
            return finish(text), []
        fix = (system + "\n## Your previous explanation\n" + text
               + "\n\n## Rewrite it: a senior data analyst would not write it this way\n- " + "\n- ".join(problems)
               + "\nKeep every correct number. Return only the new explanation.")
        with self.using("explain"):
            text2 = self.generate(fix, question)
        problems2 = problems_of(text2)
        best, left = (text2, problems2) if len(problems2) <= len(problems) else (text, problems)
        if any(p.startswith("stat_name:") for p in left):  # still a median called an average: fix the word itself
            best = fix_stat_names({**draft, "explanation": best})
            left = problems_of(best)
        return finish(best), left

    def chat(self, user_input: str) -> str:
        """same as ask(), as one text block for the terminal"""
        r = self.ask(user_input)
        if r["type"] != "analysis":
            return r["explanation"]
        if r["status"] == "FAILED":
            return f"```python\n{r['code']}\n```\n\n{r['explanation']}\n{r['result']}"
        return f"```python\n{r['code']}\n```\n\nالنتيجة:\n{r['result']}\n\n{r['explanation']}"

    def report(self, user_input: str = None, selected=None) -> str:
        """
        4) REPORT (findings summary): built only from the real step results.
        selected = list of step indexes to include (default: all).
        With fewer than MIN_STEPS_FOR_REPORT successful steps it runs the auto plan first,
        so a report is never empty.
        """
        if self.df is None:  # a report without data would be invented
            return NO_DATA_REPORT
        typed = user_input is not None  # typed by the user (not a button): its language counts
        user_input = user_input or "Write the executive report."
        if sum(s["status"] == "OK" for s in self.steps) < MIN_STEPS_FOR_REPORT and selected is None:
            return self.auto_report(user_input=user_input if typed else None)
        steps = self.steps if selected is None else [self.steps[i] for i in selected]
        self.last_report_steps = steps
        system = REPORT_PROMPT.format(steps=self.steps_text(steps), notes=self.notes_text(), n=len(steps),
                                      language=self.answer_language(user_input if typed else ""))
        try:
            with self.using("explain"):
                answer = self.generate(system, user_input, temperature=0.2)
        except LLMError as e:
            return f"⚠️ The report could not be written: {e}"
        self.last_report = answer
        self.add_to_history("assistant", answer)
        return answer

    def guess_target(self):
        """
        بيخمن عمود الهدف (اللي هنتنبأ بيه) لو المستخدم ماختارش:
        1) a column whose name looks like a target (churn, target, label, class, outcome, ...)
        2) otherwise the last column, if it has 2 to 10 values (typical yes/no or class label)
        returns None when nothing fits, so the report stays descriptive.
        """
        if self.df is None:
            return None
        names = ("churn", "target", "label", "class", "outcome", "survived", "default",
                 "fraud", "attrition", "converted", "result", "y")
        for col in self.df.columns:
            if col.strip().lower() in names or any(col.strip().lower().startswith(n) for n in names[:-1]):
                if 2 <= self.df[col].nunique() <= 10:
                    return col
        last = self.df.columns[-1]
        if 2 <= self.df[last].nunique() <= 10:
            return last
        return None

    def auto_plan(self, target: str = None) -> list:
        plan = list(AUTO_PLAN)
        if target:
            plan += [q.format(target=target) for q in AUTO_PLAN_TARGET]
        return plan

    def auto_report(self, target: str = None, user_input: str = None,
                    on_step=None, on_result=None) -> str:
        """
        Full auto report: runs the standard plan by itself, then writes the report from ALL steps.
        on_step(i, total, question) is called before each step and on_result(question, answer)
        after it (the UI uses them for progress and to show each answer).
        """
        if self.df is None:
            return NO_DATA_REPORT
        typed = user_input is not None  # typed by the user (not a button): its language counts
        user_input = user_input or "Write the full analysis report."
        plan = self.auto_plan(target)
        self.auto_running = True
        try:
            for i, question in enumerate(plan, 1):
                if on_step:
                    on_step(i, len(plan), question)
                answer = self.ask(question)
                if on_result:
                    on_result(question, answer)
        finally:
            self.auto_running = False
        self.last_report_steps = list(self.steps)
        system = REPORT_PROMPT.format(steps=self.steps_text(), notes=self.notes_text(), n=len(self.steps),
                                      language=self.answer_language(user_input if typed else ""))
        try:
            with self.using("explain"):
                answer = self.generate(system, user_input, temperature=0.2)
        except LLMError as e:
            return f"⚠️ The report could not be written: {e}"
        self.last_report = answer
        self.add_to_history("assistant", answer)
        return answer


# ================== طريقة الاستخدام ==================

if __name__ == "__main__":

    agent = DataAnalystAgent()
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    print(agent.load_data(url, "csv"))

    QUESTIONS = [
        {"id": 1, "step": "Profile", "q": "Profile the dataset: rows, columns, dtypes, missing values, and anything that looks wrong."},
        {"id": 2, "step": "Baseline", "q": "What percentage of customers have Churn = 'Yes'?"},
        {"id": 3, "step": "Self-correction", "q": "Compare the average TotalCharges for churned vs retained customers."},
        {"id": 4, "step": "Drivers", "q": "Show the churn rate by Contract type as a table, sorted from highest to lowest."},
        {"id": 5, "step": "Model", "q": "Train an XGBoost classifier to predict Churn. Report accuracy, precision, recall and F1, then list the top 5 features by SHAP and explain each in one sentence."},
        {"id": 6, "step": "Report", "q": "Write a one-page executive report with key findings and 3 recommendations."},
    ]

    # run only some questions:  python data_analyst_agent.py 5   or   python data_analyst_agent.py 1 5
    # anything else is asked as a custom question:  python data_analyst_agent.py "What is the average tenure?"
    # previous results are kept, so "python data_analyst_agent.py 6" reports on everything asked before.
    # start clean with:  python data_analyst_agent.py --new
    args = sys.argv[1:]
    if "--clean" in args:  # clean once before the questions:  python data_analyst_agent.py --clean
        args.remove("--clean")
        args.append("--new")  # results saved from the dirty data must not be mixed in
        c = agent.clean_data()
        print("تنظيف الداتا:", c["status"], f"{c.get('rows_before')} -> {c.get('rows_after')} صف")
        for x in c.get("log", []):
            print(" -", x)
    if "--new" in args:
        args.remove("--new")
    else:
        restored = agent.load_session()
        if restored:
            print(f"تم استرجاع {restored} خطوة من الجلسة السابقة")
    if args and all(a.isdigit() for a in args):
        QUESTIONS = [item for item in QUESTIONS if str(item["id"]) in args]
    elif args:
        QUESTIONS = [{"id": 0, "step": "Custom", "q": " ".join(args)}]

    for item in QUESTIONS:
        print(f"\n=== Q{item['id']} | {item['step']} ===\n{item['q']}")
        print(agent.chat(item["q"]))

    # حفظ الجلسة
    agent.export_session()
