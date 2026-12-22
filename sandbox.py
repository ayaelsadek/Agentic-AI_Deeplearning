# Safe code execution for the Data Analyst Agent.
#
# The model writes Python, and we run it. Without protection that code runs with YOUR rights:
# it can read .env (your GROQ_API_KEY), delete files, call the internet, or hang forever.
# This file adds three layers, each one catching what the one before it misses:
#
#   1. check_code()    : reads the code BEFORE running it (AST) and blocks dangerous parts.
#                        Fast, and the model gets a clear message so it can rewrite the code.
#   2. run_sandboxed() : runs the code in a SEPARATE Python process, never inside the app:
#                        - no secrets in its environment (GROQ_API_KEY is not there)
#                        - its own empty temp folder as working directory
#                        - a time limit, a memory limit, a file-size limit
#                        - network calls switched off
#                        - only TEXT comes back (never pickled objects, which could run code in the app)
#   3. (optional, stronger) run the whole app in Docker / Codespaces, so even an escape only
#      reaches a throw-away container. See SAFE_EXECUTION_LESSON.md.
#
#   from sandbox import check_code, run_sandboxed
#   problems = check_code(code)                      # [] = OK
#   out = run_sandboxed(code, df, timeout=120)        # {"output", "error", "warnings", "chart", "struct"}
#   out = run_sandboxed(code, df, mode="clean")       # cleaning: also {"clean": DataFrame, "log": [...]}
#
# Cleaning runs here too (since 2026-11-17.2). `clean` comes back as JSON TEXT (table_to_json), never
# pickled, and only if every cell is data (data_only_problems): a number, text, true/false, a date,
# a duration or empty (list columns are joined back to text 'A, B, C'). A module, a function, a regex, a set, a dict or any other
# object is sent back to the model as a cleaning error that names the column and an example value.
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile

# ---------------------------------------------------------------- layer 1: check before running
# allow-list ("deny by default"): anything not listed is blocked, so a module we forgot is safe
ALLOWED_MODULES = {
    "pandas", "numpy", "matplotlib", "seaborn", "scipy", "sklearn", "statsmodels",
    "xgboost", "lightgbm", "shap",
    "math", "statistics", "re", "collections", "itertools", "functools", "operator",
    "datetime", "json", "string", "textwrap", "random", "warnings", "typing",
    "helpers",  # our own tested functions (helpers.py); they are also preloaded, so no import is needed
}
# built-in functions that let code run other code, read files or escape the checks
BLOCKED_CALLS = {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint",
                 "globals", "locals", "vars", "getattr", "setattr", "delattr", "help", "exit", "quit"}
# methods that read files from disk (the data is already in `df`) or run shell commands
BLOCKED_METHODS = {"read_csv", "read_excel", "read_json", "read_parquet", "read_pickle", "read_sql",
                   "read_table", "read_html", "read_feather", "read_fwf", "read_clipboard",
                   "load", "loadtxt", "fromfile", "genfromtxt", "memmap", "imread",
                   "system", "popen", "remove", "unlink", "rmtree", "rmdir"}
# methods that write files: allowed only with a simple relative path (they land in the temp folder)
WRITE_METHODS = {"savefig", "to_csv", "to_excel", "to_parquet", "to_json", "to_html", "to_pickle",
                 "save", "savez", "savetxt", "imsave"}



PRINTED_MAX = 2000  # characters of print() output kept for the next try


def _constant_columns(scope: dict, df) -> None:
    """ConstantColumn: a column the code MADE from a data column (its name contains the data column's name, e.g.
    unit_price_num from unit_price) that holds ONE value on every row while the data column has many (bakery bk09:
    parse_check(...)["converted"], a count, became the price of every row: revenue 47.6 billion). Never fails."""
    import warnings
    try:
        import pandas as pd
        names = {str(c): c for c in df.columns}
        seen = set()
        for v in list(scope.values()):
            if not isinstance(v, pd.DataFrame) or len(v) < 20 or id(v) in seen:
                continue
            seen.add(id(v))
            for c in v.columns:
                if c in df.columns or not pd.api.types.is_numeric_dtype(v[c]):
                    continue
                src = max((n for n in names if len(n) >= 3 and n.lower() in str(c).lower()), key=len, default=None)
                if src is None:
                    continue
                col = v[c].dropna()
                raw = df[names[src]].dropna()
                if len(col) >= 20 and col.nunique() == 1 and raw.astype(str).nunique() > 1:
                    one = col.iloc[0].item() if hasattr(col.iloc[0], "item") else col.iloc[0]
                    warnings.warn(f"ConstantColumn: `{c}` (made from `{src}`) is {one!r} on every row, but "
                                  f"`{src}` has {raw.astype(str).nunique():,} different values. A count or a single "
                                  f"number (such as parse_check(...)['converted']) was used as the column: convert "
                                  f"the column itself, e.g. d['{c}'] = to_number(d['{src}']).")
                    return
    except Exception:
        pass  # a check must never break the analysis

def check_code(code: str) -> list:
    """list of problems in plain words; [] means the code may run"""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []  # let it run: the real SyntaxError message is more useful to the fixer
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                if name.split(".")[0] not in ALLOWED_MODULES:
                    problems.append(f"line {node.lineno}: `import {name}` is not allowed")
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in BLOCKED_CALLS:
                problems.append(f"line {node.lineno}: `{f.id}()` is not allowed")
            if isinstance(f, ast.Attribute):
                if f.attr in BLOCKED_METHODS:
                    problems.append(f"line {node.lineno}: `.{f.attr}()` is not allowed (no reading files "
                                    "or running commands; the data is already in `df`)")
                if f.attr in WRITE_METHODS and node.args:
                    path = node.args[0]
                    if isinstance(path, ast.Constant) and isinstance(path.value, str):
                        p = path.value
                        if p.startswith(("/", "~", "\\")) or ".." in p or ":" in p:
                            problems.append(f"line {node.lineno}: `.{f.attr}('{p}')` writes outside the "
                                            "working folder")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            # __class__, __subclasses__, __globals__ ... are the classic way out of any Python sandbox
            problems.append(f"line {node.lineno}: `.{node.attr}` is not allowed")
        elif isinstance(node, ast.Name) and node.id in {"__builtins__", "__loader__", "__spec__"}:
            problems.append(f"line {node.lineno}: `{node.id}` is not allowed")
    return sorted(set(problems), key=lambda p: int(p.split()[1].rstrip(":")))


# ---------------------------------------------------------------- layer 2: run in a separate process
def run_sandboxed(code: str, df, timeout: int = 120, memory_mb: int = 3072, mode: str = "analysis") -> dict:
    """run `code` with `df` in a child process. Returns
    {"output": text of `result`, "struct": `result` as JSON data (to_struct), "error": traceback or None,
     "warnings": [...], "chart": png path or None}
    mode="clean": the code must define `clean` (a DataFrame) and may define `log`; they come back as
    out["clean"] (rebuilt from JSON text) and out["log"]."""
    work = tempfile.mkdtemp(prefix="agent_run_")
    # the caller copies the chart, then calls cleanup(out) to delete `work`
    # hidden metadata (attrs) no analysis uses; a stray object there must never block a run
    to_send = without_attrs(df)
    problems = data_only_problems(to_send)
    if problems:  # cannot happen after clean_data's check, but say it plainly instead of a pickle error
        return {"output": None, "warnings": [], "chart": None, "_work": work, "struct": None,
                "error": "DataError: the table holds values that are not data:\n- " + "\n- ".join(problems)}
    to_send.to_pickle(os.path.join(work, "df.pkl"))  # written by US, so safe for the child to read
    with open(os.path.join(work, "mode.txt"), "w", encoding="utf-8") as f:
        f.write(mode)
    with open(os.path.join(work, "code.py"), "w", encoding="utf-8") as f:
        f.write(code)
    # -I (below) hides packages installed with  pip install --user  (common in Codespaces),
    # so the child gets the exact package folders this app uses
    with open(os.path.join(work, "paths.json"), "w", encoding="utf-8") as f:
        json.dump([p for p in sys.path if p and os.path.isdir(p)], f)
    # a clean environment: no GROQ_API_KEY, no tokens, nothing from your shell
    env = {"PATH": os.environ.get("PATH", ""), "HOME": work, "MPLBACKEND": "Agg",
           "MPLCONFIGDIR": work, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
           "PYTHONIOENCODING": "utf-8", "SANDBOX_MEMORY_MB": str(memory_mb),
           "SANDBOX_CPU_SECONDS": str(timeout * 4)}  # CPU time adds up across threads
    try:
        # -I = isolated mode: ignores PYTHON* variables and user site-packages tricks
        proc = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--child", work],
                              cwd=work, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"output": None, "warnings": [], "chart": None, "_work": work,
                "error": f"TimeoutError: the code ran longer than {timeout} seconds and was stopped. "
                         "Use a smaller sample, fewer rows or a simpler method."}
    report_file = os.path.join(work, "report.json")
    if not os.path.exists(report_file):  # the child died before reporting (memory limit, crash)
        tail = (proc.stderr or "").strip().splitlines()[-3:]
        hint = "MemoryError: the code used more than the memory limit. " if (
            proc.returncode < 0 or "MemoryError" in (proc.stderr or "")) else ""
        return {"output": None, "warnings": [], "chart": None, "_work": work,
                "error": f"{hint}The code stopped unexpectedly (exit code {proc.returncode}). "
                         + " | ".join(tail)}
    with open(report_file, encoding="utf-8") as f:
        report = json.load(f)  # plain JSON text only, never pickle from the child
    chart = None
    if report.get("chart"):
        os.makedirs("charts", exist_ok=True)
        chart = os.path.join(work, "chart.png")
    out = {"output": report.get("output"), "error": report.get("error"), "struct": report.get("struct"),
           "printed": report.get("printed") or "",
           "warnings": report.get("warnings", []), "chart": chart, "_work": work}
    if mode == "clean" and not out["error"]:
        try:
            with open(os.path.join(work, "clean.json"), encoding="utf-8") as f:
                out["clean"] = table_from_json(json.load(f))  # JSON text, rebuilt by OUR code
            out["log"] = report.get("log") or []
        except Exception as e:
            out["error"] = f"DataError: the cleaned table could not be read back ({type(e).__name__}: {e})."
    return out


def cleanup(out: dict) -> None:
    """delete the temp folder of a finished run"""
    work = out.get("_work") if out else None
    if work:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------- preloaded helpers
def helper_functions() -> dict:
    """the tested functions of helpers.py (count_by, to_number, to_dates...), by name, so the
    model's code can call them with no import. {} if helpers.py is missing (old deploys)."""
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "helpers.py")
    if not os.path.exists(path):
        return {}
    if "helpers" not in sys.modules:  # loaded by path, so a pip package called "helpers" never wins
        spec = importlib.util.spec_from_file_location("helpers", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules["helpers"] = module
    helpers = sys.modules["helpers"]
    return {name: getattr(helpers, name) for name in helpers.__all__}


def _set_cutoff(df) -> None:
    """the chart helpers grey every group below this data's small-group cutoff (helpers.set_small_cutoff)"""
    h = sys.modules.get("helpers")
    if h is not None and hasattr(h, "set_small_cutoff"):
        try:
            h.set_small_cutoff(h.small_cutoff(df))
            if hasattr(h, "set_currency"):
                h.set_currency(h.data_currency(df))
        except Exception:
            pass


def _watch_filters():
    """a .str.contains that matches no row warns ZeroMatch (helpers.watch_text_filters); None if unavailable"""
    h = sys.modules.get("helpers")
    try:
        return h.watch_text_filters() if h is not None and hasattr(h, "watch_text_filters") else None
    except Exception:
        return None


# ---------------------------------------------------------------- the result as data
def _cell(v):
    """one value of a result as plain JSON (numbers rounded, NaN -> None, dates -> text)"""
    import math
    try:
        import numpy as np
        if isinstance(v, np.generic):
            v = v.item()
    except ImportError:
        pass
    if isinstance(v, bool) or v is None or isinstance(v, int):
        return v
    if isinstance(v, float):
        return None if math.isnan(v) or math.isinf(v) else round(v, 4)
    return str(v)


def drop_empty_columns(obj, fixes: list, depth: int = 0):
    """a result table column that is empty in EVERY row says nothing and shows as a broken table (Chipotle cp02:
    result["parsed_check"] = parse_check(...) on the top-5 table made a column of NaN; demo run 8 Q4). Fixed code,
    no model: the column is dropped and the fix is logged. Tables in a dict or list are handled too."""
    import pandas as pd
    if depth > 3:
        return obj
    if isinstance(obj, pd.DataFrame):
        if len(obj) and obj.shape[1] > 1:
            empty = [c for c in obj.columns if obj[c].isna().all()]
            if empty and len(empty) < obj.shape[1]:
                fixes.append("dropped column(s) empty in every row: " + ", ".join(map(str, empty)))
                return obj.drop(columns=empty)
        return obj
    if isinstance(obj, dict):
        return {k: drop_empty_columns(v, fixes, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [drop_empty_columns(v, fixes, depth + 1) for v in obj]
    return obj


def to_struct(obj, max_rows: int = 50, depth: int = 0):
    """`result` as JSON-safe data, so the checks read the STRUCTURE instead of guessing it from printed
    text: a DataFrame or Series -> {"_table": [columns], "rows": [[...]], "n_rows": N} (a named index
    becomes the first column), a dict -> a dict, a list -> a list, numbers -> numbers."""
    import pandas as pd
    if depth > 5:
        return str(obj)[:200]
    if isinstance(obj, pd.Series):
        name = obj.name if obj.name is not None else "value"
        obj = obj.to_frame(name=str(name))
        if obj.index.name is None and not isinstance(obj.index, pd.RangeIndex):
            obj.index.name = "label"
    if isinstance(obj, pd.DataFrame):
        t = obj
        if not isinstance(t.index, pd.RangeIndex) or any(n is not None for n in t.index.names):
            t = t.reset_index()
        cols = [" ".join(str(x) for x in c if str(x)) if isinstance(c, tuple) else str(c) for c in t.columns]
        rows = [[_cell(v) for v in r] for r in t.head(max_rows).itertuples(index=False, name=None)]
        return {"_table": cols, "rows": rows, "n_rows": int(len(t))}
    if isinstance(obj, dict):
        return {str(k): to_struct(v, max_rows, depth + 1) for k, v in list(obj.items())[:200]}
    if isinstance(obj, (list, tuple, set)):
        return [to_struct(v, max_rows, depth + 1) for v in list(obj)[:max_rows]]
    if hasattr(obj, "tolist") and not isinstance(obj, str):  # numpy array
        try:
            return to_struct(obj.tolist(), max_rows, depth + 1)
        except Exception:
            pass
    return _cell(obj)


# ---------------------------------------------------------------- the data-only check and the JSON table
_DATE_KINDS = "Mm"  # numpy kinds: datetime64, timedelta64


def _scalar_ok(v) -> bool:
    """a single data value: number, text, true/false, date, duration or empty"""
    import datetime
    import numpy as np
    import pandas as pd
    if v is None or v is pd.NA or v is pd.NaT:
        return True
    if isinstance(v, (bool, int, float, str, np.bool_, np.integer, np.floating, np.str_,
                      datetime.date, datetime.timedelta, np.datetime64, np.timedelta64)):
        return True  # datetime.datetime and pd.Timestamp are datetime.date; pd.Timedelta is timedelta
    return False


def _is_list(v) -> bool:
    import numpy as np
    return isinstance(v, (list, tuple)) or (isinstance(v, np.ndarray) and v.ndim == 1)


def _cell_ok(v) -> bool:
    """one data value. A list is NOT: the whole agent reads list columns as text "A, B, C"
    (count_by / group_stats sep=",", has_item); join_list_columns turns lists back into that text."""
    return _scalar_ok(v)


def _item_text(x) -> str:
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return str(x).strip()


def join_list_columns(df):
    """columns where the cleaning code made Python lists (["Python", "SQL"]) become text "Python, SQL"
    again, with no model call. Returns (df, log entries, problems). Not joined (left for the model):
    an item that holds a comma itself ("Smith, John" would split wrongly later) or a non-data item
    (a nested list, a dict...). An empty list becomes empty (missing), like an empty raw cell."""
    import numpy as np
    import pandas as pd
    log, problems, out = [], [], None
    for col in df.columns:
        s = df[col]
        if isinstance(s, pd.DataFrame) or s.dtype != object:
            continue
        is_list = s.map(_is_list)
        if not is_list.any():
            continue
        items = [x for v in s[is_list] for x in v]
        bad = next((x for x in items if not _scalar_ok(x) or _is_list(x)), _MISSING)
        if bad is not _MISSING:
            problems.append(f"column {col!r} holds lists with {_show(bad)} inside; keep list columns as text 'A, B, C'")
            continue
        comma = next((x for x in items if isinstance(x, str) and "," in x), None)
        if comma is not None:
            problems.append(f"column {col!r} holds lists, and an item has a comma itself ({comma[:40]!r}), so it "
                            "cannot be joined as 'A, B, C'; keep the original text of this column")
            continue

        def join(v):
            parts = [_item_text(x) for x in v if not (x is None or x is pd.NA or (isinstance(x, float) and np.isnan(x)))]
            parts = [p for p in parts if p]
            return ", ".join(parts) if parts else None
        if out is None:
            out = df.copy()
        out[col] = s.where(~is_list, s[is_list].map(join)).astype(object)
        log.append({"action": "joined lists back to text 'A, B' (fixed step)", "column": str(col),
                    "rows_affected": int(is_list.sum())})
    return (df if out is None else out), log, problems, [c for c in df.columns if any(
        p.startswith(f"column {c!r} ") for p in problems)]


def _show(v) -> str:
    import types
    if isinstance(v, types.ModuleType):
        return f"the module `{v.__name__}`"
    text = repr(v)
    return f"{type(v).__name__} {text[:60]}"


def without_attrs(df):
    """a shallow copy with empty attrs. pandas deep-copies attrs into EVERY copy and every df[col], so
    one module there breaks the whole table ("cannot pickle 'module' object"); attrs are emptied first."""
    saved = df.attrs
    try:
        df.attrs = {}
        return df.copy(deep=False)
    finally:
        df.attrs = saved


def data_only_problems(df, max_problems: int = 5, skip=()) -> list:
    """[] when every cell of `df` is data; else one line per bad column with an example value.
    Something in df.attrs is a problem too (pandas copies attrs everywhere, see without_attrs)."""
    import pandas as pd
    problems = []
    for key, value in (df.attrs or {}).items():
        if not _cell_ok(value):
            problems.append(f"df.attrs[{key!r}] holds {_show(value)}; never put anything in attrs")
            break
    df = without_attrs(df)
    for col in df.columns:
        if col in skip:
            continue
        s = df[col]
        if isinstance(s, pd.DataFrame):
            problems.append(f"column name {col!r} is used twice")
            continue
        dtype = s.dtype
        if isinstance(dtype, pd.CategoricalDtype):
            values = list(dtype.categories)
        elif dtype == object:
            values = s.tolist()
        elif isinstance(dtype, (pd.DatetimeTZDtype, pd.StringDtype, pd.BooleanDtype)) or dtype.kind in "biuf" + _DATE_KINDS:
            continue  # typed columns can only hold data
        else:
            problems.append(f"column {col!r} has the type {dtype}; use numbers, text, dates or lists")
            continue
        bad = next((v for v in values if not _cell_ok(v)), _MISSING)
        if bad is not _MISSING:
            problems.append(f"column {col!r} holds {_show(bad)}")
        if len(problems) >= max_problems:
            break
    return problems


_MISSING = object()


def _enc(v):
    """one object-column cell as JSON: dates and durations are tagged ({"d": ...} / {"td": ...})"""
    import datetime
    import math
    import numpy as np
    import pandas as pd
    if isinstance(v, (list, tuple)) or (isinstance(v, np.ndarray) and v.ndim == 1):
        return {"l": [_enc(x) for x in v]}
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and math.isnan(v):
        return {"f": "nan"}
    if isinstance(v, float) and math.isinf(v):
        return {"f": "inf" if v > 0 else "-inf"}
    if isinstance(v, datetime.datetime):
        return {"dt": pd.Timestamp(v).isoformat()}
    if isinstance(v, datetime.date):
        return {"d": v.isoformat()}
    if isinstance(v, datetime.timedelta):
        return {"td": pd.Timedelta(v).value}
    return v


def _dec(v):
    import datetime
    import pandas as pd
    if isinstance(v, dict):
        if "l" in v:
            return [_dec(x) for x in v["l"]]
        if "f" in v:
            return float(v["f"])
        if "dt" in v:
            return pd.Timestamp(v["dt"])
        if "d" in v:
            return datetime.date.fromisoformat(v["d"])
        if "td" in v:
            return pd.Timedelta(v["td"])
    return v


def table_to_json(df) -> dict:
    """a DataFrame as plain JSON data (types kept); only call after data_only_problems(df) == []"""
    import pandas as pd
    cols = []
    for col in df.columns:
        s = df[col]
        dtype = s.dtype
        entry = {"name": col if isinstance(col, (str, int, float, bool)) else str(col), "dtype": str(dtype)}
        if isinstance(dtype, pd.CategoricalDtype):
            entry.update(kind="category", ordered=bool(dtype.ordered), codes=s.cat.codes.tolist(),
                         categories=[_enc(v) for v in dtype.categories])
        elif isinstance(dtype, pd.DatetimeTZDtype) or dtype.kind in _DATE_KINDS:
            unit = "dt" if (isinstance(dtype, pd.DatetimeTZDtype) or dtype.kind == "M") else "td"
            v = s.dt.tz_convert("UTC").dt.tz_localize(None) if isinstance(dtype, pd.DatetimeTZDtype) else s
            ns = v.astype(f"{'datetime64' if unit == 'dt' else 'timedelta64'}[ns]")
            entry.update(kind=unit, tz=str(dtype.tz) if isinstance(dtype, pd.DatetimeTZDtype) else None,
                         values=[None if pd.isna(x) else int(x.value) for x in ns])
        elif dtype == object:
            entry.update(kind="object", values=[_enc(v) for v in s.tolist()])
        else:  # numbers, true/false, nullable numbers, text dtypes
            entry.update(kind="plain", values=[_enc(v) for v in s.astype(object).tolist()])
        cols.append(entry)
    return {"columns": cols, "n_rows": int(len(df))}


def table_from_json(data: dict):
    """the DataFrame of table_to_json, with the same column types"""
    import pandas as pd
    out = {}
    for c in data["columns"]:
        kind, dtype = c["kind"], c["dtype"]
        if kind == "category":
            cats = [_dec(v) for v in c["categories"]]
            s = pd.Series(pd.Categorical.from_codes(c["codes"], categories=cats, ordered=c["ordered"]))
        elif kind == "dt":
            s = pd.Series(pd.to_datetime([pd.NaT if v is None else v for v in c["values"]], unit="ns"))
            if c.get("tz"):
                s = s.dt.tz_localize("UTC").dt.tz_convert(c["tz"])
            s = s.astype(dtype)
        elif kind == "td":
            s = pd.Series(pd.to_timedelta([pd.NaT if v is None else v for v in c["values"]], unit="ns")).astype(dtype)
        elif kind == "object":
            s = pd.Series([_dec(v) for v in c["values"]], dtype=object)
        else:
            values = [_dec(v) for v in c["values"]]
            try:
                s = pd.Series(values, dtype=object).astype(dtype)
            except (TypeError, ValueError):
                s = pd.Series(values)
        out[len(out)] = s
    df = pd.DataFrame(out)
    df.columns = [c["name"] for c in data["columns"]]
    if len(df.columns) == 0:
        df = pd.DataFrame(index=range(data.get("n_rows", 0)))
    return df


# ---------------------------------------------------------------- the child process
def _child(work: str) -> None:
    with open(os.path.join(work, "paths.json"), encoding="utf-8") as f:
        sys.path[:] = json.load(f)  # same packages as the app (written by the app, not by the model's code)
    import traceback
    import warnings

    # limits (Linux / Codespaces; skipped quietly on Windows)
    try:
        import resource
        mem = int(os.environ["SANDBOX_MEMORY_MB"]) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))                 # memory
        cpu = int(os.environ["SANDBOX_CPU_SECONDS"])
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))                # CPU time
        resource.setrlimit(resource.RLIMIT_FSIZE, (50 * 2**20, 50 * 2**20))  # no file above 50 MB
    except (ImportError, ValueError, OSError):
        pass

    # network off: any connection attempt raises an error
    import socket

    def _no_network(*a, **k):
        raise PermissionError("network access is disabled for analysis code")
    socket.socket.connect = _no_network
    socket.create_connection = _no_network

    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def to_plain(obj):
        if isinstance(obj, dict):
            return {k: to_plain(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(to_plain(v) for v in obj)
        if isinstance(obj, np.generic):
            return round(obj.item(), 4) if isinstance(obj.item(), float) else obj.item()
        return obj

    # a DataFrame inside a dict is printed with str(): without these options pandas hides the middle
    # columns as "...", and the explainer then invents the hidden numbers (demo Q4: median_stipend)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    report = {"output": None, "error": None, "warnings": [], "chart": False, "struct": None, "chart_fixes": []}
    os.makedirs("charts", exist_ok=True)
    df = pd.read_pickle(os.path.join(work, "df.pkl"))
    with open(os.path.join(work, "code.py"), encoding="utf-8") as f:
        code = f.read()
    with open(os.path.join(work, "mode.txt"), encoding="utf-8") as f:
        mode = f.read().strip()
    real_close = plt.close
    plt.close = plt.show = lambda *a, **k: None  # keep the chart until we save it
    scope = {"df": df, "pd": pd, "np": np, "plt": plt, **helper_functions()}
    _set_cutoff(df)
    undo = _watch_filters() if mode != "clean" else None
    import contextlib
    import io
    printed = io.StringIO()  # what the code print()ed: sent back when `result` is empty (chocolate ch07)
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(printed):
        warnings.simplefilter("always")
        try:
            exec(compile(code, "<analysis>", "exec"), scope)
            if mode != "clean":
                _constant_columns(scope, df)
            if mode == "clean":
                _export_clean(scope, work, report, to_plain)
            result = scope.get("result") if mode != "clean" else None
            if result is not None and not isinstance(result, matplotlib.artist.Artist):
                try:
                    result = drop_empty_columns(result, report["chart_fixes"])
                except Exception:
                    pass  # a fix must never break the analysis
                report["output"] = str(to_plain(result))[:20000]
                try:
                    report["struct"] = to_struct(result)
                except Exception:
                    report["struct"] = None  # the text above is still there
            if plt.get_fignums():
                from helpers import fix_chart_order
                report["chart_fixes"] = fix_chart_order()  # largest bar on top, bar_chart's order kept
                plt.savefig(os.path.join(work, "chart.png"), bbox_inches="tight", dpi=120)
                report["chart"] = True
        except MemoryError:
            report["error"] = "MemoryError: the code used more than the memory limit."
        except Exception:
            report["error"] = traceback.format_exc(limit=3).replace('File "<analysis>"', "File <your code>")
    if undo:
        undo()
    text = printed.getvalue()
    report["printed"] = text if len(text) <= PRINTED_MAX else text[:PRINTED_MAX] + f"\n... ({len(text):,} characters in all)"
    def ours(w):  # the helpers' checks (ZeroMatch, LossyParse, MixedUnits): never pushed out by other warnings
        return str(w.message).startswith(("ZeroMatch", "LossyParse", "MixedUnits", "ConstantColumn"))
    zero = [w for w in caught if ours(w)]
    rest = [w for w in caught if not ours(w)]
    report["warnings"] = [f"{w.category.__name__}: {w.message}" for w in (zero[:4] + rest)][:10]
    real_close("all")
    with open(os.path.join(work, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, default=str)


def _export_clean(scope: dict, work: str, report: dict, to_plain) -> None:
    """cleaning mode: check `clean` holds only data, then write it as JSON text for the app"""
    import pandas as pd
    clean = scope.get("clean")
    if not isinstance(clean, pd.DataFrame):
        report["error"] = "The code must define `clean` as a pandas DataFrame."
        return
    attrs = data_only_problems(clean, skip=list(clean.columns))  # only the attrs, no copy of the table
    clean, joined, list_problems, list_cols = join_list_columns(without_attrs(clean))
    problems = attrs + list_problems + data_only_problems(clean, skip=list_cols)
    if problems:
        report["error"] = ("DataError: `clean` holds values that are not data:\n- " + "\n- ".join(problems)
                           + "\nEvery cell must be a number, text, true/false, a date or empty; list columns stay "
                             "text 'A, B, C'. Never store a module, function, regex, set, dict or other object in a cell.")
        return
    with open(os.path.join(work, "clean.json"), "w", encoding="utf-8") as f:
        json.dump(table_to_json(clean), f, ensure_ascii=False)
    log = scope.get("log", [])
    report["log"] = ([to_plain(x) for x in log if isinstance(x, dict)] if isinstance(log, (list, tuple)) else []) + joined


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--child":
    _child(sys.argv[2])
