# Several tables in one go: every sheet of an Excel file, or several uploaded files. No model calls.
#
#   read_tables(source, kind, name)  -> {table name: DataFrame}; empty sheets are left out
#   combine(tables)                  -> {"df", "log", "left_out", "joins", "stacked"}: the automatic plan
#       1. tables with the same columns (one sheet per month, one file per branch) are STACKED into one, with a
#          column `source` that says which sheet or file each row came from
#       2. the other tables are JOINED onto the biggest one by a key column found by find_keys (only when the
#          other table has one row per key, so the rows of the big table are never multiplied)
#       3. a table with no key is left out and named, so the user can pick it alone instead
#   find_keys(left, right)           -> key pairs ranked by how many of left's keys right has
#   join(left, right, lkey, rkey)    -> {"df", "log", "matched", "unmatched", ...}: a left join, keys compared
#       after trimming, case folding, Arabic-Indic digits and "12.0" -> "12"; never adds or drops a left row
#       unless right repeats a key (then the log says how many rows were added)
#   only(tables, name)               -> one table as it is
#
# Single tables keep their old path: the agent calls combine() only when there are 2+ tables.
# Tests: python test_multi_table.py
import io
import os
import re

import pandas as pd

import cleaning
import column_words

SOURCE_COL = "source"
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_WHOLE = re.compile(r"^-?\d+\.0+$")


def _i(x) -> str:
    """a table, column or value name inside an English log line, wrapped in Unicode isolate marks (invisible), so an
    Arabic name does not reorder the words around it on the page ("on رقم العميل = رقم العميل: 84 of 90 rows")"""
    return "\u2068" + str(x) + "\u2069"


# ---------- reading ----------
def read_tables(source, kind: str, name: str = "data") -> dict:
    """kind "csv" or "excel". Excel: every sheet that has data, named by its sheet. CSV: one table named `name`."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    if kind == "csv":
        return {name: pd.read_csv(source)}
    sheets = pd.read_excel(source, sheet_name=None)
    out = {str(k): v for k, v in sheets.items() if not _empty(v)}
    if not out and sheets:  # every sheet is empty: keep the first one, the caller reports 0 rows
        k = next(iter(sheets))
        out[str(k)] = sheets[k]
    return out


def file_name(path: str) -> str:
    """'C:/x/sales 2024.xlsx' -> 'sales 2024' (Gradio adds a temp folder; the user knows the file by its name)"""
    return os.path.splitext(os.path.basename(str(path)))[0] or "data"


def _empty(d: pd.DataFrame) -> bool:
    return d is None or d.shape[1] == 0 or bool(cleaning.empty_rows(d).all())


def tidy(d: pd.DataFrame) -> tuple:
    """a title above the headers is moved out of the way (cleaning.header_suggestion), so two sheets with the
    same headers under different titles still stack. Returns (table, note or None)."""
    s = cleaning.header_suggestion(d)
    if s:
        return cleaning.use_header(d, s["row"]), f"used row {s['row'] + 2} as the column names (a title was above it)"
    d = d[~cleaning.empty_rows(d)].reset_index(drop=True) if len(d) else d
    return d, None


# ---------- keys ----------
def _col_key(c) -> str:
    return re.sub(r"[\s_\-]+", " ", str(c)).strip().casefold()


def norm_keys(s: pd.Series) -> pd.Series:
    """the value two tables compare on: ' C001 ' == 'c001', 12 == 12.0 == '12' == '١٢'. Missing stays missing."""
    t = s.astype("string").str.strip().str.casefold().str.translate(_DIGITS)
    t = t.where(~t.fillna("").str.match(_WHOLE), t.str.replace(r"\.0+$", "", regex=True))
    return t.mask(t.fillna("").eq(""))


# what a key column is about, so "Order ID" never joins "Customer ID" (English and Arabic, one meaning per group)
_ENTITY = {
    "order": ["order", "orders", "طلب", "طلبات", "طلبيه", "اوردر"],
    "customer": ["customer", "customers", "client", "clients", "buyer", "عميل", "عملاء", "زبون", "مشتري"],
    "product": ["product", "products", "item", "items", "sku", "article", "منتج", "منتجات", "صنف", "اصناف", "سلعه"],
    "invoice": ["invoice", "invoices", "bill", "receipt", "فاتوره", "فواتير", "ايصال"],
    "employee": ["employee", "employees", "staff", "emp", "موظف", "موظفين", "عامل"],
    "store": ["store", "shop", "branch", "outlet", "فرع", "متجر", "محل", "معرض"],
    "supplier": ["supplier", "vendor", "مورد", "موردين"],
    "user": ["user", "users", "member", "account", "مستخدم", "عضو", "حساب"],
    "category": ["category", "categories", "group", "type", "فئه", "تصنيف", "نوع", "مجموعه"],
    "city": ["city", "town", "مدينه", "مدن"],
    "region": ["region", "area", "state", "province", "منطقه", "محافظه", "اقليم"],
    "country": ["country", "دوله", "بلد"],
    "deal": ["deal", "transaction", "صفقه", "معامله"],
    "property": ["property", "unit", "عقار", "وحده"],
}
_ENTITY_OF = {w: k for k, ws in _ENTITY.items() for w in ws}
# words that say "this is a key/name", not what it is about
_KEY_WORDS = {"id", "ids", "code", "no", "number", "num", "nbr", "key", "ref", "reference", "name", "#",
              "رقم", "كود", "رمز", "معرف", "مرجع", "مرجعي", "اسم"}
_ROLES = ("qty", "count", "price", "total", "unit", "money")  # a column whose name says one of these is a measure


def _entity(col) -> str:
    """'Product Code' -> 'product', 'رقم الطلب' -> 'order', 'Code' -> '' (no subject), 'prod_ref' -> 'prod'"""
    words = []
    for w in column_words.norm(col).split():
        w = w[2:] if w.startswith("ال") and len(w) > 3 else w
        if w and w not in _KEY_WORDS:
            words.append(_ENTITY_OF.get(w, w))
    known = [w for w in words if w in _ENTITY]
    return known[0] if known else " ".join(words)


def _same_subject(a, b) -> bool:
    """two key names can be the same key: same subject, or one of them names no subject ('Code', 'رقم')"""
    ea, eb = _entity(a), _entity(b)
    if not ea or not eb or ea == eb:
        return True
    if ea in _ENTITY and eb in _ENTITY:
        return False
    return ea.startswith(eb) or eb.startswith(ea) or ea[:4] == eb[:4]  # 'prod' / 'product'


def key_kind(name, s: pd.Series):
    """None when the column cannot be a join key, else "code" (text codes or names: P1, C001, Cairo), "number"
    (whole numbers, also written as text or Arabic digits) or "date". A measure (quantity, price, amount, total,
    any 'number of' column, by its English or Arabic name) is never a key, and neither are fractions or yes/no."""
    if pd.api.types.is_bool_dtype(s) or any(column_words.says(r, name) for r in _ROLES):
        return None
    v = s.dropna()
    if v.empty:
        return None
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    if pd.api.types.is_float_dtype(s):  # amounts are not keys; whole floats (ids read with a gap) are
        return "number" if bool((v == v.round()).all()) else None
    if pd.api.types.is_numeric_dtype(s):
        return "number"
    t = norm_keys(v).dropna()
    if t.str.fullmatch(r"-?\d+").mean() > 0.95:
        return "number"
    if t.str.fullmatch(r"-?\d+\.\d+").mean() > 0.5:
        return None  # prices written as text
    return "code"


def _numbering(t: pd.Series) -> bool:
    """the values are a plain count of rows: unique whole numbers with no gaps (1, 2, 3 ... n)"""
    try:
        n = pd.to_numeric(t, errors="raise").astype("int64")
    except (ValueError, TypeError):
        return False
    return len(n) > 1 and n.is_unique and int(n.max() - n.min()) + 1 == len(n) and int(n.min()) <= 1


def key_order(d: pd.DataFrame) -> list:
    """column names for a key picker, likely keys first: id names (English or Arabic), then other codes or
    whole numbers, then the rest (measures last), so a table with 100 columns shows its keys at the top"""
    def rank(c):
        k = key_kind(c, d[c])
        return 0 if k and column_words.says("id", c) else 1 if k == "code" else 2 if k else 3
    return [str(c) for c in sorted(d.columns, key=lambda c: (rank(c), list(d.columns).index(c)))]


def find_keys(left: pd.DataFrame, right: pd.DataFrame, top: int = 3) -> list:
    """column pairs (left column, right column) that look like the same key. Each: {"left", "right", "coverage"
    (share of left's distinct keys found in right), "right_unique" (right has one row per key), "same_name",
    "doubt" (None, or why the match may be a coincidence)}. Sure keys first, then right unique, coverage, same name.
    Rules (English and Arabic names alike):
      - neither column is a measure (key_kind): a quantity 1..5 is inside any running number
      - both are the same kind of value (codes with codes, whole numbers with whole numbers)
      - the names are about the same thing ("Order ID" never pairs with "Customer ID", رقم الطلب with رقم العميل)
      - whole numbers pair only when both names say they are ids, or the names are the same
      - doubtful: both sides only number their rows 1..n (two files that each count from 1 match by chance)"""
    found = []
    kinds_r = {c: key_kind(c, right[c]) for c in right.columns}
    rk = {c: norm_keys(right[c]).dropna() for c, k in kinds_r.items() if k}
    for lc in left.columns:
        kl = key_kind(lc, left[lc])
        if not kl:
            continue
        lv = norm_keys(left[lc]).dropna()
        lset = set(lv.unique())
        if not lset:
            continue
        for rc, rv in rk.items():
            if rv.empty or kinds_r[rc] != kl:
                continue
            same = _col_key(lc) == _col_key(rc) or column_words.norm(lc) == column_words.norm(rc)
            if not same and not _same_subject(lc, rc):
                continue
            ids = column_words.says("id", lc) and column_words.says("id", rc)
            if kl in ("number", "date") and not (same or ids):
                continue
            rset = set(rv.unique())
            coverage = len(lset & rset) / len(lset)
            if coverage < 0.5 and not (same and coverage > 0):
                continue
            # a yes/no or 1..5 column overlaps everything: a key must have several values, or the same name
            if len(rset) < 3 and not same:
                continue
            unique = bool(rv.is_unique)
            doubt = None
            if kl == "number" and _numbering(lv) and _numbering(rv):
                cols = _i(lc) if same else f"{_i(lc)} and {_i(rc)}"
                doubt = (f"both tables just number their rows 1, 2, 3... ({cols}), so the same number may not be "
                         "the same record")
            found.append({"left": lc, "right": rc, "coverage": round(coverage, 3), "right_unique": unique,
                          "same_name": same, "doubt": doubt})
    found.sort(key=lambda k: (k["doubt"] is None, k["right_unique"], k["coverage"] >= 0.8, k["same_name"],
                              k["coverage"]), reverse=True)
    return found[:top]


# ---------- join ----------
def join(left: pd.DataFrame, right: pd.DataFrame, lkey, rkey, right_name: str = "right", how: str = "left") -> dict:
    """left join right on lkey = rkey (normalised values). Columns of right that left already has get
    ' (<right_name>)' after their name. The right key column is dropped (left's key says the same).
    Returns {"df", "log", "matched", "unmatched", "unmatched_examples", "rows_before", "rows_after", "duplicated_keys"}"""
    if lkey not in left.columns or rkey not in right.columns:
        raise KeyError(f"key column not found: {lkey!r} or {rkey!r}")
    lk, rk = norm_keys(left[lkey]), norm_keys(right[rkey])
    dup = int(rk.dropna().duplicated().sum())
    r = right.drop(columns=[rkey]).copy()
    clash = {c: f"{c} ({right_name})" for c in r.columns if c in left.columns or c == "_key"}
    r = r.rename(columns=clash)
    r["_key"] = rk.values
    l = left.copy()
    l["_key"] = lk.values
    out = l.merge(r[r["_key"].notna()], on="_key", how=how, sort=False).drop(columns="_key")
    found = lk.isin(set(rk.dropna()))
    matched, unmatched = int(found.sum()), int((~found & lk.notna()).sum())
    examples = left.loc[~found & lk.notna(), lkey].astype(str).drop_duplicates().head(5).tolist()
    rn, lq, rq = _i(right_name), _i(lkey), _i(rkey)
    log = [f"joined '{rn}' on {lq} = {rq}: {matched:,} of {len(left):,} rows found a match"]
    if unmatched:
        log.append(f"{unmatched:,} rows have a {lq} that '{rn}' does not have (e.g. {', '.join(map(_i, examples))}); "
                   f"their '{rn}' columns are empty")
    if lk.isna().any():
        log.append(f"{int(lk.isna().sum()):,} rows have no {lq}, so nothing was joined to them")
    if dup:
        log.append(f"'{rn}' repeats {dup:,} {rq} values, so rows were added: {len(left):,} -> {len(out):,}")
    if clash:
        log.append("renamed to keep both: " + ", ".join(f"{_i(a)} -> {_i(b)}" for a, b in clash.items()))
    return {"df": out.reset_index(drop=True), "log": log, "matched": matched, "unmatched": unmatched,
            "unmatched_examples": examples, "rows_before": len(left), "rows_after": len(out), "duplicated_keys": dup}


# ---------- the automatic plan ----------
def stack(tables: dict) -> pd.DataFrame:
    """tables with the same columns, one under the other, with `source` = the table's name. Column order and
    names follow the first table (names compared after trimming and case)."""
    first = next(iter(tables.values()))
    names = {_col_key(c): c for c in first.columns}
    parts = []
    for n, d in tables.items():
        d = d.rename(columns={c: names[_col_key(c)] for c in d.columns})[list(first.columns)].copy()
        d[_source_name(first)] = n
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def _source_name(d: pd.DataFrame) -> str:
    return SOURCE_COL if SOURCE_COL not in d.columns else "source_table"


def _shape_key(d: pd.DataFrame) -> frozenset:
    return frozenset(_col_key(c) for c in d.columns)


def combine(tables: dict) -> dict:
    """the automatic plan (top of this file). Returns {"df", "log", "left_out", "joins", "stacked", "tables"}:
    `tables` are the tidied tables, by name, for the user to pick another way."""
    tidy_tables, log = {}, []
    for n, d in tables.items():
        d, note = tidy(d)
        if note:
            log.append(f"'{_i(n)}': {note}")
        if not _empty(d):
            tidy_tables[n] = d
    if not tidy_tables:
        return {"df": None, "log": log + ["no table has data"], "left_out": [], "joins": [], "stacked": [],
                "tables": {}}
    if len(tidy_tables) == 1:
        n, d = next(iter(tidy_tables.items()))
        others = [x for x in tables if x != n]
        if others:
            log.append(f"used '{_i(n)}'; {', '.join(repr(_i(x)) for x in others)} had no data")
        return {"df": d, "log": log, "left_out": [], "joins": [], "stacked": [], "tables": tidy_tables}

    # 1. stack the tables that share their columns (2+ columns, so one-column notes do not stack by chance)
    groups = {}
    for n, d in tidy_tables.items():
        groups.setdefault(_shape_key(d), []).append(n)
    blocks, stacked_by = {}, {}
    for names in groups.values():
        if len(names) > 1 and tidy_tables[names[0]].shape[1] >= 2:
            label = " + ".join(names) if len(names) <= 3 else f"{names[0]} + {len(names) - 1} more"
            blocks[label] = stack({n: tidy_tables[n] for n in names})
            stacked_by[label] = names
        else:
            for n in names:
                blocks[n] = tidy_tables[n]

    # 2. join the rest onto the biggest block (the facts); small lookup tables join on a unique key
    stacked_rows = {b: len(blocks[b]) for b in stacked_by}
    main_name = max(blocks, key=lambda k: len(blocks[k]))
    df, joins, left_out, doubtful = blocks.pop(main_name), [], [], []
    pending = sorted(blocks, key=lambda k: -len(blocks[k]))
    progress = True
    while pending and progress:  # a table can join on a column another join brought in
        progress = False
        for n in list(pending):
            keys = [k for k in find_keys(df, blocks[n]) if k["right_unique"] and k["coverage"] >= 0.5]
            if not keys or keys[0]["doubt"]:
                continue
            k = keys[0]
            j = join(df, blocks[n], k["left"], k["right"], right_name=n)
            df = j["df"]
            joins.append({"table": n, "left": k["left"], "right": k["right"], "matched": j["matched"],
                          "unmatched": j["unmatched"]})
            log += j["log"]
            pending.remove(n)
            progress = True
    for n in pending:
        left_out.append(n)
        unsure = [k for k in find_keys(df, blocks[n]) if k["right_unique"] and k["coverage"] >= 0.5 and k["doubt"]]
        if unsure:  # a match that may be chance is shown, never joined silently
            k = unsure[0]
            doubtful.append({"table": n, "left": k["left"], "right": k["right"], "reason": k["doubt"]})
            log.append(f"'{_i(n)}' was NOT joined, to be safe: it matches on {_i(k['left'])} = {_i(k['right'])}, but "
                       f"{k['doubt']}. If they really are the same records, pick the two tables below and click Use this")
        else:
            log.append(f"'{_i(n)}' was not used: no column in it matches a column of the main table "
                       "(pick it alone, or join it by hand)")
    # only the stacked groups that are in the result (a stacked group can be left out like any table)
    used = {main_name} | {j["table"] for j in joins}
    stacked = [stacked_by[b] for b in stacked_by if b in used]
    log = [f"stacked {len(names)} tables with the same columns ({', '.join(map(_i, names))}): "
           f"{stacked_rows[b]:,} rows; column '{_source_name(tidy_tables[names[0]])}' says which one each row came "
           f"from" + ("" if b in used else " (this group was not used: see below)")
           for b, names in stacked_by.items()] + log
    if left_out:
        log.insert(0, f"{len(left_out)} of the {len(blocks) + 1} tables {'does' if len(left_out) == 1 else 'do'} not connect to the main table and are left "
                      "out (listed below). To analyse one of them instead, pick it as Table A")
    if joins or stacked:
        log.insert(0, f"main table: '{_i(main_name)}' ({len(df):,} rows after combining)")
    else:
        log.insert(0, f"used '{_i(main_name)}', the biggest table")
    return {"df": df, "log": log, "left_out": left_out, "joins": joins, "stacked": stacked, "tables": tidy_tables,
            "main": main_name, "doubtful": doubtful}


def only(tables: dict, name: str) -> dict:
    d = tables[name]
    return {"df": d, "log": [f"used only '{_i(name)}'"], "left_out": [n for n in tables if n != name], "joins": [],
            "stacked": [], "tables": tables, "main": name}


def notes_for_model(plan: dict) -> list:
    """lines for the agent's data notes, so the code it writes knows where the columns came from"""
    out = []
    for names in plan.get("stacked") or []:
        out.append(f"The rows come from {len(names)} sheets/files stacked together ({', '.join(names)}); "
                   f"the column '{SOURCE_COL}' says which one. Group by it to compare them.")
    for j in plan.get("joins") or []:
        out.append(f"The columns of '{j['table']}' were joined by {j['left']}; {j['unmatched']:,} rows had no match "
                   f"and are empty in those columns.")
    if plan.get("left_out"):
        out.append("Not in the data (not joined): " + ", ".join(plan["left_out"]) + ". Never answer about them.")
    return out
