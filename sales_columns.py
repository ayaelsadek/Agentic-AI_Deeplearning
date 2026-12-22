"""
sales_columns.py - which column is the order, the date, the product ... in a shop export.

Salla lets each merchant choose and reorder the export columns, and Zid / Shopify name them differently,
so the sales pack never assumes a layout. match_columns() suggests one column per role from the column
NAME (English + Arabic synonyms) and the VALUES (dates parse, quantities are small whole numbers, an order
id repeats on line-level files ...). The user confirms or corrects the suggestion (confirm()); the model is
asked only for roles the rules could not fill (model_prompt / read_model_answer), and it sees column names
and pseudonymised examples only (run privacy.hide_personal first).

Roles
  order_id     the order / invoice number                       needed for orders and average order value
  date         when the order was placed                        needed for every trend
  product      product name or SKU                              needed for product metrics
  quantity     units on the line
  unit_price   price of ONE unit                                revenue = quantity x unit_price
  line_total   price of the line or the whole order             revenue = this column
  customer     customer id / pseudonym (phone or email works)   needed for customer metrics
  status       order status (completed, cancelled, returned ...)
  city, payment, discount, shipping                             optional extras
"""
import re

import numpy as np
import pandas as pd

from helpers import to_dates, to_number

ROLES = ["order_id", "date", "product", "quantity", "unit_price", "line_total", "customer", "status",
         "city", "payment", "discount", "shipping"]

# name synonyms per role, most specific first. Arabic forms with and without "ال" and with ة / ه.
SYNONYMS = {
    "order_id": [r"order\s*(id|no|number|#|ref)", r"invoice\s*(id|no|number)?", r"^order$", r"reference",
                 r"رقم\s*(?:ال)?طلب", r"رقم\s*(?:ال)?فاتور[ةه]", r"(?:ال)?طلب\s*رقم", r"^(?:ال)?طلب$", r"^#$", r"^id$"],
    "date": [r"order\s*date", r"invoice\s*date", r"created(\s*at)?", r"purchase\s*date", r"paid\s*at", r"^date", r"date|time",
             r"تاريخ\s*(?:ال)?طلب", r"تاريخ\s*(?:ال)?انشاء|تاريخ\s*(?:ال)?إنشاء", r"تاريخ", r"وقت"],
    "product": [r"product\s*(name|title)?", r"item\s*(name|title|description)?", r"lineitem\s*name", r"description",
                r"stock\s*code", r"sku", r"اسم\s*(?:ال)?منتج", r"(?:ال)?منتجات?", r"(?:ال)?صنف", r"(?:ال)?اصناف|(?:ال)?أصناف", r"(?:ال)?بند", r"رمز\s*(?:ال)?منتج"],
    "quantity": [r"quantity", r"^qty", r"units?\b", r"lineitem\s*quantity", r"count", r"(?:ال)?كمي[ةه]", r"(?:ال)?عدد"],
    "unit_price": [r"unit\s*price", r"price\s*per", r"item\s*price", r"lineitem\s*price", r"^price$", r"price",
                   r"سعر\s*(?:ال)?وحد[ةه]", r"سعر\s*(?:ال)?منتج", r"^(?:ال)?سعر$", r"سعر"],
    "line_total": [r"line\s*total", r"order\s*total", r"grand\s*total", r"^total", r"total\s*(amount|price)?",
                   r"amount", r"revenue", r"sales", r"subtotal", r"net\s*sales",
                   r"(?:ال)?اجمالي|(?:ال)?إجمالي", r"(?:ال)?مجموع", r"(?:ال)?مبلغ", r"قيم[ةه]\s*(?:ال)?طلب", r"(?:ال)?مبيعات", r"(?:ال)?صافي"],
    # an id, email or phone tells customers apart better than a name (two "Sara Ahmed"s), so they come first
    "customer": [r"customer\s*(id|no|number|code)", r"client\s*(id|no)", r"رقم\s*(?:ال)?عميل", r"e-?mail", r"(?:ال)?بريد",
                 r"phone|mobile", r"(?:ال)?جوال", r"customer", r"buyer", r"(?:ال)?عميل", r"(?:ال)?زبون", r"(?:ال)?مشتري"],
    "status": [r"order\s*status", r"status", r"state", r"financial\s*status", r"fulfil+ment\s*status",
               r"حال[ةه]\s*(?:ال)?طلب", r"(?:ال)?حال[ةه]"],
    "city": [r"city", r"region", r"(?:ال)?مدين[ةه]", r"(?:ال)?منطق[ةه]"],
    "payment": [r"payment\s*(method|type)?", r"طريق[ةه]\s*(?:ال)?دفع", r"(?:ال)?دفع"],
    "discount": [r"discount", r"coupon", r"(?:ال)?خصم", r"كوبون|(?:ال)?كوبون"],
    "shipping": [r"shipping\s*(cost|fee|price|amount)", r"delivery\s*(fee|cost)", r"تكلف[ةه]\s*(?:ال)?شحن", r"رسوم\s*(?:ال)?شحن", r"(?:ال)?شحن"],
}
# a word in the name that rules a role OUT ("order date" is not the order id, "shipping total" is not revenue)
NOT = {
    "order_id": r"date|status|time|total|amount|price|تاريخ|حال[ةه]|مبلغ|اجمالي|إجمالي|سعر",
    "date": r"update|modified|ship|deliver|birth|تحديث|شحن|توصيل|ميلاد",
    "product": r"price|qty|quantity|count|total|id$|سعر|كمي|عدد|اجمالي|إجمالي",
    "quantity": r"price|total|amount|سعر|مبلغ|اجمالي|إجمالي",
    "unit_price": r"total|cost|ship|discount|tax|اجمالي|إجمالي|شحن|خصم|ضريب",
    "line_total": r"ship|discount|tax|vat|cost|qty|quantity|شحن|خصم|ضريب|كمي|تكلف",
    "customer": r"note|ملاحظ|city|مدين",
    "status": r"payment|دفع",
    "city": r"", "payment": r"", "discount": r"", "shipping": r"",
}


def _norm(c) -> str:
    return re.sub(r"[_\-.]+", " ", str(c)).strip().lower()


def _name_score(role: str, col) -> float:
    """1.0 for the first synonym, a bit less for later ones, 0 when none matches or a NOT word is in the name"""
    name = _norm(col)
    bad = NOT.get(role)
    if bad and re.search(bad, name):
        return 0.0
    pats = SYNONYMS[role]
    for i, p in enumerate(pats):
        if re.search(p, name):
            return 1.0 - 0.5 * i / max(len(pats), 1)
    return 0.0


def _numbers(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    try:
        return to_number(s.astype(str))
    except Exception:
        return pd.Series(np.nan, index=s.index)


def _dates_share(s: pd.Series) -> float:
    if pd.api.types.is_datetime64_any_dtype(s):
        return 1.0
    if pd.api.types.is_numeric_dtype(s):
        return 0.0
    v = s.dropna().astype(str).head(300)
    if v.empty or not v.str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{4}-\d{2}", regex=True).mean() > 0.6:
        return 0.0
    try:
        return float(to_dates(v).notna().mean())
    except ValueError:
        return 0.0


def _value_fit(role: str, s: pd.Series, n_rows: int) -> tuple:
    """(factor 0..1, why) - how well the values fit the role. 0 rules the column out."""
    filled = s.dropna()
    if filled.empty:
        return 0.0, "empty"
    nun = filled.nunique()
    if role == "date":
        share = _dates_share(s)
        return (share, f"{share:.0%} read as dates") if share >= 0.8 else (0.0, "not dates")
    if role in ("quantity", "unit_price", "line_total", "discount", "shipping"):
        x = _numbers(s)
        ok = x.notna().mean()
        if ok < 0.8:
            return 0.0, "not numbers"
        if role == "quantity":
            whole = (x.dropna() == x.dropna().round()).mean()
            med = x.dropna().abs().median()
            if whole < 0.95 or med > 1000:
                return 0.0, "not whole unit counts"
            return 1.0, "whole numbers"
        return 1.0, "numbers"
    if role in ("order_id",):
        if _dates_share(s) >= 0.8:
            return 0.0, "dates"
        return (1.0, "an id that repeats on lines of the same order" if nun < len(filled)
                else "one value per row") if nun >= 2 else (0.0, "one value")
    if role == "product":
        if pd.api.types.is_numeric_dtype(s):
            return 0.0, "numbers"
        return (1.0, f"{nun} different products") if 2 <= nun <= max(n_rows * 0.9, 2) else (0.3, "almost all values differ")
    if role == "customer":
        return (1.0, f"{nun} different customers") if 2 <= nun < len(filled) else (0.4, "no customer repeats")
    if role == "status":
        if pd.api.types.is_numeric_dtype(s):
            return 0.0, "numbers"
        return (1.0, f"{nun} statuses") if 1 <= nun <= 30 else (0.0, "too many values for a status")
    if role in ("city", "payment"):
        return (1.0, f"{nun} values") if not pd.api.types.is_numeric_dtype(s) and nun <= 500 else (0.0, "no")
    return 1.0, ""


def match_columns(df: pd.DataFrame) -> dict:
    """{role: {"column", "score", "why"} or None}. One column per role, each column used once, the best
    score wins. A missing role is None: the metrics that need it are skipped with the reason."""
    n = len(df)
    cand = []
    for role in ROLES:
        for c in df.columns:
            ns = _name_score(role, c)
            if ns == 0:
                continue
            fit, why = _value_fit(role, df[c], n)
            if fit == 0:
                continue
            cand.append((ns * fit, role, c, f"name '{c}', {why}".strip(", ")))
    cand.sort(key=lambda t: -t[0])
    out = {r: None for r in ROLES}
    used = set()
    for score, role, c, why in cand:
        if out[role] is None and c not in used and score >= 0.3:
            out[role] = {"column": c, "score": round(score, 2), "why": why}
            used.add(c)
    _price_or_total(df, out)
    return out


def price_kind(q: pd.Series, p: pd.Series, item: pd.Series, tol: float = 0.15, min_lines: int = 20) -> dict:
    """is p the price of ONE unit or the line total? Same test as answer_checks.price_kind, on given columns:
    the one-unit price of each item = its median price on quantity == 1 lines; on quantity > 1 lines a price
    near quantity x that is a line total, near that itself a unit price. The majority decides."""
    q, p = pd.to_numeric(q, errors="coerce"), _numbers(p)
    unit = p[q == 1].groupby(item[q == 1]).median()
    many = (q > 1) & p.notna() & (p > 0)
    u = item[many].map(unit)
    ok = u.notna() & (u > 0)
    qq, pp, uu = q[many][ok], p[many][ok], u[ok]
    info = {"kind": "unclear", "n_checked": int(len(pp))}
    if len(pp) < min_lines:
        info["why"] = f"only {len(pp)} lines with quantity > 1 to compare"
        return info
    total = int((((pp / (qq * uu)) - 1).abs() <= tol).sum())
    one = int((((pp / uu) - 1).abs() <= tol).sum())
    info.update(n_total=total, n_unit=one)
    if total >= 0.6 * len(pp) and total > 3 * one:
        info["kind"] = "line_total"
    elif one >= 0.6 * len(pp) and one > 3 * total:
        info["kind"] = "unit"
    else:
        info["why"] = f"{total} lines look like totals and {one} like one-unit prices"
    return info


def _price_or_total(df: pd.DataFrame, out: dict) -> None:
    """a column called 'price' can hold line totals (Chipotle item_price): the values decide, not the name"""
    up, qt, pr = out.get("unit_price"), out.get("quantity"), out.get("product")
    if not (up and qt and pr) or out.get("line_total"):
        return
    k = price_kind(df[qt["column"]], df[up["column"]], df[pr["column"]])
    if k["kind"] == "line_total":
        out["line_total"] = dict(up, why=up["why"] + f"; values are line totals ({k['n_total']} of {k['n_checked']} "
                                                       f"lines with quantity > 1 equal quantity x unit price)")
        out["unit_price"] = None
    elif k["kind"] == "unit":
        up["why"] += f"; values are one-unit prices ({k['n_unit']} of {k['n_checked']} lines checked)"


def confirm(suggested: dict, changes: dict = None) -> dict:
    """the user's answer: {role: column or None}. changes overrides the suggestion ({"customer": None} drops it)."""
    m = {r: (v["column"] if isinstance(v, dict) else v) for r, v in suggested.items()}
    for r, c in (changes or {}).items():
        if r not in ROLES:
            raise ValueError(f"unknown role '{r}'. Roles: {ROLES}")
        m[r] = c
    cols = [c for c in m.values() if c is not None]
    dup = {c for c in cols if cols.count(c) > 1}
    if dup:
        raise ValueError(f"one column for two roles: {sorted(map(str, dup))}")
    return m


def describe(suggested: dict) -> str:
    """the suggestion as lines the user can check"""
    lines = []
    for r in ROLES:
        v = suggested.get(r)
        lines.append(f"- {r}: " + (f"{v['column']}  ({v['why']})" if v else "not found"))
    return "\n".join(lines)


# ---------- the model, only for roles the rules left empty ----------

def model_prompt(df: pd.DataFrame, suggested: dict, examples: int = 3) -> str:
    """column names + a few examples of the columns no role took. Call it on the PSEUDONYMISED table."""
    used = {v["column"] for v in suggested.values() if v}
    missing = [r for r in ("order_id", "date", "product", "quantity", "unit_price", "line_total", "customer", "status")
               if not suggested.get(r)]
    free = [c for c in df.columns if c not in used]
    if not missing or not free:
        return ""
    shown = "\n".join(f"- {c}: " + " | ".join(map(str, df[c].dropna().astype(str).drop_duplicates().head(examples)))
                      for c in free)
    return ("A shop's order export. Match each ROLE to ONE column of the list, or null when none fits.\n"
            f"Roles to fill: {missing}\n"
            "unit_price = price of one unit; line_total = price of the line or the whole order.\n"
            f"Columns not used yet, with examples:\n{shown}\n\n"
            'Answer JSON only: {"role": "exact column name or null", ...}')


def read_model_answer(text: str, df: pd.DataFrame, suggested: dict) -> dict:
    """adds the model's picks to the suggestion, marked so the user knows to check them. A pick that is not a
    real column, is already used, or fails the value check is dropped."""
    import json
    m = re.search(r"\{.*\}", text or "", flags=re.DOTALL)
    try:
        picks = json.loads(m.group()) if m else {}
    except ValueError:
        picks = {}
    out = dict(suggested)
    used = {v["column"] for v in out.values() if v}
    for role, col in picks.items():
        if role not in ROLES or out.get(role) or col is None or col not in df.columns or col in used:
            continue
        fit, why = _value_fit(role, df[col], len(df))
        if fit == 0:
            continue
        out[role] = {"column": col, "score": 0.5, "why": f"suggested by the model ({why}); please check"}
        used.add(col)
    return out
