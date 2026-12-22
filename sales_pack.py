"""
sales_pack.py - the fixed sales report: tested code computes every number, the model only words them.

    from privacy import hide_personal
    from sales_columns import match_columns, confirm
    from sales_pack import run_pack, facts_for_model

    safe, private = hide_personal(df)            # 1. personal data replaced by stable labels
    suggestion = match_columns(safe)             # 2. which column is what; the user checks it
    mapping = confirm(suggestion, {"customer": "Email"})
    pack = run_pack(safe, mapping)               # 3. the metrics, no model call
    text = facts_for_model(pack)                 # 4. the only thing the explain step sees

A metric whose column is missing is skipped with the reason ("needs a date column"), never guessed.

Rules every metric follows
- Revenue counts completed sales only. Cancelled and returned orders (status words, a "C" invoice prefix,
  negative quantities) are reported separately, never silently netted or mixed in.
- A whole-order total repeated on every line is counted once per order.
- A month the data starts or stops inside is marked partial and is never read as a rise or a fall.
- Fee lines (postage, shipping, bank charges, manual adjustments) count as revenue but are left out of
  product rankings, and the pack says so.
- Every share comes with its count and its total.
"""
import re

import numpy as np
import pandas as pd

from helpers import code_marker, over_time, to_dates, to_number

PACK_VERSION = "2026-12-22.1"

CANCELLED = (r"cancel|void|declin|fail|reject|abandon|expired|"
             r"ملغ|الغاء|إلغاء|ألغي|الغي|مرفوض|رفض|فشل|فاشل")
RETURNED = r"return|refund|chargeback|مسترجع|مرتجع|استرجاع|إسترجاع|الاسترجاع|الإسترجاع|استرداد|مسترد"
PENDING = (r"pending|unpaid|awaiting|on\s*hold|draft|"
           r"بانتظار|بإنتظار|انتظار|معلق|معلّق|لم يتم الدفع|غير مدفوع")
FEE = (r"^(?:post(?:age)?|dotcom postage|carriage|manual|bank charges?|amazon\s*fee|cruk commission|discount|"
       r"adjust(?:ment)?(?: bad debt)?|shipping|delivery|fee|samples?)$|"
       r"^(?:رسوم|الشحن|شحن|توصيل|خصم|تعديل)")

LAPSE_DAYS = 90       # a customer with no order for this long before the data ends counts as lapsed
TOP_K = 10


def _num(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return pd.to_numeric(s, errors="coerce").astype(float)
    return to_number(s.astype(str)).astype(float)


def _r(x, nd=2):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def _pct(a, b, nd=1):
    return None if not b else round(100.0 * float(a) / float(b), nd)


def status_kind(s: pd.Series) -> pd.Series:
    """'cancelled' / 'returned' / 'pending' / 'ok' per row, from the status words (English + Arabic).
    Returned is checked first: "refunded after cancel" is money back, so it counts as returned."""
    t = s.astype(str).str.strip().str.lower()
    out = pd.Series("ok", index=s.index, dtype=object)
    out[t.str.contains(PENDING, regex=True)] = "pending"
    out[t.str.contains(CANCELLED, regex=True)] = "cancelled"
    out[t.str.contains(RETURNED, regex=True)] = "returned"
    out[s.isna()] = "ok"
    return out


# ---------- 1. one clean table of lines ----------

def prepare(df: pd.DataFrame, mapping: dict) -> tuple:
    """(lines, info). lines has the standard columns
    [order, date, product, qty, line_rev, order_total, customer, kind, fee, city, payment].
    kind: ok / cancelled / returned / pending / adjustment. info says how each number was read."""
    m = {r: c for r, c in mapping.items() if c is not None and c in df.columns}
    info = {"mapping": m, "rows": int(len(df)), "notes": []}
    totals = total_rows(df, m)
    if totals.any():  # a "Total" line at the bottom of an export would double every sum
        info["notes"].append(f"{int(totals.sum())} summary row(s) (Total / الإجمالي) left out: they would count "
                             "the sales twice")
        df = df[~totals]
    L = pd.DataFrame(index=df.index)
    L["order"] = df[m["order_id"]].astype(str).str.strip() if "order_id" in m else pd.Series(np.nan, index=df.index)
    L["date"] = to_dates(df[m["date"]]) if "date" in m else pd.NaT
    L["product"] = df[m["product"]].astype(str).str.strip().where(df[m["product"]].notna()) if "product" in m else np.nan
    L["qty"] = _num(df[m["quantity"]]) if "quantity" in m else np.nan
    L["customer"] = df[m["customer"]].where(df[m["customer"]].notna()).astype(object) if "customer" in m else np.nan
    for extra in ("city", "payment"):
        L[extra] = df[m[extra]] if extra in m else np.nan

    # revenue of each line, and the order total when the file gives one per order
    L["line_rev"], L["order_total"] = np.nan, np.nan
    total = _num(df[m["line_total"]]) if "line_total" in m else None
    if "unit_price" in m and "quantity" in m:
        L["line_rev"] = L["qty"] * _num(df[m["unit_price"]])
        info["revenue_from"] = f"{m['quantity']} x {m['unit_price']}"
    if total is not None:
        if _is_order_total(L["order"], total, "order_id" in m, m["line_total"]):
            L["order_total"] = total
            info["notes"].append(f"'{m['line_total']}' is the order total repeated on each line: counted once per order")
            info.setdefault("revenue_from", f"{m['line_total']} (once per order)")
        elif L["line_rev"].isna().all():
            L["line_rev"] = total
            info["revenue_from"] = m["line_total"]
    if "revenue_from" not in info:
        info["revenue_from"] = None

    # what kind of row is it
    L["kind"] = status_kind(df[m["status"]]) if "status" in m else "ok"
    if "order_id" in m:
        marks = code_marker(df[m["order_id"]].astype(str))
        if marks:
            prefix = L["order"].str.extract(r"^([A-Za-z]{1,3})\d+$")[0]
            L.loc[prefix.str.upper() == "C", "kind"] = "credit"
            L.loc[prefix.notna() & (prefix.str.upper() != "C"), "kind"] = "adjustment"
            info["notes"].append("order numbers starting with C are credit notes: they reverse earlier sales, so "
                                 "they are taken off revenue (net) and reported under cancellations"
                                 + (f"; other letter prefixes ({', '.join(k for k in marks if k.upper() != 'C')}) "
                                    "are adjustments, left out of sales" if any(k.upper() != "C" for k in marks) else ""))
    neg = (L["qty"] < 0) & (L["kind"] == "ok")
    money = L["line_rev"].fillna(0) != 0
    if (neg & money).any():
        L.loc[neg & money, "kind"] = "credit"
        info["notes"].append(f"{int((neg & money).sum()):,} lines with a negative quantity are returns: taken off revenue")
    if (neg & ~money).any():
        L.loc[neg & ~money, "kind"] = "adjustment"
        info["notes"].append(f"{int((neg & ~money).sum()):,} lines with a negative quantity and no money (stock "
                             "write-offs) are left out")
    negp = (L["line_rev"] < 0) & (L["kind"] == "ok")
    if negp.any():
        L.loc[negp, "kind"] = "adjustment"
        info["notes"].append(f"{int(negp.sum()):,} lines with a negative price are adjustments, left out of sales")

    L["fee"] = L["product"].astype(str).str.strip().str.lower().str.contains(FEE, regex=True) if "product" in m else False
    if "product" in m and L["fee"].any():
        names = L.loc[L["fee"], "product"].value_counts().head(5).index.tolist()
        info["notes"].append(f"fee / postage lines ({', '.join(map(str, names))}) count as revenue but not as products")

    if "date" in m:
        bad = int(L["date"].isna().sum())
        if bad:
            info["notes"].append(f"{bad:,} rows have no readable date: left out of every trend")
    if "customer" in m:
        miss = int(L["customer"].isna().sum())
        if miss:
            info["notes"].append(f"{miss:,} of {len(L):,} rows ({_pct(miss, len(L))}%) have no customer: "
                                 "customer metrics use the rest")
    return L, info


TOTAL_WORDS = r"^(?:grand\s*)?(?:sub\s*)?totals?:?$|^sum$|^المجموع(?: الكلي)?:?$|^(?:ال)?[اإ]جمالي(?: العام| الكلي)?:?$|^الكل$"


def total_rows(df: pd.DataFrame, m: dict) -> pd.Series:
    """summary rows a spreadsheet export adds at the bottom: a cell says Total / الإجمالي and the order number
    or the date is blank. Never a real order."""
    text = df.select_dtypes(exclude="number")
    if text.empty:
        return pd.Series(False, index=df.index)
    says = text.apply(lambda s: s.astype(str).str.strip().str.lower().str.contains(TOTAL_WORDS, regex=True)).any(axis=1)
    keys = [m[r] for r in ("order_id", "date") if r in m]
    blank = df[keys].isna().any(axis=1) | (df[keys].astype(str).apply(lambda s: s.str.strip()) == "").any(axis=1) \
        if keys else pd.Series(True, index=df.index)
    return says & blank


def _is_order_total(order: pd.Series, total: pd.Series, has_order: bool, name: str = "") -> bool:
    """the same value on every line of a multi-line order (Salla-style "order total" on line rows). A name that
    says so ("order total", "إجمالي الطلب") needs one such order; any other name needs five."""
    if not has_order:
        return False
    x = pd.DataFrame({"o": order, "t": total}).dropna()
    sizes = x.groupby("o").size()
    multi = sizes[sizes > 1].index
    says_order = bool(re.search(r"order|طلب", str(name).lower()))
    if len(multi) < (1 if says_order else 5):
        return False
    same = x[x["o"].isin(multi)].groupby("o")["t"].nunique() == 1
    return bool(same.mean() >= 0.95)


def orders_table(L: pd.DataFrame) -> pd.DataFrame:
    """one row per order: [order, date, customer, revenue, kind, items]. The order's kind is the kind of its lines
    (cancelled wins over returned over pending over ok)."""
    if L["order"].isna().all():
        return pd.DataFrame(columns=["order", "date", "customer", "revenue", "kind", "items"])
    rank = {"cancelled": 5, "returned": 4, "credit": 3, "adjustment": 2, "pending": 1, "ok": 0}
    x = L.assign(_k=L["kind"].map(rank))
    g = x.groupby("order", sort=False)
    out = pd.DataFrame({
        "date": g["date"].min(),
        "customer": g["customer"].first(),
        "line_rev": g["line_rev"].sum(min_count=1),
        "order_total": g["order_total"].first(),
        "items": g["qty"].sum(min_count=1),
        "_k": g["_k"].max(),
    })
    out["revenue"] = out["order_total"].where(out["order_total"].notna(), out["line_rev"])
    inv = {v: k for k, v in rank.items()}
    out["kind"] = out["_k"].map(inv)
    return out.drop(columns=["_k", "line_rev", "order_total"]).reset_index()


# ---------- 2. the metrics ----------

def _skip(mid, title, reason):
    return {"id": mid, "title": title, "skipped": reason}


def _sales(L):
    return L[L["kind"] == "ok"]


def _net(L):
    """completed sales plus the credit notes / returns that reverse them (negative)"""
    return L[L["kind"].isin(["ok", "credit"])]


def m_revenue(L, O, info):
    t = "Revenue"
    if info["revenue_from"] is None:
        return _skip("revenue", t, "needs a price or total column")
    if len(O):
        gross = O.loc[O["kind"] == "ok", "revenue"].sum()
        credit = O.loc[O["kind"] == "credit", "revenue"].sum()
    else:
        gross = _sales(L)["line_rev"].sum()
        credit = L.loc[L["kind"] == "credit", "line_rev"].sum()
    out = {"id": "revenue", "title": t, "value": _r(gross + credit), "from": info["revenue_from"],
           "rule": "net = completed sales minus credit notes / returned lines; cancelled, returned and pending "
                   "orders are not sales and are reported separately"}
    if credit:
        out.update(gross=_r(gross), credit_notes=_r(credit))
    if L["date"].notna().any():
        d = L["date"].dropna()
        out["period"] = f"{d.min():%Y-%m-%d} to {d.max():%Y-%m-%d}"
    return out


def m_orders(L, O, info):
    t = "Orders"
    if L["order"].isna().all():
        return _skip("orders", t, "needs an order number column")
    ok = O[O["kind"] == "ok"]
    return {"id": "orders", "title": t, "value": int(len(ok)), "all_orders": int(len(O)),
            "rule": "distinct completed orders (not rows)"}


def m_aov(L, O, info):
    t = "Average order value"
    if L["order"].isna().all() or info["revenue_from"] is None:
        return _skip("aov", t, "needs an order number column and a price or total column")
    ok = O[O["kind"] == "ok"]
    if ok.empty:
        return _skip("aov", t, "no completed orders")
    return {"id": "aov", "title": t, "value": _r(ok["revenue"].mean()), "median": _r(ok["revenue"].median()),
            "n_orders": int(len(ok)), "rule": "completed revenue / completed orders; the median shows a typical order"}


def m_items(L, O, info):
    t = "Items sold"
    if L["qty"].isna().all():
        return _skip("items", t, "needs a quantity column")
    s = _sales(L)
    s = s[~s["fee"].astype(bool)]
    out = {"id": "items", "title": t, "value": _r(s["qty"].sum(), 0)}
    if not L["order"].isna().all():
        ok = O[O["kind"] == "ok"]
        out["per_order"] = _r(s["qty"].sum() / max(len(ok), 1))
    return out


def m_monthly(L, O, info):
    t = "Monthly trend"
    if L["date"].isna().all():
        return _skip("monthly", t, "needs a date column")
    if info["revenue_from"] is None:
        return _skip("monthly", t, "needs a price or total column")
    if len(O):
        base = O[O["kind"].isin(["ok", "credit"])][["date", "revenue", "kind"]]
        tab = over_time(base, "date", value="revenue", freq="M")
        orders = over_time(base[base["kind"] == "ok"], "date", freq="M")[["period", "rows"]].rename(columns={"rows": "orders"})
        tab = tab.merge(orders, on="period", how="left").drop(columns=["n"])
    else:
        tab = over_time(_net(L).rename(columns={"line_rev": "revenue"}), "date", value="revenue", freq="M").drop(columns=["n"])
    tab["revenue"] = tab["revenue"].round(2)
    full = tab[~tab["partial"]]
    out = {"id": "monthly", "title": t, "table": tab, "months": int(len(tab)), "full_months": int(len(full)),
           "partial": tab.loc[tab["partial"], "period"].tolist()}
    if len(full) >= 2:
        a, b = full.iloc[-1], full.iloc[-2]
        out["last_full_month"] = {"period": a["period"], "revenue": _r(a["revenue"]), "previous": b["period"],
                                  "previous_revenue": _r(b["revenue"]),
                                  "change_%": _pct(a["revenue"] - b["revenue"], b["revenue"])}
    if len(full) >= 13:
        a = full.iloc[-1]
        ly = str(pd.Period(a["period"], "M") - 12)
        row = tab[tab["period"] == ly]
        if len(row) and not bool(row["partial"].iloc[0]):
            out["same_month_last_year"] = {"period": ly, "revenue": _r(row["revenue"].iloc[0]),
                                           "change_%": _pct(a["revenue"] - row["revenue"].iloc[0], row["revenue"].iloc[0])}
    best = full.loc[full["revenue"].idxmax()] if len(full) else None
    if best is not None:
        out["best_month"] = {"period": best["period"], "revenue": _r(best["revenue"])}
    return out


def _product_sales(L):
    s = _net(L)
    return s[~s["fee"].astype(bool) & s["product"].notna()]


def m_top_products(L, O, info):
    t = "Top products"
    if L["product"].isna().all():
        return _skip("top_products", t, "needs a product column")
    if L["line_rev"].isna().all():
        return _skip("top_products", t, "needs a price per line (an order total cannot be split between products)")
    s = _product_sales(L)
    g = s.groupby("product").agg(revenue=("line_rev", "sum"), units=("qty", "sum"),
                                 orders=("order", "nunique"), lines=("line_rev", "size"))
    g = g.sort_values("revenue", ascending=False)
    total = g["revenue"].sum()
    g["share_%"] = (100 * g["revenue"] / total).round(1) if total else np.nan
    g["revenue"] = g["revenue"].round(2)
    top = g.head(TOP_K).reset_index()
    if L["order"].isna().all():
        top = top.drop(columns=["orders"])
    if L["qty"].isna().all():
        top = top.drop(columns=["units"])
    return {"id": "top_products", "title": t, "table": top, "n_products": int(len(g)),
            "product_revenue": _r(total), "rule": f"top {TOP_K} by revenue, completed sales, fee lines left out"}


def m_concentration(L, O, info):
    t = "Revenue concentration"
    if L["product"].isna().all() or L["line_rev"].isna().all():
        return _skip("concentration", t, "needs a product column and a price per line")
    rev = _product_sales(L).groupby("product")["line_rev"].sum().sort_values(ascending=False)
    rev = rev[rev > 0]
    n = len(rev)
    if n < 5:
        return _skip("concentration", t, f"only {n} products with sales")
    total = rev.sum()
    k20 = max(1, int(np.ceil(0.2 * n)))
    cum = rev.cumsum() / total
    n80 = int((cum < 0.8).sum() + 1)
    return {"id": "concentration", "title": t, "top20_products": k20, "n_products": n,
            "top20_share_%": _pct(rev.head(k20).sum(), total), "products_for_80%": n80,
            "products_for_80%_share_of_products_%": _pct(n80, n)}


def m_falling(L, O, info, window: int = 3, min_base_share: float = 0.002):
    t = "Falling products"
    if L["product"].isna().all() or L["date"].isna().all() or L["line_rev"].isna().all():
        return _skip("falling", t, "needs product, date and a price per line")
    s = _product_sales(L).dropna(subset=["date"])
    per = s["date"].dt.to_period("M")
    first, last = s["date"].min(), s["date"].max()
    months = pd.period_range(per.min(), per.max(), freq="M")
    full = [p for p in months if not ((p == months[0] and first.normalize() > p.start_time.normalize()) or
                                      (p == months[-1] and last.normalize() < p.end_time.normalize()))]
    if len(full) < 2 * window:
        return _skip("falling", t, f"needs {2 * window} full months, the data has {len(full)}")
    recent, before = full[-window:], full[-2 * window:-window]
    r = s[per.isin(recent)].groupby("product")["line_rev"].sum()
    b = s[per.isin(before)].groupby("product")["line_rev"].sum()
    x = pd.DataFrame({"before": b, "recent": r}).fillna(0)
    floor = min_base_share * x["before"].sum()
    x = x[x["before"] >= floor]  # tiny sellers swing by chance
    x["change"] = x["recent"] - x["before"]
    x["change_%"] = (100 * x["change"] / x["before"]).round(1)
    fall = x[x["change"] < 0].sort_values("change").head(TOP_K).round(2).reset_index()
    return {"id": "falling", "title": t, "table": fall,
            "compared": f"{recent[0]} to {recent[-1]} vs {before[0]} to {before[-1]}",
            "rule": f"full months only; products with under {min_base_share:.1%} of the earlier revenue are left out",
            "n_falling": int((x["change"] < 0).sum()), "n_compared": int(len(x))}


def m_cancellations(L, O, info):
    t = "Cancellations and returns"
    has_signal = ("status" in info["mapping"]) or (L["kind"] != "ok").any()
    if not has_signal:
        return _skip("cancellations", t, "needs an order status column (or cancel marks / negative quantities)")
    if len(O):
        c = O["kind"].value_counts()
        n = len(O)
        rev = O.groupby("kind")["revenue"].sum()
        unit = "orders"
    else:
        c = L["kind"].value_counts()
        n = len(L)
        rev = L.groupby("kind")["line_rev"].sum()
        unit = "rows"
    out = {"id": "cancellations", "title": t, "unit": unit, "total": int(n)}
    for k in ("cancelled", "returned", "credit", "pending", "adjustment"):
        out[k] = int(c.get(k, 0))
        out[f"{k}_%"] = _pct(c.get(k, 0), n)
        if k in rev.index:
            out[f"{k}_value"] = _r(abs(rev[k]))
    if "status_values" in info:  # how each status word was read, so the user can check it
        out["statuses"] = L["kind"].groupby(info["status_values"]).agg(["first", "size"]) \
            .rename(columns={"first": "read_as", "size": "rows"}).sort_values("rows", ascending=False).head(15) \
            .to_dict("index")
    out["rule"] = ("cancelled / returned / pending = order status; credit = credit notes and returned lines that "
                   "reverse earlier sales (taken off net revenue)")
    return out


def m_customers(L, O, info):
    t = "New vs returning customers"
    if L["customer"].isna().all():
        return _skip("customers", t, "needs a customer column (id, phone or email)")
    if L["date"].isna().all():
        return _skip("customers", t, "needs a date column")
    if len(O):
        x = O[(O["kind"] == "ok") & O["customer"].notna() & O["date"].notna()][["customer", "date", "revenue", "order"]]
    else:
        s = _sales(L)
        x = s[s["customer"].notna() & s["date"].notna()].rename(columns={"line_rev": "revenue"})
        x = x.assign(order=x.index)
    if x.empty:
        return _skip("customers", t, "no completed sale has both a customer and a date")
    first = x.groupby("customer")["date"].transform("min")
    x = x.assign(month=x["date"].dt.to_period("M"), first_month=first.dt.to_period("M"))
    x["type"] = np.where(x["month"] == x["first_month"], "new", "returning")
    by = x.groupby(["month", "type"]).agg(customers=("customer", "nunique"), revenue=("revenue", "sum")).unstack("type", fill_value=0)
    by.columns = [f"{a}_{b}" for a, b in by.columns]
    for col in ("customers_new", "customers_returning", "revenue_new", "revenue_returning"):
        if col not in by:
            by[col] = 0
    by["returning_revenue_%"] = (100 * by["revenue_returning"] / (by["revenue_new"] + by["revenue_returning"])).round(1)
    by = by.round(2).reset_index()
    by["month"] = by["month"].astype(str)
    orders_per = x.groupby("customer")["order"].nunique()
    repeat = int((orders_per >= 2).sum())
    return {"id": "customers", "title": t, "customers": int(len(orders_per)), "repeat_customers": repeat,
            "repeat_%": _pct(repeat, len(orders_per)), "orders_per_customer": _r(orders_per.mean()),
            "table": by[["month", "customers_new", "customers_returning", "revenue_new", "revenue_returning",
                         "returning_revenue_%"]],
            "rule": "a customer is new in the month of their first order in this data; returning after that"}


def m_lapsed(L, O, info, days: int = LAPSE_DAYS):
    t = "Customers who stopped buying"
    if L["customer"].isna().all() or L["date"].isna().all():
        return _skip("lapsed", t, "needs a customer column and a date column")
    x = (O if len(O) else L.rename(columns={"line_rev": "revenue"}))
    x = x[(x["kind"] == "ok") & x["customer"].notna() & x["date"].notna()]
    end, start = x["date"].max(), x["date"].min()
    if (end - start).days < 2 * days:
        return _skip("lapsed", t, f"needs at least {2 * days} days of data, it covers {(end - start).days}")
    g = x.groupby("customer").agg(first=("date", "min"), last=("date", "max"), revenue=("revenue", "sum"))
    eligible = g[g["first"] <= end - pd.Timedelta(days=days)]  # newer customers have not had the chance
    lapsed = eligible[eligible["last"] < end - pd.Timedelta(days=days)]
    return {"id": "lapsed", "title": t, "days": days, "data_ends": f"{end:%Y-%m-%d}",
            "lapsed": int(len(lapsed)), "eligible": int(len(eligible)), "lapsed_%": _pct(len(lapsed), len(eligible)),
            "lapsed_past_revenue": _r(lapsed["revenue"].sum()),
            "lapsed_past_revenue_%": _pct(lapsed["revenue"].sum(), eligible["revenue"].sum()),
            "rule": f"no order in the last {days} days of the data; customers whose first order is newer are left out"}


def m_weekday(L, O, info):
    t = "Sales by weekday"
    if L["date"].isna().all() or info["revenue_from"] is None:
        return _skip("weekday", t, "needs a date column and a price or total column")
    x = (O[O["kind"] == "ok"] if len(O) else _sales(L).rename(columns={"line_rev": "revenue"})).dropna(subset=["date"])
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    g = x.groupby(x["date"].dt.day_name())["revenue"].agg(["sum", "size"]).reindex(days)
    n_weeks = x["date"].dt.to_period("W").nunique()
    g = g.rename(columns={"sum": "revenue", "size": "orders" if len(O) else "rows"})
    g["revenue_%"] = (100 * g["revenue"] / g["revenue"].sum()).round(1)
    g["revenue"] = g["revenue"].round(2)
    g = g.reset_index(names="weekday")
    closed = g.loc[g["revenue"].isna() | (g["revenue"] == 0), "weekday"].tolist()
    g = g.fillna(0)
    best = g.loc[g["revenue"].idxmax()]
    return {"id": "weekday", "title": t, "table": g, "best_day": best["weekday"], "best_day_%": _r(best["revenue_%"], 1),
            "no_sales_days": closed, "weeks": int(n_weeks)}


def m_breakdown(col_role, title):
    def f(L, O, info):
        mid = f"by_{col_role}"
        if col_role not in info["mapping"]:
            return _skip(mid, title, f"needs a {col_role} column")
        x = _sales(L).copy()
        if len(O):  # one row per order: the order's first city / payment
            first = L.groupby("order")[col_role].first()
            x = O[O["kind"] == "ok"].assign(**{col_role: lambda o: o["order"].map(first)})
        else:
            x = x.rename(columns={"line_rev": "revenue"})
        g = x.groupby(col_role)["revenue"].agg(["sum", "size"]).sort_values("sum", ascending=False)
        g.columns = ["revenue", "orders" if len(O) else "rows"]
        g["share_%"] = (100 * g["revenue"] / g["revenue"].sum()).round(1)
        g["revenue"] = g["revenue"].round(2)
        return {"id": mid, "title": title, "table": g.head(TOP_K).reset_index(), "n": int(len(g))}
    return f


METRICS = [m_revenue, m_orders, m_aov, m_items, m_monthly, m_top_products, m_concentration, m_falling,
           m_cancellations, m_customers, m_lapsed, m_weekday,
           m_breakdown("city", "Sales by city"), m_breakdown("payment", "Sales by payment method")]


def run_pack(df: pd.DataFrame, mapping: dict) -> dict:
    """every metric of the pack on one confirmed mapping ({role: column or None}). No model call."""
    mapping = {r: (v["column"] if isinstance(v, dict) else v) for r, v in mapping.items()}
    L, info = prepare(df, mapping)
    if "status" in info["mapping"]:
        info["status_values"] = df[info["mapping"]["status"]].astype(str).str.strip()
    O = orders_table(L)
    metrics = []
    for f in METRICS:
        try:
            metrics.append(f(L, O, info))
        except Exception as e:  # one broken metric never stops the report
            metrics.append({"id": f.__name__.replace("m_", ""), "title": f.__name__, "error": f"{type(e).__name__}: {e}"})
    info.pop("status_values", None)
    return {"version": PACK_VERSION, "metrics": metrics, "notes": info["notes"], "rows": info["rows"],
            "mapping": info["mapping"], "revenue_from": info["revenue_from"]}


def get(pack: dict, mid: str) -> dict:
    return next((m for m in pack["metrics"] if m.get("id") == mid), {})


def facts_for_model(pack: dict, rows: int = 12) -> str:
    """the numbers, as text, for the explain step. The model writes the summary from these ONLY.
    Tables are cut to `rows` rows; customers appear only as counts."""
    parts = [f"Sales pack {pack['version']}, {pack['rows']:,} rows. Revenue read from: {pack['revenue_from']}."]
    if pack["notes"]:
        parts.append("How the data was read:\n" + "\n".join(f"- {n}" for n in pack["notes"]))
    for m in pack["metrics"]:
        if "skipped" in m:
            parts.append(f"## {m['title']}\nSKIPPED: {m['skipped']}")
            continue
        if "error" in m:
            parts.append(f"## {m['title']}\nNOT COMPUTED: {m['error']}")
            continue
        vals = {k: v for k, v in m.items() if k not in ("id", "title", "table")}
        block = f"## {m['title']}\n" + "\n".join(f"- {k}: {v}" for k, v in vals.items())
        if isinstance(m.get("table"), pd.DataFrame) and len(m["table"]):
            block += "\n" + m["table"].head(rows).to_string(index=False)
        parts.append(block)
    return "\n\n".join(parts)
