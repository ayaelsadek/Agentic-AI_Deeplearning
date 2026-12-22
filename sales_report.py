"""
sales_report.py - the sales pack as one HTML file, in Arabic (right to left) or English.

    from sales_report import render_report, summary_prompt, check_summary
    html = render_report(pack, lang="ar", summary=text, extras=[...], title="...", currency="SAR")

- Every number on the page comes from sales_pack.run_pack. The model writes only the summary paragraph,
  from facts_for_model(pack), and check_summary() rejects any number in it that the pack does not hold.
- Charts are inline SVG (no image files, no matplotlib): the report is one file that opens anywhere, prints,
  and can be sent to a client as it is. Each bar shows its exact value on hover, and the numbers are also
  in a table under the chart.
- extras = the 2 or 3 custom questions the user reviewed: [{"question", "answer", "chart" (optional png path)}].
- Skipped metrics are listed with their reason ("needs a date column"), never hidden.
"""
import base64
import html as H
import math
import os
import re
from datetime import datetime

import pandas as pd

from sales_pack import facts_for_model, get

# ---------- words ----------
T = {
    "en": {
        "title": "Sales report", "period": "Period", "rows": "rows", "made": "Made on",
        "revenue": "Net revenue", "orders": "Orders", "aov": "Average order", "items": "Items sold",
        "cancel_rate": "Cancelled or returned", "repeat": "Repeat customers",
        "summary": "Summary", "no_summary": "No written summary in this version: the numbers below are complete.",
        "sales": "Sales", "monthly": "Revenue by month", "orders_by_month": "orders",
        "partial": "partial month", "partial_note": "Lighter bars are partial months (the data starts or stops inside them): "
                                                   "they are not a rise or a fall.",
        "last_month": "Last full month {p}: {v}, {c} vs {q}.",
        "same_month": "Same month last year ({p}): {v}, {c}.",
        "best_month": "Best full month: {p} ({v}).",
        "weekday": "Revenue by weekday", "no_sales_days": "No sales on: {d}.",
        "products": "Products", "top_products": "Top products by revenue",
        "concentration": "The top {k} products (20% of {n}) bring {s}% of product revenue; {n80} products make 80%.",
        "falling": "Falling products ({c})", "no_falling": "No product fell in {c}.",
        "returns": "Cancellations and returns", "statuses": "How each order status was read",
        "customers": "Customers", "cust_line": "{n} customers bought in this period; {r} of them ({p}%) ordered more than once "
                                               "({o} orders per customer on average).",
        "lapsed": "{n} of {e} customers ({p}%) have not ordered in the last {d} days of the data. Their past purchases "
                  "were {v} ({vp}% of these customers' revenue).",
        "new_returning": "New and returning customers by month",
        "by_city": "Sales by city", "by_payment": "Sales by payment method",
        "extras": "Your questions", "skipped": "Not in this report", "how": "How the data was read",
        "mapping": "Columns used", "privacy": "Customer names, phones and emails were replaced by labels before any "
                                             "analysis; they are not in this report.",
        "footer": "Every number in this report was computed from the data by tested code. The summary was written "
                  "from these numbers only.",
        "show_table": "Show the numbers",
        "kinds": {"cancelled": "Cancelled", "returned": "Returned", "credit": "Credit notes / returned lines",
                  "pending": "Pending (not counted as sales)", "adjustment": "Adjustments (left out)", "ok": "Completed"},
        "col": {"period": "Month", "revenue": "Revenue", "orders": "Orders", "change_%": "Change %", "product": "Product",
                "units": "Units", "share_%": "Share %", "lines": "Lines", "before": "Before", "recent": "Recent",
                "change": "Change", "weekday": "Day", "revenue_%": "Share %", "month": "Month",
                "customers_new": "New customers", "customers_returning": "Returning customers",
                "revenue_new": "Revenue, new", "revenue_returning": "Revenue, returning",
                "returning_revenue_%": "Returning share %", "city": "City", "payment": "Payment", "rows": "Rows",
                "kind": "Type", "count": "Count", "value": "Value", "status": "Status", "read_as": "Read as"},
        "roles": {"order_id": "Order number", "date": "Date", "product": "Product", "quantity": "Quantity",
                  "unit_price": "Unit price", "line_total": "Total", "customer": "Customer", "status": "Status",
                  "city": "City", "payment": "Payment", "discount": "Discount", "shipping": "Shipping"},
        "weekdays": {},
    },
    "ar": {
        "title": "تقرير المبيعات", "period": "الفترة", "rows": "صف", "made": "تاريخ التقرير",
        "revenue": "صافي الإيرادات", "orders": "الطلبات", "aov": "متوسط قيمة الطلب", "items": "القطع المباعة",
        "cancel_rate": "ملغاة أو مسترجعة", "repeat": "عملاء متكررون",
        "summary": "الملخص", "no_summary": "لا يوجد ملخص مكتوب في هذه النسخة: الأرقام التالية كاملة.",
        "sales": "المبيعات", "monthly": "الإيرادات حسب الشهر", "orders_by_month": "طلب",
        "partial": "شهر غير مكتمل", "partial_note": "الأعمدة الفاتحة أشهر غير مكتملة (البيانات تبدأ أو تنتهي في منتصفها): "
                                                   "لا تعني ارتفاعًا ولا انخفاضًا.",
        "last_month": "آخر شهر مكتمل {p}: {v}، {c} مقارنة بـ {q}.",
        "same_month": "نفس الشهر من العام الماضي ({p}): {v}، {c}.",
        "best_month": "أفضل شهر مكتمل: {p} ({v}).",
        "weekday": "الإيرادات حسب يوم الأسبوع", "no_sales_days": "لا مبيعات في: {d}.",
        "products": "المنتجات", "top_products": "أعلى المنتجات إيرادًا",
        "concentration": "أعلى {k} منتجًا (20% من {n}) تحقق {s}% من إيرادات المنتجات، و{n80} منتجًا تحقق 80%.",
        "falling": "منتجات تراجعت مبيعاتها ({c})", "no_falling": "لم يتراجع أي منتج في {c}.",
        "returns": "الإلغاءات والمرتجعات", "statuses": "كيف قُرئت كل حالة طلب",
        "customers": "العملاء", "cust_line": "اشترى {n} عميلًا في هذه الفترة، منهم {r} ({p}%) طلبوا أكثر من مرة "
                                             "(بمتوسط {o} طلب لكل عميل).",
        "lapsed": "{n} من {e} عميلًا ({p}%) لم يطلبوا خلال آخر {d} يومًا من البيانات. مشترياتهم السابقة {v} "
                  "({vp}% من إيرادات هؤلاء العملاء).",
        "new_returning": "العملاء الجدد والعائدون حسب الشهر",
        "by_city": "المبيعات حسب المدينة", "by_payment": "المبيعات حسب طريقة الدفع",
        "extras": "أسئلتك", "skipped": "غير موجود في هذا التقرير", "how": "كيف قُرئت البيانات",
        "mapping": "الأعمدة المستخدمة", "privacy": "تم استبدال أسماء العملاء وأرقام الجوال والبريد الإلكتروني برموز قبل أي "
                                                  "تحليل، ولا تظهر في هذا التقرير.",
        "footer": "كل رقم في هذا التقرير محسوب من البيانات بكود مختبر. الملخص مكتوب من هذه الأرقام فقط.",
        "show_table": "عرض الأرقام",
        "kinds": {"cancelled": "ملغاة", "returned": "مسترجعة", "credit": "إشعارات دائنة / بنود مرتجعة",
                  "pending": "معلقة (لا تحسب مبيعات)", "adjustment": "تسويات (مستبعدة)", "ok": "مكتملة"},
        "col": {"period": "الشهر", "revenue": "الإيرادات", "orders": "الطلبات", "change_%": "التغير %", "product": "المنتج",
                "units": "الكمية", "share_%": "الحصة %", "lines": "البنود", "before": "قبل", "recent": "مؤخرًا",
                "change": "التغير", "weekday": "اليوم", "revenue_%": "الحصة %", "month": "الشهر",
                "customers_new": "عملاء جدد", "customers_returning": "عملاء عائدون",
                "revenue_new": "إيرادات الجدد", "revenue_returning": "إيرادات العائدين",
                "returning_revenue_%": "حصة العائدين %", "city": "المدينة", "payment": "طريقة الدفع", "rows": "الصفوف",
                "kind": "النوع", "count": "العدد", "value": "القيمة", "status": "الحالة", "read_as": "قُرئت كـ"},
        "roles": {"order_id": "رقم الطلب", "date": "التاريخ", "product": "المنتج", "quantity": "الكمية",
                  "unit_price": "سعر الوحدة", "line_total": "الإجمالي", "customer": "العميل", "status": "الحالة",
                  "city": "المدينة", "payment": "طريقة الدفع", "discount": "الخصم", "shipping": "الشحن"},
        "weekdays": {"Monday": "الاثنين", "Tuesday": "الثلاثاء", "Wednesday": "الأربعاء", "Thursday": "الخميس",
                     "Friday": "الجمعة", "Saturday": "السبت", "Sunday": "الأحد"},
    },
}

# skip reasons and data notes are written in English by sales_pack; these turn them into Arabic
AR_TEXT = [
    (r"^needs a price or total column$", "يحتاج عمود سعر أو إجمالي"),
    (r"^needs an order number column$", "يحتاج عمود رقم الطلب"),
    (r"^needs an order number column and a price or total column$", "يحتاج عمود رقم الطلب وعمود سعر أو إجمالي"),
    (r"^no completed orders$", "لا توجد طلبات مكتملة"),
    (r"^needs a quantity column$", "يحتاج عمود الكمية"),
    (r"^needs a date column$", "يحتاج عمود التاريخ"),
    (r"^needs a product column$", "يحتاج عمود المنتج"),
    (r"^needs a price per line .*$", "يحتاج سعرًا لكل بند (إجمالي الطلب لا يمكن تقسيمه على المنتجات)"),
    (r"^needs a product column and a price per line$", "يحتاج عمود المنتج وسعرًا لكل بند"),
    (r"^only (\d+) products with sales$", r"\1 منتجات فقط عليها مبيعات"),
    (r"^needs product, date and a price per line$", "يحتاج المنتج والتاريخ وسعرًا لكل بند"),
    (r"^needs (\d+) full months, the data has (\d+)$", r"يحتاج \1 أشهر مكتملة، والبيانات فيها \2"),
    (r"^needs an order status column .*$", "يحتاج عمود حالة الطلب (أو علامات الإلغاء / كميات سالبة)"),
    (r"^needs a customer column \(id, phone or email\)$", "يحتاج عمود العميل (رقم أو جوال أو بريد)"),
    (r"^no completed sale has both a customer and a date$", "لا يوجد بيع مكتمل له عميل وتاريخ معًا"),
    (r"^needs a customer column and a date column$", "يحتاج عمود العميل وعمود التاريخ"),
    (r"^needs at least (\d+) days of data, it covers (\d+)$", r"يحتاج \1 يومًا من البيانات على الأقل، والبيانات تغطي \2"),
    (r"^needs a date column and a price or total column$", "يحتاج عمود التاريخ وعمود سعر أو إجمالي"),
    (r"^needs a city column$", "يحتاج عمود المدينة"),
    (r"^needs a payment column$", "يحتاج عمود طريقة الدفع"),
    (r"^(\d+) summary row\(s\) .*$", r"تم استبعاد \1 صف إجمالي (Total / الإجمالي) لأنه يكرر المبيعات"),
    (r"^'(.+)' is the order total repeated on each line: counted once per order$",
     r"العمود '\1' هو إجمالي الطلب مكررًا في كل بند: يحسب مرة واحدة لكل طلب"),
    (r"^order numbers starting with C are credit notes.*?(; other letter prefixes \((.+)\) are adjustments, left out of sales)?$",
     r"أرقام الطلبات التي تبدأ بحرف C إشعارات دائنة تلغي مبيعات سابقة: خصمت من صافي الإيرادات"),
    (r"^([\d,]+) lines with a negative quantity are returns: taken off revenue$", r"\1 بندًا بكمية سالبة مرتجعات: خصمت من الإيرادات"),
    (r"^([\d,]+) lines with a negative quantity and no money .*$", r"\1 بندًا بكمية سالبة وبدون مبلغ (شطب مخزون): مستبعدة"),
    (r"^([\d,]+) lines with a negative price are adjustments.*$", r"\1 بندًا بسعر سالب تسويات: مستبعدة من المبيعات"),
    (r"^fee / postage lines \((.+)\) count as revenue but not as products$",
     r"بنود الرسوم والشحن (\1) تحسب في الإيرادات وليست منتجات"),
    (r"^([\d,]+) rows have no readable date: left out of every trend$", r"\1 صفًا بدون تاريخ مقروء: مستبعدة من الاتجاهات"),
    (r"^([\d,]+) of ([\d,]+) rows \(([\d.]+)%\) have no customer: customer metrics use the rest$",
     r"\1 من \2 صفًا (\3%) بدون عميل: مقاييس العملاء تستخدم الباقي"),
]


def tr(text: str, lang: str) -> str:
    if lang != "ar" or not text:
        return text
    for pat, rep in AR_TEXT:
        if re.match(pat, text):
            return re.sub(pat, rep, text)
    return text


# ---------- numbers ----------

def fmt(v, nd: int = 0, currency: str = "") -> str:
    """1234567.8 -> 1,234,568 (money: no cents above 1,000)"""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    v = float(v)
    nd = 0 if abs(v) >= 1000 else nd
    s = f"{v:,.{nd}f}"
    return f"{s} {currency}".strip() if currency else s


def ltr(s) -> str:
    """dates, periods and amounts keep their left-to-right order inside Arabic text"""
    return f'<bdi dir="ltr">{H.escape(str(s))}</bdi>'


def compared_text(c: str, lang: str) -> str:
    m = re.match(r"^(\S+) to (\S+) vs (\S+) to (\S+)$", c or "")
    if not m:
        return H.escape(c or "")
    a, b, x, y = (ltr(g) for g in m.groups())
    return f"{a} إلى {b} مقابل {x} إلى {y}" if lang == "ar" else f"{a} to {b} vs {x} to {y}"


def period_text(period: str, lang: str) -> str:
    a, _, b = (period or "").partition(" to ")
    return f"{ltr(a)} {'إلى' if lang == 'ar' else 'to'} {ltr(b)}" if b else H.escape(period or "")


def signed_pct(v, lang) -> str:
    if v is None:
        return "–"
    word = ("+" if v > 0 else "") + f"{v:.1f}%"
    return f'<bdi dir="ltr">{word}</bdi>'


def short(v: float) -> str:
    a = abs(v)
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            x = v / div
            return f"{x:.1f}{suf}".replace(".0" + suf, suf)
    return f"{v:,.0f}"


# ---------- charts (inline SVG) ----------
BLUE, BLUE_LIGHT, INK, MUTED, GRID = "#257de0", "#a8cbf3", "#191919", "#666666", "#e6e6e6"


def _nice_max(m: float) -> float:
    if m <= 0:
        return 1.0
    p = 10 ** math.floor(math.log10(m))
    for k in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if k * p >= m:
            return k * p
    return 10 * p


def bar_chart_v(labels, values, faint=None, tips=None, width=860, height=260, label_every=1) -> str:
    """vertical bars (one per period). faint[i]=True draws a lighter bar (partial month)."""
    n = len(values)
    if not n:
        return ""
    faint = faint or [False] * n
    left, right, top, bottom = 56, 12, 16, 42
    pw, ph = width - left - right, height - top - bottom
    vmax = _nice_max(max(max(values), 0))
    vmin = min(min(values), 0)
    span = vmax - vmin or 1
    y = lambda v: top + ph * (vmax - v) / span  # noqa: E731
    step = pw / n
    bw = max(4.0, min(48.0, step - 2))
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" class="chart" preserveAspectRatio="xMidYMid meet">']
    for i in range(5):  # grid + axis labels
        v = vmin + span * i / 4
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}" stroke-width="1"/>'
                   f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">{short(v)}</text>')
    for i, v in enumerate(values):
        x = left + step * i + (step - bw) / 2
        y0, y1 = y(max(v, 0)), y(min(v, 0))
        h = max(1.0, y1 - y0)
        col = BLUE_LIGHT if faint[i] else BLUE
        tip = H.escape(tips[i] if tips else f"{labels[i]}: {v:,.0f}")
        out.append(f'<g class="bar"><title>{tip}</title>'
                   f'<rect x="{left + step * i:.1f}" y="{top}" width="{step:.1f}" height="{ph}" fill="transparent"/>'
                   f'<rect x="{x:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{h:.1f}" rx="3" fill="{col}"/></g>')
        if i % label_every == 0 or i == n - 1:
            out.append(f'<text x="{x + bw / 2:.1f}" y="{height - bottom + 16}" text-anchor="middle" font-size="11" '
                       f'fill="{MUTED}">{H.escape(str(labels[i]))}</text>')
    out.append(f'<line x1="{left}" x2="{width - right}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="{MUTED}" stroke-width="1"/>')
    out.append("</svg>")
    return "".join(out)


def bar_chart_h(labels, values, value_text, width=860, row=26, label_w=300, rtl=False) -> str:
    """horizontal bars, biggest first, the value written at the end of each bar"""
    n = len(values)
    if not n:
        return ""
    height = row * n + 8
    pw = width - label_w - 130  # room for the value written past the longest bar
    vmax = max(max(values), 1e-9)
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" class="chart">']
    for i, (lab, v, vt) in enumerate(zip(labels, values, value_text)):
        yy = 4 + row * i
        w = max(2.0, pw * max(v, 0) / vmax)
        name = str(lab)
        name = name if len(name) <= 42 else name[:40] + "…"
        if rtl:  # names on the right, bars grow to the left
            x0 = width - label_w - 10
            out.append(f'<g><title>{H.escape(str(lab))}: {H.escape(vt)}</title>'
                       f'<text x="{width - 4}" y="{yy + row * 0.62:.1f}" text-anchor="end" font-size="12" fill="{INK}">'
                       f'{H.escape(name)}</text>'
                       f'<rect x="{x0 - w:.1f}" y="{yy + 4}" width="{w:.1f}" height="{row - 10}" rx="3" fill="{BLUE}"/>'
                       f'<text x="{x0 - w - 6:.1f}" y="{yy + row * 0.62:.1f}" text-anchor="end" font-size="11" '
                       f'fill="{MUTED}">{H.escape(vt)}</text></g>')
        else:
            out.append(f'<g><title>{H.escape(str(lab))}: {H.escape(vt)}</title>'
                       f'<text x="{label_w - 8}" y="{yy + row * 0.62:.1f}" text-anchor="end" font-size="12" fill="{INK}">'
                       f'{H.escape(name)}</text>'
                       f'<rect x="{label_w}" y="{yy + 4}" width="{w:.1f}" height="{row - 10}" rx="3" fill="{BLUE}"/>'
                       f'<text x="{label_w + w + 6:.1f}" y="{yy + row * 0.62:.1f}" font-size="11" fill="{MUTED}">'
                       f'{H.escape(vt)}</text></g>')
    out.append("</svg>")
    return "".join(out)


# ---------- tables ----------

def table(t: pd.DataFrame, lang: str, money=(), pct=(), ints=(), currency="", rename_values=None) -> str:
    if t is None or not len(t):
        return ""
    cols = T[lang]["col"]
    head = "".join(f"<th>{H.escape(cols.get(c, str(c)))}</th>" for c in t.columns)
    rows = []
    for _, r in t.iterrows():
        cells = []
        for c in t.columns:
            v = r[c]
            if rename_values and c in rename_values:
                v = rename_values[c].get(v, v)
            if c in money:
                s, cls = fmt(v, 2, currency), "num"
            elif c in pct:
                s, cls = ("–" if pd.isna(v) else f"{v:.1f}"), "num"
            elif c in ints:
                s, cls = fmt(v, 0), "num"
            elif isinstance(v, bool):
                s, cls = ("✓" if v else ""), ""
            else:
                s, cls = ("" if (not isinstance(v, str) and pd.isna(v)) else str(v)), ""
            cells.append(f'<td class="{cls}">{H.escape(s)}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def details(inner: str, lang: str) -> str:
    return f'<details><summary>{T[lang]["show_table"]}</summary>{inner}</details>' if inner else ""


# ---------- the summary: model-written, number-checked ----------

def summary_prompt(pack: dict, lang: str = "ar", shop: str = "") -> tuple:
    """(system, user) for the explain step"""
    language = "Arabic (Modern Standard, simple business wording)" if lang == "ar" else "English"
    system = ("You write the summary of a shop's sales report for the shop owner. Use ONLY the numbers in the facts; "
              "never compute a new number, never estimate, never round differently from the facts except to drop "
              "decimals. Do not mention customers by any label. A partial month is never a rise or a fall. "
              "A SKIPPED metric is not mentioned as a finding.")
    user = (f"Write the summary in {language}: 5 to 7 short bullet points, most important first (revenue and its trend, "
            "products, cancellations and returns, customers), then 2 practical suggestions that follow from the numbers. "
            "Plain text bullets starting with '- '. No headings, no tables."
            + (f" The shop: {shop}." if shop else "") + "\n\nFACTS:\n" + facts_for_model(pack))
    return system, user


_NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?\s*[KMB]?(?![\w])")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")


def _numbers_in(text: str) -> list:
    out = []
    for m in _NUM.finditer(text.translate(_AR_DIGITS)):
        s = m.group().replace(",", "").replace(" ", "")
        mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get(s[-1], 1)
        s = s.rstrip("KMB")
        try:
            out.append((m.group().strip(), float(s) * mult, mult != 1 or "." in s))
        except ValueError:
            pass
    return out


def _fact_numbers(pack: dict) -> list:
    vals = [v for _, v, _ in _numbers_in(facts_for_model(pack, rows=50))]
    for m in pack["metrics"]:  # derived figures the explain step may fairly quote
        if m.get("id") == "cancellations" and "total" in m:
            for k in ("cancelled", "returned", "credit"):
                if m.get(f"{k}_%") is not None:
                    vals.append(m[f"{k}_%"])
    return vals


def check_summary(text: str, pack: dict) -> list:
    """numbers in the summary that the facts do not hold (after rounding). [] = every number is backed.
    Small whole numbers (1-12: '3 months', 'top 10') and years are allowed."""
    facts = _fact_numbers(pack)
    bad = []
    for raw, v, approx in _numbers_in(text or ""):
        if float(v).is_integer() and (abs(v) <= 12 or 1990 <= v <= 2100):
            continue
        ok = False
        for f in facts:
            if f == 0:
                ok = v == 0
            elif approx or abs(v) >= 1000:
                ok = abs(abs(v) - abs(f)) <= max(0.051 * abs(f) if approx else 0.5, 0.5) or \
                    abs(abs(v) - abs(f)) / abs(f) <= (0.05 if approx else 0.0005)
            else:
                ok = abs(abs(v) - abs(f)) <= 0.05 + 1e-9 or round(abs(f)) == abs(v)
            if ok:
                break
        if not ok:
            bad.append(raw)
    return bad


def drop_unbacked(text: str, pack: dict) -> str:
    """the last resort: bullet lines whose numbers the facts do not hold are removed"""
    keep = [ln for ln in (text or "").splitlines() if not check_summary(ln, pack)]
    return "\n".join(keep).strip()


# ---------- the page ----------

def _section(title, body):
    return f"<section><h2>{H.escape(title)}</h2>{body}</section>" if body.strip() else ""


def _tile(label, value, sub=""):
    return (f'<div class="tile"><div class="tl">{H.escape(label)}</div><div class="tv"><bdi dir="ltr">{H.escape(value)}</bdi></div>'
            + (f'<div class="ts"><bdi dir="ltr">{sub}</bdi></div>' if sub else "") + "</div>")


def _img(path):
    if not path or not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return f'<img src="data:image/png;base64,{base64.b64encode(f.read()).decode()}" alt="">'


def _bullets(text: str) -> str:
    lines = [re.sub(r"^\s*[-•*]\s*", "", ln).strip() for ln in (text or "").splitlines() if ln.strip()]
    return "<ul>" + "".join(f"<li>{H.escape(ln)}</li>" for ln in lines) + "</ul>" if lines else ""


def render_report(pack: dict, lang: str = "ar", summary: str = None, extras: list = None, title: str = None,
                  shop: str = "", currency: str = "", privacy_columns: dict = None) -> str:
    """the whole report as one HTML string. lang "ar" (right to left) or "en"."""
    lang = "ar" if str(lang).lower().startswith("ar") else "en"
    L = T[lang]
    rtl = lang == "ar"
    cur = currency
    parts = []

    # header + tiles
    rev, orders, aov, items = (get(pack, k) for k in ("revenue", "orders", "aov", "items"))
    canc, cust = get(pack, "cancellations"), get(pack, "customers")
    period = rev.get("period", "")
    meta = " · ".join(x for x in [f"{L['period']}: {period_text(period, lang)}" if period else "",
                                  f"{pack['rows']:,} {L['rows']}",
                                  f"{L['made']}: {datetime.now():%Y-%m-%d}"] if x)
    tiles = []
    if "value" in rev:
        sub = ""
        if rev.get("credit_notes"):
            sub = (f"{fmt(rev['gross'], 0, cur)} − {fmt(abs(rev['credit_notes']), 0, cur)}")
        tiles.append(_tile(L["revenue"], fmt(rev["value"], 0, cur), H.escape(sub)))
    if "value" in orders:
        tiles.append(_tile(L["orders"], fmt(orders["value"])))
    if "value" in aov:
        tiles.append(_tile(L["aov"], fmt(aov["value"], 2, cur)))
    if "value" in items:
        tiles.append(_tile(L["items"], fmt(items["value"])))
    if "total" in canc:
        bad = sum(canc.get(k, 0) for k in ("cancelled", "returned", "credit"))
        tiles.append(_tile(L["cancel_rate"], f"{100 * bad / canc['total']:.1f}%" if canc["total"] else "–",
                           f"{bad:,} / {canc['total']:,}"))
    if "repeat_%" in cust:
        tiles.append(_tile(L["repeat"], f"{cust['repeat_%']:.1f}%", f"{cust['repeat_customers']:,} / {cust['customers']:,}"))
    parts.append(f'<div class="tiles">{"".join(tiles)}</div>')

    # summary
    parts.append(_section(L["summary"], _bullets(summary) if summary else f'<p class="muted">{L["no_summary"]}</p>'))

    # sales: months + weekday
    sales = []
    mo = get(pack, "monthly")
    if "table" in mo:
        t = mo["table"]
        tips = [f"{p}: {fmt(v, 0, cur)}" + (f" · {int(o):,} {L['orders_by_month']}" if "orders" in t and pd.notna(o) else "")
                + (f" · {L['partial']}" if pt else "")
                for p, v, o, pt in zip(t["period"], t["revenue"], t.get("orders", t["revenue"]), t["partial"])]
        every = max(1, math.ceil(len(t) / 14))
        sales.append(f"<h3>{L['monthly']}</h3><div class='chartbox' dir='ltr'>"
                     + bar_chart_v(t["period"].tolist(), t["revenue"].astype(float).tolist(), t["partial"].tolist(), tips,
                                   label_every=every) + "</div>")
        notes = []
        if mo.get("partial"):
            notes.append(L["partial_note"])
        lm = mo.get("last_full_month")
        if lm:
            notes.append(L["last_month"].format(p=ltr(lm["period"]), v=ltr(fmt(lm["revenue"], 0, cur)),
                                                c=signed_pct(lm["change_%"], lang), q=ltr(lm["previous"])))
        sm = mo.get("same_month_last_year")
        if sm:
            notes.append(L["same_month"].format(p=ltr(sm["period"]), v=ltr(fmt(sm["revenue"], 0, cur)), c=signed_pct(sm["change_%"], lang)))
        if mo.get("best_month"):
            notes.append(L["best_month"].format(p=ltr(mo["best_month"]["period"]), v=ltr(fmt(mo["best_month"]["revenue"], 0, cur))))
        sales.append("".join(f"<p>{n}</p>" for n in notes))
        cols = [c for c in ("period", "revenue", "orders", "change_%", "partial") if c in t]
        sales.append(details(table(t[cols], lang, money=("revenue",), pct=("change_%",), ints=("orders",), currency=cur), lang))
    wd = get(pack, "weekday")
    if "table" in wd:
        t = wd["table"]
        names = [L["weekdays"].get(d, d) for d in t["weekday"]]
        sales.append(f"<h3>{L['weekday']}</h3><div class='chartbox' dir='ltr'>"
                     + bar_chart_v(names, t["revenue"].astype(float).tolist(),
                                   tips=[f"{n}: {fmt(v, 0, cur)} ({p:.1f}%)" for n, v, p in zip(names, t["revenue"], t["revenue_%"])],
                                   height=200) + "</div>")
        if wd.get("no_sales_days"):
            sales.append(f"<p class='muted'>{L['no_sales_days'].format(d='، '.join(L['weekdays'].get(d, d) for d in wd['no_sales_days']) if rtl else ', '.join(wd['no_sales_days']))}</p>")
    parts.append(_section(L["sales"], "".join(sales)))

    # products
    prod = []
    tp = get(pack, "top_products")
    if "table" in tp:
        t = tp["table"]
        prod.append(f"<h3>{L['top_products']}</h3><div class='chartbox' dir='ltr'>"
                    + bar_chart_h(t["product"].tolist(), t["revenue"].astype(float).tolist(),
                                  [f"{fmt(v, 0)} · {s:.1f}%" for v, s in zip(t["revenue"], t["share_%"])], rtl=rtl) + "</div>")
        cols = [c for c in ("product", "revenue", "units", "orders", "share_%") if c in t]
        prod.append(details(table(t[cols], lang, money=("revenue",), pct=("share_%",), ints=("units", "orders"), currency=cur), lang))
    co = get(pack, "concentration")
    if "top20_share_%" in co:
        prod.append("<p>" + L["concentration"].format(k=co["top20_products"], n=co["n_products"], s=co["top20_share_%"],
                                                       n80=co["products_for_80%"]) + "</p>")
    fa = get(pack, "falling")
    if "table" in fa:
        prod.append(f"<h3>{L['falling'].format(c=compared_text(fa['compared'], lang))}</h3>")
        prod.append(table(fa["table"], lang, money=("before", "recent", "change"), pct=("change_%",), currency=cur)
                    if len(fa["table"]) else f"<p>{L['no_falling'].format(c=compared_text(fa['compared'], lang))}</p>")
    parts.append(_section(L["products"], "".join(prod)))

    # cancellations and returns
    if "total" in canc:
        rows = [{"kind": L["kinds"][k], "count": canc[k], "share_%": canc[f"{k}_%"], "value": canc.get(f"{k}_value")}
                for k in ("cancelled", "returned", "credit", "pending", "adjustment") if canc.get(k)]
        body = table(pd.DataFrame(rows, columns=["kind", "count", "share_%", "value"]), lang, money=("value",),
                     pct=("share_%",), ints=("count",), currency=cur) if rows else f"<p>0 / {canc['total']:,}</p>"
        if canc.get("statuses"):
            st = pd.DataFrame([{"status": s, "read_as": L["kinds"].get(v["read_as"], v["read_as"]), "rows": v["rows"]}
                               for s, v in canc["statuses"].items()])
            body += f"<h3>{L['statuses']}</h3>" + table(st, lang, ints=("rows",))
        parts.append(_section(L["returns"], body))

    # customers
    cu = []
    if "customers" in cust:
        cu.append("<p>" + L["cust_line"].format(n=f"{cust['customers']:,}", r=f"{cust['repeat_customers']:,}",
                                                 p=cust["repeat_%"], o=cust["orders_per_customer"]) + "</p>")
    la = get(pack, "lapsed")
    if "lapsed" in la:
        cu.append("<p>" + L["lapsed"].format(n=f"{la['lapsed']:,}", e=f"{la['eligible']:,}", p=la["lapsed_%"], d=la["days"],
                                              v=ltr(fmt(la["lapsed_past_revenue"], 0, cur)), vp=la["lapsed_past_revenue_%"]) + "</p>")
    if "table" in cust:
        cu.append(f"<h3>{L['new_returning']}</h3>" + table(cust["table"], lang, money=("revenue_new", "revenue_returning"),
                                                             pct=("returning_revenue_%",),
                                                             ints=("customers_new", "customers_returning"), currency=cur))
    parts.append(_section(L["customers"], "".join(cu)))

    # city / payment
    for mid, key, col in (("by_city", "by_city", "city"), ("by_payment", "by_payment", "payment")):
        m = get(pack, mid)
        if "table" in m:
            parts.append(_section(L[key], table(m["table"], lang, money=("revenue",), pct=("share_%",),
                                                ints=("orders", "rows"), currency=cur)))

    # the user's reviewed questions
    if extras:
        ex = []
        for e in extras[:3]:
            ex.append(f"<div class='extra'><h3>{H.escape(str(e.get('question', '')))}</h3>"
                      + _bullets(str(e.get("answer", ""))) + _img(e.get("chart")) + "</div>")
        parts.append(_section(L["extras"], "".join(ex)))

    # skipped metrics, data notes, columns
    sk = [m for m in pack["metrics"] if "skipped" in m or "error" in m]
    if sk:
        titles = {"en": {}, "ar": {"revenue": "الإيرادات", "orders": "الطلبات", "aov": "متوسط قيمة الطلب",
                                   "items": "القطع المباعة", "monthly": "الاتجاه الشهري", "top_products": "أعلى المنتجات",
                                   "concentration": "تركز الإيرادات", "falling": "المنتجات المتراجعة",
                                   "cancellations": "الإلغاءات والمرتجعات", "customers": "العملاء الجدد والعائدون",
                                   "lapsed": "العملاء المتوقفون", "weekday": "أيام الأسبوع", "by_city": "المدن",
                                   "by_payment": "طرق الدفع"}}[lang]
        parts.append(_section(L["skipped"], "<ul>" + "".join(
            f"<li><b>{H.escape(titles.get(m['id'], m['title']))}</b>: {H.escape(tr(m.get('skipped') or m.get('error', ''), lang))}</li>"
            for m in sk) + "</ul>"))
    how = [f"<li>{H.escape(tr(n, lang))}</li>" for n in pack["notes"]]
    if privacy_columns:
        how.append(f"<li>{H.escape(L['privacy'])}</li>")
    maptab = "".join(f"<tr><td>{H.escape(L['roles'].get(r, r))}</td><td><bdi>{H.escape(str(c))}</bdi></td></tr>"
                     for r, c in pack["mapping"].items())
    parts.append(_section(L["how"], (f"<ul>{''.join(how)}</ul>" if how else "")
                          + f"<h3>{L['mapping']}</h3><table class='narrow'>{maptab}</table>"))

    head_title = title or (f"{L['title']} · {shop}" if shop else L["title"])
    return f'''<!doctype html>
<html lang="{lang}" dir="{'rtl' if rtl else 'ltr'}">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{H.escape(head_title)}</title>
<style>
  :root {{ --ink:#191919; --muted:#666; --line:#e6e6e6; --accent:#1f5fb0; --soft:#f5f8fc; }}
  * {{ box-sizing:border-box; }}
  body {{ font-family:"Segoe UI", Tahoma, "Noto Naskh Arabic", "Noto Sans Arabic", Arial, sans-serif; color:var(--ink);
         max-width:960px; margin:28px auto; padding:0 18px; line-height:1.7; background:#fff; }}
  h1 {{ margin:0 0 2px; font-size:1.7em; }} .meta {{ color:var(--muted); margin:0 0 18px; font-size:.92em; }}
  h2 {{ font-size:1.25em; border-bottom:2px solid var(--line); padding-bottom:4px; margin-top:34px; }}
  h3 {{ font-size:1.02em; margin:18px 0 6px; }}
  .tiles {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(140px, 1fr)); gap:10px; }}
  .tile {{ background:var(--soft); border-radius:10px; padding:10px 14px; }}
  .tl {{ color:var(--muted); font-size:.85em; }} .tv {{ font-size:1.35em; font-weight:600; white-space:nowrap; }} .ts {{ color:var(--muted); font-size:.8em; }}
  .chartbox {{ width:100%; }} svg.chart {{ width:100%; height:auto; display:block; }}
  svg .bar:hover rect + rect {{ opacity:.8; }}
  table {{ border-collapse:collapse; width:100%; margin:8px 0 12px; font-size:.9em; }}
  table.narrow {{ width:auto; }}
  th, td {{ border-bottom:1px solid var(--line); padding:5px 8px; text-align:start; vertical-align:top; }}
  th {{ color:var(--muted); font-weight:600; }} td.num {{ text-align:end; font-variant-numeric:tabular-nums; direction:ltr; }}
  details summary {{ cursor:pointer; color:var(--accent); font-size:.9em; margin:4px 0; }}
  .muted {{ color:var(--muted); font-size:.9em; }} li {{ margin:3px 0; }}
  .extra {{ border:1px solid var(--line); border-radius:10px; padding:2px 14px 8px; margin:10px 0; }}
  .extra img {{ max-width:100%; }}
  footer {{ color:var(--muted); font-size:.85em; margin:34px 0 10px; border-top:1px solid var(--line); padding-top:8px; }}
  @media print {{ details {{ display:block; }} details > summary {{ display:none; }} body {{ margin:0; }} section {{ break-inside:avoid; }} }}
</style></head>
<body>
<h1>{H.escape(head_title)}</h1>
<p class="meta">{meta}</p>
{"".join(parts)}
<footer>{H.escape(L["footer"])} <span dir="ltr">· sales pack {H.escape(pack.get("version", ""))}</span></footer>
</body></html>'''
