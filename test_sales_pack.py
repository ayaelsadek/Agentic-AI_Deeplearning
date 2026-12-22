# Tests for privacy.py, sales_columns.py and sales_pack.py. No model calls.
#   python test_sales_pack.py        (or: pytest test_sales_pack.py)
# The small tables are made up, with every answer worked out by hand. The two real datasets (Online Retail,
# Chipotle) are checked against plain pandas written independently here; those tests are skipped when the
# files are not on this machine (set SALES_DATA to the folder that holds them).
import os

import numpy as np
import pandas as pd

from privacy import hide_personal, personal_columns, scrub_text
from sales_columns import confirm, match_columns, model_prompt, read_model_answer
from sales_pack import facts_for_model, get, prepare, run_pack, status_kind

DATA = os.environ.get("SALES_DATA", "/mnt/project-files/datasets")


def salla_like() -> pd.DataFrame:
    """a made-up Salla-style export: Arabic headers, one row per product line, the ORDER total repeated on each
    line, prices written with the currency, Arabic statuses, customer name / phone / email.
    Orders: 1001 (2 lines, done), 1002 (cancelled), 1003 (done), 1004 (returned), 1005 (pending), 1006 (done),
            1007 (done, same customer as 1001 with the phone written differently)."""
    rows = [
        # order, date, name, phone, email, product, qty, unit price, order total, status, city, payment
        (1001, "2026-01-05 10:00", "سارة أحمد", "0551234567", "sara@example.com", "عطر الورد", 1, "150 ر.س", "230 ر.س", "تم التنفيذ", "الرياض", "مدى"),
        (1001, "2026-01-05 10:00", "سارة أحمد", "0551234567", "sara@example.com", "بخور", 2, "40 ر.س", "230 ر.س", "تم التنفيذ", "الرياض", "مدى"),
        (1002, "2026-01-20 12:00", "خالد علي", "0567654321", "k@example.com", "عطر الورد", 1, "150 ر.س", "150 ر.س", "ملغي", "جدة", "Apple Pay"),
        (1003, "2026-02-03 09:30", "خالد علي", "0567654321", "k@example.com", "دهن عود", 1, "300 ر.س", "300 ر.س", "تم التوصيل", "جدة", "Apple Pay"),
        (1004, "2026-02-10 15:00", "منى حسن", "0509998888", "mona@example.com", "بخور", 3, "40 ر.س", "120 ر.س", "مسترجع", "الدمام", "مدى"),
        (1005, "2026-02-25 18:00", "منى حسن", "0509998888", "mona@example.com", "عطر الورد", 1, "150 ر.س", "150 ر.س", "بإنتظار الدفع", "الدمام", "تحويل بنكي"),
        (1006, "2026-03-01 11:00", "ريم", "0541112222", "reem@example.com", "دهن عود", 1, "300 ر.س", "300 ر.س", "تم التنفيذ", "الرياض", "مدى"),
        (1007, "2026-03-15 20:00", "سارة احمد", "+966 55 123 4567", "Sara@example.com", "عطر الورد", 2, "150 ر.س", "300 ر.س", "تم التنفيذ", "الرياض", "مدى"),
    ]
    cols = ["رقم الطلب", "تاريخ الطلب", "اسم العميل", "جوال العميل", "البريد الإلكتروني", "اسم المنتج", "الكمية",
            "سعر المنتج", "إجمالي الطلب", "حالة الطلب", "المدينة", "طريقة الدفع"]
    return pd.DataFrame(rows, columns=cols)


# ---------- privacy ----------

def test_personal_columns_by_name_and_values():
    d = salla_like().assign(contact=["a@b.co"] * 8, notes=["x"] * 8, CustomerID=range(8))
    found = personal_columns(d)
    assert {c: v["kind"] for c, v in found.items()} == {
        "اسم العميل": "name", "جوال العميل": "phone", "البريد الإلكتروني": "email", "contact": "email"}
    # product name, city and a numeric customer id are not personal data
    assert "اسم المنتج" not in found and "المدينة" not in found and "CustomerID" not in found


def test_english_export_columns():
    d = pd.DataFrame({"Billing Name": ["A B"] * 3, "Shipping Name": ["A B"] * 3, "Lineitem name": ["Mug"] * 3,
                      "Phone": ["+20 101 234 5678"] * 3, "Shipping Address1": ["1 St"] * 3,
                      "Shipping City": ["Cairo"] * 3, "Name": ["#1001"] * 3, "Customer Name": ["X"] * 3})
    kinds = {c: v["kind"] for c, v in personal_columns(d).items()}
    assert kinds == {"Billing Name": "name", "Shipping Name": "name", "Phone": "phone",
                     "Shipping Address1": "address", "Name": "name", "Customer Name": "name"}
    # "Name" in a Shopify export is the order number; hiding it costs nothing (stable labels keep it countable)


def test_words_inside_other_words_are_not_personal():
    """eval_cleaning: a "hotel" column was read as a phone ("tel")"""
    d = pd.DataFrame({"hotel": ["H0", "H1"], "cancelled": [0, 1], "is_cancelled": ["yes", "no"], "unzip_time": [1, 2],
                      "التأمين الصحي": ["نعم", "لا"], "Shipping City": ["Cairo", "Giza"], "الحي": ["النخيل", "الملقا"]})
    assert personal_columns(d) == {}


def test_places_are_not_addresses():
    """held-out cleaning run: a "city / district" column was hidden as an address, which breaks every analysis by
    place. A city, district, region or postal area stays; a street address is hidden."""
    places = pd.DataFrame({"المدينة / الحي": [f"مدينة{i}/حي{i}" for i in range(30)],
                           "الحي": [f"حي{i}" for i in range(30)], "City / District": [f"C{i}/D{i}" for i in range(30)],
                           "Shipping Province": [f"P{i}" for i in range(30)], "zip": [f"{11000 + i}" for i in range(30)],
                           "عنوان المدينة": [f"x{i}" for i in range(30)]})
    assert personal_columns(places) == {}
    homes = pd.DataFrame({"Shipping Address1": [f"{i} King Fahd Rd" for i in range(30)],
                          "العنوان": [f"شارع {i}، مبنى {i}" for i in range(30)], "street": [f"St {i}" for i in range(30)]})
    assert {c: v["kind"] for c, v in personal_columns(homes).items()} == {
        "Shipping Address1": "address", "العنوان": "address", "street": "address"}
    telco = pd.DataFrame({"PhoneService": ["Yes", "No"] * 20, "Contract": ["Month-to-month"] * 40})
    assert personal_columns(telco) == {}  # the name says phone, the values say yes / no


def test_hide_personal_keeps_the_same_person_together():
    safe, info = hide_personal(salla_like())
    phones = safe["جوال العميل"]
    assert phones[0] == phones[7]           # 0551234567 and +966 55 123 4567 are one person
    assert safe["البريد الإلكتروني"][0] == safe["البريد الإلكتروني"][7]   # case does not matter
    assert safe["اسم العميل"].nunique() == 4  # "سارة أحمد" / "سارة احمد": the same name, أ written as ا
    text = safe.to_string()
    for real in ("0551234567", "sara@example.com", "خالد علي", "0509998888"):
        assert real not in text
    assert info["key"]["جوال العميل"][phones[0]] in ("0551234567", "+966 55 123 4567")


def test_scrub_text():
    assert scrub_text("call 0551234567 or +966 55 123 4567, mail a.b@x.com") == "call [phone] or [phone], mail [email]"
    assert scrub_text("رقمي ٠٥٥١٢٣٤٥٦٧ شكرا") == "رقمي [phone] شكرا"
    assert scrub_text("Egypt 01012345678") == "Egypt [phone]"
    # numbers that are not phones survive: order ids, revenue, changes
    for keep in ("order 536365", "total 1234567.5", "change +12.5%", "invoice 1012345678", "id 2026122201"):
        assert scrub_text(keep) == keep, keep


# ---------- column matching ----------

def test_match_salla_like_arabic():
    safe, _ = hide_personal(salla_like())
    m = confirm(match_columns(safe))
    assert m["order_id"] == "رقم الطلب" and m["date"] == "تاريخ الطلب" and m["product"] == "اسم المنتج"
    assert m["quantity"] == "الكمية" and m["unit_price"] == "سعر المنتج" and m["line_total"] == "إجمالي الطلب"
    assert m["status"] == "حالة الطلب" and m["city"] == "المدينة" and m["payment"] == "طريقة الدفع"
    assert m["customer"] == "البريد الإلكتروني"  # an email tells people apart better than a name


def test_match_online_retail_names():
    d = pd.DataFrame({"InvoiceNo": ["1", "1", "2"] * 10, "StockCode": ["85123A"] * 30, "Description": ["A", "B", "C"] * 10,
                      "Quantity": [6, 2, 1] * 10, "InvoiceDate": ["2010-12-01 08:26"] * 30, "UnitPrice": [2.55, 3.39, 1.0] * 10,
                      "CustomerID": [17850.0, 17850.0, 13047.0] * 10, "Country": ["UK"] * 30})
    m = confirm(match_columns(d))
    assert (m["order_id"], m["date"], m["product"], m["quantity"], m["unit_price"], m["customer"]) == \
        ("InvoiceNo", "InvoiceDate", "Description", "Quantity", "UnitPrice", "CustomerID")


def test_price_column_holding_line_totals():
    """Chipotle's item_price is quantity x price: the values decide, not the name"""
    rng = np.random.default_rng(0)
    items = ["Bowl", "Burrito", "Chips"]
    unit = {"Bowl": 8.75, "Burrito": 9.25, "Chips": 2.15}
    rows = []
    for o in range(60):
        it = items[o % 3]
        q = int(rng.integers(1, 4))
        rows.append((o, q, it, f"${unit[it] * q:.2f} "))
    d = pd.DataFrame(rows, columns=["order_id", "quantity", "item_name", "item_price"])
    s = match_columns(d)
    assert s["line_total"]["column"] == "item_price" and s["unit_price"] is None


def test_confirm_and_model_fallback():
    d = pd.DataFrame({"col_a": ["2026-01-01", "2026-01-02"] * 5, "ref": list("abcdeabcde"), "v": [1.5, 2.5] * 5})
    s = match_columns(d)
    assert s["date"] is None  # "col_a" says nothing
    prompt = model_prompt(d, s)
    assert "col_a" in prompt and "2026-01-01" in prompt
    s2 = read_model_answer('{"date": "col_a", "product": "nope", "line_total": "v"}', d, s)
    assert s2["date"]["column"] == "col_a" and "please check" in s2["date"]["why"]
    assert s2["product"] is None  # not a real column: dropped
    m = confirm(s2, {"line_total": None})
    assert m["line_total"] is None
    try:
        confirm(s2, {"product": "col_a"})
        assert False, "one column for two roles must fail"
    except ValueError:
        pass


# ---------- metrics on the made-up Salla-style table ----------

def _salla_pack():
    safe, _ = hide_personal(salla_like())
    return run_pack(safe, confirm(match_columns(safe), {"customer": "جوال العميل"}))


def test_status_words():
    s = pd.Series(["تم التنفيذ", "ملغي", "مسترجع", "بإنتظار الدفع", "Cancelled", "refunded", "paid", "قيد التنفيذ", None])
    assert status_kind(s).tolist() == ["ok", "cancelled", "returned", "pending", "cancelled", "returned", "ok", "ok", "ok"]


def test_salla_revenue_counts_order_total_once():
    p = _salla_pack()
    # completed orders: 1001 (230, two lines), 1003 (300), 1006 (300), 1007 (300) = 1,130
    assert get(p, "revenue")["value"] == 1130.0
    assert get(p, "orders")["value"] == 4 and get(p, "orders")["all_orders"] == 7
    assert get(p, "aov")["value"] == 282.5
    assert any("order total repeated" in n for n in p["notes"])


def test_salla_cancellations():
    c = get(_salla_pack(), "cancellations")
    assert (c["cancelled"], c["returned"], c["pending"], c["total"]) == (1, 1, 1, 7)
    assert c["cancelled_value"] == 150.0 and c["returned_value"] == 120.0
    assert c["statuses"]["ملغي"]["read_as"] == "cancelled"


def test_salla_products_and_items():
    p = _salla_pack()
    top = get(p, "top_products")["table"].set_index("product")
    # completed lines: عطر 150 (1001) + 300 (1007); بخور 80; دهن عود 300 + 300
    assert top.loc["دهن عود", "revenue"] == 600.0 and top.loc["عطر الورد", "revenue"] == 450.0
    assert top.loc["بخور", "revenue"] == 80.0 and top.index[0] == "دهن عود"
    assert get(p, "items")["value"] == 7  # 1 + 2 + 1 + 1 + 2


def test_salla_months_and_customers():
    p = _salla_pack()
    t = get(p, "monthly")["table"].set_index("period")
    assert t.loc["2026-01", "revenue"] == 230 and t.loc["2026-02", "revenue"] == 300 and t.loc["2026-03", "revenue"] == 600
    assert t.loc["2026-03", "partial"]  # the data stops on 15 March
    cu = get(p, "customers")
    # completed buyers: Sara (1001, 1007), Khaled (1003), Reem (1006)
    assert cu["customers"] == 3 and cu["repeat_customers"] == 1
    march = cu["table"].set_index("month").loc["2026-03"]
    assert march["customers_new"] == 1 and march["customers_returning"] == 1 and march["revenue_returning"] == 300


def test_salla_skips_with_reasons():
    p = _salla_pack()
    assert "6 full months" in get(p, "falling")["skipped"]
    assert "180 days" in get(p, "lapsed")["skipped"]
    city = get(p, "by_city")["table"].set_index("city")
    assert city.loc["الرياض", "revenue"] == 830 and city.loc["جدة", "revenue"] == 300


def test_facts_have_no_personal_data():
    safe, _ = hide_personal(salla_like())
    p = run_pack(safe, confirm(match_columns(safe), {"customer": "جوال العميل"}))
    text = facts_for_model(p)
    for real in ("0551234567", "sara@example.com", "سارة", "خالد"):
        assert real not in text
    assert "SKIPPED: needs 6 full months" in text


def test_missing_columns_are_skipped_not_guessed():
    d = pd.DataFrame({"product": ["a", "b", "a"], "price": [1.0, 2.0, 1.0]})
    p = run_pack(d, {"product": "product", "unit_price": "price"})
    for mid in ("orders", "aov", "monthly", "customers", "lapsed", "weekday"):
        assert "skipped" in get(p, mid), mid
    assert get(p, "revenue")["skipped"] == "needs a price or total column"  # a unit price needs a quantity


def test_credit_notes_and_write_offs():
    """Online Retail style: C invoices reverse earlier sales, zero-price negative lines are stock write-offs"""
    d = pd.DataFrame({"InvoiceNo": ["1", "1", "2", "C3", "4", "5"],
                      "InvoiceDate": ["2011-01-03", "2011-01-03", "2011-01-10", "2011-01-11", "2011-01-12", "2011-01-31"],
                      "Description": ["MUG", "POSTAGE", "MUG", "MUG", "?", "BAG"],
                      "Quantity": [10, 1, 5, -5, -20, 2], "UnitPrice": [2.0, 18.0, 2.0, 2.0, 0.0, 3.0],
                      "CustomerID": [1, 1, 2, 2, None, 1]})
    p = run_pack(d, confirm(match_columns(d)))
    r = get(p, "revenue")
    assert (r["gross"], r["credit_notes"], r["value"]) == (54.0, -10.0, 44.0)
    assert get(p, "orders")["value"] == 3
    top = get(p, "top_products")["table"].set_index("product")
    assert top.loc["MUG", "revenue"] == 20.0 and "POSTAGE" not in top.index  # 20 + 10 - 10; fee left out
    c = get(p, "cancellations")
    assert c["credit"] == 1 and c["credit_value"] == 10.0 and c["adjustment"] == 1


def test_total_row_at_the_bottom_is_left_out():
    """an export with a "Total" line under the orders must not double revenue or rank "Total" as a product"""
    for word in ("Total", "الإجمالي", "Grand Total:"):
        d = pd.DataFrame({"order_id": [1, 2, 3, None], "date": ["2026-01-01", "2026-01-02", "2026-01-03", None],
                          "product": ["a", "b", "a", word], "total": [10.0, 20.0, 30.0, 60.0]})
        p = run_pack(d, confirm(match_columns(d)))
        assert get(p, "revenue")["value"] == 60.0, word
        assert word not in get(p, "top_products")["table"]["product"].tolist()
        assert any("summary row" in n for n in p["notes"])
    # a product really called "Total Care" on a normal order stays
    d = pd.DataFrame({"order_id": [1, 2], "product": ["Total Care", "total"], "total": [5.0, 7.0]})
    assert get(run_pack(d, {"order_id": "order_id", "product": "product", "line_total": "total"}), "revenue")["value"] == 12.0


# ---------- the real datasets, against plain pandas ----------

def _file(name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        raise ImportError(f"{path} not found")
    return path


def test_online_retail_full_matches_plain_pandas():
    o = pd.read_csv(_file("online_retail_full.csv.gz"), dtype={"InvoiceNo": str, "StockCode": str})
    inv, rev = o["InvoiceNo"], o["Quantity"] * o["UnitPrice"]
    sale = ~inv.str.match(r"^[A-Za-z]") & (o["Quantity"] > 0)
    credit = inv.str.startswith("C")
    gross, cred = rev[sale].sum(), rev[credit].sum()
    p = run_pack(o, confirm(match_columns(o)))
    r = get(p, "revenue")
    assert abs(r["gross"] - gross) < 0.01 and abs(r["credit_notes"] - cred) < 0.01
    assert abs(r["value"] - (gross + cred)) < 0.01
    assert get(p, "orders")["value"] == inv[sale].nunique()
    assert get(p, "cancellations")["credit"] == inv[credit].nunique()
    m = get(p, "monthly")
    assert m["partial"] == ["2011-12"] and m["full_months"] == 12
    nov = o[(sale | credit) & o["InvoiceDate"].str.startswith("2011-11")]
    assert abs(m["table"].set_index("period").loc["2011-11", "revenue"] - (nov["Quantity"] * nov["UnitPrice"]).sum()) < 0.01
    cust = o[sale & o["CustomerID"].notna()].groupby("CustomerID")["InvoiceNo"].nunique()
    cu = get(p, "customers")
    assert cu["customers"] == len(cust) and cu["repeat_customers"] == int((cust >= 2).sum())
    # PAPER CRAFT , LITTLE BIRDIE: 80,995 sold and credited back the same day; net 0, never a top product
    assert "PAPER CRAFT , LITTLE BIRDIE" not in get(p, "top_products")["table"]["product"].tolist()


def test_chipotle_matches_plain_pandas():
    c = pd.read_csv(_file("chipotle_orders.csv"))
    price = c["item_price"].str.replace("$", "", regex=False).astype(float)
    p = run_pack(c, confirm(match_columns(c)))
    assert abs(get(p, "revenue")["value"] - price.sum()) < 0.01            # 34,500.16
    assert get(p, "orders")["value"] == c["order_id"].nunique()           # 1,834
    assert abs(get(p, "aov")["value"] - round(price.sum() / c["order_id"].nunique(), 2)) < 0.01
    assert get(p, "items")["value"] == c["quantity"].sum()
    top = get(p, "top_products")["table"]
    assert top["product"].iloc[0] == price.groupby(c["item_name"]).sum().idxmax()
    for mid in ("monthly", "customers", "lapsed", "weekday"):
        assert "skipped" in get(p, mid), mid  # no dates, no customers


if __name__ == "__main__":
    import sys
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("  ok   " + name)
        except ImportError as e:
            print(f"  skip {name} ({e})")
        except Exception as e:
            failed += 1
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} of {len(tests)} sales pack tests passed")
    sys.exit(1 if failed else 0)
