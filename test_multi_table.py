# Unit tests for multi_table.py and the agent's multi-sheet / multi-file loading. No model calls, a few seconds.
#   python test_multi_table.py        (or: pytest test_multi_table.py)
import io
import os
import tempfile

import pandas as pd

import multi_table as mt


def _xlsx(sheets: dict, header: bool = True) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, d in sheets.items():
            d.to_excel(w, sheet_name=name, index=False, header=header)
    return buf.getvalue()


def _orders(n=6, start=1):
    return pd.DataFrame({"Order ID": range(start, start + n), "Product Code": ["P1", "P2", "P1", "P3", "P2", "P9"][:n],
                         "Qty": [1, 2, 3, 1, 2, 5][:n], "Price": [10.5, 20.0, 10.5, 7.25, 20.0, 3.0][:n]})


PRODUCTS = pd.DataFrame({"code": ["p1", " P2 ", "P3", "P4"], "Product name": ["Tea", "Coffee", "Cake", "Juice"],
                         "Price": [10.5, 20.0, 7.25, 5.0]})


def test_read_every_sheet_skips_empty():
    data = _xlsx({"Jan": _orders(), "Empty": pd.DataFrame(), "Products": PRODUCTS})
    t = mt.read_tables(data, "excel")
    assert list(t) == ["Jan", "Products"]


def test_norm_keys():
    s = pd.Series([" C001 ", "c001", 12, 12.0, "١٢", None, ""])
    assert mt.norm_keys(s).tolist()[:5] == ["c001", "c001", "12", "12", "12"]
    assert mt.norm_keys(s).isna().tolist()[5:] == [True, True]


def test_find_keys_picks_the_code_column():
    k = mt.find_keys(_orders(), PRODUCTS)
    assert (k[0]["left"], k[0]["right"]) == ("Product Code", "code")
    assert k[0]["right_unique"] and k[0]["coverage"] == 0.75  # P9 is not in products


def test_find_keys_ignores_amounts_and_small_numbers():
    left = pd.DataFrame({"rating": [1, 2, 3, 4, 5] * 4, "amount": [1.5, 2.5] * 10})
    right = pd.DataFrame({"stars": [1, 2, 3, 4, 5], "price": [1.5, 2.5, 3.5, 4.5, 5.5]})
    assert mt.find_keys(left, right) == []


def test_join_keeps_every_left_row_and_reports_misses():
    j = mt.join(_orders(), PRODUCTS, "Product Code", "code", right_name="Products")
    d = j["df"]
    assert len(d) == 6 and j["matched"] == 5 and j["unmatched"] == 1 and j["unmatched_examples"] == ["P9"]
    assert d.loc[d["Product Code"] == "P2", "Product name"].tolist() == ["Coffee", "Coffee"]
    assert "Price (Products)" in d.columns and "code" not in d.columns  # clash renamed, right key dropped
    assert pd.isna(d.loc[d["Product Code"] == "P9", "Product name"]).all()
    assert any("P9" in x for x in j["log"])


def test_join_log_isolates_arabic_names():
    """an Arabic column name between English words reordered the line on the page (bidi): names are isolated"""
    l = pd.DataFrame({"رقم العميل": ["ع1", "ع2", "ع9"], "المبلغ": [1, 2, 3]})
    r = pd.DataFrame({"رقم العميل": ["ع1", "ع2"], "المدينة": ["القاهرة", "الجيزة"]})
    line = mt.join(l, r, "رقم العميل", "رقم العميل", right_name="العملاء")["log"][0]
    assert "\u2068رقم العميل\u2069 = \u2068رقم العميل\u2069" in line and "'\u2068العملاء\u2069'" in line


def test_join_says_when_rows_multiply():
    right = pd.DataFrame({"code": ["P1", "P1", "P2", "P3"], "store": ["a", "b", "a", "a"]})
    j = mt.join(_orders(), right, "Product Code", "code")
    assert j["rows_after"] == 8 and j["duplicated_keys"] == 1 and any("rows were added" in x for x in j["log"])


def test_combine_stacks_monthly_sheets_and_joins_products():
    jan, feb = _orders(), _orders(4, start=100)
    feb.columns = [" order id", "PRODUCT CODE", "qty", "price"]  # same columns, other spelling
    plan = mt.combine({"Jan": jan, "Feb": feb, "Products": PRODUCTS})
    d = plan["df"]
    assert len(d) == 10 and d["source"].value_counts().to_dict() == {"Jan": 6, "Feb": 4}
    assert list(d.columns[:4]) == list(jan.columns)
    assert plan["stacked"] == [["Jan", "Feb"]] and plan["joins"][0]["table"] == "Products"
    assert d["Product name"].notna().sum() == 9  # P9 has no product
    notes = mt.notes_for_model(plan)
    assert any("'source'" in n for n in notes) and any("Products" in n for n in notes)


def test_combine_leaves_out_a_table_with_no_key():
    notes = pd.DataFrame({"Note": ["made by finance", "do not share", "v2"], "When": ["x", "y", "z"]})
    plan = mt.combine({"Orders": _orders(), "Readme": notes})
    assert len(plan["df"]) == 6 and plan["left_out"] == ["Readme"] and not plan["joins"]


def test_combine_moves_a_title_out_of_the_way():
    raw = pd.DataFrame([["Sales report 2024", None, None, None], list(_orders().columns)] +
                       _orders().values.tolist())
    raw.columns = ["Sales report", "Unnamed: 1", "Unnamed: 2", "Unnamed: 3"]
    plan = mt.combine({"Jan": raw.iloc[1:].reset_index(drop=True), "Feb": _orders(3, start=50)})
    assert len(plan["df"]) == 9 and plan["stacked"]


def test_combine_a_lookup_can_join_on_a_column_another_join_brought():
    cats = pd.DataFrame({"Category": ["Drinks", "Food"], "Manager": ["Mona", "Ali"]})
    prods = PRODUCTS.assign(Category=["Drinks", "Drinks", "Food", "Drinks"])
    plan = mt.combine({"Orders": _orders(), "Categories": cats, "Products": prods})
    assert [j["table"] for j in plan["joins"]] == ["Products", "Categories"]
    assert plan["df"].loc[0, "Manager"] == "Mona"


# ---------- the agent ----------
def _agent():
    from data_analyst_agent import DataAnalystAgent
    a = DataAnalystAgent.__new__(DataAnalystAgent)  # no Groq key needed for loading
    a.hide_personal, a.privacy, a.steps = False, {"columns": {}, "key": {}}, []
    a.cleaning, a.table_plan, a.tables = None, None, {}
    return a


def _agent_or_skip():
    try:
        return _agent()
    except ImportError as e:  # the agent's own packages (groq, ...) are not installed here
        print(f"skipped agent test: {e}")
        return None


def test_agent_single_sheet_loads_as_before():
    a = _agent_or_skip()
    if a is None:
        return
    msg = a.load_data(_xlsx({"Sheet1": _orders()}), "excel")
    assert a.df.shape == (6, 4) and a.table_plan is None and "source" not in a.df.columns, msg


def test_agent_multi_sheet_and_choices():
    a = _agent_or_skip()
    if a is None:
        return
    msg = a.load_data(_xlsx({"Jan": _orders(), "Feb": _orders(3, start=50), "Products": PRODUCTS}), "excel")
    assert a.df.shape[0] == 9 and "Product name" in a.df.columns, msg
    assert any("stacked" in n for n in a.notes)
    a.use_tables("only", left="Products")
    assert a.df.shape == (4, 3) and not a.steps
    a.use_tables("join", left="Jan", right="Products", left_key="Product Code", right_key="code")
    assert len(a.df) == 6 and a.table_plan["joins"][0]["unmatched"] == 1
    a.use_tables("join", left="Jan", right="Products")  # keys found by themselves
    assert a.table_plan["joins"][0]["left"] == "Product Code"


def test_agent_two_files():
    a = _agent_or_skip()
    if a is None:
        return
    with tempfile.TemporaryDirectory() as d:
        p1, p2 = os.path.join(d, "orders.csv"), os.path.join(d, "products.xlsx")
        _orders().to_csv(p1, index=False)
        with open(p2, "wb") as f:
            f.write(_xlsx({"Sheet1": PRODUCTS}))
        a.load_files([(p1, "csv", "orders"), (p2, "excel", "products")])
        assert a.table_names() == ["orders", "products"] and len(a.df) == 6 and "Product name" in a.df.columns


def test_agent_bad_file_clears_old_data():
    a = _agent_or_skip()
    if a is None:
        return
    a.load_data(_orders().to_csv(index=False).encode(), "csv")
    assert a.df is not None
    a.load_data(b"not an excel file", "excel")
    assert a.df is None


# ---------- wrong joins found by the six sample files uploaded together (2026-12-23) ----------
def _numbered(n, key="Order ID", **cols):
    return pd.DataFrame({key: range(1, n + 1), **{k: v[:n] for k, v in cols.items()}})


def test_a_quantity_never_joins_a_running_number():
    """الكمية 1..5 was inside orders_en's Order ID 1..100 (coverage 100%): a measure is never a key, in any language"""
    qty = [1, 2, 3, 4, 5] * 30
    for name in ("الكمية", "Qty", "Quantity", "عدد القطع", "units", "Amount", "المبلغ", "Total", "سعر الوحدة"):
        left = pd.DataFrame({name: qty, "code": ["P1"] * 150})
        assert mt.find_keys(left, _numbered(100, other=list(range(100)))) == [], name


def test_ids_about_different_things_never_pair():
    """Order ID / Customer ID, رقم الطلب / رقم العميل, and across languages"""
    for lc, rc in [("Customer ID", "Order ID"), ("رقم العميل", "رقم الطلب"), ("Customer ID", "رقم الطلب"),
                   ("رقم المنتج", "Invoice No")]:
        left = pd.DataFrame({lc: list(range(1, 21)) * 3})
        right = pd.DataFrame({rc: range(1, 31), "x": range(30)})
        assert mt.find_keys(left, right) == [], (lc, rc)


def test_ids_about_the_same_thing_pair_across_languages():
    left = pd.DataFrame({"Customer ID": [1, 2, 3, 2, 1, 4] * 5, "Amount": range(30)})
    for rc in ("رقم العميل", "ID", "Customer No", "client_id", "كود"):
        right = pd.DataFrame({rc: [1, 2, 3, 4, 5], "City": list("ABCDE")})
        k = mt.find_keys(left, right)
        assert k and k[0]["right"] == rc and k[0]["doubt"] is None, rc


def test_two_files_that_each_number_rows_from_1_are_doubtful_and_not_joined():
    """orders_ar's رقم الطلب 1..90 matched the stacked sheets' رقم الطلب 1..150 by chance"""
    for key in ("رقم الطلب", "Order ID"):
        big = _numbered(150, key, Amount=list(range(150)))
        other = _numbered(90, key, City=["Cairo"] * 90)
        plan = mt.combine({"sales": big, "orders": other})
        assert len(plan["df"]) == 150 and "City" not in plan["df"].columns, key
        assert plan["doubtful"][0]["table"] == "orders" and "orders" in plan["left_out"]
        assert any("NOT joined" in x for x in plan["log"])
    # the user can still join them by hand
    j = mt.join(big, other, key, key, right_name="orders")
    assert j["matched"] == 90


def test_a_numbered_lookup_still_joins_a_repeated_id():
    """customers numbered 1..20 ARE the targets of orders' Customer ID (repeats): not a coincidence"""
    orders = pd.DataFrame({"ID": range(1, 101), "Customer ID": [1 + i % 20 for i in range(100)], "Amount": range(100)})
    customers = pd.DataFrame({"ID": range(1, 21), "City": ["Giza"] * 20})
    plan = mt.combine({"orders": orders, "customers": customers})
    assert plan["joins"] and plan["joins"][0]["left"] == "Customer ID" and plan["df"]["City"].notna().all()


def test_ids_written_as_text_or_arabic_digits_count_as_numbers():
    s = pd.Series(["١", "٢", "3", "4"])
    assert mt.key_kind("رقم العميل", s) == "number" and mt.key_kind("City", pd.Series(["Cairo", "Giza"])) == "code"
    assert mt.key_kind("Qty", pd.Series(["1", "2"])) is None and mt.key_kind("السعر", pd.Series(["10.5", "3"])) is None


def test_notes_never_name_a_stacked_group_that_was_left_out():
    """the notes said the rows came from Jan + Feb while the last note said those were not in the data"""
    ar = {m: pd.DataFrame({"رقم الطلب": range(1, 51), "كود المنتج": ["م1", "م2"] * 25, "الكمية": [1, 2] * 25})
          for m in ("يناير", "فبراير", "مارس")}
    en = {m: _orders(6) for m in ("Jan", "Feb")}
    plan = mt.combine({**ar, **en, "المنتجات": pd.DataFrame({"الكود": ["م1", "م2", "م3"], "الفئة": ["أ", "ب", "ج"]})})
    notes = " ".join(mt.notes_for_model(plan))
    assert plan["stacked"] == [["يناير", "فبراير", "مارس"]] and "Jan" not in notes.split("Not in the data")[0]
    assert "Jan + Feb" in plan["left_out"] and any("was not used: see below" in x for x in plan["log"])


def test_six_unrelated_sample_files_uploaded_together():
    """only the main table and its own lookup are used; nothing is joined by chance; the rest is named"""
    a = _agent_or_skip()
    if a is None:
        return
    S = "/mnt/project-files/agent/samples/multi_table/"
    files = ["shop_sales_ar.xlsx", "shop_sales_en.xlsx", "orders_en.csv", "orders_ar.csv", "customers_en.xlsx",
             "customers_ar.xlsx"]
    if not all(os.path.exists(S + f) for f in files):
        print("skipped: sample files not here")
        return
    a.load_files([(S + f, "csv" if f.endswith(".csv") else "excel", f.rsplit(".", 1)[0]) for f in files])
    assert a.df.shape == (150, 8) and [j["table"] for j in a.table_plan["joins"]] == ["shop_sales_ar / المنتجات"]
    assert {d["table"] for d in a.table_plan["doubtful"]} == {"orders_en", "orders_ar"}


# ---------- the file checklist (2026-12-23) ----------
def test_key_order_puts_likely_keys_first():
    d = pd.DataFrame({"Qty": [1, 2], "City": ["a", "b"], "Note": ["x", "y"], "رقم العميل": [1, 2], "Price": [1.5, 2.5]})
    order = mt.key_order(d)
    assert order[0] == "رقم العميل" and order[-1] == "Price" and order.index("City") < order.index("Qty")


def test_agent_file_checklist_uses_only_ticked_files():
    a = _agent_or_skip()
    if a is None:
        return
    with tempfile.TemporaryDirectory() as d:
        # two files with the SAME sheet names: each table must still know its own file
        p1, p2, p3 = (os.path.join(d, n) for n in ("shop.xlsx", "shop2.xlsx", "products.csv"))
        for p, start in ((p1, 1), (p2, 500)):
            with open(p, "wb") as f:
                f.write(_xlsx({"Jan": _orders(6, start=start), "Feb": _orders(4, start=start + 50)}))
        PRODUCTS.to_csv(p3, index=False)
        a.load_files([(p1, "excel", "shop"), (p2, "excel", "shop2"), (p3, "csv", "products")])
        assert [f["name"] for f in a.files] == ["shop.xlsx", "shop2.xlsx", "products.csv"]
        assert a.files[0]["sheets"] == 2 and a.files[0]["rows"] == 10
        assert len(a.df) == 20 and "Product name" in a.df.columns  # 4 sheets stacked + products joined
        a.use_tables("auto", files=[0, 2])
        assert len(a.df) == 10 and set(a.df["source"]) == {"shop / Jan", "shop / Feb"}
        assert a.table_names() == ["shop / Jan", "shop / Feb", "products"]
        try:
            a.use_tables("join", left="shop2 / Jan", right="products")
            raise AssertionError("a table of an unticked file was used")
        except ValueError:
            pass
        try:
            a.use_tables("auto", files=[])
            raise AssertionError("no file ticked")
        except ValueError:
            pass
        assert a.picked_files == [0, 2] and len(a.df) == 10  # the last pick stays
        a.use_tables("only", left="products", files=[2])
        assert a.df.shape == (4, 3)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")
