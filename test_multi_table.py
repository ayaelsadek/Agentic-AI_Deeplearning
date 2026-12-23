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


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")
