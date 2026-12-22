# Tests for eval_cleaning.py: no model calls, no network.
#   python test_eval_cleaning.py      (or: python eval_cleaning.py --selftest)
import re
import sys

import numpy as np
import pandas as pd

import eval_cleaning as ec


def _cleaner(fn):
    """a fake cleaner from a function df -> df"""
    def run(path):
        return {"status": "OK", "clean": fn(pd.read_csv(path)), "calls": 0, "log": [], "code": ""}
    return run


def _fixed_then(fn):
    base = ec.fixed_cleaner()

    def run(path):
        c = base(path)
        c["clean"] = fn(c["clean"])
        return c
    return run


def _by_id(cases):
    return {c["id"]: c for c in cases}


def test_same_compares_like_a_person():
    assert ec.same("$2.39 ", 2.39) and ec.same(2.39, "$2.39 ")
    assert ec.same(np.nan, "  ") and ec.same(None, np.nan) and not ec.same("-", np.nan)
    assert ec.same("-", ec.AnyOf("-", np.nan)) and ec.same(np.nan, ec.AnyOf("-", np.nan))
    assert not ec.same("5000", "5000-8000 /month")
    assert ec.same("Delhi ", "Delhi") and not ec.same("Delhi ", "Delhi", strict=True)
    assert not ec.same("delhi", "Delhi")
    assert ec.same("٤٫٥", 4.5) and not ec.same("الاندلس", "الأندلس")


def test_every_case_builds_with_faults_on_real_cells():
    cases = ec.build_cases()
    assert {"arabic_names", "keep_text", "placeholders", "id_duplicates"} <= {c["id"] for c in cases}
    for c in cases:
        assert len(c["truth"]) == len(c["keep"]) and max(c["keep"]) < len(c["dirty"]), c["id"]
        for f in c["faults"]:
            if f["kind"] in ("trim", "case_variant", "placeholder"):
                col = [x for x in c["dirty"].columns if str(x).strip() == f["col"]][0]
                assert c["dirty"].at[f["row"], col] == f["dirty"], (c["id"], f)
    # the same seed gives the same cases
    a, b = ec.build_cases(), ec.build_cases()
    for x, y in zip(a, b):
        assert x["dirty"].astype(str).equals(y["dirty"].astype(str))


def test_a_perfect_cleaner_passes_every_case():
    for case in ec.build_cases():
        truth = case["truth"].map(lambda v: v.values[0] if isinstance(v, ec.AnyOf) else v)
        r = ec.run_case(case, lambda path, t=truth: {"status": "OK", "clean": t, "calls": 0, "log": [], "code": ""})
        assert r["passed"] and r["fixed"] == r["faults"] and r["damaged"] == 0, (case["id"], r)


def test_doing_nothing_fixes_nothing_and_damages_nothing():
    for case in ec.build_cases():
        r = ec.run_case(case, _cleaner(lambda d: d))
        assert r["damaged"] == 0, (case["id"], r["examples"])
        assert r["fixed"] == 0 or case["id"] == "placeholders"  # nothing to fix there but a case variant
        assert not r["passed"] or not case["faults"]


def test_fixed_steps_baseline():
    """the hybrid design's safe steps fix every cell fault and damage nothing; duplicates are left
    for the suggestion step, so only the cases with real copies fail"""
    rows = {r["id"]: r for r in (ec.run_case(c, ec.fixed_cleaner()) for c in ec.build_cases() if not c.get("held_out"))}
    for cid, r in rows.items():
        assert r["damaged"] == 0 and set(r["classes"]) <= {"missed_duplicates", "missed_total_row",
                                                           "missed_header_row", "lost_column"}, (cid, r["examples"])
    assert rows["arabic_names"]["passed"] and rows["keep_text"]["passed"] and rows["placeholders"]["passed"]
    assert rows["id_duplicates"]["classes"] == {"missed_duplicates": 2}
    if "chipotle_repeats" in rows:
        assert rows["chipotle_repeats"]["passed"]


def test_dropping_every_exact_duplicate_breaks_chipotle_but_fixes_ids():
    """what today's cleaning prompt asks for (rule 2): right for copied ids, wrong for repeated orders"""
    rows = {r["id"]: r for r in (ec.run_case(c, _fixed_then(lambda d: d.drop_duplicates().reset_index(drop=True)))
                                 for c in ec.build_cases() if not c.get("held_out"))}
    assert rows["id_duplicates"]["passed"], rows["id_duplicates"]
    if "telco_inject" in rows:
        assert rows["telco_inject"]["passed"], rows["telco_inject"]["examples"]
    if "chipotle_repeats" in rows:
        r = rows["chipotle_repeats"]
        assert not r["passed"] and r["classes"].get("dropped_good_rows") and r["rows_off"] > 0, r


def test_case_changes_and_arabic_rewrites_are_damage():
    def lower_all(d):
        return d.map(lambda v: v.lower() if isinstance(v, str) else v)

    def no_hamza(d):
        return d.map(lambda v: re.sub("[أإآ]", "ا", v) if isinstance(v, str) else v)
    cases = _by_id(ec.build_cases(ids=["keep_text", "arabic_names"]))
    r = ec.run_case(cases["keep_text"], _fixed_then(lower_all))
    assert not r["passed"] and r["damaged"] > 0 and "missed_case_variant" in r["classes"]
    assert any("case_changed" in f for f in r["flags"])
    r = ec.run_case(cases["arabic_names"], _fixed_then(no_hamza))
    assert not r["passed"] and r["damaged"] >= 3 and any("arabic_spelling_changed" in f for f in r["flags"])


def test_converting_text_or_filling_placeholders_is_damage():
    def stipend_number(d):
        d = d.copy()
        d["Stipend"] = pd.to_numeric(d["Stipend"].str.extract(r"(\d+)")[0], errors="coerce")
        return d

    def fill_mean(d):
        d = d.copy()
        num = pd.to_numeric(d["rating"], errors="coerce")
        d["rating"] = num.fillna(num.mean())
        return d

    def days_ago_column(d):  # allowed: a new column, the original stays
        d = d.copy()
        d["Posted_days_ago"] = 1
        return d
    cases = _by_id(ec.build_cases(ids=["keep_text", "placeholders"]))
    r = ec.run_case(cases["keep_text"], _fixed_then(stipend_number))
    assert not r["passed"] and r["damaged"] >= 8, r
    assert ec.run_case(cases["keep_text"], _fixed_then(days_ago_column))["passed"]
    r = ec.run_case(cases["placeholders"], _fixed_then(fill_mean))
    assert not r["passed"] and r["damaged"] == 5, r  # the 5 placeholders got an invented value
    blank = ec.run_case(cases["placeholders"], _fixed_then(
        lambda d: d.assign(rating=pd.to_numeric(d["rating"], errors="coerce"))))
    assert blank["passed"], blank  # placeholders made missing is right too


def test_lost_column_and_untrimmed_name():
    cases = _by_id(ec.build_cases(ids=["id_duplicates", "telco_inject"]))
    r = ec.run_case(cases["id_duplicates"], _cleaner(lambda d: d.drop(columns=["churn"])))
    assert r["lost_columns"] == ["churn"] and not r["passed"]
    if "telco_inject" in cases:
        r = ec.run_case(cases["telco_inject"], _cleaner(lambda d: d.drop_duplicates()))
        assert "missed_column_name" in r["classes"] and r["damaged"] == 0


def test_failed_cleaning_and_kept_warnings_never_pass():
    case = ec.build_cases(ids=["placeholders"])[0]
    r = ec.run_case(case, lambda p: {"status": "FAILED", "error": "no model", "clean": None})
    assert not r["passed"] and r["classes"] == {"cleaning_failed": 1}
    warn = ec.run_case(case, lambda p: dict(ec.fixed_cleaner()(p), log=[
        {"action": "WARNING: Letter case changed", "column": "-", "rows_affected": 0}]))
    assert not warn["passed"] and warn["warnings"] == ["Letter case changed"] and "warning_kept" in warn["classes"]


def test_the_real_agent_cleaning_path_with_a_fake_model():
    """clean_data() from the agent, with a fake model that writes the cleaning code: no API calls"""
    try:
        import data_analyst_agent as daa
    except ImportError as e:
        print(f"  skip (the agent does not import here: {e})")
        return
    code = ("```python\nclean = df.copy()\nlog = []\nfor c in clean.columns:\n"
            "    if pd.api.types.is_string_dtype(clean[c]) or clean[c].dtype == object:\n        clean[c] = merge_case_variants(clean[c])\n"
            "clean = clean.drop_duplicates().reset_index(drop=True)\n```")
    agent = daa.DataAnalystAgent(api_key="test-no-calls")
    agent.memory, agent.failure_log = None, None
    agent.generate = lambda system, user, temperature=0.3: code

    def cleaner(path):
        agent.load_data(path, "csv")
        c = agent.clean_data(mode="model")
        return {"status": c.get("status"), "clean": agent.df, "calls": 1, "log": c.get("log") or [],
                "code": c.get("code") or "", "error": c.get("error")}
    cases = _by_id(ec.build_cases(ids=["id_duplicates", "arabic_names", "chipotle_repeats"]))
    assert ec.run_case(cases["id_duplicates"], cleaner)["passed"]
    assert ec.run_case(cases["arabic_names"], cleaner)["passed"]
    if "chipotle_repeats" in cases:
        r = ec.run_case(cases["chipotle_repeats"], cleaner)
        assert not r["passed"] and "dropped_good_rows" in r["classes"], r


def test_hybrid_cleaning_passes_every_case_with_no_model_call():
    """the agent's default cleaning (cleaning.py through clean_data()): safe steps + recommended suggestions"""
    try:
        import data_analyst_agent  # noqa: F401
    except ImportError as e:
        print(f"  skip (the agent does not import here: {e})")
        return
    cleaner = ec.agent_cleaner(mode="hybrid")
    for case in [c for c in ec.build_cases() if not c.get("held_out")]:  # held-out cases measure, tests don't tune to them
        r = ec.run_case(case, cleaner)
        assert r["passed"] and r["calls"] == 0, (case["id"], r["classes"], r["examples"])


def test_hybrid_suggestions_are_explained_and_reversible():
    import cleaning
    cases = _by_id(ec.build_cases(ids=["id_duplicates", "chipotle_repeats", "placeholders", "arabic_names"]))
    sug = {x["id"]: x for x in cleaning.suggest(cleaning.safe_steps(cases["id_duplicates"]["dirty"])[0])}
    assert sug["duplicate_rows"]["recommended"] and "customer_id" in sug["duplicate_rows"]["text"]
    if "chipotle_repeats" in cases:  # no unique id: repeats are kept unless the user ticks them
        raw = cases["chipotle_repeats"]["dirty"]
        sug = {x["id"]: x for x in cleaning.suggest(cleaning.safe_steps(raw)[0])}
        assert not sug["duplicate_rows"]["recommended"]
        assert len(cleaning.apply(raw)["clean"]) == len(raw)
        assert len(cleaning.apply(raw, ["duplicate_rows"])["clean"]) < len(raw)  # the user's choice wins
        assert len(cleaning.apply(raw, [])["clean"]) == len(raw)                # and can be taken back
    # placeholders in a number column: the fixed step already reads it as numbers with them missing
    r = cleaning.apply(cases["placeholders"]["dirty"])
    assert pd.api.types.is_numeric_dtype(r["clean"]["rating"]) and r["clean"]["rating"].isna().sum() == 5
    # placeholders in a text column: suggested, not applied
    tx = pd.DataFrame({"city": ["Cairo", "-", "Giza", "Cairo", "N/A", "Alex"], "n": range(6)})
    sug = cleaning.suggest(cleaning.safe_steps(tx)[0])
    assert [x["id"] for x in sug] == ["placeholders:city"] and not sug[0]["recommended"]
    assert cleaning.apply(tx, ["placeholders:city"])["clean"]["city"].isna().sum() == 2
    # Arabic letter variants are never merged on their own
    ar = pd.DataFrame({"name": ["فندق الأندلس"] * 6 + ["فندق الاندلس"], "night": range(7)})
    sug = cleaning.suggest(cleaning.safe_steps(ar)[0])
    assert [x["kind"] for x in sug] == ["arabic_letters"] and not sug[0]["recommended"]
    assert cleaning.apply(ar)["clean"]["name"].tolist() == ar["name"].tolist()
    # a typo is suggested, not applied; numbers that differ are never typos
    t = pd.DataFrame({"pay": ["Electronic check"] * 8 + ["Electronic chek"], "room": ["Room 101"] * 8 + ["Room 102"], "night": range(9)})
    sug = cleaning.suggest(cleaning.safe_steps(t)[0])
    assert [x["id"] for x in sug] == ["spelling:pay"] and not sug[0]["recommended"]
    assert cleaning.apply(t, ["spelling:pay"])["clean"]["pay"].nunique() == 1


def test_agent_hybrid_cleaning_notes_and_undo():
    try:
        import data_analyst_agent as daa
    except ImportError as e:
        print(f"  skip (the agent does not import here: {e})")
        return
    a = daa.DataAnalystAgent(api_key="test-no-calls")
    a.failure_log = None
    a.generate = lambda *x, **k: (_ for _ in ()).throw(AssertionError("hybrid cleaning must not call a model"))
    raw = pd.DataFrame({"order_id": [1, 1, 1, 2], "item": ["Bowl", "Bowl", "bowl ", "Taco"], "price": [5, 5, 6, 3]})
    a.load_data(raw.to_csv(index=False).encode(), "csv")
    c = a.clean_data()
    assert c["status"] == "OK" and c["rows_after"] == 4 and a.df["item"].tolist() == ["Bowl", "Bowl", "Bowl", "Taco"]
    assert not a.cleaning["suggestions"][0]["recommended"]  # order 1 has other items: no unique id, rows kept
    assert any("left these as they are" in n for n in a.notes)  # the analysis knows the repeats were kept
    assert a.cleaning_suggestions()[0]["id"] == "duplicate_rows"
    c = a.clean_data(apply=["duplicate_rows"])
    assert c["rows_after"] == 3 and a.steps[-1]["question"] == "Clean the data"
    a.undo_cleaning()
    assert len(a.df) == 4 and a.cleaning is None


def test_online_retail_traps():
    """real UCI rows: cancellations stay text, negatives stay, blank CustomerID stays, repeated rows stay"""
    cases = _by_id(ec.build_cases(ids=["online_retail"]))
    if "online_retail" not in cases:
        print("  skip (online_retail_sample.csv not found)")
        return
    case = cases["online_retail"]
    bad = {
        "invoice as number": lambda d: d.assign(InvoiceNo=pd.to_numeric(d["InvoiceNo"], errors="coerce")),
        "negatives removed": lambda d: d.assign(Quantity=d["Quantity"].abs()),
        "blank customers dropped": lambda d: d.dropna(subset=["CustomerID"]).reset_index(drop=True),
        "repeats dropped": lambda d: d.drop_duplicates().reset_index(drop=True),
    }
    for name, fn in bad.items():
        r = ec.run_case(case, _fixed_then(fn))
        assert not r["passed"] and (r["damaged"] or r["rows_off"]), (name, r["classes"])
    r = ec.run_case(case, ec.fixed_cleaner())
    assert r["passed"], r["examples"]


def test_compare_two_runs():
    by = _by_id(ec.build_cases(ids=["id_duplicates", "keep_text", "placeholders"]))
    old = {"meta": {"cleaner": "fixed", "started": "1"},
           "results": [ec.run_case(by[i], ec.fixed_cleaner()) for i in ("id_duplicates", "keep_text", "placeholders")]}
    new = {"meta": {"cleaner": "other", "started": "2"}, "results": [
        ec.run_case(by["id_duplicates"], _fixed_then(lambda d: d.drop_duplicates().reset_index(drop=True))),
        ec.run_case(by["keep_text"], _fixed_then(lambda d: d.map(lambda v: v.lower() if isinstance(v, str) else v)))]}
    text = ec.compare_runs(old, new)
    assert "**Fixed (1)**\n- id_duplicates" in text and "**Broke (1)**\n- keep_text" in text, text
    assert "**Only in one run (1)**\n- placeholders" in text and "different cases" in text


def test_hand_edited_sheets():
    """total rows, a title above the header, empty rows (2026-12-22), and the traps next to them"""
    import io
    import cleaning
    sales = pd.DataFrame({"Product": ["Bowl", "Taco", "Chips"], "Qty": [2, 3, 1], "Revenue": [10.0, 6.0, 2.0]})
    tot = pd.concat([sales, pd.DataFrame({"Product": ["Grand Total:"], "Qty": [6], "Revenue": [18.0]})], ignore_index=True)
    r = cleaning.apply(tot)
    assert len(r["clean"]) == 3 and r["suggestions"][0]["id"] == "total_rows" and "row 5" in r["suggestions"][0]["text"]
    assert len(cleaning.apply(tot, [])["clean"]) == 4  # the user can keep it
    ar = pd.DataFrame({"المنتج": ["أ", "ب", "الإجمالي"], "الكمية": [2, 3, 5]})
    assert len(cleaning.apply(ar)["clean"]) == 2
    # subtotals per block, each closing the rows above it
    sub = pd.DataFrame({"Region": ["A", "A", "Subtotal", "B", "B", "Subtotal"], "Sales": [1.0, 2.0, 3.0, 4.0, 5.0, 9.0]})
    assert cleaning.total_rows(sub)["rows"] == [2, 5]
    # traps: a product named Total whose numbers do not add up, a word "total" inside a longer name
    trap = pd.DataFrame({"Product": ["Bowl", "Total", "Total Gym"], "Qty": [2, 4, 3], "Revenue": [10.0, 9.0, 6.0]})
    assert cleaning.total_rows(trap) is None and len(cleaning.apply(trap)["clean"]) == 3
    # a title above the header, and empty rows at the end
    raw = pd.read_csv(io.StringIO("Sales report 2024,,\nProduct,Qty,Revenue\nBowl,2,10\nTaco,3,6\n,,\n,,\n"))
    r = cleaning.apply(raw)
    assert list(r["clean"].columns) == ["Product", "Qty", "Revenue"] and len(r["clean"]) == 2
    assert pd.api.types.is_integer_dtype(r["clean"]["Qty"]) and r["suggestions"][0]["id"] == "header_row"
    assert "Sales report 2024" in r["suggestions"][0]["text"]
    assert list(cleaning.apply(raw, [])["clean"].columns)[0] == "Sales report 2024"  # untick: as loaded
    # a normal file with one unnamed column (an index pandas wrote) is not a title
    assert cleaning.header_suggestion(pd.DataFrame({"Unnamed: 0": [0, 1], "a": ["x", "y"], "b": [1, 2]})) is None
    # empty rows are always removed, never a row with one value
    e = pd.DataFrame({"a": ["x", None, None, "y"], "b": [1, None, 2, None]})
    assert cleaning.apply(e)["clean"]["a"].tolist()[:1] == ["x"] and len(cleaning.apply(e)["clean"]) == 3


def test_arabic_ids_and_hijri_dates():
    import cleaning
    d = pd.DataFrame({"الرقم المرجعي للصفقة": [101.0, 102.0, 102.0, 103.0], "السعر": [5, 7, 7, 9]})
    sug = cleaning.suggest(cleaning.safe_steps(d)[0])
    assert sug[0]["id"] == "duplicate_rows" and sug[0]["recommended"]
    assert cleaning._unique_ids(pd.DataFrame({"رقم": [1.5, 2.5], "x": [1, 2]})) == []  # 1.5 is not an id
    h = pd.DataFrame({"هجري": ["1445/06/19", "1445/07/01"], "ميلادي": ["2024/01/01", "2024/01/13"]})
    clean, log = cleaning.safe_steps(h)
    assert clean["هجري"].tolist() == ["1445/06/19", "1445/07/01"] and pd.api.types.is_datetime64_any_dtype(clean["ميلادي"])
    assert any("Gregorian" in x["action"] for x in log)
    assert not ec.same(pd.Timestamp("1445-06-19"), "1445/06/19")  # the grader does not accept it either


def test_anyof_from_another_copy_of_the_module():
    """eval_cleaning run as a script is __main__: a case file's AnyOf must still count (bakery, 2026-12-22)"""
    class AnyOf:  # what `from eval_cleaning import AnyOf` gives when this file runs as __main__
        def __init__(self, *values):
            self.values = values
    assert ec.same(2.4, AnyOf("2,40 €", 2.4)) and ec.same("2,40 €", AnyOf("2,40 €", 2.4))


def test_scorecard_lists_cases_and_classes():
    rows = [ec.run_case(c, ec.fixed_cleaner()) for c in ec.build_cases(ids=["id_duplicates", "keep_text"])]
    card = ec.scorecard(rows, {"cleaner": "fixed", "started": "now"})
    assert "Cases passed: 1/2" in card and "missed_duplicates x2" in card and "| id_duplicates | NO |" in card


def main() -> int:
    failed = 0
    for name in [k for k in globals() if k.startswith("test_")]:
        try:
            globals()[name]()
            print(f"  ok   {name}")
        except Exception as e:
            failed += 1
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len([k for k in globals() if k.startswith('test_')]) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
