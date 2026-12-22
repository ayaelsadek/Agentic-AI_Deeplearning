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
    rows = {r["id"]: r for r in (ec.run_case(c, ec.fixed_cleaner()) for c in ec.build_cases())}
    for cid, r in rows.items():
        assert r["damaged"] == 0 and set(r["classes"]) <= {"missed_duplicates"}, (cid, r["examples"])
    assert rows["arabic_names"]["passed"] and rows["keep_text"]["passed"] and rows["placeholders"]["passed"]
    assert rows["id_duplicates"]["classes"] == {"missed_duplicates": 2}
    if "chipotle_repeats" in rows:
        assert rows["chipotle_repeats"]["passed"]


def test_dropping_every_exact_duplicate_breaks_chipotle_but_fixes_ids():
    """what today's cleaning prompt asks for (rule 2): right for copied ids, wrong for repeated orders"""
    rows = {r["id"]: r for r in (ec.run_case(c, _fixed_then(lambda d: d.drop_duplicates().reset_index(drop=True)))
                                 for c in ec.build_cases())}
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
    agent.memory = None
    agent.generate = lambda system, user, temperature=0.3: code

    def cleaner(path):
        agent.load_data(path, "csv")
        c = agent.clean_data()
        return {"status": c.get("status"), "clean": agent.df, "calls": 1, "log": c.get("log") or [],
                "code": c.get("code") or "", "error": c.get("error")}
    cases = _by_id(ec.build_cases(ids=["id_duplicates", "arabic_names", "chipotle_repeats"]))
    assert ec.run_case(cases["id_duplicates"], cleaner)["passed"]
    assert ec.run_case(cases["arabic_names"], cleaner)["passed"]
    if "chipotle_repeats" in cases:
        r = ec.run_case(cases["chipotle_repeats"], cleaner)
        assert not r["passed"] and "dropped_good_rows" in r["classes"], r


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
