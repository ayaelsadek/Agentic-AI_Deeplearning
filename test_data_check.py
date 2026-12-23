# Tests for the FIXED data check in data_analyst_agent.py (the steps the agent always runs itself:
# profile, missing_report, duplicates_report, auto_types, data_check) and for the fixed helper
# check in the graph, and the senior-analyst wording check (answer_checks.wording_checks). No Groq calls, a few seconds.
#   python test_data_check.py        (or: pytest test_data_check.py; also runs in python eval.py --selftest)
import os

import numpy as np
import pandas as pd

from data_analyst_agent import auto_types, data_check, data_check_notes, duplicates_report, missing_report, profile
from helpers import rate_by

HERE = os.path.dirname(os.path.abspath(__file__))


def test_profile_hints_and_placeholders():
    d = pd.DataFrame({"id": [f"u{i}" for i in range(30)], "price": ["1,000"] * 29 + ["-"],
                      "const": ["x"] * 30, "when": ["2024-01-05"] * 30})
    p = profile(d).set_index("column")
    assert p.loc["price", "n_missing"] == 1                      # "-" counts as missing
    assert "numbers stored as text" in p.loc["price", "hint"] and p.loc["price", "max"] == 1000
    assert "constant" in p.loc["const", "hint"]
    assert "id-like" in p.loc["id", "hint"]
    assert "dates stored as text" in p.loc["when", "hint"]


def test_missing_report():
    d = pd.DataFrame({"a": [1, None, 3], "b": ["x", "N/A", " "], "c": [1, 2, 3]})
    m = missing_report(d).set_index("column")
    assert "c" not in m.index
    assert m.loc["b", "n_placeholder"] == 2 and m.loc["b", "n_nan"] == 0
    assert list(m.index) == ["b", "a"]


def test_duplicates_report():
    d = pd.DataFrame({"id": [1, 2, 2, 3, None], "name": ["A", "B ", "B", "C", "D"]})
    r = duplicates_report(d)
    assert r["duplicate_rows"] == 1                               # "B " == "B" after trimming


def test_auto_types():
    d = pd.DataFrame({"amt": ["$1,200", "300", "N/A", "45"], "day": ["2024-01-01", "2024-02-01", "2024-03-01", None],
                      "zip": ["01234", "02345", "03456", "04567"], "city": ["Cairo", "Giza", "Cairo", "Alex"]})
    out, rep = auto_types(d)
    assert out["amt"].tolist()[:2] == [1200.0, 300.0] and rep["amt"]["to"] == "number"
    assert pd.api.types.is_datetime64_any_dtype(out["day"]) and rep["day"]["to"] == "date"
    assert out["zip"].tolist() == d["zip"].tolist()              # leading zeros = an id, kept as text
    assert "city" not in rep


def test_telco_smoke():
    f = os.path.join(HERE, "..", "datasets", "Telco-Customer-Churn.csv")
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    p = profile(d).set_index("column")
    assert "numbers stored as text" in p.loc["TotalCharges", "hint"]
    d2, rep = auto_types(d)
    assert pd.api.types.is_numeric_dtype(d2["TotalCharges"]) and rep["TotalCharges"]["missing"] == 11
    t = rate_by(d2, "Contract", "Churn", "Yes")
    assert t["Contract"].iloc[0] == "Month-to-month" and 40 < t["rate_%"].iloc[0] < 45


def test_data_check_notes():
    d = pd.DataFrame({"cast": ["A, B", "C", "D, E"] * 20, "x": [None] * 40 + list(range(20)),
                      "cost": range(60), "profit": range(60), "revenue": [2 * i for i in range(60)]})
    c = data_check(d, target="revenue")
    assert c["small_group_below"] == 10 and "cast" in c["list_columns"]
    assert set(c["leakage"]) >= {"cost", "profit"}
    text = " ".join(data_check_notes(c, "revenue"))
    assert "count_by(d, 'cast', sep=',')" in text and "'x' is 66.67% missing" in text and "Small-group cutoff" in text


def test_helper_hint_hand_bar_chart():
    from answer_checks import helper_hints
    d = pd.DataFrame({"g": ["a", "b"], "v": [1, 2]})
    hand = "m = d.groupby('g')['v'].mean()\nplt.bar(m.index, m)\nresult = m"
    assert any("bar_chart" in h for h in helper_hints(hand, d))
    assert not any("bar_chart" in h for h in helper_hints("t = rate_by(d, 'g', 'v', 1)\nbar_chart(t, 'g', 'rate_%')\nresult = t", d))
    assert not any("bar_chart" in h for h in helper_hints(hand.replace("plt.bar(m.index, m)", "b = plt.bar(m.index, m)\nplt.bar_label(b)"), d))


def test_graph_has_fixed_check_step():
    try:
        from agent_graph import build_graph
    except ImportError as e:
        raise ImportError(f"langgraph missing: {e}")

    class Fake:
        df = None
    nodes = set(build_graph(Fake()).get_graph().nodes)
    assert {"run_code", "check", "explain"} <= nodes


# ------------------------------------------------------------------ senior-analyst wording check
def _ans(explanation, result="{'mean': 42.5}"):
    return {"type": "analysis", "status": "OK", "code": "", "result": result, "explanation": explanation}


Q1_RESULT = ("{'Month-to-month': {'n': 3875, 'rate_%': 42.71}, 'One year': {'n': 1473, 'rate_%': 11.27}, "
             "'Two year': {'n': 1695, 'rate_%': 2.83}}")


def test_wording_q1_dominates_and_moderate_association():
    """demo Q1: "dominates" with no share, "moderate association" with no coefficient, no n"""
    from answer_checks import wording_checks
    bad = _ans("`Month-to-month` customers dominate churn, and contract length has a moderate association "
               "with leaving.", Q1_RESULT)
    kinds = {p.split(":")[0] for p in wording_checks(bad)}
    assert {"unsupported_share", "unsupported_strength", "base_n"} <= kinds
    good = _ans("42.71% of the 3875 `Month-to-month` customers left, against 2.83% of the 1695 `Two year` "
                "customers. This gap is an association, not proof that the contract causes leaving.", Q1_RESULT)
    assert wording_checks(good) == []


def test_wording_banned_words():
    from answer_checks import wording_checks
    cases = {"unsupported_signif": "Churn is significantly higher for `Fiber optic`.",
             "causal_claim": "Short tenure leads to churn.",
             "forecast_certainty": "Sales will increase next quarter.",
             "hype": "There is a huge gap between the two plans.",
             "filler": "Interestingly, the average is 42.5."}
    for kind, text in cases.items():
        assert any(p.startswith(kind) for p in wording_checks(_ans(text))), kind
    # allowed when the result has the statistic, or the cause is denied
    assert not wording_checks(_ans("The gap is significant (p = 0.001).", "{'p_value': 0.001, 'mean': 42.5}"))
    assert not wording_checks(_ans("42.71% of the 3875 `Month-to-month` customers left against 2.83% of the 1695 "
                                   "`Two year` customers; this does not prove that the contract causes churn.", Q1_RESULT))
    assert not wording_checks(_ans("Most of the rows (62.5%) are `Male`.", "{'share_%': 62.5}"))


def test_wording_must_have():
    from answer_checks import wording_checks
    small = "{'A': {'n': 500, 'median': 10.0, 'few_rows': False}, 'B': {'n': 4, 'median': 30.0, 'few_rows': True}}"
    p = " ".join(wording_checks(_ans("`B` has the highest median, 30.0, against 10.0 for `A` (500 rows).", small)))
    assert "small_group_caveat" in p and "association_caveat" in p
    ok = _ans("`A` has a median of 10 across 500 rows; `B` shows 30 but has only 4 rows, so it is not "
              "reliable. The gap is an association, not a cause.", small)
    assert wording_checks(ok) == []
    lost = "{'mean': 42.5, 'parsed_check': {'rows': 100, 'converted': 90, 'lost': 10}}"
    assert any(p.startswith("lost_rows_caveat") for p in wording_checks(_ans("The average is 42.5.", lost)))
    assert not wording_checks(_ans("The average is 42.5 over the 90 converted rows; 10 values could not be read "
                                   "and were left out.", lost))


def test_wording_arabic():
    from answer_checks import wording_checks
    kinds = {p.split(":")[0] for p in wording_checks(_ans("عقود `Month-to-month` تهيمن على المغادرة، وهناك ارتباط متوسط بين المدة والمغادرة، وسوف يزيد العدد.", Q1_RESULT))}
    assert {"unsupported_share", "unsupported_strength", "forecast_certainty"} <= kinds


def test_explain_retries_once_on_bad_wording():
    """the agent rewrites a failing explanation once and keeps the better one"""
    import data_analyst_agent as daa
    agent = daa.DataAnalystAgent(api_key="test-no-calls")
    replies = iter(["`Month-to-month` customers dominate churn (moderate association).",
                    "42.71% of the 3875 `Month-to-month` customers left, against 2.83% of the 1695 `Two year` "
                    "customers. This is an association, not proof of a cause."])
    prompts = []
    agent.generate = lambda system, user, temperature=0.3: (prompts.append(system), next(replies))[1]
    text, left = agent.explain_with_check("Churn by contract?", "result = t", Q1_RESULT)
    assert left == [] and text.startswith("42.7% of the 3,875") and len(prompts) == 2
    assert "association" not in text  # not a "why" question: the caveat sentence is dropped
    assert "unsupported_share" in prompts[1] and "Your previous explanation" in prompts[1]
    # a good first answer is not rewritten
    agent.generate = lambda system, user, temperature=0.3: (prompts.append(system), "The average is 42.5.")[1]
    prompts.clear()
    assert agent.explain_with_check("avg?", "result = 1", "{'mean': 42.5}") == ("The average is 42.5.", [])
    assert len(prompts) == 1


# ------------------------------------------------------------------ ar03 / ar04 regressions (hard set, 2026-11-16 run)
AR03_RESULT = ("{'missing_percent': 12.69, 'missing_count': 13413, 'denominator': 105698, 'cleaning': "
               "[\"used is_missing on 'user type' to treat '-' and other placeholders as missing\"]}")
AR03_TEXT = ("نسبة المراجعات التي لا يُعرف فيها `user type` هي **12.69 %** من إجمالي **105698** مراجعة، أي ما يعادل "
             "**13413** مراجعة مفقودة. هذه النسبة تُظهر مدى انتشار القيم غير المعروفة في العمود `user type` دون إشارة "
             "إلى أي سبب محدد. لا توجد مجموعات صغيرة تؤثر على موثوقية هذا القياس. وبالتالي، النتيجة تعكس ارتباطاً "
             "فقط بين عدد المراجعات المفقودة وحجم العينة.")
AR04_CODE = ('d = df.copy()\nd["nights_num"] = to_number(d["nights"])\naverage_nights = round(d["nights_num"].mean(), 2)\n'
             'result = {"average_nights": average_nights, "cleaning": ["converted \'nights\' to numeric using to_number"]}')
AR04_TEXT = ("تم تحويل عمود `nights` إلى قيم رقمية باستخدام الدالة `to_number`. المتوسط المحسوب لعدد الليالي هو **2.3** "
             "على جميع الصفوف المتاحة في مجموعة البيانات. هذا المتوسط يصف توزيع الليالي لكنه لا يثبت أي علاقة سببية. "
             "لا توجد مجموعات صغيرة تؤثر على موثوقية النتيجة.")


def test_ar03_single_value_has_no_boilerplate_caveats():
    """ar03: one share; the answer added an association sentence, a small-group sentence and "sample"
    although every row was used"""
    from answer_checks import wording_checks
    p = " | ".join(wording_checks(_ans(AR03_TEXT, AR03_RESULT), rows=105698))
    assert p.count("irrelevant_caveat") == 2 and "whole_data_called_sample" in p
    good = ("12.69% of the 105698 reviews (13413) have no known `user type`; placeholders such as '-' were "
            "counted as unknown.")
    assert wording_checks(_ans(good, AR03_RESULT), rows=105698) == []


def test_ar04_conversion_must_report_converted_and_lost():
    """ar04: to_number without parse_check (932 rows lost unreported) -> helper hint sends it back;
    with parse_check the explanation must give the rows converted and lost"""
    from answer_checks import helper_hints, wording_checks
    d = pd.DataFrame({"nights": ["ليلة واحدة", "ليلتين", "3 ليال", "-", "غير مذكور"]})
    hints = helper_hints(AR04_CODE, d)
    assert any("parse_check" in h and "'nights'" in h for h in hints)
    fixed_code = AR04_CODE + '\nresult["parsed_check"] = parse_check(d["nights"], d["nights_num"])'
    assert not any("parse_check" in h for h in helper_hints(fixed_code, d))
    res = "{'average_nights': 2.3, 'parsed_check': {'rows': 105698, 'converted': 104766, 'missing': 0, 'lost': 932}}"
    p = " | ".join(wording_checks(_ans(AR04_TEXT, res), rows=105698))
    assert "conversion_counts" in p and "104766" in p and "lost_rows_caveat" in p and "irrelevant_caveat" in p
    good = ("The average stay is 2.3 nights, over the 104766 reviews whose `nights` could be read; 932 values "
            "could not be read and were left out.")
    assert wording_checks(_ans(good, res), rows=105698) == []


def test_ar04_ask_sends_conversion_back_and_counts_calls():
    """the fixed check step really runs in ask() (the eval path): the hint retry happens, and the
    answer says how many model calls it took and how long it waited on rate limits"""
    import data_analyst_agent as daa
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.self_check = False
    a.failure_log = None
    a.df = pd.DataFrame({"nights": ["ليلة واحدة", "ليلتين", "3 ليال", "-", "2"] * 4})
    a.df_info, a.notes = a.describe_df(), []
    replies = iter(["```python\n" + AR04_CODE + "\n```",
                    "```python\n" + AR04_CODE + '\nresult["parsed_check"] = parse_check(d["nights"], d["nights_num"])\n```',
                    "The average stay is 2 nights over the 16 rows that could be read; 4 values could not be read."])
    prompts = []
    a.generate = lambda system, user, temperature=0.3: (prompts.append(system), a.__setattr__("llm_calls", a.llm_calls + 1), next(replies))[2]
    r = a.ask("حوّل عمود nights إلى رقم ثم احسب المتوسط")
    assert r["status"] == "OK" and "parsed_check" in r["result"] and "HelperHint" in prompts[1]
    assert r["llm_calls"] == 3 and r["waited_s"] == 0 and "seconds" in r


# ------------------------------------------------------------------ demo review (Internshala demo, 2026-11-16)
DEMO_Q1_RESULT = ("             City  internships  median_stipend\n0  work from home         2046          7500.0\n"
                  "1          mumbai          793         10000.0\n2       bangalore          777         13000.0\n"
                  "3           delhi          589         10000.0\n4           noida          424         10500.0\n"
                  "5            pune          317         10000.0\n6         gurgaon          305         12500.0\n"
                  "7          jaipur          220          9000.0\n8       hyderabad          206         12500.0\n"
                  "9       ahmedabad          197          8500.0")


def test_demo_q1_table_result_counts_as_a_comparison():
    """a printed DataFrame with a median column IS a group comparison (no false irrelevant_caveat),
    but listing all 10 rows and writing 7500.0 are flagged"""
    from answer_checks import wording_checks
    listed = ", ".join(f"`{c}` ({n} internships, median stipend {m})" for c, n, m in
                       [("work from home", 2046, "7500.0"), ("mumbai", 793, "10000.0"), ("bangalore", 777, "13000.0"),
                        ("delhi", 589, "10000.0"), ("noida", 424, "10500.0"), ("pune", 317, "10000.0"),
                        ("gurgaon", 305, "12500.0"), ("jaipur", 220, "9000.0"), ("hyderabad", 206, "12500.0"),
                        ("ahmedabad", 197, "8500.0")])
    text = (f"The 10 cities with the most internships are {listed}. These differences are associations only; "
            "the data do not prove that city location causes the stipend level.")
    kinds = {p.split(":")[0] for p in wording_checks(_ans(text, DEMO_Q1_RESULT), rows=6594)}
    assert {"repeat_table", "number_format"} <= kinds and "irrelevant_caveat" not in kinds
    good = ("`work from home` has the most internships (2046) but the lowest median stipend, 7500, while "
            "`bangalore` (777 internships) has the highest, 13000; the other eight cities sit between 8500 and 12500. "
            "This is an association, not proof that the city sets the stipend.")
    assert wording_checks(_ans(good, DEMO_Q1_RESULT), rows=6594) == []


def test_demo_q2_counts_get_no_cause_sentence_and_no_key_names():
    """skills chart: an association sentence on plain counts, and `few_rows` written in the answer"""
    from answer_checks import check_leaked_keys, wording_checks
    res = "    Skills     n  share_%  few_rows\n0  python  1826    27.69     False\n1  excel  1305    19.79     False"
    text = ("`python` leads with 1826 (27.69%), then `excel` with 1305 (19.79%), with no group flagged "
            "(`few_rows = False`). These counts show an association between each skill and internships.")
    ans = _ans(text, res)
    assert any(p.startswith("irrelevant_caveat") for p in wording_checks(ans, rows=6594))
    assert check_leaked_keys(ans, ["Skills"])


def test_demo_q4_nested_table_is_printed_whole():
    """a DataFrame inside a dict was printed with '...' hiding median_stipend, so the explainer
    invented '~₹12 k'. The sandbox now prints every column."""
    from sandbox import run_sandboxed, cleanup
    d = pd.DataFrame({"m": [1.0, 6.0], "a": [1, 2], "b": [3, 4], "c": [5, 6], "d": [7, 8], "median_stipend": [9000.0, 12000.0],
                      "mean_stipend": [9500.0, 11980.54], "few_rows": [True, False]})
    code = "t = df.copy()\nfor k in range(6):\n    t[f'extra_{k}'] = k\nresult = {'table': t, 'small_group_below': 62}"
    out = run_sandboxed(code, d)
    try:
        assert out["error"] is None and "..." not in out["output"] and "median_stipend" in out["output"]
    finally:
        cleanup(out)


def test_bar_chart_numeric_labels_in_order_and_currency_prefix():
    import matplotlib
    matplotlib.use("Agg")
    from helpers import bar_chart
    t = pd.DataFrame({"months": [6.0, 1.0, 24.0, 3.0], "median": [12000.0, 8500.0, 10500.0, 11000.0],
                      "n": [2411, 326, 31, 2425], "few_rows": [False, False, True, False]})
    fig = bar_chart(t, "months", "median", unit="₹", sort=False)
    ax = fig.axes[0]
    assert [l.get_text() for l in ax.get_yticklabels()] == ["1", "3", "6", "24"]  # bottom to top, no ".0"
    labels = [tx.get_text() for tx in ax.texts]
    assert any(s.startswith("₹12,000") for s in labels) and not any(s.endswith(".0₹") for s in labels)


def test_cleaning_that_changes_case_is_sent_back():
    """demo data came out all lower case ('ms-excel'): clean_data now treats a case change as an error"""
    import data_analyst_agent as daa
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.self_check = False
    a.failure_log = None
    a.df = pd.DataFrame({"Skills": ["MS-Excel", "SEO", "Python", "MS-Excel"] * 5})
    a.df_raw, a.df_info, a.notes = a.df.copy(), a.describe_df(), []
    replies = iter(["```python\nclean = df.copy()\nclean['Skills'] = clean['Skills'].str.lower()\nlog = []\n```",
                    "```python\nclean = df.copy()\nclean['Skills'] = merge_case_variants(clean['Skills'])\nlog = []\n```"])
    prompts = []
    a.generate = lambda system, user, temperature=0.3: (prompts.append(system), next(replies))[1]
    r = a.clean_data(mode="model")
    assert r["status"] == "OK" and "Letter case changed" in prompts[1] and "'MS-Excel' -> 'ms-excel'" in prompts[1]
    assert a.df["Skills"].iloc[0] == "MS-Excel"


# ------------------------------------------------------------------ demo run 2 (2026-11-16 10:55)
def test_demo2_q3_median_comparison_without_n_is_sent_back():
    from answer_checks import result_hints
    q3 = "{'share_%_work_from_home': 31.03, 'median_stipend_wfh': 5000.0, 'median_stipend_other': 8000.0, 'denominator': 6594}"
    assert result_hints(q3) and "no n" in result_hints(q3)[0]
    ok = "{'Work from home': {'median': 5000.0, 'n': 2046}, 'Other': {'median': 8000.0, 'n': 4548}}"
    assert result_hints(ok) == [] and result_hints("{'mean': 2.3}") == []
    table = "    city  n  median\n0  Mumbai  793  8000.0\n1  Delhi  589  8000.0"
    assert result_hints(table) == []


def test_demo2_q4_axis_titles_and_renamed_n():
    """Q4 renamed n to n_with_stipend (no n on the bars) and called plt.xlabel after bar_chart"""
    import matplotlib
    matplotlib.use("Agg")
    from answer_checks import helper_hints
    from helpers import bar_chart
    t = pd.DataFrame({"duration_months": [6.0, 1.0, 24.0], "median_stipend": [12000.0, 8500.0, 10500.0],
                      "n_rows": [2411, 326, 31], "n_with_stipend": [2000, 300, 30], "few_rows": [False, False, True]})
    fig = bar_chart(t, "duration_months", "median_stipend", unit="₹", value_label="Median stipend (₹)",
                    label_title="Duration (months)")
    ax = fig.axes[0]
    assert [l.get_text() for l in ax.get_yticklabels()] == ["1", "6", "24"]   # number order with no sort=
    assert ax.get_xlabel() == "Median stipend (₹)" and ax.get_ylabel() == "Duration (months)"
    assert any("(n=2,000)" in tx.get_text() for tx in ax.texts)              # n found under its new name
    code = "s = group_stats(d, 'Duration_months', 'Stipend_min')\nbar_chart(s, 'Duration_months', 'median')\nplt.xlabel('Duration')"
    assert any("wrong axis" in h for h in helper_hints(code, pd.DataFrame({"x": [1]})))


def test_demo2_stipend_basis_is_one_definition_and_named():
    from answer_checks import wording_checks
    d = pd.DataFrame({"Stipend_min": [5000.0, 8000.0] * 10, "Stipend_max": [7000.0, 9000.0] * 10, "City": ["a", "b"] * 10})
    notes = " ".join(data_check_notes(data_check(d)))
    assert "'Stipend_min' and 'Stipend_max' are the two ends of one range" in notes and "midpoint" in notes
    code = "m = d.loc[wfh, 'Stipend_min'].median()"
    bad = _ans("The median stipend for `Work from home` is 5000, against 8000 for the rest.", "{'mean': 42.5}")
    bad["code"] = code
    assert any(p.startswith("basis_column") for p in wording_checks(bad))
    good = dict(bad, explanation="The median minimum stipend (`Stipend_min`) is 5000 for `Work from home`.")
    assert not any(p.startswith("basis_column") for p in wording_checks(good))


# ------------------------------------------------------------------ demo run 3 (2026-11-16 14:44)
def test_demo3_q1_meta_comment_and_made_up_column_names():
    from answer_checks import check_leaked_keys, wording_checks
    res = ("{'table':              City  internships  share_%  median_stipend\n0  Work from home         2046    31.03         7500.00\n"
           "1          Mumbai          793    12.03        10000.00, 'small_group_below': 66}")
    text = ("`Work from home` (`internships` 2046, `median_stipend` 7500) leads. Note that the extra `share_%` column "
            "was not requested, which may mislead the reader. This is an association, not a cause.")
    ans = _ans(text, res)
    assert any(p.startswith("meta_comment") for p in wording_checks(ans, rows=6594))
    from answer_checks import allowed_names, check_names
    d = pd.DataFrame({"Location": ["Work from home", "Mumbai"], "Stipend_min": [5000, 8000]})
    struct = {"table": {"_table": ["City", "internships", "share_%", "median_stipend"],
                        "rows": [["Work from home", 2046, 31.03, 7500.0], ["Mumbai", 793, 12.03, 10000.0]], "n_rows": 2},
              "small_group_below": 66}
    bad = check_names(ans, allowed_names(d, struct))
    assert bad and "internships" in bad[0] and "median_stipend" in bad[0] and "share_%" in bad[0]
    assert "Work from home" not in bad[0]


def test_demo3_q3_each_group_needs_its_n_and_a_caveat():
    from answer_checks import result_hints, wording_checks
    r3 = ("{'share_%_work_from_home': 31.03, 'count_work_from_home': 2046, 'total_internships': 6594, "
          "'median_stipend_work_from_home': 7500.0, 'median_stipend_others': 10000.0, 'small_group_cutoff': 66}")
    assert result_hints(r3)                         # only one group has its n
    text = "31.03% of the 6594 internships (2046) are `Work from home`; the median is 7500 against 10000 for the rest."
    assert any(p.startswith("association_caveat") for p in wording_checks(_ans(text, r3), rows=6594))


def test_demo3_q2_counts_chart_does_not_repeat_n():
    import matplotlib
    matplotlib.use("Agg")
    from helpers import bar_chart
    t = pd.DataFrame({"Skills": ["English", "MS-Excel"], "n": [1826, 1305], "share_%": [27.69, 19.79]})
    ax = bar_chart(t, "Skills", "n").axes[0]
    assert [tx.get_text() for tx in ax.texts] == ["1,305", "1,826"] and ax.get_xlabel() == "number of rows"


# ------------------------------------------------------------------ general fixes (names, explanation input, comparisons)
def test_sandbox_returns_the_result_as_data():
    from sandbox import cleanup, run_sandboxed
    d = pd.DataFrame({"City": ["a", "b", "a"], "pay": [1.0, 2.0, 3.0]})
    out = run_sandboxed("result = {'t': group_stats(df, 'City', 'pay'), 's': df.set_index('City')['pay'].head(2), "
                        "'x': np.float64(1.234567), 'none': float('nan')}", d)
    try:
        st = out["struct"]
        assert st["t"]["_table"][:3] == ["City", "n_rows", "n"] and st["t"]["n_rows"] == 2
        assert st["s"]["_table"] == ["City", "pay"] and st["x"] == 1.2346 and st["none"] is None
    finally:
        cleanup(out)


def test_readable_result_for_the_explainer():
    from answer_checks import readable, render_result
    keep = {"City", "Work from home"}
    assert readable("median_stipend") == "median stipend" and readable("few_rows") == "few rows"
    assert readable("Work from home", keep) == "Work from home" and readable("City", keep) == "City"
    st = {"table": {"_table": ["City", "internships", "median_stipend", "few_rows"],
                    "rows": [["Work from home", 2046, 7500.0, False]], "n_rows": 12},
          "small_group_below": 66, "Work from home": {"median": 7500.0, "n": 2046}}
    text = render_result(st, keep)
    assert "City | internships | median stipend\n" in text and "| 7,500\n" in text and "7500.0" not in text
    assert "small-group cutoff (rows): 66" in text and "(first 1 of 12 rows)" in text
    assert "Work from home:" in text and "median_stipend" not in text and "small_group_below" not in text


def test_names_in_backticks_must_be_in_the_data():
    from answer_checks import allowed_names, check_names
    d = pd.DataFrame({"Skills": ["Python, SQL", "Excel", "Python"], "Location": ["Mumbai", "Delhi", "Mumbai"]})
    ok = allowed_names(d, {"Other locations": {"median": 1.0}, "t": {"_table": ["grp"], "rows": [["Rest"]], "n_rows": 1}})
    good = {"explanation": "`Python` appears in 2 of 3 rows; `Mumbai` and `Rest` and `Other locations` follow; `Skills`."}
    assert check_names(good, ok) == []
    bad = {"explanation": "`python_share` is 66.67 (`few_rows = False`), `median_wfh` 10."}
    p = check_names(bad, ok)[0]
    assert "python_share" in p and "few_rows = False" in p and "median_wfh" in p


def test_method_line_replaces_the_code():
    from answer_checks import method_summary
    d = pd.DataFrame({"nights": ["1"], "City": ["a"]})
    m = method_summary("d = df.copy()\nn = to_number(d['nights'])\nx = d[~is_missing(d['City'])]", d)
    assert m.startswith("1 rows in the data") and "`nights`" in m and "`City`" in m
    assert "converted to numbers" in m and "part of the rows" in m and "to_number" not in m


def test_find_comparisons_from_the_structure():
    from answer_checks import comparison_hints, find_comparisons
    # a table of groups with a statistic (any column names), n found by name or as whole numbers
    t = {"t": {"_table": ["City", "internships", "median_stipend", "few_rows"],
               "rows": [["Mumbai", 793, 10000.0, False], ["Goa", 5, 7500.0, True]], "n_rows": 2}}
    c = find_comparisons("", t)[0]
    assert c["has_n"] and c["small"] and c["stat"] == "median_stipend"
    no_n = {"_table": ["City", "mean_pay"], "rows": [["a", 1.5], ["b", 2.5]], "n_rows": 2}
    assert not find_comparisons("", no_n)[0]["has_n"] and "no n" in comparison_hints("", no_n)[0]
    # a dict of groups, each with its statistic: n in each one, or not
    assert find_comparisons("", {"WFH": {"median": 5000, "n": 2046}, "Other": {"median": 8000, "n": 4548}})[0]["has_n"]
    assert not find_comparisons("", {"WFH": {"median": 5000, "n": 2046}, "Other": {"median": 8000}})[0]["has_n"]
    # a flat dict with two keys of the same statistic (demo run 3, Q3): one count for two medians is not enough
    r3 = {"count_work_from_home": 2046, "median_stipend_work_from_home": 7500.0, "median_stipend_others": 10000.0}
    assert not find_comparisons("", r3)[0]["has_n"]
    r3["count_others"] = 4548
    assert find_comparisons("", r3)[0]["has_n"] and comparison_hints("", r3) == []
    # NOT comparisons: counts and shares per group, one number, a list of rates without groups
    counts = {"_table": ["Skills", "n", "share_%"], "rows": [["Python", 10, 50.0], ["SQL", 5, 25.0]], "n_rows": 2}
    assert find_comparisons("", counts) == [] and find_comparisons("", {"average_nights": 2.3, "rows": 10}) == []
    # the code compares and the result shows no structure for it: found from the code
    code = "w = d['Location'].eq('Work from home')\na = d.loc[w, 'pay'].median()\nb = d[~w]['pay'].median()"
    assert find_comparisons(code, {"wfh": 1.0, "rest": 2.0})[0]["where"] == "code"


def test_comparison_decides_the_association_and_small_group_sentences():
    from answer_checks import wording_checks
    st = {"t": {"_table": ["City", "n", "mean_pay"], "rows": [["a", 50, 1.5], ["b", 3, 2.5]], "n_rows": 2},
          "small_group_below": 10}
    from answer_checks import find_comparisons
    ans = _ans("`a` (50 rows) has a mean pay of 1.5 and `b` (3 rows) 2.5.", "{'t': ..., 'small_group_below': 10}")
    ans["comparisons"] = find_comparisons("", st)
    p = " | ".join(wording_checks(ans))
    assert "association_caveat" in p and "small_group_caveat" in p
    ans["explanation"] += " This is an association, not a cause; `b` has too few rows to be reliable."
    assert wording_checks(ans) == []
    # counts only: the association sentence is not wanted
    ans2 = _ans("`a` has 50 rows. This is an association only.", "{'t': ...}")
    ans2["comparisons"] = []
    assert any(x.startswith("irrelevant_caveat") for x in wording_checks(ans2))


def test_agent_explains_from_the_readable_result_and_sends_made_up_names_back():
    import data_analyst_agent as daa
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.self_check, a.failure_log = False, None
    a.df = pd.DataFrame({"Location": ["Mumbai", "Delhi", "Work from home"] * 10, "Stipend": [5000.0, 8000.0, 4000.0] * 10})
    a.df_info, a.notes = a.describe_df(), []
    code = ("```python\nd = df.copy()\nt = group_stats(d, 'Location', 'Stipend').rename(columns={'median': 'median_stipend'})"
            "\nresult = {'table': t, 'small_group_below': small_cutoff(d)}\n```")
    replies = iter([code, "`Mumbai` has a `median_stipend` of 5000 over 10 rows, against 8000 in `Delhi` (10 rows).",
                    "`Mumbai` has a median stipend of 5000 over 10 rows, against 8000 in `Delhi` (10 rows). "
                    "This is an association, not a cause."])
    prompts = []
    a.generate = lambda system, user, temperature=0.3: (prompts.append(system), next(replies))[1]
    r = a.ask("Median stipend by location?")
    explain = prompts[1]
    assert "```python" not in explain and "group_stats(" not in explain and "median stipend" in explain
    assert "median_stipend" not in explain.split("## Rules")[0]
    assert "names:" in prompts[2] and "median_stipend" in prompts[2]
    assert r["wording"] == [] and r["comparisons"][0]["has_n"] and "median stipend of 5,000" in r["explanation"]


# ------------------------------------------------------------------ charts: one set of rules for every chart
def _texts(ax):
    return [t.get_text() for t in ax.texts]


def test_line_chart_n_at_points_partial_grey_plain_titles():
    import matplotlib
    matplotlib.use("Agg")
    from helpers import line_chart
    t = pd.DataFrame({"month": [3, 1, 2], "median_stipend": [9000.0, 8000.0, 8500.0], "n": [40, 300, 310],
                      "partial": [True, False, False]})
    ax = line_chart(t, "month", "median_stipend").axes[0]
    assert [l.get_text() for l in ax.get_xticklabels()] == ["1", "2", "3"]          # x order, no ".0"
    assert _texts(ax) == ["n=300", "n=310", "n=40"]
    assert ax.get_ylabel() == "median stipend" and ax.get_xlabel() == "month"
    assert any("partial" in x.get_text() for x in ax.get_legend().get_texts())
    counts = pd.DataFrame({"month": [1, 2], "n": [300, 310]})
    assert _texts(line_chart(counts, "month", "n").axes[0]) == []                     # n is the value: not repeated


def test_scatter_and_hist_state_n_and_return_what_they_drew():
    import matplotlib
    matplotlib.use("Agg")
    from helpers import hist_chart, scatter_chart
    d = pd.DataFrame({"tenure_months": list(range(20)) + [None], "monthly_charges": [x * 2.0 for x in range(21)]})
    s = scatter_chart(d, "tenure_months", "monthly_charges")
    assert s == {"n": 20, "spearman_r": 1.0, "drawn": 20}
    import matplotlib.pyplot as plt
    ax = plt.gcf().axes[0]
    assert "n = 20 rows with both values, Spearman r = 1.0" in ax.get_title(loc="left") and ax.get_xlabel() == "tenure months"
    h = hist_chart(d["tenure_months"])
    assert h["n"] == 20 and h["missing"] == 1 and h["median"] == 9.5
    ax = plt.gcf().axes[0]
    assert "n = 20, 1 empty values left out" in ax.get_title(loc="left") and any("median 9.5" in x for x in _texts(ax))


def test_hand_drawn_charts_and_plotted_table_are_sent_back():
    from answer_checks import helper_hints
    d = pd.DataFrame({"x": [1]})
    assert any("line_chart" in h for h in helper_hints("m = d.groupby('m')['v'].sum()\nplt.plot(m.index, m)\nresult = m", d))
    assert any("scatter_chart" in h for h in helper_hints("plt.scatter(d['a'], d['b'])\nresult = 1", d))
    assert any("hist_chart" in h for h in helper_hints("d['a'].hist(bins=20)\nresult = 1", d))
    ok = "s = scatter_chart(d, 'a', 'b')\nresult = s"
    assert helper_hints(ok, d) == []
    other = "t = group_stats(d, 'g', 'v')\nbar_chart(t, 'g', 'median')\nresult = {'top': count_by(d, 'g')}"
    assert any("does not hold `t`" in h for h in helper_hints(other, d))
    assert not any("does not hold" in h for h in helper_hints(other.replace("{'top'", "{'table': t, 'top'"), d))
    assert any("overwrite its axis titles" in h for h in helper_hints("line_chart(t, 'm', 'v')\nplt.ylabel('x')\nresult = t", d))


# ------------------------------------------------------------------ demo run 4 (2026-11-16 19:08)
DEMO4_Q4 = {"median_stipend_by_duration": {
    "_table": ["duration_months", "n_rows", "n", "median", "mean", "few_rows"],
    "rows": [[0.92, 11, 9, 3000.0, 4218.6, True], [1.0, 458, 326, 7500.0, 8530.11, False],
             [2.0, 621, 597, 8500.0, 10060.98, False], [3.0, 2519, 2425, 9500.0, 11067.63, False],
             [4.0, 365, 326, 8750.0, 10354.51, False], [5.0, 60, 60, 9500.25, 11409.18, True],
             [6.0, 2456, 2411, 10250.0, 11997.6, False], [24.0, 31, 31, 10000.0, 10556.47, True]], "n_rows": 8},
    "small_group_cutoff": 66}


def test_demo4_small_groups_are_their_own_block():
    from answer_checks import render_result
    text = render_result(DEMO4_Q4)
    big, small = text.split("small groups (fewer than 66 rows")
    assert "5 | 60 | 60 | 9,500.25" in small and "4 weeks | 11" in small and "24 | 31" in small
    assert "6 | 2,456" in big and "5 | 60" not in big and "few rows" not in text


def test_demo4_trend_claim_must_hold_on_the_reliable_groups():
    from answer_checks import find_comparisons, wording_checks
    bad = _ans("The median stipend increases with duration: 7500 at 1 month to 10250 at 6 months. "
               "This is an association, not a cause; groups under 66 rows are not reliable.", "...")
    bad["struct"], bad["comparisons"] = DEMO4_Q4, find_comparisons("", DEMO4_Q4)
    p = [x for x in wording_checks(bad) if x.startswith("trend_claim")]
    assert p and "4 (8750) is lower than 3 (9500)" in p[0]
    good = dict(bad, explanation="The median stipend is generally higher for longer internships, from 7500 at 1 month "
                                 "to 10250 at 6 months, except 4 months (8750). This is an association, not a cause; "
                                 "groups under 66 rows are not reliable.")
    assert not any(x.startswith("trend_claim") for x in wording_checks(good))


def test_demo4_invented_cutoff_lists_and_reviewer_block():
    from answer_checks import wording_checks
    ans = _ans("The median is 10000 across 6234 rows. Groups with fewer than 10 rows are not reliable.", "{'n': 6234}")
    ans["struct"] = {"small_group_below": 66}
    p = " | ".join(wording_checks(ans))
    assert "small_group_cutoff" in p and "cutoff is 66 rows" in p
    q2 = ("الرسم يعرض 15 مهارة؛ `MS-Excel` تكررت 1306 مرة، أي 19.76 % من إجمالي الإشارات. عدد قليل من المهارات "
          "يشكل الجزء الأكبر.\n\n**ملاحظات المراجع**\n1. تُحسب الإشارات عبر 6610 صفاً.")
    kinds = {x.split(":")[0] for x in wording_checks(_ans(q2, "{'n': 1306, 'share_%': 19.76}"))}
    assert {"format", "share_base", "meta_comment", "unsupported_share"} <= kinds


def test_demo4_sentences_in_result_and_size_next_to_median_are_sent_back():
    from answer_checks import result_hints
    q5 = {"forecast_summary": "Forecast Analysis & Limitations: a multi-month forecast cannot be computed because the "
                              "dataset lacks dates. Short-term postings indicate stable compensation levels across "
                              "recent posting days. Higher stipends remain correlated with full-time roles.",
          "cannot_answer": "The data has no calendar dates, so a forecast over the next 12 months is not possible "
                           "from this data at all, whatever the method, because the posting time is relative.",
          "median": 10000.0}
    h = result_hints("", "", q5)
    assert len(h) == 1 and "sentences (forecast_summary)" in h[0]
    q1 = "t = d.groupby('City', as_index=False).agg(\n    n=('Stipend_num', 'size'),\n    median_stipend=('Stipend_num', 'median'))"
    assert any("group_stats" in x for x in result_hints("", q1, {"x": 1}))
    assert not any("size" in x for x in result_hints("", q1.replace("'size'", "'count'"), {"x": 1}))


def test_demo4_word_unit_has_a_space():
    import matplotlib
    matplotlib.use("Agg")
    from helpers import bar_chart
    t = pd.DataFrame({"Skills": ["English", "MS-Excel"], "n": [1835, 1306]})
    texts = [x.get_text() for x in bar_chart(t, "Skills", "n", unit="internships").axes[0].texts]
    assert texts == ["1,306 internships", "1,835 internships"]
    t2 = pd.DataFrame({"g": ["a"], "median": [9500.0], "n": [12]})
    assert bar_chart(t2, "g", "median", unit="₹").axes[0].texts[0].get_text().startswith("₹9,500")


def test_agent_checks_and_helpers_are_the_same_version():
    import data_analyst_agent as daa
    assert daa.files_in_sync() == [], daa.files_in_sync()


# ------------------------------------------------------------------ pyarrow strings (RE2 regex engine)
def test_no_raw_unicode_escape_in_regex():
    """a raw string with \\u in a regex works in Python's re but crashes .str methods on pyarrow
    strings (RE2: "invalid escape sequence: \\u"). Write the letters themselves, or a normal string."""
    import io
    import tokenize
    bad = []
    for name in ("data_analyst_agent.py", "helpers.py", "answer_checks.py", "sandbox.py", "agent_graph.py"):
        with open(os.path.join(HERE, name), encoding="utf-8") as f:
            for tok in tokenize.generate_tokens(io.StringIO(f.read()).readline):
                prefix = tok.string[:2].lower() if tok.type == tokenize.STRING else ""
                if "r" in prefix and "\\u" in tok.string and "\\\\u" not in tok.string:
                    bad.append(f"{name}:{tok.start[0]}")
    unsafe = [b for b in bad if _str_call_on_line(b)]  # Python's re alone accepts \\u: those may stay
    assert not unsafe, f"raw \\u regex reaches a .str method: {unsafe}"


def _str_call_on_line(where: str) -> bool:
    name, line = where.split(":")
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return ".str." in f.read().splitlines()[int(line) - 1]


def test_fixed_steps_on_pyarrow_strings():
    """make_demo crash: profile / auto_types / data_check on string[pyarrow] columns"""
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        raise ImportError("pyarrow not installed")
    d = pd.DataFrame({"amt": pd.Series(["$1,200", "300", "N/A", "45", "٢٥٠"], dtype="string[pyarrow]"),
                      "city": pd.Series(["Cairo", "القاهرة", "Giza", "Cairo ", None], dtype="string[pyarrow]"),
                      "skills": pd.Series(["Python, SQL", "SQL", "Excel, SQL", "R", "SQL, R"], dtype="string[pyarrow]"),
                      "day": pd.Series(["2024-01-01", "2024-02-01", None, "2024-03-01", "2024-04-01"], dtype="string[pyarrow]")})
    out, rep = auto_types(d)
    assert rep["amt"]["to"] == "number" and out["amt"].tolist()[:2] == [1200.0, 300.0] and out["amt"].iloc[4] == 250
    assert "city" not in rep and rep["day"]["to"] == "date"
    p = profile(d).set_index("column")
    assert "numbers stored as text" in p.loc["amt", "hint"]
    c = data_check(d)
    assert "skills" in c["list_columns"] and missing_report(d).set_index("column").loc["amt", "n_placeholder"] == 1

# ------------------------------------------------------------------ demo run 5 (2026-11-17): cleaning in the sandbox
def _cleaning_agent(replies):
    import data_analyst_agent as daa
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.self_check = False
    a.failure_log = None
    a.df = pd.DataFrame({"city": ["Delhi", "Mumbai", "Pune", "Delhi"] * 5, "stipend": [5000, 8000, None, 7000] * 5})
    a.df_raw, a.df_info, a.notes = a.df.copy(), a.describe_df(), []
    replies, prompts = iter(replies), []
    a.generate = lambda system, user, temperature=0.3: (prompts.append(system), next(replies))[1]
    return a, prompts


GOOD_CLEAN = "```python\nclean = df.copy()\nlog = [{'action': 'none', 'column': '-', 'rows_affected': np.int64(0)}]\n```"


def test_demo5_module_in_a_cleaned_cell_is_sent_back():
    """run 5: the cleaned table held a module, and every question then failed with
    "cannot pickle 'module' object". Now cleaning names the column and the model fixes it."""
    from sandbox import run_sandboxed
    a, prompts = _cleaning_agent(["```python\nimport re\nclean = df.copy()\nclean['pattern'] = re\nlog = []\n```",
                                  GOOD_CLEAN])
    r = a.clean_data(mode="model")
    assert r["status"] == "OK", r
    assert "column 'pattern' holds the module `re`" in prompts[1]
    assert list(a.df.columns) == ["city", "stipend"] and r["log"][-1]["rows_affected"] == 0
    out = run_sandboxed("result = df['stipend'].median()", a.df)
    assert out["error"] is None and out["output"] == "7000.0"


def test_demo5_object_in_attrs_is_sent_back():
    """pandas copies attrs into every copy and every df[col], so one module there breaks the whole table"""
    a, prompts = _cleaning_agent(["```python\nclean = df.copy()\nclean.attrs['np'] = np\nlog = []\n```", GOOD_CLEAN])
    assert a.clean_data(mode="model")["status"] == "OK"
    assert "df.attrs['np'] holds the module `numpy`" in prompts[1] and a.df.attrs == {}


def test_demo5_cleaning_code_is_checked_like_analysis_code():
    a, prompts = _cleaning_agent(["```python\nimport os\nclean = df.copy()\nlog = []\n```", GOOD_CLEAN])
    assert a.clean_data(mode="model")["status"] == "OK"
    assert "SafetyError" in prompts[1] and "import os" in prompts[1]


def test_data_only_problems_names_each_kind_of_object():
    import re
    from sandbox import data_only_problems

    class Thing:
        pass
    ok = pd.DataFrame({"skills": ["SQL, Python", "", None], "n": [1, 2, 3], "when": pd.to_datetime(["2024-01-01"] * 3),
                       "mixed": pd.Series([1, "two", None], dtype=object)})
    assert data_only_problems(ok) == []
    for value, words in [(re, "the module `re`"), (len, "builtin_function_or_method"), (lambda x: x, "function"),
                         (re.compile("a"), "Pattern"), ({1, 2}, "set"), ({"a": 1}, "dict"), (Thing(), "Thing")]:
        bad = ok.assign(extra=pd.Series([value, None, None], dtype=object))
        problems = data_only_problems(bad)
        assert len(problems) == 1 and "column 'extra'" in problems[0] and words in problems[0], (value, problems)


def test_clean_table_comes_back_with_the_same_types():
    """`clean` crosses from the sandbox as JSON text (never pickle); every column type must survive"""
    import datetime
    import json
    from sandbox import table_from_json, table_to_json
    df = pd.DataFrame({
        "int": [1, 2, 3], "float": [1.5, np.nan, 3.0], "text": ["x", None, "z"], "flag": [True, False, True],
        "date": pd.to_datetime(["2024-01-01", None, "2024-03-01"]),
        "local": pd.to_datetime(["2024-01-01 10:00", None, "2024-03-01 00:00"]).tz_localize("Africa/Cairo"),
        "nullable": pd.array([1, None, 3], dtype="Int64"), "maybe": pd.array([True, None, False], dtype="boolean"),
        "level": pd.Categorical(["lo", "hi", "lo"], categories=["lo", "hi"], ordered=True),
        "skills": [["SQL", "Python"], [], ["Excel"]], "wait": pd.to_timedelta([1, 2, None], unit="D"),
        "mixed": pd.Series([1, "two", datetime.date(2024, 1, 1)], dtype=object)})
    back = table_from_json(json.loads(json.dumps(table_to_json(df))))
    assert list(back.columns) == list(df.columns)
    for c in df.columns:
        assert str(back[c].dtype) == str(df[c].dtype), c
        assert back[c].astype(str).tolist() == df[c].astype(str).tolist(), c


def test_analysis_run_ignores_attrs_and_leaves_them_alone():
    from sandbox import run_sandboxed
    df = pd.DataFrame({"a": [1, 2, 3]})
    df.attrs["module"] = np
    out = run_sandboxed("result = int(df['a'].sum())", df)
    assert out["error"] is None and out["output"] == "6" and "module" in df.attrs


def test_list_columns_are_joined_back_to_text_with_no_model_call():
    """run 6: a model split Skills into Python lists; the cleaning summary crashed (unhashable 'list').
    Lists become "A, B" text again by fixed code: no extra call, and it is in the cleaning log."""
    a, prompts = _cleaning_agent(["```python\nclean = df.copy()\nclean['skills'] = clean['city'].map("
                                  "lambda c: [c, 'SQL', 1.0] if c != 'Pune' else [])\nlog = []\n```"])
    r = a.clean_data(mode="model")
    assert r["status"] == "OK" and len(prompts) == 1, r
    assert a.df["skills"].tolist()[:2] == ["Delhi, SQL, 1", "Mumbai, SQL, 1"] and pd.isna(a.df["skills"].iloc[2])
    assert any("joined lists back to text" in x["action"] and x["column"] == "skills" for x in r["log"])
    from helpers import count_by
    assert "SQL" in count_by(a.df, "skills", sep=",").iloc[:, 0].tolist()


def test_lists_that_cannot_be_joined_go_back_to_the_model():
    from sandbox import join_list_columns
    d = pd.DataFrame({"people": [["Smith, John", "Doe"], ["Ann"]], "deep": [[["a"]], ["b"]], "fine": [("x", "y"), None]})
    out, log, problems, skipped = join_list_columns(d)
    assert sorted(skipped) == ["deep", "people"] and len(problems) == 2
    assert "comma" in " ".join(problems) and out["fine"].tolist() == ["x, y", None] and log[0]["column"] == "fine"
    a, prompts = _cleaning_agent(["```python\nclean = df.copy()\nclean['who'] = [['Smith, John']] * len(clean)\nlog = []\n```",
                                  GOOD_CLEAN])
    assert a.clean_data(mode="model")["status"] == "OK" and "an item has a comma itself" in prompts[1]


def test_cleaning_climbs_the_error_ladder():
    """run 6: the same AttributeError on all 4 cleaning tries with plain retries. Cleaning now gets the
    targeted hint on a repeat, and a fresh rewrite on the last try, like questions."""
    bad = "```python\nclean = df.copy()\nclean['city'] = clean['city'].apply(lambda x: x.astype(str))\nlog = []\n```"
    a, prompts = _cleaning_agent([bad, bad, bad, GOOD_CLEAN])
    r = a.clean_data(mode="model")
    assert r["status"] == "OK", r
    assert "Targeted hint" not in prompts[1] and "Targeted hint" in prompts[2] and "ONE Python value" in prompts[2]
    assert "do NOT patch that code" in prompts[3] and "cleans the data" in prompts[3]


def test_cleaning_with_no_model_is_a_system_failure():
    """make_demo stops instead of asking the questions on the raw data"""
    import data_analyst_agent as daa
    a, _ = _cleaning_agent([])

    def no_model(system, user, temperature=0.3):
        raise daa.LLMError("No model could answer the code step.")
    a.generate = no_model
    r = a.clean_data(mode="model")
    assert r["status"] == "FAILED" and r["system"] is True and r["daily_limit"] is False
    b, _ = _cleaning_agent(["```python\nclean = 5\nlog = []\n```"] * 4)
    r2 = b.clean_data(mode="model")
    assert r2["status"] == "FAILED" and not r2.get("system")  # its own code: the run goes on


def test_cleaning_keeps_each_try_error_when_no_model_answers_later():
    """run 7: the first cleaning code failed, a retry found no free model, and the first error was lost"""
    import data_analyst_agent as daa
    bad = "```python\nclean = df.copy()\nclean['city'] = clean['city'].apply(lambda x: x.astype(str))\nlog = []\n```"
    a, _ = _cleaning_agent([bad])
    a.failure_log = None
    replies = iter([bad])

    def gen(system, user, temperature=0.3):
        try:
            return next(replies)
        except StopIteration:
            raise daa.LLMError("No model could answer the code step.")
    a.generate = gen
    logged = []
    a.log_failure = lambda q, tries, code, final: logged.append((q, [t["error"] for t in tries], final))
    r = a.clean_data(mode="model")
    assert r["status"] == "FAILED" and r["system"] is True
    assert r["try_errors"] and "AttributeError" in r["try_errors"][0] and "'str' object" in r["try_errors"][0]
    assert logged and logged[0][0] == daa.CLEAN_QUESTION and "AttributeError" in logged[0][1][0]
    b, _ = _cleaning_agent(["```python\nclean = 5\nlog = []\n```"] * 4)
    r2 = b.clean_data(mode="model")
    assert len(r2["try_errors"]) == 4 and all("DataFrame" in x for x in r2["try_errors"])


# ------------------------------------------------------------------ demo run 8 (2026-11-18)
RUN8_Q3 = {"total_internships": 6594, "wfh_count": 2046, "wfh_share_%": 31.03,
           "stipend_comparison": [{"group": "Other locations", "n_rows": 4548, "n": 4459, "median": 10000.0, "few_rows": False},
                                  {"group": "Work from home", "n_rows": 2046, "n": 1775, "median": 7500.0, "few_rows": False}],
           "small_group_below": 66,
           "parsed_check": {"rows": 6594, "converted": 6234, "missing": 0, "lost": 360, "median": 10000.0,
                            "lost_examples": {"Unpaid": 292, "Performance Based": 25, "Not provided": 17}}}


def test_run8_left_out_kinds_and_group_gap_reach_the_explainer():
    from answer_checks import explain_facts_checks, group_losses, left_out_lines
    lines = left_out_lines(RUN8_Q3)
    assert "360 of 6,594 have no number" in lines[0] and "Unpaid 292" in lines[0] and "real values" not in lines[0]
    assert "26 other" in lines[0]  # 292 + 25 + 17 = 334 of 360
    assert "Work from home: 13% (271 of 2,046)" in lines[1] and "Other locations: 2%" in lines[1]
    assert group_losses(RUN8_Q3)[0][0][0] == "Work from home"
    old = ("31.03% of the 6594 internships are `Work from home`. The median stipend for `Work from home` internships "
           "(n = 1775) is 7500, compared to 10000 for `Other locations` (n = 4459). 6234 rows were converted, with "
           "360 values that could not be read and were omitted.")
    p = explain_facts_checks(old, RUN8_Q3)
    assert any(x.startswith("left_out_kinds") for x in p) and any(x.startswith("group_loss_gap") for x in p)
    good = ("31.03% of the 6,594 internships are `Work from home`; their median stipend is ₹7,500 against ₹10,000 "
            "elsewhere. 292 unpaid internships and 68 others have no stipend and are left out, which removes 13% of the "
            "work-from-home internships but only 2% of the others.")
    assert explain_facts_checks(good, RUN8_Q3) == []


def test_run8_refusal_comes_first():
    from answer_checks import explain_facts_checks, says_cannot
    st = {"forecast_possible": False, "reason": "no dates", "recent": {"n": 801, "median": 10000.0}}
    assert says_cannot(st) and not says_cannot({"forecast_possible": True}) and says_cannot({"cannot_answer": "x"})
    late = "Recent postings have a median of 10000 over 801 rows. The data cannot be used to forecast stipends."
    assert any(x.startswith("refusal_first") for x in explain_facts_checks(late, st))
    first = "The data cannot forecast stipends for the next 12 months: it has no dates. Recent postings have a median of 10000."
    assert explain_facts_checks(first, st) == []
    assert explain_facts_checks("لا يمكن التنبؤ بالمكافآت من هذه البيانات لأنها بلا تواريخ.", st) == []


def test_run8_arabic_mentions_is_a_wrong_base():
    from answer_checks import wording_checks
    ans = {"type": "analysis", "status": "OK", "result": "Skills n share_%",
           "explanation": "أكثر مهارة شائعة تمثل 27.69% أي نحو ربع جميع الإشارات."}
    assert any(x.startswith("share_base") for x in wording_checks(ans))


def test_run8_empty_column_and_hand_durations_get_hints():
    from answer_checks import empty_column_hints, helper_hints
    st = {"_table": ["Duration (months)", "median_stipend", "n", "parsed_check"],
          "rows": [[0, 2750.0, 29, None], [1, 7500.0, 349, None]], "n_rows": 2}
    assert "parsed_check" in empty_column_hints(st)[0] and empty_column_hints({"a": 1}) == []
    code = ('d["duration_val"] = d["Duration"].str.extract(r"(\\d+)")[0].astype(float)\n'
            'if "week" in unit: m = v / 4.33\nif "month" in unit: m = v')
    df = pd.DataFrame({"Duration": ["3 Months", "6 Weeks"]})
    assert any("to_months" in h for h in helper_hints(code, df))
    assert not any("to_months" in h for h in helper_hints("m = to_months(d['Duration'])\nweek month / 4.33", df))
    assert not any("to_months" in h for h in helper_hints("weekly = d['sales'] / 7", df))


def test_run8_numbers_for_the_reader():
    from answer_checks import money_unit, render_result
    from data_analyst_agent import unquote_numbers
    text = render_result({"_table": ["year", "median_stipend", "n"], "rows": [[2024, 10250.0, 2411]], "n_rows": 1})
    assert "2024 | 10,250 | 2,411" in text
    assert unquote_numbers("rising from `7500` for `Duration` 1 (n=`349`) to `₹10,250`") == \
        "rising from 7500 for `Duration` 1 (n=349) to ₹10,250"
    df = pd.DataFrame({"Stipend": ["₹ 10,000 /month", "₹ 5,000-8,000 /month", "Unpaid"]})
    assert money_unit("d['s'] = to_number(d['Stipend'])", df) == "₹"
    assert money_unit("bar_chart(t, 'a', 'b', unit='$')") == "$" and money_unit("x = 1", df) == ""


def test_run8_not_a_category_gets_one_code_retry_at_medium():
    import data_analyst_agent as daa
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = pd.DataFrame({"Location": ["Delhi", "Work from home"] * 40, "s": range(80)})
    a.df_info, a.notes = a.describe_df(), []
    verdicts = iter([{"confidence": "medium", "issues": ["not_a_category"], "reason": "a work mode among cities",
                      "fix_hint": "drop Work from home"},
                     {"confidence": "high", "issues": [], "reason": "ok", "fix_hint": ""}])
    a.run_self_check = lambda q, c, o: next(verdicts)
    a.generate = lambda system, user, temperature=0.3: "```python\nresult = {'Delhi': 40}\n```"
    code, out, attempts, v = a.confidence_check("top cities", "result = {'Delhi': 40, 'Work from home': 40}", "x", 0)
    assert attempts == 1 and v["confidence"] == "high" and "Work from home" not in code
    verdicts = iter([{"confidence": "medium", "issues": ["base_differs"], "reason": "x", "fix_hint": "y"}])
    a.run_self_check = lambda q, c, o: next(verdicts)
    assert a.confidence_check("q", "result = 1", "1", 0)[2] == 0  # other medium issues: no retry


def test_run8_sandbox_gives_the_charts_the_data_cutoff():
    from sandbox import run_sandboxed
    df = pd.DataFrame({"d": [1] * 3000 + [24] * 31 + [3] * 3569, "s": range(6600)})  # cutoff 66
    code = ("t = df.groupby('d').agg(median=('s', 'median'), n=('s', 'count')).reset_index()\n"
            "fig = bar_chart(t, 'd', 'median')\n"
            "result = {'grey': sum(1 for p in fig.axes[0].patches if abs(p.get_facecolor()[0] - 0.72) < 0.01)}")
    out = run_sandboxed(code, df)
    assert out["error"] is None and out["struct"] == {"grey": 1}, out


def test_run9_cleaning_that_converts_a_text_column_is_sent_back():
    """run 9: every cleaning try split Stipend ("5000-8000 /month", "Unpaid") into min / max by hand and failed.
    Cleaning now leaves such text columns alone; a try that converts one gets one clear message."""
    from data_analyst_agent import new_typed_columns
    a, prompts = _cleaning_agent([
        "```python\nclean = df.copy()\nclean['Stipend_min'] = clean['Stipend'].str.extract(r'(\\d+)')[0].astype(float)\nlog = []\n```",
        "```python\nclean = df.copy()\nlog = []\n```"])
    a.df = pd.DataFrame({"city": ["Delhi", "Pune"] * 10, "Stipend": ["5000-8000 /month", "Unpaid"] * 10,
                         "posted": ["3 days ago", "Today"] * 10})
    a.df_raw, a.df_info = a.df.copy(), a.describe_df()
    r = a.clean_data(mode="model")
    assert r["status"] == "OK", r
    assert "Leave 'Stipend' as text" in prompts[1], prompts[1][-600:]
    assert not pd.api.types.is_numeric_dtype(a.df["Stipend"]) and "Stipend_min" not in a.df.columns
    prepared = pd.DataFrame({"Stipend": ["5000", "Unpaid"], "n": [1, 2], "posted": ["3 days ago", "Today"]})
    ok = prepared.assign(posted_days_ago=[3.0, 0.0], n=[1.0, 2.0], flag=[True, False])
    assert new_typed_columns(prepared, ok) is None  # days_ago, an already numeric column, true/false: fine
    assert "'Stipend'" in new_typed_columns(prepared, prepared.assign(Stipend=[5000.0, None]))


def test_conversion_error_points_to_to_number():
    from data_analyst_agent import conversion_losses
    raw = pd.DataFrame({"Stipend": ["5000-8000", "10,000 /month", "Unpaid"] * 10})
    clean = raw.assign(Stipend_mid=[6500.0, None, None] * 10)
    msg = str(conversion_losses(raw, clean) or "")
    assert "to_number(clean['Stipend'], range=" in msg, msg


def test_applymap_error_gets_a_hint():
    from data_analyst_agent import error_hint
    h = error_hint("AttributeError: 'DataFrame' object has no attribute 'applymap'", pd.DataFrame({"a": [1]}))
    assert "DataFrame.map" in h, h


def test_rule_groups_pick_only_what_the_question_needs():
    from data_analyst_agent import rule_groups, code_rules, CODE_PROMPT
    plain = pd.DataFrame({"city": ["A", "B"] * 5, "price": [1, 2] * 5})
    assert rule_groups("What is the median price per city?", plain) == {"core"}
    assert {"charts", "time"} <= rule_groups("Plot the monthly trend of sales", plain)
    assert "models" in rule_groups("Predict churn with XGBoost and SHAP", plain)
    assert "vague" in rule_groups("Which is the best city?", plain)
    assert "cause" in rule_groups("لماذا الأسعار أعلى في القاهرة؟", plain)
    assert "charts" in rule_groups("and as a chart?", plain, previous_question="Median price per city")
    assert "time" in rule_groups("same as a chart", plain, previous_question="Sales trend per month")
    tags = pd.DataFrame({"tags": ["Python, SQL", "Excel, Word"] * 5})
    assert "lists" in rule_groups("What is the median price per city?", tags)
    money = pd.DataFrame({"pay": ["10,000", "12,500"] * 5})  # thousands separators are not lists
    assert "lists" not in rule_groups("Median pay?", money)
    core = code_rules({"core"})
    assert "13." in core and "6. Models" not in core and "8. Charts" not in core
    assert all(f"{n}." in CODE_PROMPT for n in (1, 6, 8, 11, 12, 19, 20, 22, 24))  # the rewrite rung gets all
    for word in ("Bangalore", "Internshala", "stipend", "Stipend", "Skills"):
        assert word not in code_rules(), word


def test_removed_pandas_names_get_one_general_hint():
    from data_analyst_agent import error_hint
    df = pd.DataFrame({"a": [1]})
    for err, want in [("AttributeError: 'DataFrame' object has no attribute 'iteritems'", "items()"),
                      ("AttributeError: module 'pandas' has no attribute 'np'", "import numpy"),
                      ("TypeError: NDFrame.fillna() got an unexpected keyword argument 'method'", ".ffill()"),
                      ("AttributeError: 'DataFrame' object has no attribute 'append'", "pd.concat"),
                      ("AttributeError: module 'numpy' has no attribute 'float'", "float")]:
        assert want in error_hint(err, df), (err, error_hint(err, df))
    assert "removed" not in error_hint("AttributeError: 'DataFrame' object has no attribute 'foo'", df)


def test_ask_runs_the_graph():
    a, _ = _cleaning_agent(["```python\nresult = {'n': int(len(df))}\n```", "There are 20 rows."])
    r = a.ask("How many rows?")
    assert r["status"] == "OK" and r["path"][:3] == ["route", "write_code", "run_code"] and "explain" in r["path"]
    assert "checks" in r and "memory" in r


def test_anonymous_error_log_holds_nothing_from_the_data_or_the_question():
    import io, json
    import anon_log
    lines = []
    a, _ = _cleaning_agent(["```python\nresult = d['Mumbai pay'].median()\n```"] * 8)  # a repeat of the same code asks the next model too
    a.anon_errors = lambda *args: lines.append(anon_log.log(*args, stream=io.StringIO()))
    q = "Plot the secret salary of Ahmed in Delhi as a chart"
    r = a.ask(q)
    assert r["status"] == "FAILED" and len(lines) == 1
    text = json.dumps(lines[0])
    for word in ("Ahmed", "secret", "Delhi", "Mumbai", "salary", "city", "stipend", "5000", "median()"):
        assert word not in text, (word, text)
    assert lines[0]["category"] == "charts" and lines[0]["step"] == "code" and lines[0]["error_type"]
    assert set(lines[0]) == {"time", "category", "step", "error_type", "error", "version"}
    assert anon_log.scrub("KeyError: 'Stipend' not in [5000, 'Delhi']", ["city"]) == "KeyError: '…' not in [#, '…']"
    assert anon_log.scrub("column city has 12 rows", ["city"]) == "column <col> has # rows"


def test_guest_memory_is_for_the_tab_only_and_nudges_to_sign_in():
    """read from the source, so it also runs where chromadb is not installed"""
    import os, re
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "agent_memory.py"), encoding="utf-8").read()
    body = src[src.index("def make_memory"):]
    guest = body[body.index("if user is None:"):body.index("elif supabase_ready():")]
    assert "SessionStore()" in guest and "SIGN_IN_NUDGE" in guest and "Supabase" not in guest.replace("supabase", "")
    assert re.search(r"can_share=owner and user is not None", body)  # a guest never writes the shared tier
    assert 'SIGN_IN_NUDGE = "Sign in to keep your questions and notes."' in src
    app = open(os.path.join(here, "app_gradio.py"), encoding="utf-8").read()
    assert "a.failure_log, a.anon_errors = None, anon_log.log" in app and "delete_callback=end_session" in app
    assert 'SIGN_IN_NUDGE = "Sign in to keep your questions and notes."' in app  # same text if chromadb is missing


# ------------------------------------------------------------------ demo run 10 (fixes 1-12)
def _table(cols, rows):
    return {"_table": cols, "rows": rows}


def test_run10_reviewer_issue_means_not_sure():
    import data_analyst_agent as daa
    a, _ = _cleaning_agent(["```python\nresult = {'n': 1}\n```", "x"])
    a.self_check = True
    a.run_self_check = lambda q, c, o: {"confidence": "high", "reason": "Work from home is not a city", "issues":
                                        ["not_a_category"], "fix_hint": "filter it out"}
    calls = []
    a.execute_code = lambda resp: (calls.append(1), ("result = 2", "{'n': 2}", None))[1]
    a.generate = lambda system, user, temperature=0.3: "```python\nresult = 2\n```"
    code, out, att, v = a.confidence_check("Top cities?", "result = 1", "{'n': 1}", 0)
    assert calls and v["retried"]  # "high" with a named issue now gets the retry


def test_run10_left_out_kinds_add_up_and_facts_hold_no_instructions():
    from answer_checks import left_out_lines
    st = {"parsed_check": {"rows": 6610, "converted": 6191, "lost": 419,
                           "lost_examples": {"Unpaid": 292, "Performance Based": 27, "Not provided": 17}}}
    (line,) = left_out_lines(st)
    assert "83 other" in line and "Name these" not in line and "real values" not in line and "rows" not in line


def test_run10_statistical_clarity_and_ties_are_facts():
    from answer_checks import left_out_lines
    st = {"test": {"groups": ["Python", "No Python"], "n": [217, 6031], "median": [12500, 9750], "p_value": 0.0}}
    assert any("statistically clear" in l for l in left_out_lines(st))
    st2 = {"test": {"groups": ["A", "B"], "n": [50, 60], "p_value": 0.31}}
    assert any("could be chance" in l for l in left_out_lines(st2))
    t = _table(["Field", "n", "median"], [["Content", 224, 10000], ["Marketing", 2300, 10000], ["Design", 900, 9000]])
    assert any("tie at 10,000" in l and "Content" in l and "Marketing" in l for l in left_out_lines({"table": t}))


def test_run10_peak_must_be_the_largest_and_grey_groups_are_shown():
    from answer_checks import check_extremes
    t = _table(["months", "n", "median", "few_rows"], [[1, 327, 7500, False], [2, 597, 8500, False], [3, 2432, 9500, False],
                                                    [6, 2416, 10250, False], [1.38, 9, 12500, True]])
    st = {"table": t, "small_group_below": 66}
    bad = check_extremes("The median peaks at 9,500 for 3 months, then climbs to 10,250.", st)
    assert bad and bad[0].startswith("extreme_word")
    assert check_extremes("The highest median is 10,250 for 6 months.", st) == []
    grey = check_extremes("Small groups are not shown in the trend.", st, chart="c.png")
    assert grey and grey[0].startswith("small_groups_shown")


def test_run10_hints_for_durations_today_and_zero_tables():
    from answer_checks import helper_hints, result_hints
    df = pd.DataFrame({"Duration": ["3 Months", "2 Weeks"] * 5, "Posted": ["3 days ago", "Today"] * 5})
    h = helper_hints("d['m'] = to_months(d['Duration'])\nline_chart(t, 'm', 'median')", df)
    assert any("months_group" in x for x in h)
    h2 = helper_hints("d['a'] = days_ago(d['Posted'])\ntoday = pd.Timestamp('now')\nd['date'] = today - d['a']", df)
    assert any("rule 11" in x for x in h2)
    zero = {"table": _table(["month", "n"], [["2025-01", 0], ["2025-02", 0], ["2025-03", 0]])}
    assert any("0 in every row" in x for x in result_hints("", "", zero))


def test_run10_question_hints_drops_and_best():
    from data_analyst_agent import question_hints
    assert question_hints("Top 5 companies?", "d = d.drop_duplicates()", {"n": 1})
    assert question_hints("How many duplicate rows are there?", "d = d.drop_duplicates()", {"n": 1}) == []
    one = {"best_field": {"Field": "Content", "median": 10000}}
    assert any("rule 22" in h for h in question_hints("Which field pays best?", "", one))
    assert question_hints("Median stipend, top 10 cities", "", one) == []  # "top 10" is a defined count


def test_run10_no_dates_note():
    from data_analyst_agent import DataAnalystAgent
    df = pd.DataFrame({"Posted": ["3 days ago", "Today", None, "1 week ago"] * 5, "city": ["A", "B", "C", "D"] * 5})
    (note,) = DataAnalystAgent.no_dates_note(df)
    assert "no calendar dates" in note and "Posted" in note
    dated = df.assign(when=pd.to_datetime(["2024-01-01"] * 20))
    assert DataAnalystAgent.no_dates_note(dated) == []


def test_run10_tidy_text_numbers_and_caveat():
    from data_analyst_agent import tidy_text
    t = tidy_text("86.82% of 6248 internships. Year 2025 stays. This is an association, not proof of a cause.",
                  "How many internships?")
    assert "86.8%" in t and "6,248" in t and "2025" in t and "association" not in t
    keep = tidy_text("A pays more. This is an association, not proof of a cause.", "Why does A pay more?")
    assert "association" in keep


def test_page_splits_the_short_answer():
    import importlib.util
    if importlib.util.find_spec("gradio") is None:
        return
    import app_gradio as g
    assert g.split_answer("**Answer:** A pays more: 12,500.\n\nMore.") == ("A pays more: 12,500.", "More.")
    assert g.split_answer("**الإجابة:** الأعلى 10,000.\n\nشرح.") == ("الأعلى 10,000.", "شرح.")
    short, rest = g.split_answer("⚠️ Low confidence: x.\n\n**Answer:** 5.\n\nWhy.")
    assert short.startswith("⚠️") and short.endswith("5.") and rest == "Why."


# ---------------- demo run 11 (2026-11-19): general fixes for any data ----------------
RUN11_DF = pd.DataFrame({"Location": ["Work from home", "Delhi, Work from home", "Mumbai", "Bangalore", "Delhi"] * 4,
                         "Stipend": ["5000", "Unpaid", "8000", "12000", "7000"] * 4,
                         "Skills": ["Python, SQL", "Excel", "Python", "SQL, Excel", "Canva"] * 4})


def test_run11_has_item_ignores_case_and_spaces():
    from helpers import has_item
    s = pd.Series(["Work from home", "Delhi,  Work  from home ", "Mumbai"])
    assert has_item(s, "Work From Home").tolist() == [True, True, False]
    assert has_item(s, "Work From Home", case=True).tolist() == [False, False, False]


def test_run11_zero_match_warns_with_close_values():
    import warnings
    from answer_checks import zero_match_hints
    from helpers import has_item
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        has_item(RUN11_DF["Location"], "Bangalor")
    msgs = [f"{x.category.__name__}: {x.message}" for x in w]
    assert any("ZeroMatch" in m and "'Bangalore'" in m for m in msgs)
    assert zero_match_hints(msgs) and "Bangalore" in zero_match_hints(msgs)[0]


def test_run11_quoted_values_fixed_before_running():
    from answer_checks import value_index, value_literal_fixes
    idx = value_index(RUN11_DF)
    code = ('is_wfh = has_item(d["Location"], "Work From Home")\n'
            'd["g"] = np.where(is_wfh, "Work From Home", "Rest")\n'
            'x = d[d["Stipend"] == "unpaid"]\n'
            'y = d[d["Location"] == "Bangalor"]\n'
            'a = d.groupby("Location")["Stipend"].agg(["count"])\n')
    new, notes, hints = value_literal_fixes(code, idx, RUN11_DF.columns)
    assert "has_item(d[\"Location\"], 'Work from home')" in new and "'Unpaid'" in new
    assert 'np.where(is_wfh, "Work From Home", "Rest")' in new  # a label, not a comparison: unchanged
    assert '"count"' in new and len(notes) == 2
    assert len(hints) == 1 and "`Bangalore`" in hints[0]


def test_run11_chart_largest_bar_on_top():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from helpers import bar_chart, fix_chart_order
    t = pd.DataFrame({"Skill": list("ABCDE"), "n": [50, 40, 30, 20, 10]})
    fig = bar_chart(t, label="Skill", value="n")
    plt.gca().invert_yaxis()  # what the code did in demo run 11, Q2
    assert fix_chart_order(fig) and not fig.axes[0].yaxis_inverted()
    plt.close("all")
    fig, ax = plt.subplots()  # a hand-made chart: largest drawn at the bottom
    ax.barh(list("ABCDE"), [50, 40, 30, 20, 10])
    assert fix_chart_order(fig) == ["put the largest bar on top"] and ax.yaxis_inverted()
    fig2, ax2 = plt.subplots()
    ax2.barh(list("ABCDE"), [10, 20, 30, 20, 10])  # not in value order: left alone
    assert fix_chart_order(fig2) == []
    plt.close("all")


def test_run11_duration_labels_in_words():
    from helpers import duration_label, to_months
    m = to_months(pd.Series(["1 Week", "6 Weeks", "45 days", "3 Months", "2-3 months"]))
    assert [duration_label(v) for v in m] == ["1 week", "6 weeks", "45 days", "3", "2.5"]
    assert duration_label(3.0, words=True) == "3 months" and duration_label(1.0, words=True) == "1 month"


def test_run11_group_sentence_never_uses_true_false():
    from answer_checks import left_out_lines
    st = {"table": {"_table": ["duration_months", "n_rows", "n", "median", "mean", "few_rows"],
                    "rows": [[0.4615, 23, 12, 3000.0, 7320.9, True], [0.2308, 27, 17, 2500.0, 4005.9, True],
                             [1.0, 458, 326, 7500.0, 8517.3, False], [3.0, 2519, 2425, 9500.0, 11173.0, False]]}}
    line = left_out_lines(st)[0]
    assert "True" not in line and "False" not in line
    assert "2 weeks: 48% (11 of 23)" in line and "1 month: 29%" in line and "3 months: 4%" in line


def test_run11_percentages_rounded_not_cut():
    from data_analyst_agent import tidy_text
    assert tidy_text("Bangalore 11.78%, Ahmedabad 2.99%, skills 27.69% and 5.79 ٪") == \
        "Bangalore 11.8%, Ahmedabad 3.0%, skills 27.7% and 5.8 ٪"


def test_run11_unreliable_answer_is_gated():
    from data_analyst_agent import gate_text, unreliable
    assert unreliable({"confidence": "low", "answers_question": False})
    assert not unreliable({"confidence": "low", "answers_question": True}) and not unreliable(None)
    text = gate_text("**Answer:** 0% of the 6,594 internships are `Work from home`.\n\nMore.", "English",
                     "the result may not measure what was asked")
    assert text.startswith("**Answer:** I couldn't answer this reliably: the result may not measure what was asked.")
    assert text.count("**Answer:**") == 1 and "0% of the 6,594" in text
    assert gate_text("**الإجابة:** ٠٪", "Arabic", "x").startswith("**الإجابة:** لم أستطع")


def test_run11_refusal_stays_short():
    from data_analyst_agent import short_refusal
    t = ("**Answer:** cannot answer: the data has no calendar dates.\n\nThe analysis examined 6,594 internships, "
         "median ₹10,000.\n\nA column with posting dates would make a forecast possible.\n\nAnother line.")
    assert short_refusal(t) == ("**Answer:** cannot answer: the data has no calendar dates.\n\nA column with "
                                "posting dates would make a forecast possible.")


# ---------------- demo run 11b (2026-11-22): values of another kind, p values, group sizes ----------------
ODD_DF = pd.DataFrame({"Location": ["Work from home", "Delhi", "Mumbai", "Pune", "Delhi, Work from home", "Bangalore"] * 50,
                       "Stipend": ["5000", "Unpaid", "8000 /month", "12000", "7000", "9000"] * 50,
                       "Profile": ["Data Science", "Marketing", "Sales", "Other", "Design", "HR"] * 50,
                       "Mode": ["Office"] * 300})


def test_run11b_odd_values_found_in_any_column():
    from answer_checks import find_odd_values, odd_value_notes
    odd = find_odd_values(ODD_DF)
    assert [x["value"] for x in odd["Location"]] == ["Work from home"] and odd["Location"][0]["is"] == "a work mode"
    assert [x["value"] for x in odd["Profile"]] == ["Other"]
    assert "Stipend" not in odd and "Mode" not in odd  # numbers as text, and a column of one value
    note = odd_value_notes(odd)[0]
    assert "`Work from home` (100 rows" in note and "names `Work from home` keeps it" in note
    total = pd.DataFrame({"Region": ["North", "South", "East", "West", "Total"] * 3})
    assert find_odd_values(total)["Region"][0]["is"] == "a total"


def test_run11b_odd_value_left_out_unless_named():
    from answer_checks import column_values, find_odd_values, odd_value_hints, odd_value_lines
    odd, seen = find_odd_values(ODD_DF), column_values(ODD_DF)
    inc = {"top": {"_table": ["Location", "n", "median"], "rows": [["Work from home", 100, 7500], ["Delhi", 100, 9000],
                                                                    ["Mumbai", 50, 9000]]}}
    exc = {"top": {"_table": ["Location", "n", "median"], "rows": [["Delhi", 100, 9000], ["Mumbai", 50, 9000],
                                                                    ["Pune", 50, 8000]]}}
    q = "Which 10 cities have the most internships?"
    h = odd_value_hints(q, inc, odd, seen)
    assert len(h) == 1 and "`Work from home` is a work mode" in h[0]
    assert odd_value_hints("What share is Work From Home?", inc, odd, seen) == []  # named: it stays
    assert odd_value_lines(q, exc, odd, seen) == ["`Work from home` (100 rows) is left out: it is a work mode, not one "
                                                  "of the `Location` values"]
    # a made-up "Other" label in a two-group comparison is not the data's "Other"
    two = {"t": {"_table": ["group", "n", "median"], "rows": [["Work from home", 100, 7500], ["Other", 200, 10000]]}}
    assert odd_value_hints("Compare work from home with the rest", two, odd, seen) == []


def test_run11b_p_value_never_zero():
    from answer_checks import render_result
    from data_analyst_agent import tidy_text
    shown = render_result({"comparison": {"median_gap": 2500.0, "p_value": 0.0}})
    assert "p value: < 0.001" in shown
    assert tidy_text("A Mann-Whitney test gives a p value of 0, so") == "A Mann-Whitney test gives p < 0.001, so"
    assert tidy_text("(p = 0.0)") == "(p < 0.001)" and tidy_text("p value of 0.03") == "p value of 0.03"


def test_run11b_group_sizes_count_rows_with_a_value():
    from answer_checks import group_n_hints
    q3 = {"median_stipend": {"Work from home": {"median": 7500.0, "n": 2046}, "Other": {"median": 10000.0, "n": 4548}},
          "parsed_check": {"rows": 6594, "converted": 6234, "missing": 0, "lost": 360}}
    assert group_n_hints(q3) and "360 rows have no number" in group_n_hints(q3)[0]
    ok = {"median_stipend": {"Work from home": {"median": 7500.0, "n": 1775}, "Other": {"median": 10000.0, "n": 4459}},
          "parsed_check": {"rows": 6594, "converted": 6234, "missing": 0, "lost": 360}}
    assert group_n_hints(ok) == []


# ---------------- eval 2026-11-22 (15 questions, 5 datasets): real problems and false flags ----------------
def test_eval1122_odd_value_only_for_the_grouped_column():
    """tc08: a Churn Yes/No table was taken for MultipleLines (Yes/No/No phone service): an omission was invented"""
    from answer_checks import odd_value_hints, odd_value_lines
    odd = {"MultipleLines": [{"value": "No phone service", "n": 682, "share": 9.7, "is": "a catch-all value",
                              "others_are": "phone line answers"}]}
    seen = {"MultipleLines": {"Yes", "No", "No phone service"}}
    t = {"t": {"_table": ["Churn", "n_rows", "n", "median"], "rows": [["Yes", 1869, 1869, 79.65], ["No", 5174, 5174, 64.43]]}}
    code = 'table = group_stats(d, by="Churn", col="MonthlyCharges")'
    assert odd_value_lines("median MonthlyCharges by churn", t, odd, seen, code) == []
    assert odd_value_hints("median MonthlyCharges by churn", t, odd, seen, code) == []
    t2 = {"t": {"_table": ["MultipleLines", "n_rows", "n", "median"], "rows": [["Yes", 1, 1, 1.0], ["No", 1, 1, 1.0]]}}
    assert odd_value_lines("median by MultipleLines", t2, odd, seen, 'group_stats(d, by="MultipleLines", col="x")')


def test_eval1122_share_base_after_a_filter():
    from answer_checks import share_base_lines
    t = {"_table": ["Location", "n", "share_%"], "rows": [["Bangalore", 669, 17.34], ["Mumbai", 616, 15.97]]}
    line = share_base_lines(t, 6610)
    assert line and "3,858 rows that were counted" in line[0] and "6,610" in line[0]
    whole = {"_table": ["Location", "n", "share_%"], "rows": [["Mumbai", 793, 12.03]]}
    assert share_base_lines(whole, 6594) == []


def test_eval1122_false_flags_gone():
    from answer_checks import all_checks, wording_checks
    # association: the question (kept under "q" by eval) is not a why-question
    a = {"type": "analysis", "status": "OK", "q": "Compare the churn rate of senior citizens and non-senior customers.",
         "code": "rate_by(d, by='SeniorCitizen', flag='Churn', positive='Yes')",
         "result": "{'t':    SeniorCitizen     n  n_Yes  rate_%  few_rows\n0  1  1142  476  41.68  False\n1  0  5901  1393  23.61  False}",
         "explanation": "**Answer:** 41.7% against 23.6% (1,142 and 5,901 customers).",
         "comparisons": [{"where": "t", "stat": "rate_%", "groups": 2, "has_n": True, "small": False}]}
    assert not any(x.startswith("association_caveat") for x in wording_checks(a))
    assert any(x.startswith("association_caveat") for x in wording_checks(dict(a, q="Why do seniors churn more?")))
    # small group: 'significant': True is not a small group (in03); "caution" says it (ho09)
    b = dict(a, result=a["result"].replace("}", ", 'cmp': {'p_value': 0.0, 'significant': True}}"))
    assert not any(x.startswith("small_group_caveat") for x in wording_checks(b))
    c = dict(a, result=a["result"].replace("False\n1", "True\n1"), comparisons=None,
             explanation="**Answer:** 41.7% against 23.6%; the first group is small, so treat it with caution.")
    assert not any(x.startswith("small_group_caveat") for x in wording_checks(c))
    # a refusal is not asked for conversion details (in11)
    r = {"type": "analysis", "status": "OK", "q": "How will stipends change next year?", "code": "",
         "result": "{'cannot_answer': 'no calendar dates', 'parsed_check': {'rows': 6610, 'converted': 6248, 'lost': 362, "
                   "'lost_examples': {'Unpaid': 292}}}",
         "explanation": "**Answer:** cannot answer: there are no calendar dates."}
    assert wording_checks(r) == []
    # in09: list rows filtered out first; the data's row count; 16.0% is fine
    raw = pd.DataFrame({"Location": ["Delhi", "Mumbai, Pune", "Work from home"] * 5})
    d = {"type": "analysis", "status": "OK", "q": "Which 3 single cities have the most internships?",
         "code": 'single = d[(~d["Location"].str.contains(",")) & (d["Location"] != "Work from home")]\n'
                 'result = count_by(single, "Location").head(3)',
         "result": "    Location    n  share_%\n0  Delhi  5  100.0",
         "explanation": "**Answer:** `Delhi` (n = 5), 16.0% of the 15 rows."}
    assert all_checks(d, raw) == [], all_checks(d, raw)


def test_eval1122_refusal_is_never_gated():
    """ar14: the reviewer said a correct refusal does not answer the question; it must stay a refusal"""
    import data_analyst_agent as daa
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = pd.DataFrame({"x": [1, 2, 3]})
    a.last_struct = {"cannot_answer": "no calendar dates", "data_covers": "no calendar dates"}
    a.generate = lambda system, user, temperature=0.3: "**Answer:** cannot answer: the data has no calendar dates."
    text, _ = a.explain_with_check("How will x change next year?", "result = {}", str(a.last_struct),
                                   {"confidence": "low", "answers_question": False, "issues": ["off_question"]})
    assert text.startswith("**Answer:** cannot answer") and not a.last_gated


# ================== Online Retail (2026-12-06): codes with markers, fees, partial months, forecasts ==================
def _retail(n_inv=400):
    import numpy as np
    rng = np.random.default_rng(3)
    prods = [("85123A", "WHITE HEART", 2.5), ("22423", "CAKESTAND", 12.0), ("47566", "BUNTING", 5.0),
             ("85099B", "JUMBO BAG", 2.0), ("23084", "NIGHT LIGHT", 2.0), ("22197", "POPCORN", 1.0),
             ("84879", "BIRD ORNAMENT", 1.7), ("21212", "CAKE CASES", 0.5), ("22086", "PAPER CHAIN", 3.0),
             ("21733", "RED HEART", 2.9)]
    fees = [("POST", "POSTAGE", 18.0), ("DOT", "DOTCOM POSTAGE", 60.0), ("M", "Manual", 3.0)]
    rows, inv = [], 536365
    days = pd.date_range("2010-12-01", "2011-12-09", freq="D")
    for _ in range(n_inv):
        inv += 1
        dt = days[rng.integers(len(days))]
        cancel = rng.random() < 0.05
        cust = None if rng.random() < 0.25 else float(rng.integers(12346, 13000))
        no = ("C" if cancel else "") + str(inv)
        for _ in range(1 if cancel else int(rng.integers(3, 8))):
            code, desc, price = prods[rng.integers(len(prods))]
            q = int(rng.integers(1, 20))
            rows.append([no, code, desc, -q if cancel else q, dt, price, cust, "United Kingdom"])
        if rng.random() < 0.08:
            code, desc, price = fees[rng.integers(len(fees))]
            rows.append([no, code, desc, 1, dt, price, cust, "United Kingdom"])
    return pd.DataFrame(rows, columns=["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
                                       "UnitPrice", "CustomerID", "Country"])


def test_retail_marker_code_stays_text():
    """A: "C536379" among "536365" is a cancellation marker; converting the column would blank exactly those rows"""
    import helpers
    from data_analyst_agent import auto_types
    d = _retail()
    marks = helpers.code_marker(d["InvoiceNo"])
    assert set(marks) == {"C"} and marks["C"] > 0, marks
    out, rep = auto_types(d, share=0.9)
    assert "InvoiceNo" not in rep and out["InvoiceNo"].astype(str).str.startswith("C").sum() == marks["C"]
    assert helpers.code_marker(pd.Series(["10", "20", "abc", "x y z"] * 3)) == {}  # not a marker pattern
    assert helpers.code_marker(pd.Series(["1,200", "$45", "300"])) == {}            # money text is not a code


def test_retail_data_notes():
    """A-F: the notes a senior analyst writes first on this data"""
    import data_analyst_agent as daa
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = _retail()
    notes = "\n".join(a.find_data_issues())
    assert "'InvoiceNo' is a code, not a number" in notes and "startswith('C')" in notes
    assert "numbers stored as text" not in notes
    assert "'Quantity' has" in notes and "negative values" in notes and "starts with 'C'" in notes   # B
    assert "'CustomerID' is blank on" in notes                                                      # C
    assert "the last month (2011-12) has data for only 9 of 31 days" in notes                      # D
    assert "fee, postage or adjustment lines" in notes and "`POST`" in notes                        # E
    assert "`POSTAGE`" in notes and "`DOTCOM POSTAGE`" in notes                                      # E+
    assert "distinct values on" in notes and "check for duplicated or multi-line" not in notes      # F


def test_retail_fee_names_left_out_of_a_product_ranking():
    """E+: top products grouped by Description: POSTAGE in the result gets a hint, and once left out, a fact"""
    from answer_checks import find_odd_values, column_values, odd_value_hints, odd_value_lines
    d = _retail(600)
    odd, seen = find_odd_values(d), column_values(d)
    assert any(i["value"] == "DOTCOM POSTAGE" for i in odd.get("Description", []))
    code = 'top = d.groupby("Description")["Revenue"].sum().reset_index().head(10)\nresult = top'
    struct = {"cols": ["Description", "Revenue"], "rows": [["DOTCOM POSTAGE", 900.0], ["CAKESTAND", 800.0],
                                                           ["BUNTING", 500.0], ["JUMBO BAG", 300.0]]}
    struct = pd.DataFrame(struct["rows"], columns=struct["cols"]).to_dict("records")
    hints = odd_value_hints("What are the top 10 products by revenue?", struct, odd, seen, code)
    assert any("DOTCOM POSTAGE" in h for h in hints), hints
    kept = [r for r in struct if r["Description"] != "DOTCOM POSTAGE"]
    lines = odd_value_lines("What are the top 10 products by revenue?", kept, odd, seen, code)
    assert any("DOTCOM POSTAGE" in l for l in lines), lines


def test_retail_rows_are_not_invoices():
    """G: a count of distinct invoices: the method line says the row count is rows"""
    from answer_checks import method_summary
    d = _retail()
    s = method_summary('total = d["InvoiceNo"].nunique()', d)
    assert "distinct `InvoiceNo` values" in s and "never the result's unit" in s


def test_retail_forecast_is_a_range():
    """K: partial month left out, a low-high range, rounded, the limit in words; too little history refuses"""
    import helpers
    import matplotlib
    matplotlib.use("Agg")
    vals = [750, 560, 500, 680, 490, 720, 690, 680, 700, 1020, 1070, 1460, 430]
    t = pd.DataFrame({"period": [str(p) for p in pd.period_range("2010-12", "2011-12", freq="M")],
                      "n": 100, "Revenue": [v * 1000.37 for v in vals], "partial": [False] * 12 + [True]})
    r = helpers.forecast(t, "Revenue", periods=3, chart=True)
    f = r["forecast"]
    assert list(f["period"]) == ["2012-01", "2012-02", "2012-03"]
    assert r["left_out_partial"] == ["2011-12"] and r["full_periods"] == 12 and r["reliable"] is False
    assert (f["low"] <= f["trend"]).all() and (f["trend"] <= f["high"]).all()
    assert (f["low"] <= f["same_period_last_year"]).all()            # the range covers "last year repeats"
    assert all(float(x) % 1000 == 0 for x in f["low"])               # rounded, never cents
    assert "season cannot be measured" in r["limit"]
    short = helpers.forecast(t.head(3), "Revenue", chart=False)
    assert "cannot_answer" in short


def test_retail_forecast_and_partial_facts():
    """K + L: the explainer must give the range and the limit; a partial month read as a fall is flagged"""
    from answer_checks import forecast_lines, partial_lines, check_partial_wording
    struct = {"forecast": [{"period": "2012-01", "low": 560000.0, "high": 1650000.0}], "full_periods": 12,
              "left_out_partial": ["2011-12"], "limit": "only 12 full months of history: ...", "reliable": False}
    facts = forecast_lines(struct)
    assert len(facts) == 2 and "range" in facts[0] and "only 12 full months" in facts[1]
    table = [{"period": "2011-11", "n": 84445, "Revenue": 1461756.25, "partial": False},
             {"period": "2011-12", "n": 25471, "Revenue": 433668.01, "partial": True}]
    assert partial_lines(table) and "2011-12" in partial_lines(table)[0]
    bad = {"explanation": "Monthly revenue peaks in 2011-11 and drops to 433,668 in 2011-12.", "struct": table}
    assert check_partial_wording(bad)
    good = {"explanation": "It drops to 433,668 in 2011-12, a partial month (9 days).", "struct": table}
    assert check_partial_wording(good) == []


def test_retail_currency_and_axis():
    """J + M: a currency the data never names is dropped from charts; big axis numbers read 1.4M, not 1e6"""
    import helpers
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    assert helpers.data_currency(_retail()) == set()
    assert helpers.data_currency(pd.DataFrame({"Stipend": ["₹ 5000 /month", "Unpaid"]})) == {"₹"}
    helpers.set_currency(set())
    assert helpers._unit("£") == "" and helpers._unit("%") == "%"
    helpers.set_currency({"₹"})
    assert helpers._unit("₹") == "₹"
    helpers.set_currency(None)
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [400000, 900000, 1460000])
    assert helpers.readable_ticks(fig)
    fig.canvas.draw()
    labels = [x.get_text() for x in ax.get_yticklabels()]
    assert any(l.endswith("M") for l in labels) and not ax.yaxis.get_offset_text().get_text(), labels
    plt.close(fig)


# ================== Chipotle train run (2026-12-07): zero-match filters, nested lists, line totals ==================
def _chipotle(n=600):
    import numpy as np
    rng = np.random.default_rng(5)
    menu = [("Chicken Bowl", 8.75), ("Steak Burrito", 9.25), ("Canned Soda", 1.09), ("Canned Soft Drink", 1.25),
            ("Chips", 2.15)]
    extras = ["Rice", "Black Beans", "Cheese", "Sour Cream", "Guacamole"]
    rows = []
    for oid in range(1, n + 1):
        name, unit = menu[rng.integers(len(menu))]
        q = 1 if rng.random() < 0.8 else int(rng.integers(2, 4))
        if "Bowl" in name or "Burrito" in name:
            desc = f"[Fresh Tomato Salsa, [{', '.join(rng.choice(extras, size=3, replace=False))}]]"
        elif "Can" in name:
            desc = f"[{rng.choice(['Coke', 'Sprite', 'Diet Coke'])}]"
        else:
            desc = None
        rows.append([oid, q, name, desc, f"${unit * q:.2f} "])
    return pd.DataFrame(rows, columns=["order_id", "quantity", "item_name", "choice_description", "item_price"])


def test_chipotle_zero_match_text_filter():
    """1: .str.lower().str.contains('Guacamole') matched nothing (cp05: 0% guacamole); only the model's code warns"""
    import warnings
    import helpers
    from answer_checks import zero_match_hints
    d = _chipotle()
    undo = helpers.watch_text_filters()
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            exec(compile('g = d["choice_description"].str.lower().str.contains("Guacamole")\n'
                         'ok = d["choice_description"].str.contains("Guacamole", na=False)\n'
                         'comma = d["item_name"].str.contains(",")', "<analysis>", "exec"), {"d": d})
            helpers.looks_like_list(d["item_name"], sep="zzz")  # a helper's own filter stays silent
    finally:
        undo()
    msgs = [str(x.message) for x in w if "ZeroMatch" in str(x.message)]
    assert len(msgs) == 1 and "all lowercase" in msgs[0] and "'guacamole'" in msgs[0], msgs
    assert zero_match_hints(msgs)
    from pandas.core.strings.accessor import StringMethods
    assert StringMethods.contains.__qualname__.startswith("StringMethods")  # undone


def test_chipotle_has_item_nested_lists():
    """2: brackets around items are ignored: "[Rice, Cheese, Guacamole]]" holds Guacamole"""
    from helpers import has_item
    s = pd.Series(["[Fresh Tomato Salsa, [Rice, Cheese, Guacamole]]", "[Coke]", None, "[Salsa, [Rice]]"])
    assert list(has_item(s, "Guacamole")) == [True, False, False, False]
    assert list(has_item(s, "coke")) == [False, True, False, False]
    assert list(has_item(s, "Rice")) == [True, False, False, True]


def test_chipotle_list_rule_from_the_data():
    """3: bracketed lists switch the list rule on, whatever the question says"""
    import data_analyst_agent as daa
    assert "lists" in daa.rule_groups("Which soft drink flavour sells the most?", _chipotle())
    assert "lists" not in daa.rule_groups("What is the average price?", pd.DataFrame({"p": [1, 2], "c": ["a", "b"]}))


def test_chipotle_line_total_price():
    """4: item_price already includes the quantity (cp01): a note, and a code that multiplies is sent back"""
    from answer_checks import price_kind, price_note, price_hints
    info = price_kind(_chipotle())
    assert info["kind"] == "line_total" and info["price"] == "item_price" and info["qty"] == "quantity", info
    assert "LINE total" in price_note(info)
    bad = 'd = df.copy()\nd["p"] = to_number(d["item_price"])\nd["rev"] = d["p"] * d["quantity"]\nresult = d["rev"].sum()'
    assert price_hints(bad, info)
    assert price_hints('result = to_number(df["item_price"]).sum()', info) == []
    assert price_hints('unit = to_number(df["item_price"]) / df["quantity"]', info) == []
    unit = price_kind(_retail())
    assert unit["kind"] == "unit"
    assert price_hints('result = df["UnitPrice"].sum()', unit)
    assert price_hints('d["r"] = d["Quantity"] * d["UnitPrice"]\nresult = d["r"].sum()', unit) == []
    few = price_kind(_chipotle(30))
    assert few["kind"] == "unclear" and "Never multiply" in price_note(few)
    assert price_kind(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})) is None


def test_chipotle_low_notice_never_dash():
    """5: a low-confidence notice with no named issue gives a reason in words, never "(-)" """
    import data_analyst_agent as daa
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = pd.DataFrame({"x": [1, 2, 3]})
    a.last_struct = {"share_%": 0.0}
    a.generate = lambda system, user, temperature=0.3: "**Answer:** 0% of bowls have guacamole."
    text, _ = a.explain_with_check("What share of bowls have guacamole?", "result = {}", "{'share_%': 0.0}",
                                   {"confidence": "low", "answers_question": True, "issues": [],
                                    "reason": "The filter matched no rows."})
    assert "(-)" not in text and "The filter matched no rows" in text, text



def test_chipotle_lowered_text_compared_with_capitals():
    """cp05 run 2: .str.lower() == 'Chicken Bowl' can never match; the literal is lowercased before the run, and
    only for the lowered column (another condition on the same line keeps its value)"""
    from answer_checks import value_index, value_literal_fixes
    d = pd.DataFrame({"item_name": ["Chicken Bowl", "Chips"] * 5, "b": ["Yes", "No"] * 5})
    code = ('m = (d["item_name"].str.lower() == "Chicken Bowl") & (d["b"] == "Yes")\n'
            'g = d["item_name"].str.lower().str.contains("Chips", na=False)\n'
            'u = d["item_name"].str.upper().isin(["Chips"])\n'
            'k = d["item_name"].str.lower().str.contains("Chips", case=False)')
    fixed, notes, _ = value_literal_fixes(code, value_index(d), d.columns)
    lines = fixed.splitlines()
    assert "'chicken bowl'" in lines[0] and '"Yes"' in lines[0]
    assert "'chips'" in lines[1] and "'CHIPS'" in lines[2] and '"Chips", case=False' in lines[3]
    assert len(notes) == 2  # one note per value: "Chips" is noted once



def test_cp06_method_line_lists_the_code_filters():
    """cp06 run 3: the code kept item_name with 'Canned' and not 'pack'; the explainer, given only the method line,
    wrote "orders where quantity equals 1". The method line now says what the code filtered, in plain words."""
    from answer_checks import method_summary, text_filters
    code = ('s = d[d["item_name"].str.contains("Canned", na=False) & ~d["item_name"].str.contains("pack", case=False)]\n'
            'x = d[d["Country"] != "Unspecified"]\ny = d[~d["StockCode"].isin(["POST", "DOT"])]\n'
            'z = d[has_item(d["Location"], "Delhi")]\nsingle_can_orders_count = len(s)')
    f = text_filters(code)
    assert f[0] == "kept rows where `item_name` contains 'Canned' and does not contain 'pack' (any case)", f
    assert "kept rows where `Country` is not 'Unspecified'" in f
    assert "kept rows where `StockCode` is not one of 'POST', 'DOT'" in f
    assert "kept rows where `Location` lists the item 'Delhi'" in f
    s = method_summary(code, pd.DataFrame({"item_name": ["Canned Soda"], "Country": ["UK"]}))
    assert "filters in the code: kept rows where `item_name` contains 'Canned'" in s
    assert text_filters('result = d["n"].sum()') == []



def test_cp02_no_chart_talk_without_a_chart():
    """cp02: "The chart shows" when no chart was drawn is sent back; with a chart it is fine"""
    from answer_checks import wording_checks
    a = {"type": "analysis", "status": "OK", "result": "{'top': 5}", "chart": None,
         "explanation": "**Answer:** Chicken Bowl.\n\nThe chart shows Chicken Bowl far ahead of the rest."}
    assert any(p.startswith("no_chart") for p in wording_checks(a))
    assert not any(p.startswith("no_chart") for p in wording_checks({**a, "chart": "charts/c.png"}))
    plain = {**a, "explanation": "**Answer:** Chicken Bowl, 7,342 in sales."}
    assert not any(p.startswith("no_chart") for p in wording_checks(plain))


def test_cp02_all_empty_column_is_dropped():
    """cp02: result["parsed_check"] = parse_check(...) on a table made a column of NaN; it is dropped by fixed code"""
    import numpy as np
    from sandbox import drop_empty_columns
    t = pd.DataFrame({"item_name": ["A", "B"], "revenue": [1.0, 2.0]})
    t["parsed_check"] = {"rows": 5}
    fixes = []
    out = drop_empty_columns({"top5": t, "n": 2}, fixes)
    assert list(out["top5"].columns) == ["item_name", "revenue"] and out["n"] == 2 and fixes
    keep = pd.DataFrame({"a": [np.nan, np.nan]})          # a table that is only empty stays as it is
    assert list(drop_empty_columns(keep, []).columns) == ["a"]
    some = pd.DataFrame({"a": ["x", "y"], "b": [1.0, np.nan]})  # partly empty: kept
    assert list(drop_empty_columns(some, []).columns) == ["a", "b"]


def _messy_table(n: int = 120) -> pd.DataFrame:
    """a horror-like table: dates in 3 formats, a budget in 3 currencies, NOT RATED / UNRATED ratings, a year column"""
    rng = np.random.default_rng(7)
    days = pd.date_range("2021-01-01", periods=n, freq="3D")
    fmt = [d.strftime("%Y-%m-%d") if i % 3 == 0 else d.strftime("%d/%m/%Y") if i % 3 == 1 else d.strftime("%B %d, %Y")
           for i, d in enumerate(days)]
    cur = ["$", "£", "€"]
    return pd.DataFrame({"title": [f"Film {i}" for i in range(n)], "release": fmt,
                         "budget": [f"{cur[i % 3] if i % 5 else '$'}{rng.integers(1, 90)},000,000" for i in range(n)],
                         "rating": [["R", "PG-13", "NOT RATED", "Unrated", "PG"][i % 5] for i in range(n)],
                         "year": [str(2000 + i % 20) for i in range(n)]})


def test_messy_table_notes():
    """hm02 / hm04 / hm07 + the partial-month bug: what the data notes say about a horror-like table"""
    import data_analyst_agent as daa
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = _messy_table()
    notes = "\n".join(a.find_data_issues())
    assert "'release' holds dates stored as text in 3 formats" in notes and "to_dates(d['release'])" in notes, notes
    assert "pd.to_datetime(errors='coerce')" not in notes
    assert "'budget' holds amounts in 3 currencies" in notes and "Never add, average or rank" in notes, notes
    assert "numbers stored as text" not in notes.split("'budget'")[1].split("\n")[0]
    assert set(a.mixed_money["budget"]) == {"$", "£", "€"}
    assert "'rating' has" in notes and "'NOT RATED'" in notes and "'Unrated'" in notes        # hm07
    import re
    assert not re.search(r"-\d+ of \d+ days", notes)                                        # D bug: never "-24 of 31 days"
    assert "the first month" not in notes or "'year'" not in notes


def test_clean_table_gets_no_new_notes():
    """the control: one date format (even with 1- and 2-digit days), one currency, real ratings: none of the new notes"""
    import data_analyst_agent as daa
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    days = pd.date_range("2021-01-01", periods=200, freq="D")
    a.df = pd.DataFrame({"when": [f"{d.month}/{d.day}/{d.year} 8:{d.day:02d}" for d in days],
                         "price": [f"${i},000" for i in range(200)], "rating": ["R", "PG"] * 100,
                         "status": ["pending", "done"] * 100})
    notes = "\n".join(a.find_data_issues())
    assert "formats" not in notes and "currencies" not in notes and "placeholder" not in notes, notes
    assert "'when' holds dates stored as text. Convert with to_dates(d['when'])" in notes
    assert a.mixed_money == {}


def test_lossy_and_mixed_warnings_in_the_run():
    """the model's own pd.to_datetime / pd.to_numeric / to_number in the sandbox warn LossyParse / MixedUnits; the
    helpers' internal calls stay silent; the checks send them back"""
    import warnings
    import helpers
    from answer_checks import zero_match_hints
    d = _messy_table(60)
    code = ('a = pd.to_datetime(d["release"], errors="coerce")\n'
            'b = to_dates(d["release"])\n'
            'c = to_number(d["budget"])\n'
            'e = pd.to_datetime(d["release"], format="%Y-%m-%d", errors="raise") if False else None\n')
    undo = helpers.watch_text_filters()
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            exec(compile(code, "<analysis>", "exec"), {"d": d, "pd": pd, "to_dates": helpers.to_dates,
                                                        "to_number": helpers.to_number})
            helpers.to_dates(d["release"].str.replace("2021", "x"))    # not the model's code: silent
    finally:
        undo()
    msgs = [str(x.message) for x in w]
    assert any(m.startswith("LossyParse: pd.to_datetime on `release`") and "to_dates()" in m for m in msgs), msgs
    assert not any(m.startswith("LossyParse: to_dates") for m in msgs), msgs   # to_dates reads all 3 formats
    assert any(m.startswith("MixedUnits: `budget` writes amounts in 3 currencies") for m in msgs), msgs
    assert pd.to_datetime.__module__.startswith("pandas")                       # undone
    hints = zero_match_hints([f"UserWarning: {m}" for m in msgs])
    assert any(h.startswith("pd.to_datetime on `release`") for h in hints)


def test_lost_rows_in_parsed_check_are_sent_back():
    from answer_checks import lossy_parse_hints, result_hints
    bad = {"n": 5, "parsed_check": {"rows": 100, "converted": 30, "missing": 10, "lost": 60,
                                    "lost_examples": {"March 3, 2020": 30}}}
    h = lossy_parse_hints(bad)
    assert h and "60 of 90 filled values (67%)" in h[0] and "'March 3, 2020'" in h[0]
    assert lossy_parse_hints({"parsed_check": {"rows": 100, "missing": 10, "lost": 5}}) == []
    assert any("could not read 60" in x for x in result_hints("", "", bad))


def test_money_unit_none_for_mixed_currencies():
    from answer_checks import money_unit
    d = _messy_table(60)
    assert money_unit('x = to_number(d["budget"])', d) == ""
    one = pd.DataFrame({"budget": [f"${i},000" for i in range(20)]})
    assert money_unit('x = to_number(d["budget"])', one) == "$"


def test_same_problem_after_retry_goes_to_the_next_model_then_gates():
    """4: a result problem that comes back after the retry gets one try by the next code model; if it is still
    there, the answer is shown as unreliable. Advice-only hints (to_dates already used) never repeat-retry."""
    import data_analyst_agent as daa
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = pd.DataFrame({"x": [1, 2, 3]})
    a.chains["code"] = ["groq:m1", "groq:m2", "groq:m3"]
    a.repeat_problem, a.value_hints = [], []
    calls, chains = [], []

    def gen(system, user, temperature=0.3):
        chains.append(a.chain_of("code")[0])
        a.last_link = {"code": a.chain_of("code")[0]}
        return f"code{len(chains) + 1}"
    a.generate = gen
    a.execute_code = lambda c: (c, "out", None)
    zero = "ZeroMatch: 'Delhi' matched no row. A filter that matches nothing makes every share 0"
    a.run_hints = lambda q, c, o: (calls.append(c) or [zero], [zero])
    code, out, att = a.helper_check("q", "code1", "out", 0)
    assert code == "code3" and att == 2 and chains == ["groq:m1", "groq:m2"], (code, att, chains)
    assert a.repeat_problem == [zero] and not a.avoid_links
    assert "the same problem came back" in daa.repeat_reason(zero, "English")

    a.repeat_problem, chains[:] = [], []                         # fixed by the retry: no extra try, no gate
    seq = iter([([zero], [zero]), ([], [])])
    a.run_hints = lambda q, c, o: next(seq)
    code, out, att = a.helper_check("q", "code1", "out", 0)
    assert code == "code2" and att == 1 and a.repeat_problem == []

    lossy = "to_dates on `d` could not read 30 of 90 filled values (33%), e.g. 'x'."
    assert daa._same_problems([lossy], [lossy]) == []           # advice only
    assert daa._same_problems(["`n` is 0 in every row: x"], ["`m` is 0 in every row: x"])  # same check, other names


def test_a_unique_date_column_is_not_an_id():
    """one row per day (dates as text or as datetime) is a date column, not an ID; a unique code still is"""
    import data_analyst_agent as daa
    days = pd.date_range("2024-01-01", periods=50)
    d = pd.DataFrame({"day": days.astype(str), "ts": days, "code": [f"A{i:04d}" for i in range(50)]})
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = d
    notes = "\n".join(a.find_data_issues())
    assert "'day' is unique per row" not in notes and "'ts' is unique per row" not in notes, notes
    assert "'code' is unique per row (an ID)" in notes
    hints = profile(d).set_index("column")["hint"].to_dict()
    assert "id-like" not in hints["day"] and "id-like" not in hints["ts"] and "id-like" in hints["code"], hints


def _roles_table(n: int = 50) -> pd.DataFrame:
    return pd.DataFrame({"day": pd.date_range("2024-01-01", periods=n).astype(str),
                         "ts": pd.date_range("2024-01-01", periods=n),
                         "price_txt": [f"${1000 + i * 37:,}" for i in range(n)], "pct": [f"{i / 3:.2f}%" for i in range(n)],
                         "review": [f"great product, would buy again {i}" for i in range(n)],
                         "visitsNumber": np.arange(n) % 7, "orderNumber": np.arange(n) % 9 + 1000,
                         "email": [f"u{i}@x.com" for i in range(n)], "zip": [f"0{2100 + i}" for i in range(n)],
                         "cust_txt": [str(12000 + i * 7) for i in range(n)], "phone": [f"+20 10{i:08d}" for i in range(n)],
                         "PhoneService": ["Yes", "No"] * (n // 2), "year": [str(2000 + i % 20) for i in range(n)]})


def test_column_roles_one_role_per_column():
    """one role per column, decided once: dates, amounts as text, counts named like IDs, free text, digit IDs"""
    from answer_checks import column_roles
    r = column_roles(_roles_table())
    role = {c: x["role"] for c, x in r.items()}
    assert role == {"day": "date", "ts": "date", "price_txt": "measure", "pct": "measure", "review": "text",
                    "visitsNumber": "measure", "orderNumber": "id", "email": "id", "zip": "id", "cust_txt": "id",
                    "phone": "id", "PhoneService": "category", "year": "measure"}, role
    assert r["cust_txt"]["sure"] is False and all(x["sure"] for c, x in r.items() if c != "cust_txt")


def test_notes_never_disagree_about_a_column():
    """each column gets at most ONE of: ID note, numbers-as-text note, date note; IDs are never told to become
    numbers; a count named like an ID is not an ID; free text is not called an ID"""
    import data_analyst_agent as daa
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = _roles_table()
    notes = a.find_data_issues()
    for col in a.df.columns:
        kinds = [k for k, mark in (("id", "an ID"), ("id", "an identifier"), ("num", "numbers stored as text"),
                                   ("date", "dates stored as text")) for n in notes if n.startswith(f"'{col}'") and mark in n]
        assert len(set(kinds)) <= 1, (col, kinds)
    text = "\n".join(notes)
    for col in ("zip", "phone", "cust_txt"):
        assert f"'{col}' holds numbers stored as text" not in text, col
    assert "'visitsNumber' is an identifier" not in text and "'orderNumber' is an identifier" in text
    assert "'review' is free text" in text and "'price_txt' is unique per row" not in text
    assert "'cust_txt' is probably an ID" in text and "to_number(d['cust_txt'])" in text
    assert "to_number(d['price_txt'])" in text and "pd.to_numeric(errors='coerce')" not in text
    hints = profile(a.df).set_index("column")["hint"].to_dict()
    assert hints["zip"].startswith("an ID written as digits") and hints["review"] == "free text", hints
    assert "id-like" in hints["email"] and "id-like" not in hints["price_txt"]


def test_unsure_column_asks_the_model_once():
    """an unsure column (plain digits, neutral name) gets ONE cached model call; its answer rebuilds the notes;
    a failed call leaves 'probably an ID'"""
    import data_analyst_agent as daa
    cls = daa.DataAnalystAgent
    calls = []

    def fake(self, system, user, temperature=0.3):
        calls.append(system)
        return '{"cust_txt": "amount", "made_up": "id"}'
    saved = cls.generate
    cls.generate = fake
    try:
        a = cls(api_key="test-no-calls", language="English")
        a.df = _roles_table()
        a.notes = a.find_data_issues()
        a.check_column_roles()
        a.check_column_roles()                                     # cached: no second call
        assert len(calls) == 1 and "cust_txt" in calls[0] and "zip" not in calls[0]
        text = "\n".join(a.notes)
        assert "'cust_txt' holds numbers stored as text" in text and "'cust_txt' is probably an ID" not in text
        b = cls(api_key="test-no-calls", language="English")      # nothing unsure: no call at all
        b.df = _roles_table().drop(columns=["cust_txt"])
        b.notes = b.find_data_issues()
        b.check_column_roles()
        assert len(calls) == 1
        cls.generate = lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("down"))
        c = cls(api_key="test-no-calls", language="English")
        c.df = _roles_table()
        c.notes = c.find_data_issues()
        c.check_column_roles()
        assert any("'cust_txt' is probably an ID" in n for n in c.notes)
    finally:
        cls.generate = saved


def _bars(n: int = 600, empty: int = 30) -> pd.DataFrame:
    """chocolate-like: ingredients written after their own count ("4- B,S,C,L"), a rare 'S*' beside 'S', blanks"""
    rng = np.random.default_rng(3)
    codes, p = ["B", "S", "C", "L", "V", "S*", "Sa"], [.97, .9, .66, .2, .14, .05, .02]
    vals = []
    for i in range(n):
        if i < empty:
            vals.append(np.nan)
            continue
        items = [c for c, q in zip(codes, p) if rng.random() < q] or ["B"]
        vals.append(f"{len(items)}- " + ",".join(items))
    return pd.DataFrame({"company": [f"C{i % 90}" for i in range(n)], "ingredients": vals})


def test_code_list_note_counts_codes_and_empty_rows():
    """ch04 / ch07: a list of short codes gets its counts at load, the exact codes ('S*' is not 'S') and how many
    rows list nothing (the base of a share); the leading count is not part of the first code"""
    import data_analyst_agent as daa
    import helpers
    d = _bars()
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = d
    notes = "\n".join(a.find_data_issues())
    line = next(n for n in notes.splitlines() if n.startswith("'ingredients' holds lists of short codes"))
    b = int(helpers.has_item(d["ingredients"], "B").sum())
    assert f"B {b:,}" in line and "S* " in line and "'S*' is not 'S'" in line, line
    assert "the leading number is how many codes" in line and "30 rows list no code" in line
    assert "uses the 570 rows that list codes as its base, not all 600" in line
    assert "holds comma lists" not in notes                       # one note, not two
    items = helpers.count_by(d, "ingredients", sep=",")["ingredients"].tolist()
    assert not any(str(x)[:1].isdigit() for x in items), items      # never "4- B"
    assert helpers.has_item(d["ingredients"], "S*").sum() < helpers.has_item(d["ingredients"], "S").sum()
    plain = pd.Series(["Rice, Beans", "Cheese, Sour Cream, Lettuce", "Chips"] * 20)
    assert helpers.code_list(plain) == {}                            # words, not codes: the usual list note
    keep = pd.Series(["10- a, b", "x, y"] * 10)                       # a number that is not the count: unchanged
    assert helpers._strip_count(keep).equals(keep)


def test_printed_output_goes_to_the_next_try_when_result_is_empty():
    """ch07: the code only print()ed its answer; the retry gets what was printed (capped), not a blind EmptyResult"""
    import data_analyst_agent as daa
    import sandbox
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = pd.DataFrame({"x": [1, 2, 3]})
    code, out, err = a.execute_code("```python\nprint('bars with S*:', 76)\nprint('x' * 5000)\n```")
    assert "Your code printed this" in err and "bars with S*: 76" in err, err
    assert err.splitlines()[-1].startswith("EmptyResult") and len(err) < sandbox.PRINTED_MAX + 600
    assert daa.error_signature(err)[0] == "EmptyResult"
    assert "never set `result`" in daa.error_hint(err, a.df)
    code, out, err = a.execute_code("```python\nx = 1\n```")       # nothing printed: as before
    assert "printed" not in err and "matched NO rows" in daa.error_hint(err, a.df)
    code, out, err = a.execute_code("```python\nprint('hi')\nresult = 5\n```")
    assert err is None and "hi" not in out


def test_retry_prompts_keep_the_learned_rules():
    """learning loop: the first code prompt showed a learned rule; every retry (error ladder, helper check, reviewer)
    shows the SAME rule again, not matched again; with no lessons the retry prompt is unchanged"""
    import data_analyst_agent as daa
    from dev_lessons import LessonBook
    rule = {"id": "r1", "rule": True, "reason": "use `price_usd`, not the look-alike `price`"}

    class Book:
        calls = 0

        def matching(self, question, columns, step):
            Book.calls += 1
            return [rule]
        prompt_text = staticmethod(LessonBook.prompt_text)
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = pd.DataFrame({"price": [1, 2], "price_usd": [3, 4]})
    a.df_info, a.notes = a.describe_df(), []
    plain, _ = a.fix_prompt("q", "x = 1", "KeyError: 'prices'", [])
    assert "Lessons from earlier runs" not in plain                 # no lessons: as before
    a.lessons = Book()
    a.start_question()
    first = a.lesson_text("Average price?", "code")
    assert "price_usd" in first and Book.calls == 1
    for tries in ([], [{"rung": 1, "error": "KeyError: 'prices'"}], [{"rung": 2, "error": "KeyError: 'prices'"}] * 2):
        system, rung = a.fix_prompt("Average price?", "x = 1", "KeyError: 'prices'", tries)
        assert "these STILL APPLY" in system and "price_usd" in system, rung
    seen = []
    a.generate = lambda system, user, temperature=0.3: seen.append(system) or "```python\nresult = 1\n```"
    a.execute_code = lambda c: ("result = 1", "1", None)
    a.run_hints = lambda q, c, o: (["`n` is 0 in every row: x"], [])
    a.value_hints = []
    a.helper_check("Average price?", "x = 1", "1", 0)
    assert seen and all("these STILL APPLY" in x and "price_usd" in x for x in seen)
    assert Book.calls == 1                                          # reused, never matched again
    a.start_question()
    assert a.retry_lessons() == ""                                  # a new question starts empty
    # the cleaning code: its own lessons, reused by every cleaning retry
    a.start_question()
    a.lesson_text(daa.CLEAN_QUESTION, "code")
    calls = Book.calls
    for tries in ([], [{"rung": 2, "error": "KeyError: 'x'"}] * 2):
        system, rung = a.clean_fix_prompt(a.df, "x = 1", "KeyError: 'x'", tries)
        assert "these STILL APPLY" in system and "price_usd" in system, rung
    assert Book.calls == calls and a.code_lessons == []             # not matched again; question lessons untouched


def test_a_retry_that_returns_the_same_code_goes_to_the_next_model():
    """cp05 / hm04: the retry returned the code it was meant to fix. Compared directly (no model call): the next
    model tries at once, the repeat is counted, and unchanged code is never reviewed again as an 'improvement'"""
    import data_analyst_agent as daa
    old = 'd = df.copy()\nresult = d["x"].sum()  # total\n'
    assert daa.same_code(old, '# a comment\nd = df.copy()\n\nresult = d["x"].sum()\n')
    assert not daa.same_code(old, 'd = df.copy()\nresult = d["x"].mean()\n') and not daa.same_code(None, old)
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = pd.DataFrame({"x": [1, 2, 3]})
    a.df_info, a.notes, a.value_hints = a.describe_df(), [], []
    a.chains["code"] = ["groq:m1", "groq:m2"]
    a.start_question()
    a.repeat_problem, a.retry_stats = [], {"retries": 0, "repeats": []}
    used = []

    def gen(system, user, temperature=0.3):
        first = a.chain_of("code")[0]
        used.append(first)
        a.last_link = {"code": first}
        return f"```python\n{old}```" if first == "groq:m1" else '```python\nresult = d["x"].mean()\n```'
    a.generate = gen
    a.execute_code = lambda resp: (daa.extract_code(resp), "2", None)
    a.run_hints = lambda q, c, o: (["`x` is 0 in every row: x"], []) if c == old else ([], [])
    code, out, att = a.helper_check("q", old, "6", 0)
    assert used == ["groq:m1", "groq:m2"] and "mean" in code and att == 1, (used, code)
    assert a.retry_stats == {"retries": 1, "repeats": ["check"]}

    # the reviewer path: both models return the same code -> no second review, the first answer and verdict stay
    a.start_question()
    a.retry_stats, used[:] = {"retries": 0, "repeats": []}, []
    a.generate = lambda system, user, temperature=0.3: (used.append(1), f"```python\n{old}```")[1]
    reviews = []
    a.self_check = True
    a.run_self_check = lambda q, c, o: reviews.append(c) or {"confidence": "low", "issues": ["off_question"],
                                                            "reason": "wrong column", "fix_hint": "use y"}
    code, out, att, v = a.confidence_check("q", old, "6", 0)
    assert code == old and v["confidence"] == "low" and len(reviews) == 1, (len(reviews), v)
    assert a.retry_stats["repeats"][:2] == ["reviewer", "reviewer (next model)"]


def test_scorecard_counts_retries_that_repeated_the_mistake():
    import eval as ev
    rows = [{"id": "cp05", "retries": {"retries": 2, "repeats": ["reviewer"]}}, {"id": "cp01", "retries": {"retries": 1}},
            {"id": "cp02"}]
    line = ev.retry_summary(rows)[0]
    assert line == "Retries that repeated the mistake (same code): 1 of 3 retries (cp05 reviewer)", line
    assert ev.retry_summary([{"id": "a"}]) == []


def test_items_not_rows_when_a_row_holds_several():
    """cp05 / cp06: 'share of Chicken Bowls' counts bowls (sum of quantity), not rows; a note at load and one hint
    after a run that ignored the quantity. No note without rows of 2+, and no hint for orders or revenue"""
    import data_analyst_agent as daa
    from answer_checks import quantity_info, units_hints
    d = pd.DataFrame({"order_id": [1, 1, 2, 3, 4, 5] * 10, "quantity": [1, 2, 1, 1, 3, 1] * 10,
                      "item_name": ["Chicken Bowl", "Chips", "Chicken Bowl", "Chips", "Chicken Bowl", "Soda"] * 10})
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = d
    notes = "\n".join(a.find_data_issues())
    assert "'quantity' is the number of items on a row: 20 rows hold 2 or more (90 items on 60 rows)" in notes, notes
    q = "What share of Chicken Bowls come with guacamole?"
    rows_code = 'b = d[d["item_name"] == "Chicken Bowl"]\nresult = {"n": len(b)}'
    assert units_hints(q, rows_code, a.qty_info) and "d['quantity'].sum()" in units_hints(q, rows_code, a.qty_info)[0]
    assert units_hints(q, rows_code.replace("len(b)", 'b["quantity"].sum()'), a.qty_info) == []
    for other in ("How many orders include a Chicken Bowl?", "Total revenue of Chicken Bowls?", "Top 5 items?"):
        assert units_hints(other, rows_code, a.qty_info) == [], other
    assert quantity_info(d.assign(quantity=1)) == {} and quantity_info(d.assign(quantity=d["quantity"] + 0.5)) == {}
    a.run_hints = None                                            # advice only: never a second retry or a gate
    assert daa._same_problems(units_hints(q, rows_code, a.qty_info), units_hints(q, rows_code, a.qty_info)) == []


def _shop(n: int = 60) -> pd.DataFrame:
    """made-up shop lines: European prices with a decimal comma"""
    return pd.DataFrame({"ticket": [1000 + i // 2 for i in range(n)], "Quantity": [1, 2, 1, 3] * (n // 4),
                         "unit_price": [f"{p},{c:02d} €" for p, c in zip([0, 1, 2, 12] * (n // 4), [90, 20, 5, 50] * (n // 4))]})


def test_decimal_comma_is_read_per_column():
    """bakery-like prices '0,90 €': read from the whole column; '1,200' alone stays twelve hundred"""
    import data_analyst_agent as daa
    import helpers
    assert helpers.to_number(pd.Series(["0,90 €", "€1,20", "1.234,50 €", "12,5%"])).tolist() == [0.9, 1.2, 1234.5, 12.5]
    assert helpers.to_number(pd.Series(["1,200", "10,000", "5"])).tolist() == [1200, 10000, 5]
    assert helpers.to_number(pd.Series(["1,234.50", "2,000"])).tolist() == [1234.5, 2000]
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = _shop()
    notes = "\n".join(a.find_data_issues())
    assert "'unit_price' holds numbers stored as text (0 values cannot be converted), written with a DECIMAL COMMA" in notes
    assert "never replace the comma by hand" in notes


def test_a_count_used_as_a_column_is_sent_back():
    """bakery-like bk09: parse_check(...)['converted'] (a count) became the price of every row"""
    import data_analyst_agent as daa
    from answer_checks import helper_hints, zero_match_hints
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = _shop()
    code = ('d = df.copy()\npc = parse_check(d["unit_price"], to_number(d["unit_price"]))\n'
            'd["unit_price_num"] = pc["converted"]\nresult = {"revenue": float((d["Quantity"] * d["unit_price_num"]).sum())}')
    assert any("returns COUNTS" in h for h in helper_hints(code, a.df))
    c, out, err = a.execute_code("```python\n" + code + "\n```")
    assert err is None
    hints = zero_match_hints(a.last_warnings)
    assert any(h.startswith("`unit_price_num` (made from `unit_price`) is 60 on every row") for h in hints), a.last_warnings
    good = 'd = df.copy()\nd["unit_price_num"] = to_number(d["unit_price"])\nresult = {"n": 1}'
    a.execute_code("```python\n" + good + "\n```")
    assert not any("ConstantColumn" in w for w in a.last_warnings)
    assert not any("returns COUNTS" in h for h in helper_hints(good, a.df))


def test_a_change_in_percent_may_be_negative():
    from answer_checks import check_impossible_percent as check
    assert check({"result": "{'growth_%': -12.5, 'change_pct': 150}"}) == []
    assert check({"result": "{'share_%': -3}"}) and check({"result": "{'churn_rate': 120}"})


def _deals(n=120, arabic=True):
    """made-up property deals: the price is the WHOLE deal's price, the count is properties in the deal"""
    rng = np.random.default_rng(7)
    d = pd.DataFrame({"deal": [f"D{i}" for i in range(n)], "city": rng.choice(["North", "South", "East"], n),
                      "price": rng.integers(100_000, 900_000, n), "count": rng.choice([1, 1, 2, 4], n)})
    names = {"deal": "رقم الصفقة", "city": "المدينة", "price": "السعر", "count": "عدد العقارات"} if arabic else \
        {"deal": "deal_id", "city": "city", "price": "price", "count": "number_of_properties"}
    return d.rename(columns=names)


def test_column_words_read_arabic_and_english_names():
    """one shared word list: the same role in Arabic and English, and the words that rule a role out"""
    from column_words import says
    for col in ["quantity", "Qty", "الكمية", "كمية", "عدد القطع"]:
        assert says("qty", col), col
    for col in ["number_of_rooms", "visitsNumber", "عدد العقارات", "عدد الغرف"]:
        assert says("count", col) and not says("qty", col) and not says("id", col), col
    for col in ["unit_price", "UnitPrice", "price_per_unit", "سعر الوحدة", "سعر المتر"]:
        assert says("unit", col) and says("price", col), col
    for col in ["السعر", "المبلغ", "القيمة", "MonthlyCharges"]:
        assert says("price", col) and not says("unit", col), col
    for col in ["order_id", "customerID", "رقم الطلب", "رقم العميل", "كود المنتج"]:
        assert says("id", col), col
    for col in ["المنتج", "اسم المنتج", "الصنف", "item_name", "Description"]:
        assert says("item", col), col
    assert not says("price", "total_qty") and not says("price", "عدد العقارات") and not says("money", "نسبة الخصم")
    assert not says("id", "PhoneService") and not says("qty", "سعر الكمية")


def test_a_deal_price_is_never_multiplied_by_a_count():
    """Saudi sa01, Arabic and English: price x count of properties counted each deal several times. Nothing shows the
    price is per one, so the note says sum it, a multiplying code is sent back, and a summing code passes"""
    from answer_checks import price_kind, price_note, price_hints, price_total_used
    for arabic in (True, False):
        d = _deals(arabic=arabic)
        P, Q = d.columns[2], d.columns[3]
        info = price_kind(d)
        assert info and info["kind"] == "unclear" and info["price"] == P and info["qty"] == Q, info
        assert "Never multiply" in price_note(info) and "sum" in price_note(info)
        bad = f'd = df.copy()\nd["t"] = d["{P}"] * d["{Q}"]\nresult = {{"total": d["t"].sum()}}'
        assert price_hints(bad, info) and price_total_used(bad, info)
        good = f'result = {{"total": df["{P}"].sum()}}'
        assert price_hints(good, info) == [] and price_total_used(good, info)
        assert not price_total_used(f'result = df.groupby("{d.columns[1]}")["{P}"].mean()', info)  # same both ways


def test_a_real_shop_still_multiplies_in_both_languages():
    """the other side: a price per item (proved by the data, or said by the name) is still multiplied"""
    from answer_checks import price_kind, price_hints, quantity_info
    rng = np.random.default_rng(3)
    n = 200
    shop = pd.DataFrame({"item": rng.choice(list("ABCDE"), n), "quantity": rng.choice([1, 1, 2, 3], n)})
    shop["price"] = shop["item"].map(dict(zip("ABCDE", [2, 3, 5, 7, 11])))
    ar = shop.rename(columns={"item": "المنتج", "quantity": "الكمية", "price": "السعر"})
    for d in (shop, ar):
        info = price_kind(d)
        assert info["kind"] == "unit", info
        assert price_hints(f'result = df["{d.columns[2]}"].sum()', info)  # one-item prices summed alone
        assert quantity_info(d)["col"] == d.columns[1]
    lines = ar.copy()
    lines["السعر"] = lines["السعر"] * lines["الكمية"]
    assert price_kind(lines)["kind"] == "line_total"
    named = shop.drop(columns="item").rename(columns={"price": "unit_price"})
    assert price_kind(named)["kind"] == "unit" and price_kind(named.rename(columns={"unit_price": "سعر الوحدة",
                                                                                     "quantity": "الكمية"}))["kind"] == "unit"


def test_a_multiplication_is_said_in_the_explanation():
    """a total made by multiplying two columns must be said, in English or Arabic; x 100 for a percent is not one"""
    from answer_checks import check_multiplication_said, multiplied_columns, multiply_lines
    cols = ["السعر", "الكمية", "المدينة"]
    code = 'd["t"] = d["السعر"] * d["الكمية"]\nresult = {"total": d["t"].sum()}'
    assert multiplied_columns(code, cols) == [("السعر", "الكمية")] and multiply_lines(code, cols)
    assert check_multiplication_said({"code": code, "explanation": "**Answer:** the total is 5,000."}, cols)
    assert not check_multiplication_said({"code": code, "explanation": "**الإجابة:** الإجمالي هو السعر مضروبًا في الكمية."}, cols)
    assert not check_multiplication_said({"code": code, "explanation": "**Answer:** price x quantity, summed: 5,000."}, cols)
    assert multiplied_columns('d["p"] = d["السعر"] * 100\nresult = d["p"].mean()', cols) == []
    assert multiplied_columns('result = d["السعر"].sum()', cols) == []


def test_an_unclear_price_total_lowers_confidence_and_is_said():
    """the agent side of sa01: a summed price the data cannot prove lowers high to medium and names the reading"""
    import data_analyst_agent as daa
    from answer_checks import price_kind
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.df = _deals(arabic=True)
    a.price_info = price_kind(a.df)
    a.self_check = True
    a.run_self_check = lambda q, c, o: {"confidence": "high", "issues": [], "reason": "ok", "fix_hint": ""}
    code = 'result = {"total": df["السعر"].sum()}'
    _, _, _, v = a.confidence_check("ما إجمالي قيمة الصفقات؟", code, "{'total': 1}", 0)
    assert v["confidence"] == "medium" and "price_reading" in v["issues"], v
    _, _, _, v = a.confidence_check("متوسط السعر لكل مدينة", 'result = df.groupby("المدينة")["السعر"].mean()', "x", 0)
    assert v["confidence"] == "high" and "price_reading" not in v.get("issues", []), v
    seen = []
    a.last_struct = {"total": 1}
    a.generate = lambda system, user, temperature=0.3: seen.append(system) or "**Answer:** the total is 1."
    a.explain_with_check("Total deal value?", code, "{'total': 1}", {"confidence": "medium", "issues": ["price_reading"]})
    assert "amount of the whole row" in seen[0] and "per one item or for the whole row" in seen[0]


def test_a_statistic_is_called_by_its_own_name():
    """sa01 re-run: 'median': 453750 was written as "متوسط القيمة 453,750". Each named statistic is compared with its
    label in the result, in Arabic and English; the same value under two labels passes with either name"""
    from answer_checks import check_stat_names, fix_stat_names
    r = {"total": 7062.0, "check": {"rows": 591, "min": 50.0, "median": 4537.5, "mean": 11950.25, "max": 67744.0}}
    ar = {"struct": r, "explanation": "**الإجابة:** 7,062\n\nأقل قيمة 50، ومتوسط القيمة 4,537.5، وأعلى قيمة 67,744."}
    assert check_stat_names(ar) and "median" in check_stat_names(ar)[0]
    fixed = fix_stat_names(ar)
    assert "ووسيط القيمة 4,537.5" in fixed and not check_stat_names({**ar, "explanation": fixed}), fixed
    en = {"struct": r, "explanation": "The average is 4,538 and the median 11,950.25; the highest is 67,744."}
    assert len(check_stat_names(en)) == 2
    assert "The median is 4,538 and the average 11,950.25" in fix_stat_names(en)
    assert check_stat_names({"struct": r, "explanation": "المتوسط 11,950.25 والوسيط 4,537.5، والإجمالي 7,062 من 591 صف."}) == []
    assert check_stat_names({"struct": r, "explanation": "a total of 591 rows; the middle value (median) is 4,537.5"}) == []
    assert check_stat_names({"struct": {"mean": 8.0, "median": 8.0}, "explanation": "The average is 8."}) == []
    assert check_stat_names({"struct": {"median": 8.0}, "explanation": "`avg_score` is 8 for most."}) == []  # column name
    assert check_stat_names({"struct": {"median": 8.0}, "explanation": "الشريحة المتوسطة 8 تقريبًا."}) == []  # adjective
    assert check_stat_names({"struct": {"median": 8.0, "city": {"Cairo": 8}}, "explanation": "The average is 8."}) == []
    assert check_stat_names({"struct": {"median": 1_200_000.0}, "explanation": "The average is 1.2 million."}) == []
    grp = {"struct": {"North": {"median": 5, "mean": 7}, "South": {"median": 4, "mean": 6.2}},
           "explanation": "North: median 5, average 7. South averages 4."}
    assert len(check_stat_names(grp)) == 1
    assert check_stat_names({"struct": r, "explanation": "متوسط ٤٬٥٣٧٫٥"})  # Arabic digits
    table = {"t": {"_table": ["city", "n", "median_pay", "mean"], "rows": [["North", 10, 8000.0, 7000.0]]}}
    assert check_stat_names({"struct": table, "explanation": "North: an average of 8,000 over 10 rows."})
    assert check_stat_names({"struct": table, "explanation": "North: a median of 8,000 over 10 rows."}) == []


def _orders_with_lookup(arabic=False):
    """made-up orders joined to a customer list where 2 customers are missing: their city is empty after the join"""
    import multi_table as mt
    rng = np.random.default_rng(11)
    cust = pd.DataFrame({"cid": [f"C{i:03d}" for i in range(1, 21)],
                         "city": ["North"] * 10 + ["South"] * 5 + ["East"] * 5})
    orders = pd.DataFrame({"oid": range(1, 61), "cid": [f"C{i:03d}" for i in rng.integers(1, 21, 58)] + ["C099", "C099"],
                           "amount": list(rng.integers(100, 400, 58)) + [300, 340]})
    if arabic:
        cust.columns, orders.columns = ["رقم العميل", "المدينة"], ["رقم الطلب", "رقم العميل", "المبلغ"]
    plan = mt.combine({"orders": orders, "customers": cust})
    return plan


def test_rows_in_no_group_are_said_with_their_value():
    """test B: a groupby drops rows with no group silently (a customer missing from the lookup). The explanation gets
    the rows used, left out, why and their value, and 'all rows' is sent back; Arabic and English"""
    from answer_checks import group_leftout, leftout_lines, check_leftout_said
    for arabic in (False, True):
        plan = _orders_with_lookup(arabic)
        df, (oid, cid, amt) = plan["df"], plan["df"].columns[:3]
        city = [c for c in df.columns if c not in (oid, cid, amt)][0]
        for code in (f'd = df.copy()\nd = d[d["{city}"].notna()]\nt = d.groupby("{city}")["{amt}"].sum()\nresult = t.to_dict()',
                     f't = df.groupby("{city}").agg(total=("{amt}", "sum"))\nresult = t["total"].to_dict()',
                     f't = count_by(df, "{city}")\nresult = t'):
            info = group_leftout(code, df, plan["joins"], plan["tables"])
            assert info["left_out"] == 2 and info["rows"] == 60 and not info["filtered"], (code, info)
            line = leftout_lines(info)[0]
            assert "58 of 60" in line and "is not in 'customers'" in line, line
            if "count_by" not in code:
                assert "640" in line, line
        bad = {"explanation": "North leads. All 60 rows were considered." if not arabic else "الشمال في المقدمة. تم استخدام جميع الصفوف."}
        probs = check_leftout_said(bad, info)
        assert any(p.startswith("all_rows_but_left_out") for p in probs) and any(p.startswith("left_out_unsaid") for p in probs)
        good = {"explanation": "North leads; this uses 58 of the 60 orders (2 have no city)." if not arabic else
                "الشمال في المقدمة، من ٥٨ من ٦٠ طلبًا (طلبان بلا مدينة)."}
        assert check_leftout_said(good, info) == []
    full = pd.DataFrame({"city": ["A", "B"] * 5, "amount": range(10)})
    assert group_leftout('result = df.groupby("city")["amount"].sum()', full) == {}
    half = full.assign(amount=["1", "x"] * 5)  # an amount that cannot be read is left out of a sum too
    assert group_leftout('result = df.groupby("city")["amount"].sum()', half)["no_value"] == 5
    asked = full.assign(city=["A", None] * 5)  # a filter the question asked for: the count is said for the whole data
    info = group_leftout('d = df[df["amount"] > 2]\nresult = d.groupby("city")["amount"].mean()', asked)
    assert info["filtered"] and leftout_lines(info)[0].startswith("In the whole data")
    assert check_leftout_said({"explanation": "All orders above 2 were used: 7 of 10"}, info) == []


def test_a_highest_answer_names_the_runner_up():
    """'which is highest' also names the runner-up and the gap; a tie is a tie; one group says so; nothing is said
    when our grouping does not give the result's winner (the code did something else)"""
    from answer_checks import runner_up_lines
    plan = _orders_with_lookup()
    df = plan["df"]
    code = 't = df.groupby("city")["amount"].sum().sort_values(ascending=False)\nresult = {"top": t.index[0], "total": float(t.iloc[0])}'
    g = df.groupby("city")["amount"].sum().sort_values(ascending=False)
    line = runner_up_lines("Which city has the highest total amount?", code, df, {"top": g.index[0], "total": float(g.iloc[0])})
    assert line and f"Runner-up: {g.index[1]}" in line[0] and "rows, against" in line[0], line
    ar = runner_up_lines("ما المدينة الأقل في المبيعات؟", code, df, {"top": g.index[-1], "total": float(g.iloc[-1])})
    assert ar and f"Runner-up: {g.index[-2]}" in ar[0], ar
    assert runner_up_lines("Which city has the highest total amount?", code, df, {"total": 1.0}) == []
    assert runner_up_lines("Total amount per city?", code, df, {"total": float(g.iloc[0])}) == []
    tie = pd.DataFrame({"city": ["A", "B", "C"], "amount": [5, 5, 1]})
    assert "tie" in runner_up_lines("highest city", 'result = df.groupby("city")["amount"].sum().max()', tie, 5)[0]
    one = pd.DataFrame({"city": ["A", "A"], "amount": [5, 5]})
    assert "Only one" in runner_up_lines("highest city", 'result = df.groupby("city")["amount"].sum().max()', one, 10)[0]


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("  ok   " + name)
        except Exception as e:
            failed += 1
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} of {len(tests)} data check tests passed")
    raise SystemExit(1 if failed else 0)
