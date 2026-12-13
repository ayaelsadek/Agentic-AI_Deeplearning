# Tests for the self-check step (data_analyst_agent.confidence_check): a small model reviews question +
# code + result and only FLAGS. A fake model and the real sandbox; no Groq calls.
#   python test_self_check.py        (or: pytest test_self_check.py; also runs in python eval.py --selftest)
import json

import pandas as pd

import data_analyst_agent as daa
from data_analyst_agent import parse_verdict

DF = pd.DataFrame({"nights": ["ليلة واحدة", "ليلتين", "3 ليال", "-", "2"] * 4})
AR04_CODE = ("```python\nd = df.copy()\nn = to_number(d['nights'])\n"
             "result = {'average_nights': round(n.mean(), 2), 'denominator': len(d), "
             "'parsed_check': parse_check(d['nights'], n)}\n```")
FIXED_CODE = ("```python\nd = df.copy()\nn = to_number(d['nights'])\n"
              "result = {'average_nights': round(n.mean(), 2), 'rows_used': int(n.notna().sum()), "
              "'parsed_check': parse_check(d['nights'], n)}\n```")
HIGH = json.dumps({"answers_question": True, "denominator_ok": True, "n_present": True, "unasked_filter": False,
                   "confidence": "high", "reason": "ok", "fix_hint": ""})
MEDIUM = json.dumps({"answers_question": True, "denominator_ok": False, "n_present": True, "unasked_filter": False,
                     "confidence": "medium", "reason": "the average is over the 16 converted rows, not all 20",
                     "fix_hint": ""})
LOW = json.dumps({"answers_question": False, "denominator_ok": False, "n_present": True, "unasked_filter": False,
                  "confidence": "low", "reason": "the result gives a total, not the average asked for",
                  "fix_hint": "compute the mean of the converted column"})


def _agent(verdicts, code=AR04_CODE, fix=FIXED_CODE):
    """a fake model routed by role: reviewer verdicts come from `verdicts` in order"""
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.failure_log = None
    a.df = DF.copy()
    a.df_info, a.notes = a.describe_df(), []
    it = iter(verdicts)
    a.log = []

    def gen(system, user, temperature=0.3):
        if system.startswith("You review"):
            a.log.append(("review", a.model))
            v = next(it)
            if isinstance(v, Exception):
                raise v
            return v
        if "SelfCheck:" in system:
            a.log.append(("fix", system))
            return fix
        if system.startswith("You explain"):
            a.log.append(("explain", system))
            return "The average stay is 2 nights over the 16 rows that could be read; 4 values could not be read."
        a.log.append(("code", a.model))
        return code
    a.generate = gen
    return a


def test_parse_verdict():
    v = parse_verdict("Sure! Here it is:\n" + MEDIUM + "\nDone.")
    assert v["confidence"] == "medium" and v["denominator_ok"] is False and "16 converted" in v["reason"]
    assert parse_verdict("no json here")["confidence"] == "unknown"
    assert parse_verdict('{"confidence": "HIGH"}')["confidence"] == "high"
    # a failed checklist item cannot be "high"
    assert parse_verdict('{"confidence": "high", "denominator_ok": false}')["confidence"] == "medium"


def test_high_goes_straight_to_explain_with_the_small_model():
    a = _agent([HIGH])
    r = a.ask("حوّل عمود nights إلى رقم ثم احسب المتوسط")
    assert r["status"] == "OK" and r["confidence"]["confidence"] == "high"
    assert ("review", "openai/gpt-oss-20b") in a.log and a.model != "openai/gpt-oss-20b"  # model restored
    assert r["self_check_calls"] == 1 and "Low confidence" not in r["explanation"]
    explain = [s for k, s in a.log if k == "explain"][0]
    assert "Limits to state" not in explain


def test_medium_ar04_base_becomes_a_stated_limitation():
    """ar04: "average 2.3 from 105698 rows" although only the converted rows count"""
    a = _agent([MEDIUM])
    r = a.ask("Convert nights to a number and give the average.")
    assert r["confidence"]["confidence"] == "medium" and not any(k == "fix" for k, _ in a.log)
    explain = [s for k, s in a.log if k == "explain"][0]
    # the reviewer's own words never reach the explainer: its issue type becomes ONE fixed instruction
    assert "Limits to state" in explain and daa.ISSUES["base_differs"][0] in explain
    assert "16 converted rows" not in explain and r["confidence"]["issues"] == ["base_differs"]
    assert "Low confidence" not in r["explanation"]


def test_low_gets_one_fix_and_keeps_it_when_better():
    a = _agent([LOW, HIGH])
    r = a.ask("Average nights?")
    assert r["confidence"]["confidence"] == "high" and r["confidence"]["retried"]
    assert "rows_used" in r["result"] and r["self_check_calls"] == 2
    fix = [s for k, s in a.log if k == "fix"][0]
    assert "compute the mean of the converted column" in fix


def test_still_low_opens_with_an_honest_notice():
    a = _agent([LOW, LOW])
    r = a.ask("Average nights?")
    assert r["confidence"]["confidence"] == "low" and r["confidence"]["retried"]
    # still low AND not answering the question: the confidence gate (demo run 11, Q3), never shown as an answer
    assert r["explanation"].startswith("**Answer:** I couldn't answer this reliably") and r["reliable"] is False
    assert "a total, not the average" not in r["explanation"]
    assert "the result may not measure what was asked" in r["explanation"]
    assert a.steps[-1]["status"] == "LOW" and r["chart"] is None
    a2 = _agent([LOW, LOW])
    a2.language = "Arabic"
    assert a2.ask("متوسط الليالي؟")["explanation"].startswith("**الإجابة:** لم أستطع")
    # still low but it does answer the question: the honest notice on top, the answer stays
    low_ok = LOW.replace('"answers_question": false', '"answers_question": true')
    a3 = _agent([low_ok, low_ok])
    r3 = a3.ask("Average nights?")
    assert r3["explanation"].startswith("⚠️ Low confidence") and r3["reliable"] is True


def test_issue_types_are_fixed_and_follow_the_checklist():
    """only known issue types are kept; a failed checklist item adds its type; the explainer gets no code"""
    v = parse_verdict(json.dumps({"confidence": "medium", "issues": ["not_a_category", "the code is ugly"],
                                  "n_present": False, "reason": "the extra column was not requested"}))
    assert v["issues"] == ["not_a_category", "group_without_n"]
    a = _agent([json.dumps({"confidence": "medium", "issues": ["not_a_category"], "reason": "x"})])
    a.ask("Median stipend by city?")
    explain = [s for k, s in a.log if k == "explain"][0]
    assert daa.ISSUES["not_a_category"][0] in explain and "```python" not in explain and "to_number(" not in explain
    assert "## How the result was made" in explain and "text converted to numbers" in explain


def test_reviewer_failure_never_blocks_an_answer():
    a = _agent([daa.DailyLimitError("daily limit of the small model")])
    r = a.ask("Average nights?")
    assert r["status"] == "OK" and r["confidence"]["confidence"] == "unknown"
    assert "self-check unavailable" in r["confidence"]["reason"]


def test_off_means_no_reviewer_call():
    a = _agent([])
    a.self_check = False
    r = a.ask("Average nights?")
    assert r["status"] == "OK" and r["confidence"] is None and not any(k == "review" for k, _ in a.log)


def test_graph_runs_the_same_step():
    try:
        from agent_graph import ask_graph, build_graph
    except ImportError as e:
        raise ImportError(f"langgraph missing: {e}")
    a = _agent([LOW, HIGH])
    r = ask_graph(a, build_graph(a), "Average nights?")
    assert "self_check" in r["path"] and r["path"].index("self_check") < r["path"].index("explain")
    assert r["confidence"]["confidence"] == "high" and r["self_check_calls"] == 2


def test_eval_summary_counts_caught_and_false_flags():
    from eval import self_check_summary
    rows = [{"grade": "wrong", "confidence": {"confidence": "low"}, "self_check_calls": 2, "self_check_s": 3},
            {"grade": "wrong", "confidence": {"confidence": "high"}, "self_check_calls": 1, "self_check_s": 1},
            {"grade": "exact", "confidence": {"confidence": "medium"}, "self_check_calls": 1, "self_check_s": 1},
            {"grade": "exact", "confidence": {"confidence": "high"}, "self_check_calls": 1, "self_check_s": 1}]
    line = self_check_summary(rows, {"self_check": "openai/gpt-oss-20b"})[0]
    assert "caught 1/2 wrong answers" in line and "false flags on 1/2 right answers" in line and "5 calls" in line
    assert self_check_summary([{"grade": "exact"}], {"self_check": "off"})[0] == "Self-check: off"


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
    print(f"{len(tests) - failed} of {len(tests)} self-check tests passed")
    raise SystemExit(1 if failed else 0)
