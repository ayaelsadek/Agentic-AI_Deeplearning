# Tests for the error ladder in the fix step (data_analyst_agent.fix_prompt) and its two habits:
# a repeated error climbs the ladder, and every error is logged for eval.py --failures.
# A fake model and the real sandbox; no Groq calls.
#   python test_error_ladder.py        (or: pytest test_error_ladder.py; also runs in python eval.py --selftest)
import json
import os
import tempfile

import pandas as pd

import data_analyst_agent as daa
from data_analyst_agent import _empty, error_hint, error_signature, failure_message

DF = pd.DataFrame({"Contract": ["Month-to-month", "Two year", "Month-to-month", "One year"] * 5,
                   "TotalCharges": ["29.85", "1889.5", " ", "108.15"] * 5, "Churn": ["Yes", "No", "No", "Yes"] * 5})
KEYERR = "```python\nd = df.copy()\nresult = d['Contrat'].value_counts().to_dict()\n```"
# the same error from DIFFERENT code (an identical retry goes to the next model at once: agent.retry_response)
KEYERRS = [KEYERR] + [f"```python\nd{i} = df.copy()\nresult = d{i}['Contrat'].value_counts().to_dict()\n```" for i in range(2, 5)]
TYPEERR = "```python\nd = df.copy()\nresult = {'mean': d['TotalCharges'].mean()}\n```"
EMPTY = "```python\nd = df.copy()\nx = d[d['Contract'] == 'Monthly']\nresult = x['Churn'].value_counts().to_dict()\n```"
EMPTY2 = "```python\nd = df.copy()\ny = d[d['Contract'] == 'Monthly']\nresult = y['Churn'].value_counts().to_dict()\n```"
GOOD = "```python\nd = df.copy()\nresult = count_by(d, 'Contract')\n```"


def _agent(replies):
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.self_check = False
    tmp = tempfile.mkdtemp()
    a.chart_dir, a.failure_log = os.path.join(tmp, "charts"), os.path.join(tmp, "failure_log.jsonl")
    a.df = DF.copy()
    a.df_info, a.notes = a.describe_df(), []
    it = iter(replies)
    a.prompts = []
    a.generate = lambda system, user, temperature=0.3: (a.prompts.append(system), next(it))[1]
    return a


def _log(a):
    with open(a.failure_log, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def test_error_signature_ignores_line_numbers():
    e1 = 'Traceback...\n  File <your code>, line 3\nKeyError: \'Contrat\''
    e2 = 'WARNING: FutureWarning: x\nTraceback...\n  File <your code>, line 9\nKeyError: \'Contrat\''
    assert error_signature(e1) == error_signature(e2) == ("KeyError", "'Contrat'")
    assert error_signature("pandas.errors.ParserError: bad") [0] == "ParserError"


def test_error_hints_by_type():
    k = error_hint("KeyError: 'Contrat'", DF)
    assert "'Contract'" in k and "You probably meant ['Contract']" in k
    t = error_hint("TypeError: unsupported operand type(s) for +: 'int' and 'str'", DF)
    assert "to_number" in t and "TotalCharges" in t
    e = error_hint("EmptyResult: the code ran but `result` is empty", DF)
    assert "First rows" in e and "Month-to-month" in e and "Types:" in e
    assert _empty("{}") and _empty("Empty DataFrame\nColumns: []") and not _empty("{'a': 1}")


def test_ladder_climbs_on_the_same_error_and_stops_honestly():
    """KeyError three times: rung 1 (error + traceback), rung 2 (+ the real column names), rung 3
    (rewrite from scratch), then an honest failure with a narrower question and no invented number"""
    a = _agent(KEYERRS)
    r = a.ask("How many customers per Contrat?")
    assert r["status"] == "FAILED" and r["attempts"] == 4
    p1, p2, p3 = a.prompts[1:4]
    assert "Your previous code failed" in p1 and "SAME ERROR AGAIN" not in p1
    assert "SAME ERROR AGAIN" in p2 and "You probably meant ['Contract']" in p2
    assert "Earlier attempts failed (do NOT patch that code)" in p3 and "KeyError" in p3
    assert "could not answer" in r["explanation"] and "narrower question" in r["explanation"]
    assert "column name in the question did not match" in r["explanation"]
    rec = _log(a)[-1]
    assert rec["status"] == "FAILED" and [t["rung"] for t in rec["tries"]] == [1, 2, 3]
    assert rec["tries"][0]["error_type"] == "KeyError" and rec["fix"] is None


def test_new_error_is_progress_and_stays_on_the_rung():
    """KeyError, then a different error (TypeError): the fix made progress, so no hint yet; the last
    allowed try is still a rewrite"""
    a = _agent([KEYERR, TYPEERR, KEYERR, GOOD, "Month-to-month has 10 of 20 customers."])
    r = a.ask("How many customers per contract?")
    assert r["status"] == "OK"
    assert "SAME ERROR AGAIN" not in a.prompts[2]       # second fix: a new error -> rung 1 again
    assert "Earlier attempts failed" in a.prompts[3]     # third (last) fix: rewrite
    rec = _log(a)[-1]
    assert rec["status"] == "FIXED" and [t["rung"] for t in rec["tries"]] == [1, 1, 3]
    assert "count_by" in rec["fix"]


def test_empty_result_is_an_error_with_the_data_shown():
    a = _agent([EMPTY, EMPTY2, GOOD, "Month-to-month has 10 of 20 customers."])
    r = a.ask("Churn for monthly contracts?")
    assert r["status"] == "OK"
    assert "EmptyResult" in a.prompts[1]
    assert "SAME ERROR AGAIN" in a.prompts[2] and "First rows" in a.prompts[2]


def test_identical_retry_goes_to_the_next_model():
    """the fix returned the failed code unchanged: compared before it runs, the next model is asked at once with
    "you returned the SAME code", and the repeat is counted for the scorecard"""
    a = _agent([KEYERR, KEYERR, GOOD, "Month-to-month has 10 of 20 customers."])
    r = a.ask("How many customers per contract?")
    assert r["status"] == "OK" and "Your last answer returned the SAME code" in a.prompts[2]
    assert r["retries"] == {"retries": 1, "repeats": ["error"]}


def test_no_error_no_log():
    a = _agent([GOOD, "Month-to-month has 10 of 20 customers."])
    assert a.ask("Customers per contract?")["status"] == "OK"
    assert not os.path.exists(a.failure_log)


def test_graph_uses_the_same_ladder():
    try:
        from agent_graph import ask_graph, build_graph
    except ImportError as e:
        raise ImportError(f"langgraph missing: {e}")
    a = _agent(KEYERRS)
    r = ask_graph(a, build_graph(a), "How many customers per Contrat?")
    assert r["status"] == "FAILED" and r["path"].count("fix_code") == 3
    assert "SAME ERROR AGAIN" in a.prompts[2] and "Earlier attempts failed" in a.prompts[3]
    assert "could not answer" in r["explanation"]
    assert [t["rung"] for t in _log(a)[-1]["tries"]] == [1, 2, 3]


def test_failure_message_arabic():
    m = failure_message("KeyError: 'x'", 4, DF, "Arabic")
    assert "لم أستطع" in m and "Contract" in m


def test_failures_become_golden_drafts():
    import importlib.util
    from eval import failures_to_golden
    a = _agent(KEYERRS)
    a.ask("How many customers per Contrat?")
    b = _agent([KEYERR, GOOD, "ok"])
    b.failure_log = a.failure_log
    b.ask("Customers per contract?")
    out = os.path.join(os.path.dirname(a.failure_log), "golden_drafts.py")
    assert failures_to_golden(a.failure_log, out) == 2
    spec = importlib.util.spec_from_file_location("drafts", out)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    by_q = {d["q"]: d for d in m.FAILURE_DRAFTS}
    assert "TODO" in by_q["How many customers per Contrat?"]["ref"]
    assert "ref CANDIDATE" in by_q["Customers per contract?"]["ref"] and "count_by" in by_q["Customers per contract?"]["ref"]
    assert "KeyError" in by_q["How many customers per Contrat?"]["note"]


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
    print(f"{len(tests) - failed} of {len(tests)} error ladder tests passed")
    raise SystemExit(1 if failed else 0)
