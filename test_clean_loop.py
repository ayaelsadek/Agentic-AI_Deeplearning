# Tests for clean_loop.py and the SCORE_LOG.md lines of eval_cleaning.py: fake model, no API calls.
#   python test_clean_loop.py
import os
import sys
import tempfile

import clean_loop
import eval_cleaning as ec
import score_log

KEEP_RULE = "Keep rows that repeat exactly"
ALWAYS_DROP = ("```python\nclean = df.copy()\nclean.columns = [str(c).strip() for c in clean.columns]\nlog = []\n"
               "for c in clean.columns:\n    if clean[c].dtype == object or str(clean[c].dtype).startswith('str'):\n"
               "        clean[c] = merge_case_variants(clean[c])\n"
               "clean = clean.drop_duplicates().reset_index(drop=True)\n```")
ID_ONLY = ALWAYS_DROP.replace(
    "clean = clean.drop_duplicates().reset_index(drop=True)",
    "ids = [c for c in clean.columns if str(c).lower().endswith('id') and clean.drop_duplicates()[c].is_unique]\n"
    "if ids:\n    clean = clean.drop_duplicates().reset_index(drop=True)")


def _tmp():
    d = tempfile.mkdtemp()
    return {"book": clean_loop.CleanRuleBook(os.path.join(d, "rules.json")), "out": os.path.join(d, "out"),
            "proposals": os.path.join(d, "proposals"), "log": os.path.join(d, "SCORE_LOG.md")}


def _fake_factory(book, prompts):
    """the real agent and sandbox with a fake model: it drops every repeated row unless the learned rule is shown"""
    import data_analyst_agent as daa

    def factory(force=()):
        a = daa.DataAnalystAgent(api_key="test-no-calls")
        a.failure_log = None  # tests write no log file

        def gen(system, user, temperature=0.3):
            prompts.append(system)
            a.llm_calls = getattr(a, "llm_calls", 0) + 1
            return ID_ONLY if KEEP_RULE in system else ALWAYS_DROP
        a.generate = gen
        return clean_loop.model_cleaner(book, agent=a, force=force)
    return factory


def test_model_loop_learns_verifies_and_promotes():
    t = _tmp()
    old, score_log.LOG_FILE = score_log.LOG_FILE, t["log"]
    try:
        prompts = []
        ids = ["chipotle_repeats", "id_duplicates", "keep_text"]
        if not ec.find_file("chipotle_orders.csv"):
            ids = ["id_duplicates", "keep_text"]
        loop = clean_loop.CleanLoop("model", t["book"], cleaner_factory=_fake_factory(t["book"], prompts), ids=ids,
                                    out_dir=t["out"], proposals_dir=t["proposals"], log=lambda *_: None)
        report = loop.cycle()
        rule = t["book"].rules.get("clean:dropped_good_rows")
        if "chipotle_repeats" in ids:
            assert rule and rule["status"] == "active", t["book"].rules
            assert any(KEEP_RULE in p for p in prompts), "the rule reached the cleaning prompt while verifying"
            v = loop.report["verify"][0]
            assert v["failed"] == [{"case": "chipotle_repeats", "passed": True, "classes": {}}]
            assert {x["case"] for x in v["regression"]} == {"id_duplicates", "keep_text"}
            # helped on later runs -> a proposal for a person
            for _ in range(2):
                again = clean_loop.CleanLoop("model", t["book"], cleaner_factory=_fake_factory(t["book"], prompts),
                                             ids=ids, out_dir=t["out"], proposals_dir=t["proposals"], log=lambda *_: None)
                again.cycle()
            assert rule["helped"] >= 3 and rule["promoted"] and os.path.exists(rule["promoted"])
            assert "CLEAN_PROMPT rule 2" in open(rule["promoted"], encoding="utf-8").read()
        assert os.path.exists(report)
    finally:
        score_log.LOG_FILE = old


def test_a_rule_that_breaks_a_passing_case_is_rejected():
    t = _tmp()
    import data_analyst_agent as daa

    def factory(force=()):  # with the rule shown, the fake model lowercases everything: it breaks keep_text
        a = daa.DataAnalystAgent(api_key="test-no-calls")
        a.failure_log = None  # tests write no log file
        a.generate = lambda system, user, temperature=0.3: (
            ID_ONLY.replace("clean[c] = merge_case_variants(clean[c])", "clean[c] = clean[c].str.lower()")
            if KEEP_RULE in system else ALWAYS_DROP)
        return clean_loop.model_cleaner(t["book"], agent=a, force=force)
    loop = clean_loop.CleanLoop("model", t["book"], cleaner_factory=factory, ids=["id_duplicates", "keep_text"],
                                out_dir=t["out"], proposals_dir=t["proposals"], log=lambda *_: None)
    t["book"].candidate("dropped_good_rows", {"case": "keep_text", "cls": "dropped_good_rows", "examples": []})
    loop.run()
    assert not loop.verify(t["book"].rules["clean:dropped_good_rows"])
    assert t["book"].rules["clean:dropped_good_rows"]["status"] == "rejected"


def test_hybrid_loop_makes_proposals_and_no_calls():
    t = _tmp()

    def factory(force=()):  # hybrid cleaning without the duplicate suggestion: misses the id copies
        return ec.fixed_cleaner()
    loop = clean_loop.CleanLoop("hybrid", t["book"], cleaner_factory=factory, ids=["id_duplicates", "keep_text"],
                                out_dir=t["out"], proposals_dir=t["proposals"], log=lambda *_: None)
    loop.cycle()
    assert loop.calls == 0 and not t["book"].rules
    assert [os.path.basename(p) for p in loop.report["promoted"]] == ["clean_hybrid_missed_duplicates.md"]
    text = open(loop.report["promoted"][0], encoding="utf-8").read()
    assert "_unique_ids" in text and "id_duplicates" in text


def test_system_failures_never_become_rules():
    t = _tmp()

    def factory(force=()):
        return lambda path: {"status": "FAILED", "error": "no model", "clean": None, "system": True}
    loop = clean_loop.CleanLoop("model", t["book"], cleaner_factory=factory, ids=["keep_text"],
                                out_dir=t["out"], proposals_dir=t["proposals"], log=lambda *_: None)
    assert loop.run() == {} and not t["book"].rules


def test_held_out_cases_are_locked_until_logged():
    t = _tmp()
    old_log, score_log.LOG_FILE = score_log.LOG_FILE, t["log"]
    old_build = ec.build_cases
    try:
        def build(data_dir=None, ids=None):
            cases = old_build(data_dir, ["keep_text", "id_duplicates"])
            cases[0] = dict(cases[0], held_out=True, id="unseen_x")
            return cases
        ec.build_cases = build
        cases, locked = clean_loop.learnable_cases()
        assert locked == ["unseen_x"] and [c["id"] for c in cases] == ["id_duplicates"]
        # its first run is logged by eval_cleaning, once, apart from the question scores
        rows = [ec.run_case(c, ec.fixed_cleaner()) for c in build()]
        assert ec.log_held_out(rows, build(), {"cleaner": "hybrid"})
        assert not ec.log_held_out(rows, build(), {"cleaner": "hybrid"})  # not twice
        line = score_log.rows(t["log"])[0]
        assert line["kind"] == "cleaning" and line["dataset"] == "unseen_x" and line["score"].startswith("1 of 1 (cases)")
        assert "counted cleaning cases so far: 1" in line["note"]
        assert ec.log_held_out(rows, build(), {"cleaner": "hybrid"}, force=True)
        assert score_log.rows(t["log"])[1]["note"].startswith("re-run")
        cases, locked = clean_loop.learnable_cases()
        assert locked == [] and len(cases) == 2  # counted: now ordinary data
    finally:
        ec.build_cases, score_log.LOG_FILE = old_build, old_log


def test_wilson_range():
    lo, hi = score_log.wilson(6, 10)
    assert 0.31 < lo < 0.32 and 0.83 < hi < 0.84
    assert score_log.score_text(0, 0).startswith("0 of 0")


def main() -> int:
    failed = 0
    names = [k for k in globals() if k.startswith("test_")]
    for name in names:
        try:
            globals()[name]()
            print(f"  ok   {name}")
        except Exception as e:
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len(names) - failed} of {len(names)} cleaning-loop tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
