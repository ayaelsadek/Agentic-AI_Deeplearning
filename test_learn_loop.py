# Tests for the learning loop (learn_loop.py). A fake model, small made-up tables: no network, no API quota.
#   python test_learn_loop.py        (or: pytest test_learn_loop.py)
# The fake model writes the NAIVE code unless the rule it needs is in its prompt, then it writes the right code.
# So a rule that the loop learns, verifies and shows really changes the answer, exactly as a real model would.
import os
import re
import shutil
import tempfile

import pandas as pd

import learn_loop as ll

HELP = "import pandas as pd\nimport numpy as np\n"
USD = 'b = df["budget"].astype(str).str.strip()\nusd = pd.to_numeric(b.str.replace(r"[^\\d.]", "", regex=True), errors="coerce").where(b.str.startswith("$"))\n'


def _tables(tmp):
    films = pd.DataFrame({"title": [f"Film {i}" for i in range(30)],
                          "budget": [f"${(i + 1) * 1000:,}" for i in range(20)] + [f"£{(i + 1) * 100}" for i in range(10)]})
    shop = pd.DataFrame({"item": ["Tea", "Cake", "Bread", "Milk"] * 10, "price": [2.5, 4.0, 3.0, 1.5] * 10})
    pay = pd.DataFrame({"job": [f"Job {i}" for i in range(40)],
                        "pay": [f"${20 + i}/hour" for i in range(25)] + [f"${50 + i},000/year" for i in range(15)]})
    # two look-alike columns (ch03) and a column of short codes (ch07), like the chocolate data
    country = ["Vietnam"] * 10 + ["Peru"] * 10 + ["Ghana"] * 10 + ["Ecuador"] * 10
    bars = pd.DataFrame({
        "country_of_origin": country,
        "specific_origin": ["Ben Tre", "Dak Lak"] * 5 + ["Peru"] * 10 + ["Ghana"] * 10 + ["Ecuador"] * 10,
        "ingredients": ["3- B,S*,C"] * 10 + ["3- B,S,C"] * 30,
        "rating": [3.8] * 10 + [3.6] * 10 + [3.0] * 10 + [2.8] * 10})
    paths = {}
    for name, df in (("films", films), ("shop", shop), ("pay", pay), ("bars", bars)):
        paths[name] = os.path.join(tmp, name + ".csv")
        df.to_csv(paths[name], index=False)
    return paths


def _datasets(paths):
    return {
        "films": {"file": paths["films"], "helpers": HELP, "questions": [
            {"id": "f01", "q": "What is the median budget of the films?",
             "ref": USD + 'result = {"median_usd": float(usd.median())}'}]},
        "shop": {"file": paths["shop"], "helpers": HELP, "questions": [
            {"id": "s01", "q": "How many sales are there?", "ref": 'result = {"rows": len(df)}'},
            {"id": "s02", "q": "What is the average price?", "ref": 'result = {"mean_price": round(float(df["price"].mean()), 2)}'},
            {"id": "s03", "q": "What is the highest price?", "ref": 'result = {"max_price": float(df["price"].max())}'}]},
        "pay": {"file": paths["pay"], "helpers": HELP, "questions": [
            {"id": "p01", "q": "What is the median hourly pay?",
             "ref": 'p = df["pay"].astype(str)\nh = pd.to_numeric(p.str.extract(r"\\$(\\d+)/hour")[0], errors="coerce")\n'
                    'result = {"median_hourly": float(h.median())}'},
            {"id": "p02", "q": "How many jobs are listed?", "ref": 'result = {"rows": len(df)}'}]},
        "bars": {"file": paths["bars"], "helpers": HELP, "questions": [
            {"id": "b01", "q": "Which 2 origins get the highest average rating?",
             "ref": 'g = df.groupby("country_of_origin")["rating"].mean().sort_values(ascending=False).head(2)\n'
                    'result = {k: round(float(v), 3) for k, v in g.items()}\nresult["_names"] = list(g.index)'},
            {"id": "b02", "q": "Do bars with a sugar substitute in the ingredients rate differently?",
             "ref": 'sub = df["ingredients"].str.contains("S*", regex=False)\n'
                    'result = {"substitute": float(df.loc[sub, "rating"].mean()), "sugar": float(df.loc[~sub, "rating"].mean())}'}]},
    }


NAIVE = {
    "median budget": 'v = pd.to_numeric(df["budget"].astype(str).str.replace(r"[^\\d.]", "", regex=True), errors="coerce")\n'
                     'result = {"median": float(v.median()), "n": int(v.notna().sum())}',
    "median hourly": 'v = pd.to_numeric(df["pay"].astype(str).str.replace(r"[^\\d.]", "", regex=True), errors="coerce")\n'
                     'result = {"median": float(v.median())}',
}
NAIVE.update({
    "2 origins": 'g = df.groupby("specific_origin")["rating"].agg(["mean", "count"]).sort_values("mean", ascending=False).head(2)\n'
                 'result = {k: {"mean": round(float(r["mean"]), 3), "n": int(r["count"])} for k, r in g.iterrows()}',
    "sugar substitute": 'print(df["ingredients"].value_counts())',
})
NEED = {"median budget": "mixes units", "median hourly": "mixes units", "2 origins": "Some columns look alike",
        "sugar substitute": "must always end by setting `result`"}
GOOD = {
    "median budget": USD + 'result = {"median": float(usd.median()), "n": int(usd.notna().sum())}',
    "median hourly": 'p = df["pay"].astype(str)\nh = pd.to_numeric(p.str.extract(r"\\$(\\d+)/hour")[0], errors="coerce")\n'
                     'result = {"median_hourly": float(h.median()), "n": int(h.notna().sum())}',
    "2 origins": 'g = df.groupby("country_of_origin")["rating"].agg(["mean", "count"]).sort_values("mean", ascending=False).head(2)\n'
                 'result = {k: {"mean": round(float(r["mean"]), 3), "n": int(r["count"])} for k, r in g.iterrows()}',
    "sugar substitute": 'sub = df["ingredients"].str.contains("S*", regex=False)\n'
                        'result = {"substitute": float(df.loc[sub, "rating"].mean()), '
                        '"sugar": float(df.loc[~sub, "rating"].mean()), "n_substitute": int(sub.sum())}',
}
PLAIN = {
    "how many sales": 'result = {"rows": len(df)}',
    "how many jobs": 'result = {"rows": len(df)}',
    "average price": 'result = {"mean_price": round(float(df["price"].mean()), 2), "n": len(df)}',
    "highest price": 'result = {"max_price": float(df["price"].max())}',
}


def fake_factory(mode="learns", prompts=None):
    """mode: learns (uses a rule when shown) / ignores (never does) / breaks (a shown rule breaks other answers)"""
    import data_analyst_agent as daa

    def make():
        a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
        a.self_check, a.failure_log, a.memory = False, None, None
        a._model_lists = {}               # never read the providers' model lists: no network at all
        a.model_lists = lambda: {}

        def gen(system, user, temperature=0.3):
            if system.startswith("You explain"):
                return "Here is what the numbers show."
            if user.strip() == "Review this result.":
                return '{"confidence": "high", "reason": "ok", "fix_hint": "", "issues": []}'
            if prompts is not None:
                prompts.append(system)
            q = user.lower()
            ruled = "mixes units" in system
            for key in NAIVE:
                if key in q:
                    use = NEED[key] in system and mode != "ignores"
                    return "```python\n" + (GOOD[key] if use else NAIVE[key]) + "\n```"
            for key, code in PLAIN.items():
                if key in q:
                    if ruled and mode == "breaks":
                        code = 'result = {"value": 0}'
                    return "```python\n" + code + "\n```"
            return "none"
        a.generate = gen
        return a
    return make


class MemStore:
    def __init__(self):
        self.rows = []

    def load(self):
        return [dict(r) for r in self.rows]

    def save(self, rows, all_rows):
        self.rows = [dict(r) for r in all_rows]


def _loop(tmp, mode="learns", prompts=None, rules=None, regression_sets=("shop",), sample_regression=2):
    paths = _tables(tmp)
    return ll.Loop(_datasets(paths), rules or ll.RuleBook(os.path.join(tmp, "rules.json")), MemStore(),
                   fake_factory(mode, prompts), out_dir=os.path.join(tmp, "results"),
                   proposals_dir=os.path.join(tmp, "proposals"), budget=500, regression_sets=list(regression_sets),
                   sample_regression=sample_regression, sample_heldout=1, log=lambda *a: None)


# ------------------------------------------------------------------ detectors
def test_detectors_find_each_kind_and_stay_quiet_on_clean_data():
    df = pd.DataFrame({
        "budget": ["$1,000"] * 20 + ["£500"] * 8 + ["AUD 30,000"] * 6,
        "released": ["26-Oct-12"] * 25 + ["2017"] * 9,
        "rating": ["R"] * 14 + ["NOT RATED"] * 10 + ["UNRATED"] * 5 + [None] * 5,
        "country": ["U.S.A."] * 20 + ["USA"] * 6 + ["France"] * 8,
    })
    kinds = {(f["kind"], f["column"]) for f in ll.own_facts(df)}
    assert ("mixed_units", "budget") in kinds, kinds
    assert ("mixed_formats", "released") in kinds, kinds
    assert ("placeholder", "rating") in kinds, kinds
    assert ("name_variants", "country") in kinds, kinds
    clean = pd.DataFrame({"city": ["Cairo", "Giza", "Alex"] * 20, "price": ["$10", "$12", "$9"] * 20,
                          "day": ["2024-01-0%d" % (i % 9 + 1) for i in range(60)]})
    assert ll.own_facts(clean) == [], ll.own_facts(clean)


def test_line_total_and_unit_price_are_told_apart():
    rows = []
    for i in range(90):
        q = 2 if i % 4 == 0 else 1
        rows.append({"order_id": i // 2, "quantity": q, "item_name": ["Bowl", "Soda", "Chips"][i % 3],
                     "item_price": f"${[8.75, 1.09, 2.39][i % 3] * q:.2f}"})
    df = pd.DataFrame(rows)
    kinds = {f["kind"] for f in ll.detect_grain(df)}
    assert "line_total" in kinds and "repeated_id" in kinds, kinds
    df2 = df.assign(item_price=df["item_name"].map({"Bowl": "$8.75", "Soda": "$1.09", "Chips": "$2.39"}))
    assert "unit_price" in {f["kind"] for f in ll.detect_grain(df2)}


# ------------------------------------------------------------------ diagnose
def test_system_failures_and_unknown_failures_never_make_rules():
    facts = [{"kind": "mixed_units", "column": "budget", "detail": "$ 20, £ 10"}]
    d = ll.classify({"status": "ERROR", "grade": "crashed", "detail": "429 rate limit"}, facts, ["budget"])
    assert d["cls"] is None
    d = ll.classify({"status": "OK", "grade": "wrong", "detail": "off", "code": 'df["title"].nunique()',
                     "result": "{'n': 3}"}, facts, ["budget", "title"])
    assert d["cls"] == ll.NEEDS_PERSON
    d = ll.classify({"status": "OK", "grade": "wrong", "code": 'df["budget"]', "result": "{'median': 750}"}, facts, ["budget"])
    assert d["cls"] == "mixed_units"
    d = ll.classify({"status": "OK", "grade": "wrong", "code": 'm = df["item"] == "x"',
                     "result": "{'total_rows': 0, 'share_%': nan}"}, facts, ["item"])
    assert d["cls"] == "empty_filter"


# ------------------------------------------------------------------ the whole loop, fake model
def test_loop_learns_verifies_keeps_and_reports():
    tmp = tempfile.mkdtemp()
    try:
        loop = _loop(tmp)
        report = loop.cycle("films")
        rule = loop.rules.rules["rule:mixed_units"]
        assert rule["status"] == "active", rule
        v = rule["verify"][-1]
        assert v["failed"] == [{"id": "f01", "grade": "exact", "rule_shown": True}], v
        assert v["regression"] and all(x["with_rule"] in ("exact", "close") for x in v["regression"]), v
        assert v["heldout"], v
        text = open(report, encoding="utf-8").read()
        assert "rule:mixed_units: active" in text and "mixed_units" in text
        assert os.path.exists(os.path.join(tmp, "rules.json"))  # survives for the next run
    finally:
        shutil.rmtree(tmp)


def test_learns_from_a_saved_run_without_asking_again():
    """--from eval_results/x.json: the failed rows are read, not asked; only verifying calls the model"""
    tmp = tempfile.mkdtemp()
    try:
        loop = _loop(tmp)
        saved = [{"id": "f01", "q": "What is the median budget of the films?", "status": "OK", "grade": "wrong",
                  "detail": "missing or off: median_usd (want 10500.0)", "code": NAIVE["median budget"],
                  "result": "{'median': 1750.0, 'n': 30}", "shown": [], "held_out": False}]
        loop.cycle("films", None, saved)
        rule = loop.rules.rules["rule:mixed_units"]
        assert rule["status"] == "active", rule
        assert rule["failures"][0]["id"] == "f01"
    finally:
        shutil.rmtree(tmp)


def test_a_rule_that_does_not_help_is_rejected():
    tmp = tempfile.mkdtemp()
    try:
        loop = _loop(tmp, mode="ignores")
        loop.cycle("films")
        rule = loop.rules.rules["rule:mixed_units"]
        assert rule["status"] == "rejected" and "did not fix" in rule["why"], rule
    finally:
        shutil.rmtree(tmp)


def test_a_rule_that_breaks_other_answers_is_rejected():
    tmp = tempfile.mkdtemp()
    try:
        # pay has the same kind of fact (mixed units), so the rule shows there and breaks p02
        loop = _loop(tmp, mode="breaks", regression_sets=("shop", "pay"), sample_regression=9)
        loop.cycle("films")
        rule = loop.rules.rules["rule:mixed_units"]
        assert rule["status"] == "rejected" and rule["why"].startswith("broke"), rule
    finally:
        shutil.rmtree(tmp)


def test_a_learned_rule_carries_over_to_new_data_and_is_promoted():
    tmp = tempfile.mkdtemp()
    try:
        prompts = []
        loop = _loop(tmp, prompts=prompts)
        loop.cycle("films")
        assert loop.rules.rules["rule:mixed_units"]["status"] == "active"
        # new data, new column, new question: the rule is shown with THIS data's column, and the answer is right
        for _ in range(2):
            prompts.clear()
            loop.report = {"failures": [], "rules": [], "verify": [], "promoted": [], "tracked": [], "skipped": []}
            loop.cycle("pay")
            assert any("Column `pay` mixes units" in p for p in prompts), prompts[:1]
            assert all(r["grade"] == "exact" for r in loop.report["rows"]), loop.report["rows"]
        rule = loop.rules.rules["rule:mixed_units"]
        assert rule["helped"] >= ll.PROMOTE_AFTER, rule
        assert rule["promoted"] and os.path.exists(rule["promoted"])
        text = open(rule["promoted"], encoding="utf-8").read()
        assert "DRAFT proposal" in text and "def test_mixed_units_is_sent_back" in text and "films/f01" in text
    finally:
        shutil.rmtree(tmp)


def test_held_out_questions_never_make_rules():
    tmp = tempfile.mkdtemp()
    try:
        loop = _loop(tmp)
        rows = [{"id": "f01", "q": "What is the median budget of the films?", "grade": "wrong", "status": "OK",
                 "detail": "off", "code": NAIVE["median budget"], "result": "{'median': 750}", "held_out": True}]
        assert loop.run("films", rows=rows) == {}
        assert loop.rules.rules == {} and loop.report["failures"][0]["held_out"]
    finally:
        shutil.rmtree(tmp)


def test_look_alike_columns_and_code_lists_are_found():
    tmp = tempfile.mkdtemp()
    try:
        bars = pd.read_csv(_tables(tmp)["bars"])
        kinds = {f["kind"]: f for f in ll.own_facts(bars)}
        sim = kinds["similar_columns"]
        assert {sim["column"], sim["other"]} == {"country_of_origin", "specific_origin"}, sim
        assert "S* 10" in kinds["code_list"]["detail"] and "B 40" in kinds["code_list"]["detail"], kinds["code_list"]
        # same name word, different kinds of values (a name and a price): not look-alikes
        shop = pd.DataFrame({"item_name": ["Tea", "Cake", "Bread"] * 10, "item_price": ["$1", "$2", "$3"] * 10})
        assert not ll.detect_similar_columns(shop)
    finally:
        shutil.rmtree(tmp)


def test_wrong_column_and_explore_only_are_classified():
    tmp = tempfile.mkdtemp()
    try:
        bars = pd.read_csv(_tables(tmp)["bars"])
        facts = ll.own_facts(bars)
        d = ll.classify({"status": "OK", "grade": "wrong", "detail": "names not found: ['Vietnam', 'Peru']",
                         "code": NAIVE["2 origins"], "result": "{'Ben Tre': 3.8}"}, facts, bars.columns, bars)
        assert d["cls"] == "wrong_column" and "`country_of_origin`" in d["evidence"], d
        d = ll.classify({"status": "FAILED", "grade": "crashed", "detail": "EmptyResult: the code ran but `result` is empty",
                         "code": NAIVE["sugar substitute"], "result": "EmptyResult"}, facts, bars.columns, bars)
        assert d["cls"] == "explore_only" and d["fact"]["kind"] == "code_list", d
        # an unknown failure now says what the loop saw, not only "no fixed signal"
        d = ll.classify({"status": "OK", "grade": "wrong", "detail": "off: x", "code": 'df["rating"].mean()',
                         "result": "{}"}, facts, bars.columns, bars)
        assert d["cls"] == ll.NEEDS_PERSON and "code uses `rating`" in d["evidence"], d
    finally:
        shutil.rmtree(tmp)


def test_loop_learns_the_wrong_column_and_explore_only_rules():
    tmp = tempfile.mkdtemp()
    try:
        prompts = []
        loop = _loop(tmp, prompts=prompts)
        report = loop.cycle("bars")
        for rid in ("rule:wrong_column", "rule:explore_only"):
            rule = loop.rules.rules[rid]
            assert rule["status"] == "active", rule
        assert any("`country_of_origin`" in p and "`specific_origin`" in p for p in prompts)
        assert any("holds short codes" in p and "S* 10" in p for p in prompts)
        text = open(report, encoding="utf-8").read()
        assert "wrong_column" in text and "explore_only" in text
    finally:
        shutil.rmtree(tmp)


def test_without_rules_nothing_changes_in_the_lessons():
    from dev_lessons import LessonBook
    book = LessonBook(MemStore())
    assert book.matching("What is the median budget?", ["budget"]) == []
    assert LessonBook.prompt_text([]) == ""


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"  FAIL {t.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc()
    print(f"{len(tests) - failed} of {len(tests)} learning-loop tests passed")
    raise SystemExit(1 if failed else 0)
