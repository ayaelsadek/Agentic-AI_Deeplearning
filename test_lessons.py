# Tests for the training lessons (dev_lessons.py). No network, no model calls.
#   python test_lessons.py        (also runs in python eval.py --selftest)
import pandas as pd

from dev_lessons import LessonBook, is_held_out, is_system_failure, note_ok, similarity


class MemStore:
    def __init__(self, rows=None):
        self.rows, self.saves = list(rows or []), 0

    def load(self):
        return [dict(r) for r in self.rows]

    def save(self, rows, all_rows):
        self.rows, self.saves = [dict(r) for r in all_rows], self.saves + 1


COLS = ["city", "stipend", "duration_months", "skills"]
Q1 = "What is the median stipend in each city?"
Q1b = "Median stipend per city, top 10 cities"


def ev(kind="check", key="agg_size", reason="use group_stats, not size, next to a median", approach="", fix=None):
    return {"kind": kind, "reason_key": key, "reason": reason, "approach": approach, "fix": fix}


def test_system_failures_are_never_lessons():
    for text in ["Error code: 429 rate limit reached", "503 high demand", "No model could answer",
                 "TimeoutError: the code ran longer than 120 seconds", "httpx.ConnectError", "invalid API key",
                 "MemoryError: the code used more than the memory limit.", "DailyLimitError: daily limit used"]:
        assert is_system_failure(text), text
    for text in ["KeyError: 'Stipend'", "a fixed check sent the result back: use group_stats",
                 "eval graded the answer wrong: names not found", "the reviewer scored the result low"]:
        assert not is_system_failure(text), text
    book = LessonBook(MemStore())
    out = book.record([ev("code_error", "x", "the code failed with RateLimitError: 429 Too Many Requests")], Q1, COLS)
    assert out["new"] == [] and book.lessons == {}


def test_lesson_holds_fixed_reason_columns_and_fix():
    book = LessonBook(MemStore())
    code = "t = df.groupby('city').agg(n=('stipend','size'), median=('stipend','median'))"
    book.record([ev(approach=code, fix="result = group_stats(df, 'city', 'stipend')")], Q1, COLS)
    (les,) = book.lessons.values()
    assert les["status"] == "pending" and les["scope"] == "general" and les["step"] == "code"
    assert les["reason"].startswith("use group_stats") and les["model_note"] == ""
    assert les["fix"].startswith("result = group_stats") and les["failed_approach"] == code


def test_scope_general_or_data():
    book = LessonBook(MemStore())
    book.record([ev("code_error", "KeyError: 'Stipend'", "the code failed with KeyError: 'Stipend'. Hint: use 'stipend'",
                    approach="df['Stipend']")], Q1, COLS)
    (les,) = book.lessons.values()
    assert les["scope"] == "data" and les["columns"] == ["stipend"]
    assert book.matching(Q1b, COLS) and not book.matching(Q1b, ["town", "pay"])  # other data: not shown


def test_general_reasons_carry_no_numbers():
    book = LessonBook(MemStore())
    book.record([ev(reason="median of 8,750 is below 9500 for 4 months")], Q1, ["a", "b"])
    assert "8,750" not in list(book.lessons.values())[0]["reason"]


def test_similar_question_gets_the_lesson_and_others_do_not():
    book = LessonBook(MemStore())
    book.record([ev()], Q1, COLS)
    assert similarity(Q1, Q1b) >= 0.3
    found = book.matching(Q1b, COLS)
    assert len(found) == 1
    text = book.prompt_text(found)
    assert "Lessons from earlier runs" in text and "group_stats" in text
    assert book.matching("Plot the number of skills over time", COLS) == []
    assert book.matching(Q1b, COLS, step="explain") == []  # code lessons are not shown to the explainer


def test_pending_becomes_active_when_a_run_with_it_passes():
    book = LessonBook(MemStore())
    book.record([ev()], Q1, COLS)
    lid = next(iter(book.lessons))
    out = book.record([], Q1b, COLS, shown_ids=[lid], passed=True)
    assert out["helped"] == [lid] and book.lessons[lid]["status"] == "active"


def test_a_lesson_that_does_not_help_is_dropped():
    book = LessonBook(MemStore())
    book.record([ev()], Q1, COLS)
    lid = next(iter(book.lessons))
    book.record([ev()], Q1b, COLS, shown_ids=[lid], passed=True)
    assert book.lessons[lid]["status"] == "pending" and book.lessons[lid]["repeated"] == 1
    book.record([ev()], Q1b, COLS, shown_ids=[lid], passed=True)
    assert book.lessons[lid]["status"] == "dropped" and book.matching(Q1b, COLS) == []


def test_held_out_questions_never_write():
    store = MemStore()
    book = LessonBook(store)
    out = book.record([ev()], Q1, COLS, learn=False)
    assert out["new"] == [] and book.lessons == {} and store.saves == 0
    ids = [f"tc{i:02d}" for i in range(1, 41)]
    held = [i for i in ids if is_held_out(i)]
    assert 4 <= len(held) <= 18 and held == [i for i in ids if is_held_out(i)]  # stable, about 1 in 4


def test_model_note_is_one_sentence_without_numbers():
    assert note_ok("The column holds ranges like a-b. Use the midpoint.") == "The column holds ranges like a-b."
    assert note_ok("Rows with 5000 were dropped.") == ""
    book = LessonBook(MemStore(), model_notes=lambda les: "Stipends are written as ranges, so a single parse fails.")
    book.record([ev()], Q1, COLS)
    assert list(book.lessons.values())[0]["model_note"].startswith("Stipends are written")
    bad = LessonBook(MemStore(), model_notes=lambda les: 1 / 0)  # a failed note never blocks the lesson
    assert bad.record([ev()], Q1, COLS)["new"]


def test_lessons_survive_a_reload():
    store = MemStore()
    LessonBook(store).record([ev()], Q1, COLS)
    assert len(LessonBook(store).lessons) == 1


def _agent(replies):
    import data_analyst_agent as daa
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.self_check, a.failure_log = False, None
    a.df = pd.DataFrame({"city": ["Delhi", "Pune", "Delhi", "Goa"] * 10, "stipend": [5000, 8000, 7000, None] * 10})
    a.df_info, a.notes = a.describe_df(), []
    replies, prompts = iter(replies), []
    a.generate = lambda system, user, temperature=0.3: (prompts.append(system), next(replies))[1]
    return a, prompts


def test_agent_learns_a_code_error_and_shows_it_next_time():
    store = MemStore()
    a, prompts = _agent(["```python\nresult = df['Stipend'].median()\n```",
                         "```python\nresult = {'median': df['stipend'].median(), 'n': int(df['stipend'].notna().sum())}\n```",
                         "The median stipend is 7000."])
    a.enable_lessons(store, model_notes=False)
    a.start_question()
    r = a.ask(Q1)
    out = a.finish_lessons(Q1, r)
    assert r["status"] == "OK" and len(out["new"]) == 1
    (les,) = a.lessons.lessons.values()
    assert les["kind"] == "code_error" and "KeyError" in les["reason"] and les["fix"].startswith("result = {'median'")
    b, prompts_b = _agent(["```python\nresult = {'median': df['stipend'].median(), 'n': int(df['stipend'].notna().sum())}\n```",
                           "The median stipend is 7000."])
    b.enable_lessons(store, model_notes=False)
    r2 = b.ask(Q1b)
    assert "Lessons from earlier runs" in prompts_b[0] and "KeyError" in prompts_b[0]
    out2 = b.finish_lessons(Q1b, r2)
    assert out2["helped"] == [les["id"]] and b.lessons.lessons[les["id"]]["status"] == "active"


def test_agent_eval_wrong_becomes_a_data_lesson_and_errors_change_nothing():
    a, _ = _agent(["```python\nresult = {'median': df['stipend'].mean(), 'n': 30}\n```", "The median is 6667."])
    a.enable_lessons(MemStore(), model_notes=False)
    r = a.ask(Q1)
    out = a.finish_lessons(Q1, r, correct=False, eval_detail="missing or off: median (want 7000)")
    (les,) = a.lessons.lessons.values()
    assert out["new"] and les["kind"] == "eval" and les["scope"] == "data"
    assert a.finish_lessons(Q1, {"status": "ERROR", "explanation": "429"}) is None


def test_no_lessons_without_learn():
    a, prompts = _agent(["```python\nresult = df['Stipend'].median()\n```",
                         "```python\nresult = {'median': df['stipend'].median(), 'n': 30}\n```", "ok"])
    r = a.ask(Q1)
    assert a.lessons is None and a.lesson_events == [] and a.finish_lessons(Q1, r) is None
    assert "Lessons from earlier runs" not in prompts[0]


def test_cleaning_mistakes_become_lessons_and_are_shown_next_time():
    import test_data_check as tdc
    from data_analyst_agent import CLEAN_QUESTION
    store = MemStore()
    bad = "```python\nclean = df.copy()\nclean['city'] = clean['city'].apply(lambda x: x.astype(str))\nlog = []\n```"
    a, _ = tdc._cleaning_agent([bad, tdc.GOOD_CLEAN])
    a.enable_lessons(store, model_notes=False)
    c = a.clean_data(mode="model")
    out = a.finish_lessons(CLEAN_QUESTION, {"status": c["status"], "code": c.get("code")})
    (les,) = a.lessons.lessons.values()
    assert out["new"] and les["question"] == CLEAN_QUESTION and "AttributeError" in les["reason"] and les["fix"]
    b, prompts = tdc._cleaning_agent([tdc.GOOD_CLEAN])
    b.enable_lessons(store, model_notes=False)
    b.clean_data(mode="model")
    assert "Lessons from earlier runs" in prompts[0] and "AttributeError" in prompts[0]


def test_a_public_supabase_key_is_refused_with_a_clear_message():
    import base64, json as _j
    from dev_lessons import SupabaseLessonStore, secret_key, WRONG_KEY
    def jwt(role):
        body = base64.urlsafe_b64encode(_j.dumps({"role": role}).encode()).decode().rstrip("=")
        return f"eyJhbGciOiJIUzI1NiJ9.{body}.sig"
    assert not secret_key(jwt("anon")) and not secret_key("sb_publishable_abc")
    assert secret_key(jwt("service_role")) and secret_key("sb_secret_abc")
    try:
        SupabaseLessonStore("https://x.supabase.co", "sb_publishable_abc")
        raise AssertionError("no error")
    except RuntimeError as e:
        assert "service_role" in str(e)
    class R:
        status_code, text = 401, '{"code":"42501","message":"new row violates row-level security policy"}'
    store = SupabaseLessonStore.__new__(SupabaseLessonStore)
    try:
        store._check(R())
        raise AssertionError("no error")
    except RuntimeError as e:
        assert "service_role" in str(e) and "401" in str(e)


def test_wrong_supabase_url_or_missing_table_say_what_to_do():
    from dev_lessons import SupabaseLessonStore
    try:
        SupabaseLessonStore("https://x.supabase.co/rest/v1", "sb_secret_abc")
        raise AssertionError("no error")
    except RuntimeError as e:
        assert "Project URL" in str(e)
    store = SupabaseLessonStore("https://x.supabase.co", "sb_secret_abc")
    class R:
        status_code, text = 404, '{"code":"PGRST205","message":"Could not find the table public.dev_lessons"}'
    try:
        store._check(R())
        raise AssertionError("no error")
    except RuntimeError as e:
        assert "dev_lessons.sql" in str(e)
    class Down:
        def get(self, *a, **k):
            raise ConnectionError("name not resolved")
    store.http = Down()
    try:
        store.load()
        raise AssertionError("no error")
    except RuntimeError as e:
        assert "could not be reached" in str(e) and "Project URL" in str(e)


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
    print(f"{len(tests) - failed} of {len(tests)} lesson tests passed")
    raise SystemExit(1 if failed else 0)
