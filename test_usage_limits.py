# Tests for the free-question limits (usage_limits.py and spend() in app_gradio.py). No Groq or Supabase calls.
#   python test_usage_limits.py
import base64
import datetime
import json
import os

import usage_limits as ul
from usage_limits import DAILY_LIMIT, UNREACHABLE, USER_LIMIT, MemoryCounter, Quota


def test_each_user_gets_their_own_limit():
    q = Quota(per_user=2, per_day=100, counter=MemoryCounter())
    assert [q.take("hf:a"), q.take("hf:a"), q.take("hf:a")] == [1, 0, USER_LIMIT]
    assert q.take("hf:b") == 1  # another user is not affected
    assert q.left("hf:a") == 0 and q.left("hf:b") == 1


def test_daily_cap_for_everyone():
    q = Quota(per_user=5, per_day=3, counter=MemoryCounter())
    assert q.take("hf:a") >= 0 and q.take("hf:b") >= 0 and q.take("hf:c") >= 0
    assert q.take("hf:d") == DAILY_LIMIT


def test_give_back_returns_one_question():
    q = Quota(per_user=1, per_day=10, counter=MemoryCounter())
    assert q.take("hf:a") == 0 and q.take("hf:a") == USER_LIMIT
    q.give_back("hf:a")
    assert q.take("hf:a") == 0
    q.give_back("hf:nobody")  # never below zero, never an error
    assert q.left("hf:nobody") == 1


def test_a_new_day_starts_again():
    c = MemoryCounter()
    q = Quota(per_user=1, per_day=10, counter=c)
    q.take("hf:a")
    c.day = c.day - datetime.timedelta(days=1)  # pretend the count was made yesterday
    assert q.take("hf:a") == 0


def test_supabase_counter_names_only_the_caller():
    os.environ.update(SUPABASE_URL="https://x.supabase.co", SUPABASE_ANON_KEY="anon", SUPABASE_JWT_SECRET="secret")
    try:
        c = ul.SupabaseCounter()
        sent = []

        class R:
            status_code, text = 200, ""
            def json(self):
                return 4

        def post(url, json=None, headers=None):
            sent.append((url, json, headers))
            return R()
        c.http.post = post
        assert Quota(5, 100, counter=c).take("hf:aya") == 4
        url, body, headers = sent[0]
        assert url.endswith("/rest/v1/rpc/take_free_question") and body == {"per_user": 5, "per_day": 100}
        claims = json.loads(base64.urlsafe_b64decode(headers["Authorization"].split(".")[1] + "=="))
        assert claims["sub"] == "hf:aya" and claims["role"] == "authenticated" and "user_id" not in body
    finally:
        for n in ("SUPABASE_URL", "SUPABASE_ANON_KEY", "SUPABASE_JWT_SECRET"):
            os.environ.pop(n, None)


def test_supabase_down_refuses_instead_of_unlimited():
    os.environ.update(SUPABASE_URL="https://x.supabase.co", SUPABASE_ANON_KEY="anon", SUPABASE_JWT_SECRET="secret")
    try:
        c = ul.SupabaseCounter()
        def post(*a, **k):
            raise ConnectionError("down")
        c.http.post = post
        assert c.take("hf:aya", 5, 100) == UNREACHABLE
    finally:
        for n in ("SUPABASE_URL", "SUPABASE_ANON_KEY", "SUPABASE_JWT_SECRET"):
            os.environ.pop(n, None)


def _app(oauth):
    """app_gradio with a fake owner key, a fresh RAM counter, and sign-in on or off"""
    os.environ["GROQ_API_KEY"] = "gsk_test_owner"
    import app_gradio as g
    g.OWNER_KEY, g.OAUTH_ON = "gsk_test_owner", oauth
    g.QUOTA = Quota(per_user=2, per_day=100, counter=MemoryCounter())
    return g


def test_reloading_the_page_gives_no_new_questions():
    g = _app(oauth=True)
    s = g.new_session(); s["user"] = "aya"
    assert g.spend(s) is None and g.spend(s) is None and g.spend(s)  # 2 free, the 3rd refused
    s2 = g.new_session(); s2["user"] = "aya"  # same account, new tab
    assert "free questions" in g.spend(s2)


def test_anonymous_visitor_on_the_space_must_sign_in():
    g = _app(oauth=True)
    s = g.new_session()
    assert "Sign in" in g.spend(s) and "sign in" in g.key_status(s)


def test_own_key_and_owner_are_never_counted():
    g = _app(oauth=True)
    s = g.new_session(); s["user"], s["user_key"] = "aya", "gsk_visitor"
    for _ in range(5):
        assert g.spend(s) is None
    o = g.new_session(); o["user"], o["owner"] = "boss", True
    for _ in range(5):
        assert g.spend(o) is None
    assert g.QUOTA.left("hf:aya") == 2


def test_failed_call_is_refunded():
    g = _app(oauth=True)
    s = g.new_session(); s["user"] = "aya"
    assert g.spend(s) is None and g.QUOTA.left("hf:aya") == 1
    g.refund(s)
    assert g.QUOTA.left("hf:aya") == 2
    g.refund(s)  # twice does not give back twice
    assert g.QUOTA.left("hf:aya") == 2


def test_on_your_computer_the_tab_is_counted():
    g = _app(oauth=False)
    s = g.new_session()
    assert g.spend(s) is None and g.QUOTA.left("tab:" + s["tab"]) == 1


if __name__ == "__main__":
    import sys
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("  ok   " + name)
        except ImportError as e:
            print(f"  skip {name} ({e})")
        except Exception as e:
            failed += 1
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} of {len(tests)} usage limit tests passed")
    sys.exit(1 if failed else 0)
