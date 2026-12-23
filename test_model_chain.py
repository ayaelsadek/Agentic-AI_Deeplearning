# Tests for the model chains (llm_router.py + DataAnalystAgent.generate): a used-up model is skipped until it
# resets, the code step uses strong coding models only, and every answer records its models.
# Fake providers only; no network, no keys needed.
#   python test_model_chain.py        (or: pytest test_model_chain.py; also runs in python eval.py --selftest)
import os
import time

import pandas as pd

import data_analyst_agent as daa
import llm_router
from llm_router import ModelUnavailable, QuotaUsed, as_link, reset_seconds, split_link


# what the providers' live lists would say (patterns in the chains are matched against them)
LISTS = {"groq": [{"id": i} for i in ("openai/gpt-oss-120b", "moonshotai/kimi-k2-instruct-0905", "openai/gpt-oss-20b",
                                      "llama-3.1-8b-instant", "meta-llama/llama-4-scout-17b-16e-instruct")],
         "gemini": [{"id": i} for i in ("gemini-2.5-pro", "gemini-3-pro-preview", "gemini-3-flash",
                                        "gemini-2.5-flash-lite", "gemini-2.5-flash-image")],
         "openrouter": [{"id": "qwen/qwen3-coder-480b:free", "created": 5},
                        {"id": "meta-llama/llama-3.3-70b-instruct:free", "created": 3}]}


def _own_env(fn):
    """the tests set fake keys; the real environment (your real keys) is put back after each test"""
    import functools

    @functools.wraps(fn)
    def run():
        saved = dict(os.environ)
        try:
            return fn()
        finally:
            os.environ.clear()
            os.environ.update(saved)
    return run


def _agent(behaviour, keys=("GEMINI_API_KEY", "OPENROUTER_API_KEY")):
    """behaviour: link -> "ok" | "quota" | "missing" | "fail"; every call is logged in a.calls"""
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY"):
        os.environ.pop(k, None)
    for k in keys:
        os.environ[k] = "test"
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    a.failure_log, a.calls = None, []
    a._model_lists = {k: (v if k == "groq" or os.getenv(llm_router.PROVIDERS[k]["keys"][0]) else None)
                      for k, v in LISTS.items()}

    def call_link(link, system, user, temperature=0.3):
        provider, _ = split_link(link)
        if provider != "groq" and not llm_router.provider_key(provider):
            raise ModelUnavailable("no key")
        a.calls.append(link)
        b = behaviour.get(link, "ok")
        if b == "quota":
            raise QuotaUsed("daily limit used up", 3600)
        if b == "missing":
            raise ModelUnavailable("no such model")
        if b == "fail":
            raise llm_router.LinkFailed("server error")
        return b if b != "ok" else f"answer from {link}"
    a.call_link = call_link
    return a


def test_links_and_reset_times():
    assert split_link("gemini:gemini-2.5-pro") == ("gemini", "gemini-2.5-pro")
    assert split_link("openrouter:qwen/qwen3-coder:free") == ("openrouter", "qwen/qwen3-coder:free")
    assert split_link("openai/gpt-oss-120b") == ("groq", "openai/gpt-oss-120b")
    assert as_link("openai/gpt-oss-20b") == "groq:openai/gpt-oss-20b" and as_link("gemini:x") == "gemini:x"
    assert reset_seconds("Please try again in 1h2m3.5s.", 0) == 3723.5
    assert reset_seconds("try again in 7m12s", 0) == 432 and reset_seconds('"retryDelay": "34s"', 0) == 34
    assert reset_seconds("nothing", 99) == 99


@_own_env
def test_code_falls_to_the_next_strong_model_and_skips_the_used_one():
    behaviour = {"groq:openai/gpt-oss-120b": "quota"}
    a = _agent(behaviour)
    assert a.generate("s", "u") == "answer from groq:moonshotai/kimi-k2-instruct-0905"
    a.calls.clear()
    a.generate("s", "u")
    assert a.calls == ["groq:moonshotai/kimi-k2-instruct-0905"]       # the used-up model is not asked again
    assert a.models_used["code"] == ["groq:moonshotai/kimi-k2-instruct-0905"]
    a.exhausted["groq:openai/gpt-oss-120b"] = time.time() - 1          # its limit has reset
    behaviour.clear()
    a.calls.clear()
    a.generate("s", "u")
    assert a.calls == ["groq:openai/gpt-oss-120b"]


@_own_env
def test_code_never_falls_to_a_weak_model():
    a = _agent({})
    code = a.chain_of("code")
    a = _agent({link: "quota" for link in code})
    try:
        a.generate("s", "u")
        raise AssertionError("expected DailyLimitError")
    except daa.DailyLimitError as e:
        assert "strong coding models" in str(e) and "free again in about 1h00m" in str(e).replace("0h59m", "1h00m")
    weak = set(a.chain_of("explain")) - set(code)
    assert not weak & set(a.calls) and a.calls == code


@_own_env
def test_explain_and_review_start_small_and_restore_the_model():
    a = _agent({})
    main = a.model
    with a.using("explain"):
        assert a.model == "openai/gpt-oss-20b"
        assert a.generate("s", "u") == "answer from groq:openai/gpt-oss-20b"
    assert a.model == main and a.role == "code"
    with a.using("review"):
        a.generate("s", "u")
    assert a.models_used == {"explain": ["groq:openai/gpt-oss-20b"], "review": ["groq:openai/gpt-oss-20b"]}


@_own_env
def test_missing_key_and_missing_model_are_skipped():
    a = _agent({"groq:openai/gpt-oss-120b": "quota", "groq:moonshotai/kimi-k2-instruct-0905": "missing"}, keys=())
    try:
        a.generate("s", "u")   # no Gemini / OpenRouter key: their links are not even tried
        raise AssertionError("expected an error")
    except daa.LLMError as e:
        assert "gemini" not in " ".join(a.calls) and "openrouter" not in " ".join(a.calls)
    assert "groq:moonshotai/kimi-k2-instruct-0905" in a.unavailable
    b = _agent({"groq:openai/gpt-oss-120b": "quota", "groq:moonshotai/kimi-k2-instruct-0905": "missing"})
    assert b.generate("s", "u") == "answer from gemini:gemini-3-pro-preview"   # the newest pro in the live list


@_own_env
def test_a_failed_call_tries_the_next_model_without_marking_it():
    a = _agent({"groq:openai/gpt-oss-120b": "fail"})
    assert a.generate("s", "u").endswith("kimi-k2-instruct-0905")
    assert "groq:openai/gpt-oss-120b" not in a.unavailable and "groq:openai/gpt-oss-120b" not in a.exhausted


@_own_env
def test_model_argument_and_env_override():
    os.environ["MODEL_CHAIN_EXPLAIN"] = "gemini:gemini-2.5-flash, groq:openai/gpt-oss-20b"
    try:
        a = daa.DataAnalystAgent(api_key="test-no-calls", model="qwen/qwen3-32b")
        assert a.chains["code"][0] == "groq:qwen/qwen3-32b" and a.model == "qwen/qwen3-32b"
        assert a.chains["explain"] == ["gemini:gemini-2.5-flash", "groq:openai/gpt-oss-20b"]
    finally:
        os.environ.pop("MODEL_CHAIN_EXPLAIN")


@_own_env
def test_ask_records_the_model_of_each_step():
    a = _agent({"groq:openai/gpt-oss-120b": "```python\nresult = count_by(df, 'g')\n```",
                "groq:openai/gpt-oss-20b": "x"})
    a.df = pd.DataFrame({"g": ["a", "b", "a"]})
    a.df_info, a.notes = a.describe_df(), []
    replies = {"review": '{"confidence": "high", "issues": []}', "explain": "`a` has 2 of the 3 rows."}

    real = a.call_link

    def call_link(link, system, user, temperature=0.3):
        out = real(link, system, user, temperature)
        return replies.get(a.role, out)
    a.call_link = call_link
    r = a.ask("Rows per g?")
    assert r["status"] == "OK" and r["models"] == {"code": ["groq:openai/gpt-oss-120b"],
                                                    "review": ["groq:openai/gpt-oss-20b"],
                                                    "explain": ["groq:openai/gpt-oss-20b"]}


def test_patterns_pick_the_newest_live_model():
    from llm_router import CHAINS, resolve
    code = resolve(CHAINS["code"], LISTS)
    assert code == ["groq:openai/gpt-oss-120b", "groq:moonshotai/kimi-k2-instruct-0905",
                    "gemini:gemini-3-pro-preview", "openrouter:qwen/qwen3-coder-480b:free"]   # no flash below 3.5
    assert "openrouter:qwen/qwen3-coder-480b:free" in code
    assert not any("lite" in x or "image" in x or "llama" in x or "-20b" in x for x in code)   # code: strong only
    # an exact name the live list does not have is dropped; with no list it is kept (the call decides)
    assert resolve(["groq:llama-3.3-70b-versatile"], LISTS) == []
    assert resolve(["groq:llama-3.3-70b-versatile"], {"groq": None}) == ["groq:llama-3.3-70b-versatile"]
    assert resolve(["gemini:gemini-*-pro*"], {"gemini": None}) == []
    assert resolve(CHAINS["explain"], LISTS)[:2] == ["groq:openai/gpt-oss-20b", "gemini:gemini-3-flash"]


def test_every_match_down_to_the_floor_of_each_step():
    """2026-11-16 --check lists: a pattern gives EVERY match, best first, down to the step's floor"""
    from llm_router import CHAINS, resolve, size_of
    gem = ("gemini-2.5-flash gemini-2.5-flash-lite gemini-2.5-pro gemini-3-flash-preview gemini-3.1-pro-preview "
           "gemini-3.5-flash gemini-3.6-flash gemini-3.7-flash gemini-3.8-flash gemini-3.8-flash-tts gemini-3.8-live "
           "gemini-flash-latest gemini-pro-latest gemini-3.1-pro-preview-customtools").split()
    orr = ("cohere/north-mini-code:free google/gemma-4-26b-a4b-it:free google/gemma-4-31b-it:free openrouter/free "
           "nvidia/nemotron-3-ultra-550b-a55b:free nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free "
           "baidu/ernie-5.5-flash-preview:free").split()
    lists = {"groq": [{"id": i} for i in ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b")],
             "gemini": [{"id": i} for i in gem], "openrouter": [{"id": i} for i in orr]}
    flash = ["gemini:gemini-3.8-flash", "gemini:gemini-3.7-flash", "gemini:gemini-3.6-flash", "gemini:gemini-3.5-flash"]
    assert resolve(CHAINS["code"], lists) == ["groq:openai/gpt-oss-120b", "gemini:gemini-3.1-pro-preview", *flash,
                                              "openrouter:nvidia/nemotron-3-ultra-550b-a55b:free"]
    review = resolve(CHAINS["review"], lists)
    assert review[1:6] == flash + ["gemini:gemini-3-flash-preview"] and "gemini:gemini-2.5-flash" not in review
    assert "openrouter:google/gemma-4-31b-it:free" in review and "openrouter:google/gemma-4-26b-a4b-it:free" not in review
    explain = resolve(CHAINS["explain"], lists)
    assert "gemini:gemini-2.5-flash" in explain and not any("latest" in x or "lite" in x or "tts" in x for x in explain)
    assert size_of("nvidia/nemotron-3-ultra-550b-a55b:free") == (550, 55) and size_of("google/gemma-4-31b-it") == (31, 31)
    assert size_of("baidu/ernie-5.5-flash-preview") == (None, None)


@_own_env
def test_at_most_six_models_per_call():
    a = _agent({})
    a.chains["code"] = [f"groq:m{i}" for i in range(10)]
    a.call_link = lambda link, *x, **k: (a.calls.append(link), (_ for _ in ()).throw(llm_router.LinkFailed("busy")))[1]
    try:
        a.generate("s", "u")
        raise AssertionError
    except daa.LLMError as e:
        assert len(a.calls) == 6 and "stopped after 6 models" in str(e)


def test_patterns_on_the_lists_of_the_first_real_check():
    """2026-11-16 --check: Groq had only gpt-oss and qwen3.8-27b, Gemini 3.1 pro / 3.8 flash, and OpenRouter
    17 free models, none matched by the first patterns"""
    from llm_router import CHAINS, resolve
    lists = {"groq": [{"id": i} for i in ("allam-2-7b", "openai/gpt-oss-120b", "openai/gpt-oss-20b",
                                          "openai/gpt-oss-safeguard-20b", "qwen/qwen3.8-27b", "whisper-large-v3")],
             "gemini": [{"id": i} for i in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.1-pro-preview",
                                            "gemini-3.8-flash", "gemini-2.5-flash-image")],
             "openrouter": [{"id": i, "created": 1} for i in (
                 "cohere/north-mini-code:free", "google/gemma-4-31b-it:free", "liquid/lfm-3-1.7b:free",
                 "nvidia/nemotron-3-ultra-550b-a55b:free", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free")]}
    code = resolve(CHAINS["code"], lists)
    assert code == ["groq:openai/gpt-oss-120b", "gemini:gemini-3.1-pro-preview", "gemini:gemini-3.8-flash",
                    "openrouter:nvidia/nemotron-3-ultra-550b-a55b:free"]
    explain = resolve(CHAINS["explain"], lists)
    assert "groq:qwen/qwen3.8-27b" in explain and "openrouter:google/gemma-4-31b-it:free" in explain
    assert not any("safeguard" in x or "lfm" in x or "nano" in x for x in code + explain)


def test_openai_compatible_call_reads_limits_and_errors():
    import httpx

    class R:
        def __init__(self, code, body):
            self.status_code, self._body = code, body
            self.text = body if isinstance(body, str) else str(body)

        def json(self):
            return self._body
    real = httpx.post
    try:
        httpx.post = lambda *a, **k: R(429, '{"error": "Quota exceeded for requests per day. Please retry in 34s"}')
        try:
            llm_router.call_compatible("gemini", "m", "k", "s", "u")
            raise AssertionError
        except QuotaUsed as e:
            assert e.seconds == 34 and "daily" in str(e)
        httpx.post = lambda *a, **k: R(429, '{"message": "You exceeded your current quota. Quota exceeded for metric: '
                                            'generate_content_free_tier_requests, limit: 0, model: gemini-3.1-pro"}')
        try:   # Gemini Pro on a free key: limit 0 means never, not "wait an hour"
            llm_router.call_compatible("gemini", "m", "k", "s", "u")
            raise AssertionError
        except ModelUnavailable as e:
            assert "free tier" in str(e)
        httpx.post = lambda *a, **k: R(503, '{"message": "This model is currently experiencing high demand"}')
        try:
            llm_router.call_compatible("gemini", "m", "k", "s", "u")
            raise AssertionError
        except QuotaUsed as e:
            assert e.seconds == 300
        httpx.post = lambda *a, **k: R(404, '{"error": "model not found"}')
        try:
            llm_router.call_compatible("openrouter", "m", "k", "s", "u")
            raise AssertionError
        except ModelUnavailable:
            pass
        httpx.post = lambda *a, **k: R(200, {"choices": [{"message": {"content": "<think>hm</think>```python\nx=1\n```"}}]})
        assert llm_router.call_compatible("gemini", "m", "k", "s", "u") == "```python\nx=1\n```"
    finally:
        httpx.post = real


@_own_env
def test_groq_per_minute_limit_moves_on_without_sleeping():
    """run 6: Groq's own retries plus our 90 s waits held one model for minutes. Now a per-minute limit
    with a longer wait marks the model busy and the next strong model answers at once."""
    import groq
    import httpx
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    assert a.client.max_retries == 0
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    err = groq.RateLimitError("Rate limit reached for model `openai/gpt-oss-120b` on tokens per minute (TPM). "
                              "Please try again in 42.5s.", response=httpx.Response(429, request=req), body=None)

    def boom(**kw):
        raise err
    a.client.chat.completions.create = boom
    slept = []
    real_sleep, time.sleep = time.sleep, slept.append
    try:
        try:
            a._call_groq("openai/gpt-oss-120b", "s", "u", 0.1)
            assert False, "no QuotaUsed"
        except QuotaUsed as e:
            assert 40 <= e.seconds <= 50 and "per-minute" in str(e)
        assert slept == []
    finally:
        time.sleep = real_sleep


@_own_env
def test_all_models_busy_for_a_short_while_waits_then_answers():
    a = _agent({})
    calls = {"n": 0}
    real = a.call_link

    def call_link(link, system, user, temperature=0.3):
        calls["n"] += 1
        if calls["n"] <= 6:  # the first pass: every model at its per-minute limit
            raise QuotaUsed("rate limit", 30)
        return real(link, system, user, temperature)
    a.call_link = call_link
    slept = []

    def fake_sleep(seconds):  # the time passes: the per-minute limits are over
        slept.append(seconds)
        a.exhausted.clear()
    real_sleep, time.sleep = time.sleep, fake_sleep
    try:
        assert a.generate("s", "u").startswith("answer from")
    finally:
        time.sleep = real_sleep
    assert len(slept) == 1 and 25 <= slept[0] <= 35


@_own_env
def test_a_missing_model_does_not_cancel_a_short_wait():
    """bakery bk07: Groq at its per-minute limit (16 s) and an OpenRouter model that does not exist (404): the agent
    waits for Groq instead of giving up, and the missing model is skipped from then on"""
    a = _agent({})
    a.chains["code"] = ["groq:m1", "openrouter:gone/x:free"]
    state = {"busy": True}

    def call_link(link, system, user, temperature=0.3):
        if link.startswith("openrouter"):
            raise ModelUnavailable("404 no such model")
        if state["busy"]:
            raise QuotaUsed("rate limit", 16)
        return f"answer from {link}"
    a.call_link = call_link
    slept = []

    def fake_sleep(seconds):
        slept.append(seconds)
        state["busy"] = False
        a.exhausted.clear()
    real_sleep, time.sleep = time.sleep, fake_sleep
    try:
        with a.using("code"):
            assert a.generate("s", "u") == "answer from groq:m1"
    finally:
        time.sleep = real_sleep
    assert len(slept) == 1 and 15 <= slept[0] <= 20 and "openrouter:gone/x:free" in a.unavailable


@_own_env
def test_long_limits_still_stop_honestly():
    a = _agent({link: "quota" for link in []})
    a.call_link = lambda *x, **k: (_ for _ in ()).throw(QuotaUsed("daily limit used up", 3600))
    slept = []
    real_sleep, time.sleep = time.sleep, slept.append
    try:
        a.generate("s", "u")
        assert False, "no DailyLimitError"
    except daa.DailyLimitError:
        assert slept == []
    finally:
        time.sleep = real_sleep


@_own_env
def test_a_slow_model_is_skipped_for_five_minutes():
    """run 7: an OpenRouter model held the explain step for minutes, and every next call waited on it again"""
    import groq
    import httpx
    calls = []

    def slow_post(url, **kw):
        calls.append(kw["timeout"])
        raise httpx.ReadTimeout("The read operation timed out")
    real_post, httpx.post = httpx.post, slow_post
    try:
        try:
            llm_router.call_compatible("openrouter", "x:free", "k", "s", "u", timeout=45)
            assert False, "no QuotaUsed"
        except QuotaUsed as e:
            assert e.seconds == llm_router.SLOW_SKIP == 300 and "45s" in str(e)
    finally:
        httpx.post = real_post
    assert calls == [45] and llm_router.STEP_TIMEOUT["explain"] < llm_router.STEP_TIMEOUT["code"]
    a = daa.DataAnalystAgent(api_key="test-no-calls", language="English")
    seen = {}

    def timeout(**kw):
        seen.update(kw)
        raise groq.APITimeoutError(request=httpx.Request("POST", "https://api.groq.com"))
    a.client.chat.completions.create = timeout
    with a.using("explain"):
        try:
            a._call_groq("openai/gpt-oss-20b", "s", "u", 0.1)
            assert False, "no QuotaUsed"
        except QuotaUsed as e:
            assert e.seconds == 300
    assert seen["timeout"] == llm_router.STEP_TIMEOUT["explain"]
    b = _agent({})
    first = b.chain_of("code")[0]
    real = b.call_link

    def call_link(link, system, user, temperature=0.3):
        if link == first:
            b.calls.append(link)
            raise QuotaUsed("did not answer within 120s", 300)
        return real(link, system, user, temperature)
    b.call_link = call_link
    b.generate("s", "u")
    b.generate("s", "u")
    assert b.calls.count(first) == 1  # the second call does not wait on it again


@_own_env
def test_the_model_cap_still_waits_when_every_model_is_only_busy():
    """run 7: 120b busy for ~40 s, the others overloaded; the 6-model cap made it a hard failure"""
    a = _agent({})
    a.max_tries_per_call = 2
    calls = {"n": 0}
    real = a.call_link

    def call_link(link, system, user, temperature=0.3):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise QuotaUsed("per-minute limit", 40)
        return real(link, system, user, temperature)
    a.call_link = call_link
    slept = []

    def fake_sleep(seconds):
        slept.append(seconds)
        a.exhausted.clear()
    real_sleep, time.sleep = time.sleep, fake_sleep
    try:
        assert a.generate("s", "u").startswith("answer from")
    finally:
        time.sleep = real_sleep
    assert len(slept) == 1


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
    print(f"{len(tests) - failed} of {len(tests)} model chain tests passed")
    raise SystemExit(1 if failed else 0)
