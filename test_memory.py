# Tests for agent_memory.py: privacy between visitors, the shared tier, and the hard rule
# "API keys never reach memory". No Groq or Supabase calls; the first run downloads Chroma's
# small embedding model once (~80 MB).
#   python test_memory.py        (or: pytest test_memory.py)
import base64
import hashlib
import hmac
import json
import os
import tempfile

from agent_memory import (ChromaStore, CodeMemory, LocalStore, SessionStore, SupabaseStore, find_secret,
                          generic_code, make_memory)

COLS = ["city", "stipend", "duration"]
CODE = ("# Cairo only, from the client's file\n"
        "d = df[df['city'] == 'Cairo']\n"
        "result = d.groupby('city')['stipend'].agg('median').round(1)\n"
        "print(f'Median in Cairo: {result.iloc[0]}')\n")
GROQ_KEY = "gsk_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0UvWx"   # fake, but shaped like a real one
PLAIN_KEY = "my-company-key-7731-zz"                               # a key no pattern would catch


def everything_stored(store) -> str:
    """every byte a Chroma store holds, as one text (to prove a key is NOT in it)"""
    got = store.col.get(include=["documents", "metadatas"])
    return json.dumps(got, ensure_ascii=False)


def test_find_secret_catches_keys():
    assert find_secret(["here is my key " + GROQ_KEY])
    assert find_secret(["hf_" + "a" * 30])
    assert find_secret(["eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.c2lnbmF0dXJlLXNpZ25hdHVyZQ"])
    assert find_secret(["sk-ant-" + "x" * 30])
    assert find_secret(["value " + PLAIN_KEY], known=[PLAIN_KEY])
    assert not find_secret(["median stipend by city", CODE, "city\nCairo    12000.0"])


def test_key_never_saved():
    """the hard rule: a key in the question, the code or the result means nothing is saved"""
    m = CodeMemory(store=SessionStore())
    assert not m.add("why does " + GROQ_KEY + " fail?", CODE, COLS)
    assert not m.add("median stipend", CODE + f"\nkey = '{GROQ_KEY}'", COLS)
    assert not m.add("median stipend", CODE, COLS, result_preview="api_key=" + GROQ_KEY, level="auto")
    m.add_secret(PLAIN_KEY)  # what use_api_key() does when a visitor pastes their key
    assert not m.add("median stipend", CODE, COLS, result_preview="token " + PLAIN_KEY)
    assert m.count() == 0
    assert m.add("median stipend", CODE, COLS, result_preview="Cairo 12000")  # a clean one is saved
    stored = everything_stored(m.store)
    assert GROQ_KEY not in stored and PLAIN_KEY not in stored


def test_owner_key_from_env_never_saved():
    os.environ["GROQ_API_KEY"] = "owner-secret-value-123"
    try:
        m = CodeMemory(store=SessionStore())
        assert not m.add("q", "print('owner-secret-value-123')", COLS)
        assert m.count() == 0
    finally:
        del os.environ["GROQ_API_KEY"]


def test_agent_key_never_saved():
    """end to end through the agent: the visitor's key is registered and refused"""
    try:
        from data_analyst_agent import DataAnalystAgent
    except ImportError as e:
        raise ImportError(f"agent dependencies missing: {e}")
    a = DataAnalystAgent(api_key="start-key-000000", language="Auto")
    a.enable_memory(private=True)
    a.use_api_key(PLAIN_KEY)
    import pandas as pd
    a.df = pd.DataFrame({c: [1] for c in COLS})
    r = {"type": "analysis", "status": "OK", "attempts": 1, "code": "result = 1",
         "result": "connected with " + PLAIN_KEY, "explanation": "It is 1."}
    assert a.learn("which key works?", r) is False
    assert a.memory.count() == 0
    assert PLAIN_KEY not in everything_stored(a.memory.store)


def test_tabs_are_private():
    a, b = CodeMemory(store=SessionStore()), CodeMemory(store=SessionStore())
    a.add("median stipend by city", CODE, COLS)
    assert a.search("median stipend per city", COLS)
    assert b.search("median stipend per city", COLS) == []
    assert b.count() == 0


def test_tab_memory_deleted_on_close():
    m = CodeMemory(store=SessionStore())
    m.add("median stipend by city", CODE, COLS)
    name = m.store.name
    m.close()
    assert name not in [c.name for c in ChromaStore._ram.list_collections()]


def test_users_are_private_and_kept():
    path = tempfile.mkdtemp()
    aya, sara = CodeMemory(store=LocalStore("aya", path)), CodeMemory(store=LocalStore("sara", path))
    aya.add("median stipend by city", CODE, COLS)
    assert sara.search("median stipend by city", COLS) == []
    aya.close()  # closing a tab keeps a signed-in user's memory
    again = CodeMemory(store=LocalStore("aya", path))
    assert again.count() == 1
    again.clear()
    assert again.count() == 0


def test_generic_code_removes_values():
    text, used = generic_code(CODE, COLS)
    assert "Cairo" not in text and "client" not in text   # values and comments gone
    assert "'city'" in text and "'stipend'" in text       # column names kept
    assert "'median'" in text                             # method words kept
    assert used == ["city", "stipend"]


def test_shared_tier_owner_only_and_generic():
    path = tempfile.mkdtemp()
    shared = ChromaStore(path, "shared_patterns")
    visitor = CodeMemory(store=SessionStore(), shared=shared)
    owner = CodeMemory(store=SessionStore(), shared=shared, can_share=True)
    assert not visitor.share("median stipend by city", CODE, COLS)
    assert shared.count() == 0
    assert owner.share("median stipend by city", CODE, COLS)
    stored = everything_stored(shared)
    assert "Cairo" not in stored and "12000" not in stored and '"result"' not in stored
    other = CodeMemory(store=SessionStore(), shared=shared)
    hits = other.search("median stipend per city", COLS + ["company"])
    assert hits and hits[0]["level"] == "shared"
    assert other.closest("median stipend per city", COLS) is None  # rephrase check ignores shared
    assert not owner.share("q " + GROQ_KEY, CODE, COLS)


def test_make_memory_without_supabase():
    for n in ("SUPABASE_URL", "SUPABASE_ANON_KEY", "SUPABASE_JWT_SECRET"):
        os.environ.pop(n, None)
    path = tempfile.mkdtemp()
    m, label = make_memory(None, path)
    assert isinstance(m.store, SessionStore) and "this tab only" in label and not m.can_share
    m, label = make_memory("aya", path, owner=True)
    assert isinstance(m.store, LocalStore) and m.can_share


class FakeHTTP:
    """records what SupabaseStore would send, answers like PostgREST"""

    def __init__(self):
        self.calls = []

    def _r(self, body=None, headers=None):
        class R:
            status_code, text = 200, ""
        r = R()
        r.json = lambda: body or []
        r.headers = headers or {}
        return r

    def get(self, url, headers=None, params=None):
        self.calls.append(("GET", url, headers, params, None))
        return self._r([], {"content-range": "0-0/3"})

    def post(self, url, headers=None, params=None, json=None):
        self.calls.append(("POST", url, headers, params, json))
        return self._r([])

    def delete(self, url, headers=None, params=None):
        self.calls.append(("DELETE", url, headers, params, None))
        return self._r()


def claims_of(token, secret):
    head, body, sig = token.split(".")
    good = base64.urlsafe_b64encode(hmac.new(secret.encode(), f"{head}.{body}".encode(),
                                             hashlib.sha256).digest()).rstrip(b"=").decode()
    assert sig == good, "signature does not match the JWT secret"
    return json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))


def test_supabase_requests_are_scoped_to_one_user():
    os.environ.update(SUPABASE_URL="https://x.supabase.co", SUPABASE_ANON_KEY="anon-key-for-test",
                      SUPABASE_JWT_SECRET="jwt-secret-for-test-1234567890")
    try:
        st = SupabaseStore("aya")
        st.http = FakeHTTP()
        m = CodeMemory(store=st)
        assert m.add("median stipend by city", CODE, COLS, result_preview="Cairo 12000")
        assert not m.add("q", "x = '" + GROQ_KEY + "'", COLS)  # refused before any request
        m.search("median stipend", COLS, include_shared=False)
        m.clear()
        assert m.count() == 3
        for method, url, headers, params, body in st.http.calls:
            c = claims_of(headers["Authorization"].split()[1], "jwt-secret-for-test-1234567890")
            assert c["sub"] == "hf:aya" and c["role"] == "authenticated" and c["memory_owner"] is False
            assert GROQ_KEY not in json.dumps([params, body])
        upsert = next(c for c in st.http.calls if c[0] == "POST" and c[1].endswith("/agent_memory"))
        assert upsert[4]["user_id"] == "hf:aya"
        rpc = next(c for c in st.http.calls if "/rpc/match_memory" in c[1])
        assert "user_id" not in rpc[4]  # the database decides whose rows, from the signed token
        shared = SupabaseStore("visitor", table="shared_patterns", owner=False)
        assert claims_of(shared._token(), "jwt-secret-for-test-1234567890")["memory_owner"] is False
    finally:
        for n in ("SUPABASE_URL", "SUPABASE_ANON_KEY", "SUPABASE_JWT_SECRET"):
            os.environ.pop(n, None)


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
    print(f"{len(tests) - failed} of {len(tests)} memory tests passed")
    sys.exit(1 if failed else 0)
