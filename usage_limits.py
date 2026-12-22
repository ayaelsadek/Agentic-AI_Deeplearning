# Free questions on the owner's Groq key: a limit per signed-in user per day, and one daily cap for everyone.
#
# Why: the old count lived in the browser tab, so reloading the page gave 5 new free questions and anyone
# could empty the Space's key. Now the count is kept per Hugging Face account, outside the tab.
#
#   With Supabase (SUPABASE_URL, SUPABASE_ANON_KEY, SUPABASE_JWT_SECRET): kept in the free_usage table
#     (supabase_setup.sql). One database function checks both limits and counts the question in one step,
#     so two quick clicks cannot both get the last free question, and a restart forgets nothing.
#   Without Supabase: kept in this process's RAM. Same rules, but a Space restart resets the counts.
#
# Visitors who are not signed in get no free questions on a Space (they can still see the example answers
# or paste their own key): an anonymous visitor has nothing to count against except a browser tab.
# Your own key (pasted by the visitor) is never counted.
#
#   from usage_limits import Quota
#   q = Quota(per_user=5, per_day=100)
#   left = q.take("hf:aya")     # >= 0: allowed, that many left today; USER_LIMIT / DAILY_LIMIT: refused
#   q.give_back("hf:aya")       # the model call failed (network, busy): do not charge the visitor
import base64
import datetime
import hashlib
import hmac
import json
import os
import threading
import time

USER_LIMIT = -1   # this visitor used today's free questions
DAILY_LIMIT = -2  # everyone together used today's free questions on the owner's key
UNREACHABLE = -3  # Supabase did not answer: refuse rather than give unlimited questions


def _today():
    return datetime.datetime.now(datetime.timezone.utc).date()


class MemoryCounter:
    """RAM only: fine on your own computer, and the fallback on a Space without Supabase"""

    def __init__(self):
        self.lock = threading.Lock()
        self.day, self.used = _today(), {}

    def _roll(self):
        if self.day != _today():  # a new day (UTC): everyone starts again
            self.day, self.used = _today(), {}

    def take(self, user, per_user, per_day):
        with self.lock:
            self._roll()
            mine = self.used.get(user, 0)
            if mine >= per_user:
                return USER_LIMIT
            if sum(self.used.values()) >= per_day:
                return DAILY_LIMIT
            self.used[user] = mine + 1
            return per_user - mine - 1

    def give_back(self, user):
        with self.lock:
            self._roll()
            if self.used.get(user, 0) > 0:
                self.used[user] -= 1

    def used_today(self, user):
        with self.lock:
            self._roll()
            return self.used.get(user, 0)


class SupabaseCounter:
    """the free_usage table, reached only through the functions in supabase_setup.sql. The token names the
    user, so a request can only ever count (or give back) that user's own questions."""

    def __init__(self):
        import httpx  # already installed with gradio and groq
        self.url = os.environ["SUPABASE_URL"].rstrip("/") + "/rest/v1/rpc/"
        self.anon = os.environ["SUPABASE_ANON_KEY"]
        self.secret = os.environ["SUPABASE_JWT_SECRET"]
        self.http = httpx.Client(timeout=10)

    def _token(self, user):  # same 5-minute one-user token as agent_memory.SupabaseStore
        def b64(raw: bytes):
            return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()
        now = int(time.time())
        claims = {"sub": user, "role": "authenticated", "aud": "authenticated", "iat": now, "exp": now + 300}
        body = (b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode()) + "."
                + b64(json.dumps(claims, separators=(",", ":")).encode()))
        sig = hmac.new(self.secret.encode(), body.encode(), hashlib.sha256).digest()
        return body + "." + b64(sig)

    def _call(self, fn, user, args=None):
        r = self.http.post(self.url + fn, json=args or {},
                           headers={"apikey": self.anon, "Authorization": "Bearer " + self._token(user),
                                    "Content-Type": "application/json"})
        if r.status_code >= 300:
            raise RuntimeError(f"Supabase {r.status_code}: {r.text[:200]}")
        return r.json()

    def take(self, user, per_user, per_day):
        try:
            return int(self._call("take_free_question", user, {"per_user": per_user, "per_day": per_day}))
        except Exception:
            return UNREACHABLE

    def give_back(self, user):
        try:
            self._call("give_back_free_question", user)
        except Exception:
            pass

    def used_today(self, user):
        try:
            return int(self._call("free_questions_used", user) or 0)
        except Exception:
            return 0


class Quota:
    def __init__(self, per_user: int, per_day: int, counter=None):
        self.per_user, self.per_day = per_user, per_day
        if counter is None:
            ready = all(os.getenv(n) for n in ("SUPABASE_URL", "SUPABASE_ANON_KEY", "SUPABASE_JWT_SECRET"))
            counter = SupabaseCounter() if ready else MemoryCounter()
        self.counter = counter

    def take(self, user: str) -> int:
        return self.counter.take(user, self.per_user, self.per_day)

    def give_back(self, user: str) -> None:
        self.counter.give_back(user)

    def left(self, user: str) -> int:
        return max(self.per_user - self.counter.used_today(user), 0)
