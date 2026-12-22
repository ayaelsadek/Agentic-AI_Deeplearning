# Training lessons: the agent learns from its OWN logic mistakes during development runs.
#
# This is NOT user memory (agent_memory.py). It never reads or writes agent_memory or shared_patterns,
# and it is used only when you run   python make_demo.py --learn ...   or   python eval.py --learn ...
# The app (Gradio / Space) never loads it.
#
# 1. Sort every failure. System failures say nothing about the analysis and are NEVER saved:
#    rate limits / 429 / 503 / quota, overloaded models, timeouts, network errors, missing keys,
#    the memory limit. Logic failures become lessons:
#      code_error  code that failed on the error ladder (fixed later in the question or not)
#      check       a fixed check sent the result back (helper_hints / result_hints)
#      self_check  the reviewer gave a low score (fixed issue types, ISSUES)
#      wording     the wording check sent the explanation back (wording_checks)
#      eval        eval.py graded the answer wrong
# 2. A lesson holds: the question, the data columns it uses, the approach that failed (code), a FIXED
#    reason (from the checks / eval, never from a model), an optional one-sentence model note in its own
#    field (no numbers), and the code that later worked, if any.
# 3. Before writing code (or the explanation) for a similar question, matching lessons go into the
#    prompt: "Last time ... failed because X. What worked: Y."
# 4. Guards:
#      - a lesson starts "pending"; it turns "active" when a later run that was shown it passes;
#        it is "dropped" when it was shown twice and the same mistake came back both times with no help
#      - "general" lessons (no data names in them) apply to any data; "data" lessons only when every
#        column they use exists in the current data
#      - held-out questions (eval.py: is_held_out) read lessons but never write or score them, so the
#        scorecard can tell real learning from memorising
#
# Storage: a separate DEV Supabase project (table dev_lessons, SQL in space/dev_lessons.sql) when
# LESSONS_SUPABASE_URL and LESSONS_SUPABASE_KEY are set; else the local file dev_lessons.json.
import hashlib
import json
import os
import re
import time

STEPS = {"code_error": "code", "check": "code", "self_check": "code", "eval": "code", "wording": "explain"}
MAX_SHOWN = 3            # lessons per prompt
MIN_SIMILARITY = 0.3     # word overlap between the two questions (Jaccard)
DROP_AFTER = 2           # shown this many times, the same mistake came back each time, never helped -> dropped

# ------------------------------------------------------------------ 1. system or logic?
SYSTEM_FAILURE = re.compile(
    r"\b(429|500|502|503|504|529)\b|rate.?limit|quota|tokens per (minute|day)|too many requests|"
    r"overload|high demand|unavailable|timed? ?out|timeout|connect(ion)?(error)?\b|network|socket|"
    r"ssl|proxy|api.?key|unauthori[sz]ed|forbidden|\b40[13]\b|no model could answer|daily.?limit|"
    r"MemoryError|memory limit|stopped unexpectedly|LLMError|QuotaUsed|ModelUnavailable|LinkFailed",
    re.IGNORECASE)


def is_system_failure(text) -> bool:
    """True for failures of the machine, the network or the model service, never of the analysis"""
    return bool(SYSTEM_FAILURE.search(str(text or "")))


# ------------------------------------------------------------------ helpers
_STOP = set("""the a an of in on for to and or by with what which who how is are was were be does do did
each per from that this these those than then there their its it as at all any most more less much many
show give list find tell me us our your my one two top average mean median number count share percent
rate between across over under into about only also very can could would should will
ما ماذا كم هل في من على عن الى إلى و او أو مع كل هو هي هذا هذه ذلك التي الذي بين حسب لكل اكثر أكثر اقل أقل
متوسط وسيط عدد نسبة""".split())


def words(text: str) -> set:
    return {w for w in re.findall(r"[^\W\d_]{3,}", str(text or "").lower()) if w not in _STOP}


def similarity(a: str, b: str) -> float:
    x, y = words(a), words(b)
    return len(x & y) / len(x | y) if x and y else 0.0


def _no_numbers(text: str) -> str:
    """data numbers are left out of reasons and notes, so a lesson never carries one file's values"""
    return " ".join(re.sub(r"\d[\d,.]*", "#", str(text or "")).split())


def columns_in(text: str, columns) -> list:
    """data columns named in a text (code or reason), longest names first so 'Stipend_min' wins over 'Stipend'"""
    text = str(text or "")
    found = []
    for c in sorted(map(str, columns), key=len, reverse=True):
        if re.search(r"(?<![\w])" + re.escape(c) + r"(?![\w])", text) and not any(c in f for f in found):
            found.append(c)
    return sorted(found)


def note_ok(note: str) -> str:
    """the model's note: one short sentence, no numbers, else nothing"""
    note = " ".join(str(note or "").split())
    if not note or re.search(r"\d", note):
        return ""
    note = re.split(r"(?<=[.!?])\s", note)[0]
    return note[:200]


# ------------------------------------------------------------------ storage
class LocalLessonStore:
    def __init__(self, path: str = "dev_lessons.json"):
        self.path = path

    def load(self) -> list:
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    def save(self, rows: list, all_rows: list) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(all_rows, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)


class SupabaseLessonStore:
    """table dev_lessons in a SEPARATE dev Supabase project (service key, row-level security on, no
    policies: nothing but this key can read or write it). Never the app's memory project."""

    def __init__(self, url: str, key: str, table: str = "dev_lessons"):
        import httpx
        if not secret_key(key):
            raise RuntimeError(WRONG_KEY)
        if not re.match(r"^https://[^/\s]+/?$", (url or "").strip()):
            raise RuntimeError(WRONG_URL)
        self.url, self.table = url.rstrip("/") + "/rest/v1", table
        self.headers = {"apikey": key, "Authorization": "Bearer " + key, "Content-Type": "application/json"}
        self.http = httpx.Client(timeout=15)

    def _send(self, method, *args, **kw):
        try:
            return self._check(getattr(self.http, method)(*args, **kw))
        except RuntimeError:
            raise
        except Exception as e:  # httpx: DNS / connect / TLS errors
            raise RuntimeError(f"Supabase could not be reached ({type(e).__name__}): {WRONG_URL}") from e

    def _check(self, r):
        text = r.text[:300]
        if r.status_code in (401, 403) or "42501" in text:
            raise RuntimeError(f"Supabase {r.status_code}: {WRONG_KEY}")
        if "PGRST205" in text or "42P01" in text or (r.status_code == 404 and self.table in text):
            raise RuntimeError(f"Supabase {r.status_code}: {NO_TABLE}")
        if r.status_code == 404:
            raise RuntimeError(f"Supabase 404: {WRONG_URL}")
        if r.status_code >= 300:
            raise RuntimeError(f"Supabase {r.status_code}: {r.text[:200]}")
        return r

    def load(self) -> list:
        r = self._send("get", f"{self.url}/{self.table}", headers=self.headers,
                       params={"select": "*", "limit": "5000"})
        return r.json()

    def save(self, rows: list, all_rows: list) -> None:
        if rows:
            self._send("post", f"{self.url}/{self.table}", params={"on_conflict": "id"}, json=rows,
                       headers={**self.headers, "Prefer": "resolution=merge-duplicates"})


WRONG_KEY = ("LESSONS_SUPABASE_KEY must be the dev project's service_role (secret) key: Supabase -> dev project -> "
             "Settings -> API keys -> service_role / sb_secret_... The anon / publishable key cannot write the table, "
             "and reads with it return nothing.")


WRONG_URL = ("LESSONS_SUPABASE_URL must be the dev project's URL, e.g. https://<project-ref>.supabase.co "
             "(Supabase -> dev project -> Settings -> API -> Project URL), with nothing after .co.")
NO_TABLE = ("the table dev_lessons does not exist in the dev project: open its SQL editor and run "
            "space/dev_lessons.sql once.")


def secret_key(key: str) -> bool:
    """False for keys that cannot write dev_lessons: sb_publishable_... or a JWT whose role is anon"""
    key = (key or "").strip()
    if key.startswith("sb_publishable_"):
        return False
    parts = key.split(".")
    if len(parts) == 3:
        import base64
        try:
            claims = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)))
            return claims.get("role") != "anon"
        except Exception:
            return True
    return True


def make_store():
    url, key = os.getenv("LESSONS_SUPABASE_URL"), os.getenv("LESSONS_SUPABASE_KEY")
    if url and key:
        if url.rstrip("/") == (os.getenv("SUPABASE_URL") or "").rstrip("/"):
            raise RuntimeError("LESSONS_SUPABASE_URL is the app's memory project; use a separate dev project")
        return SupabaseLessonStore(url, key), "Supabase dev_lessons"
    return LocalLessonStore(os.getenv("LESSONS_FILE", "dev_lessons.json")), "dev_lessons.json"


# ------------------------------------------------------------------ the lesson book
FIELDS = ("id", "kind", "step", "scope", "reason_key", "reason", "model_note", "question", "columns",
          "failed_approach", "fix", "status", "seen", "shown", "helped", "repeated", "created", "updated")


class LessonBook:
    def __init__(self, store=None, model_notes=None):
        self.store, self.label = (store, type(store).__name__) if store else make_store()
        self.lessons = {r["id"]: r for r in self.store.load()}
        self.model_notes = model_notes  # f(lesson) -> sentence, or None
        # learning loop (learn_loop.py): verified RULES keyed by failure class + data fact. They are shown on ANY
        # data that has the same kind of fact, so a lesson learned on one file carries over to another.
        self.rules = None          # learn_loop.RuleBook, or None (then nothing changes)
        self.facts = []            # learn_loop.data_facts(df) of the data being asked about
        self.force_rules = set()   # rule ids shown even when still candidates (the loop's verification step)

    # ---- reading
    def matching(self, question: str, columns, step: str = "code", k: int = MAX_SHOWN) -> list:
        cols = set(map(str, columns))
        scored = []
        for les in self.lessons.values():
            if les["status"] == "dropped" or les["step"] != step:
                continue
            if les["scope"] == "data" and not set(les["columns"]) <= cols:
                continue  # data-specific: only when every column it uses is here
            s = similarity(question, les["question"])
            if s >= MIN_SIMILARITY:
                scored.append((les["status"] == "active", s, les["updated"], les))
        scored.sort(key=lambda x: x[:3], reverse=True)
        found = [x[3] for x in scored[:k]]
        if self.rules is not None:
            try:
                found += self.rules.as_lessons(self.facts, step, force=self.force_rules)
            except Exception:
                pass  # rules are optional; they must never break an answer
        return found

    @staticmethod
    def prompt_text(lessons: list, step: str = "code") -> str:
        if not lessons:
            return ""
        lines = ["## Lessons from earlier runs (mistakes made on similar questions; do not repeat them)"]
        for les in lessons:
            if les.get("rule"):  # a verified rule from the learning loop: general, about this data's columns
                lines.append(f"- Rule learned from earlier mistakes: {les['reason']}")
                continue
            line = f"- Question \"{les['question'][:120]}\": {les['reason']}"
            if les.get("model_note"):
                line += f" (note: {les['model_note']})"
            lines.append(line)
            if les.get("fix") and step == "code":
                fix = "\n".join(les["fix"].strip().splitlines()[:25])
                lines.append(f"  What worked then:\n```python\n{fix}\n```")
        return "\n" + "\n".join(lines) + "\n"

    # ---- writing
    @staticmethod
    def lesson_id(kind, reason_key, question, scope, columns) -> str:
        base = json.dumps([kind, reason_key, sorted(words(question)), scope, sorted(columns) if scope == "data" else []])
        return hashlib.sha1(base.encode()).hexdigest()[:16]

    def record(self, events: list, question: str, columns, shown_ids=(), passed: bool = True,
               learn: bool = True) -> dict:
        """after one question: score the lessons that were shown, then save new lessons.
        events = logic failures of this question ({"kind", "reason_key", "reason", "approach", "fix"}).
        Returns {"new": [...ids], "helped": [...], "repeated": [...], "dropped": [...]}."""
        out = {"new": [], "helped": [], "repeated": [], "dropped": []}
        if not learn:
            return out  # held-out question: lessons are read, never written or scored
        events = [e for e in events if not is_system_failure(e.get("reason")) and e.get("kind") in STEPS]
        keys = {(e["kind"], e["reason_key"]) for e in events}
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        changed = {}
        for lid in dict.fromkeys(shown_ids):
            les = self.lessons.get(lid)
            if not les:
                continue
            les["shown"] += 1
            if (les["kind"], les["reason_key"]) in keys:  # the same mistake came back
                les["repeated"] += 1
                out["repeated"].append(lid)
                if les["helped"] == 0 and les["repeated"] >= DROP_AFTER:
                    les["status"] = "dropped"
                    out["dropped"].append(lid)
            elif passed:
                les["helped"] += 1
                if les["status"] == "pending":
                    les["status"] = "active"
                out["helped"].append(lid)
            les["updated"] = now
            changed[lid] = les
        cols_all = list(map(str, columns))
        # a mistake that a shown lesson already describes counts on THAT lesson (no near-duplicate)
        shown_by_key = {(self.lessons[i]["kind"], self.lessons[i]["reason_key"]): i
                        for i in out["repeated"]}
        for e in events:
            used = columns_in((e.get("approach") or "") + "\n" + e["reason"], cols_all)
            scope = "data" if columns_in(e["reason"], cols_all) or e["kind"] == "eval" else "general"
            lid = shown_by_key.get((e["kind"], e["reason_key"])) or self.lesson_id(
                e["kind"], e["reason_key"], question, scope, used)
            les = self.lessons.get(lid)
            if les is None:
                les = {"id": lid, "kind": e["kind"], "step": STEPS[e["kind"]], "scope": scope,
                       "reason_key": e["reason_key"], "reason": _no_numbers(e["reason"])[:400] if scope == "general"
                       else str(e["reason"])[:400], "model_note": "", "question": question[:300],
                       "columns": used if scope == "data" else [], "failed_approach": (e.get("approach") or "")[:3000],
                       "fix": (e.get("fix") or "")[:3000] or None, "status": "pending", "seen": 0, "shown": 0,
                       "helped": 0, "repeated": 0, "created": now, "updated": now}
                if self.model_notes:
                    try:
                        les["model_note"] = note_ok(self.model_notes(les))
                    except Exception:
                        les["model_note"] = ""  # the note is optional; a failed call never blocks the lesson
                self.lessons[lid] = les
                out["new"].append(lid)
            les["seen"] += 1
            if e.get("fix"):
                les["fix"] = e["fix"][:3000]
            les["updated"] = now
            changed[lid] = les
        if changed:
            self.store.save(list(changed.values()), list(self.lessons.values()))
        return out

    def summary(self) -> str:
        n = {s: sum(l["status"] == s for l in self.lessons.values()) for s in ("pending", "active", "dropped")}
        return f"{len(self.lessons)} lessons ({n['active']} active, {n['pending']} pending, {n['dropped']} dropped) in {self.label}"


def is_held_out(question_id: str, share: int = 4) -> bool:
    """about 1 in `share` eval questions, always the same ones: they read lessons but never write them"""
    return int(hashlib.sha1(str(question_id).encode()).hexdigest(), 16) % share == 0
