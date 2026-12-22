# Long-term memory for the Data Analyst Agent.
# It remembers questions that were answered WELL (question + the code that worked),
# and when a similar question comes later, shows that code to the model as an example.
#
# Two levels, so nobody has to click anything for memory to work:
#   "auto"     = saved by the agent itself because the answer passed automatic checks
#   "approved" = a person clicked 👍; always preferred over "auto"
# A 👎, or the user re-asking the same thing in other words, removes the saved answer.
#
# WHO CAN SEE WHAT (privacy is enforced by where things are stored, not by the prompt):
#   anonymous visitor  -> SessionStore: RAM only, one collection per browser tab, gone when the tab closes
#   logged-in user     -> SupabaseStore: one Postgres table, every row has user_id, and row-level
#                         security lets a request touch ONLY the rows of the user in its signed token
#                         (no Supabase configured -> LocalStore: a private Chroma collection per user,
#                          lost when the Space restarts)
#   shared tier        -> only methods the Space owner approved on purpose: question + generic code,
#                         string values replaced, comments removed, NO result preview, no data values
#
# HARD RULE: API keys and other secrets never reach storage. Every save is checked by
# find_secret(); a match means nothing is saved (see test_memory.py).
#
#   pip install chromadb          (first use downloads a small embedding model, ~80 MB, once)
#
#   from agent_memory import CodeMemory, make_memory
#   memory = CodeMemory()                                   # local use: saved in ./agent_memory/
#   memory, label = make_memory(user="aya")                 # the Space: picks the right store
#   memory.add("median stipend by city", code, df.columns)  # after an answer the user approved
#   memory.examples("which city pays most?", df.columns)    # text to put in the prompt
import base64
import hashlib
import hmac
import io
import json
import os
import re
import time
import tokenize
import uuid

import chromadb

# ======================================================================
# 1. secrets never go into memory
# ======================================================================
SECRET_PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),                     # Groq
    re.compile(r"sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}"),   # OpenAI / Anthropic
    re.compile(r"hf_[A-Za-z0-9]{20,}"),                      # Hugging Face
    re.compile(r"sb_(?:secret|publishable)_[A-Za-z0-9_\-]{16,}"),  # Supabase (new keys)
    re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"),  # JWT (Supabase legacy keys)
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"),  # GitHub
    re.compile(r"AKIA[0-9A-Z]{16}"),                         # AWS
    re.compile(r"AIza[0-9A-Za-z_\-]{35}"),                   # Google
]
SECRET_ENV = ["GROQ_API_KEY", "HF_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
              "SUPABASE_ANON_KEY", "SUPABASE_JWT_SECRET", "SUPABASE_SERVICE_KEY"]


def find_secret(texts, known=()) -> str:
    """what kind of secret was found in the texts, or "" when they are clean"""
    known = [k for k in list(known) + [os.getenv(n, "") for n in SECRET_ENV] if k and len(k) >= 8]
    for text in texts:
        text = str(text or "")
        for k in known:
            if k in text:
                return "a known key"
        for p in SECRET_PATTERNS:
            if p.search(text):
                return "something that looks like an API key"
    return ""


# ======================================================================
# 2. stores: where the rows live. All have the same methods.
# ======================================================================
_embedder = None


def embed(texts):
    """same small model Chroma uses (all-MiniLM-L6-v2, 384 numbers per text), so distances match"""
    global _embedder
    if _embedder is None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        _embedder = DefaultEmbeddingFunction()
    return [[round(float(x), 6) for x in v] for v in _embedder(list(texts))]


class ChromaStore:
    """path=None: RAM only; path given: saved on disk"""
    _ram = None  # one in-RAM Chroma for the whole process; each session has its own collection

    def __init__(self, path=None, collection="solved_questions"):
        if path is None:
            if ChromaStore._ram is None:
                ChromaStore._ram = chromadb.EphemeralClient()
            self.client = ChromaStore._ram
        else:
            self.client = chromadb.PersistentClient(path=path)
        self.name = collection
        # cosine distance: 0 = same meaning, 1 = unrelated
        self.col = self.client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})

    def get_level(self, doc_id):
        old = self.col.get(ids=[doc_id])["metadatas"]
        return old[0].get("level") if old else None

    def upsert(self, doc_id, question, meta):
        self.col.upsert(ids=[doc_id], documents=[question], metadatas=[meta])

    def query(self, question, n):
        """[(question, metadata, distance)] closest first"""
        if self.col.count() == 0:
            return []
        hits = self.col.query(query_texts=[question], n_results=min(n, self.col.count()))
        return list(zip(hits["documents"][0], hits["metadatas"][0], hits["distances"][0]))

    def delete(self, doc_id):
        self.col.delete(ids=[doc_id])

    def count(self):
        return self.col.count()

    def clear(self):
        """delete everything in this store (the 'delete my memory' button)"""
        ChromaStore.drop(self)
        self.col = self.client.get_or_create_collection(self.name, metadata={"hnsw:space": "cosine"})

    def drop(self):
        try:
            self.client.delete_collection(self.name)
        except Exception:
            pass


class SessionStore(ChromaStore):
    """private memory for one browser tab: RAM only, a random collection name nobody else knows"""

    def __init__(self):
        super().__init__(None, "session_" + uuid.uuid4().hex)


class LocalStore(ChromaStore):
    """private memory for one logged-in user without Supabase: saved on this machine's disk"""

    def __init__(self, user, path="agent_memory"):
        super().__init__(path, "user_" + hashlib.sha256(user.encode()).hexdigest()[:24])

    def drop(self):
        pass  # closing a tab keeps a logged-in user's memory


class SupabaseStore:
    """
    One user's rows in Supabase (Postgres + pgvector). The server signs a short token that says
    "this request is user X"; row-level security in the database then hides and blocks every row of
    every other user, so even a bug in this file cannot read someone else's memory.
    Needs the env vars SUPABASE_URL, SUPABASE_ANON_KEY, SUPABASE_JWT_SECRET (Space secrets).
    table="agent_memory" for a user's own memory, "shared_patterns" for the shared tier.
    """

    def __init__(self, user, table="agent_memory", owner=False):
        import httpx  # already installed with gradio and groq
        self.url = os.environ["SUPABASE_URL"].rstrip("/") + "/rest/v1"
        self.anon = os.environ["SUPABASE_ANON_KEY"]
        self.secret = os.environ["SUPABASE_JWT_SECRET"]
        self.user, self.table, self.owner = "hf:" + user, table, owner
        self.http = httpx.Client(timeout=15)

    # ---- a token for exactly one user, signed with the project's JWT secret (HS256) ----
    def _token(self):
        def b64(raw: bytes):
            return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()
        now = int(time.time())
        claims = {"sub": self.user, "role": "authenticated", "aud": "authenticated",
                  "iat": now, "exp": now + 300, "memory_owner": bool(self.owner)}
        body = (b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode()) + "."
                + b64(json.dumps(claims, separators=(",", ":")).encode()))
        sig = hmac.new(self.secret.encode(), body.encode(), hashlib.sha256).digest()
        return body + "." + b64(sig)

    def _headers(self, **extra):
        return {"apikey": self.anon, "Authorization": "Bearer " + self._token(),
                "Content-Type": "application/json", **extra}

    @staticmethod
    def _check(r):
        if r.status_code >= 300:
            raise RuntimeError(f"Supabase {r.status_code}: {r.text[:200]}")
        return r

    def get_level(self, doc_id):
        if self.table != "agent_memory":
            return None
        r = self._check(self.http.get(f"{self.url}/{self.table}", headers=self._headers(),
                                      params={"id": f"eq.{doc_id}", "select": "level"}))
        rows = r.json()
        return rows[0]["level"] if rows else None

    def upsert(self, doc_id, question, meta):
        row = {"id": doc_id, "question": question, "code": meta["code"], "columns": meta["columns"],
               "embedding": str(embed([question])[0])}
        if self.table == "agent_memory":
            row.update(user_id=self.user, result=meta.get("result", ""), level=meta["level"])
            conflict = "user_id,id"
        else:
            conflict = "id"
        self._check(self.http.post(f"{self.url}/{self.table}", params={"on_conflict": conflict},
                                   headers=self._headers(Prefer="resolution=merge-duplicates"), json=row))

    def query(self, question, n):
        fn = "match_memory" if self.table == "agent_memory" else "match_shared"
        r = self._check(self.http.post(f"{self.url}/rpc/{fn}", headers=self._headers(),
                                       json={"query_embedding": str(embed([question])[0]), "match_count": n}))
        return [(row["question"], {"code": row["code"], "columns": row["columns"],
                                   "level": row.get("level", "shared")}, float(row["distance"]))
                for row in r.json()]

    def delete(self, doc_id):
        self._check(self.http.delete(f"{self.url}/{self.table}", headers=self._headers(),
                                     params={"id": f"eq.{doc_id}"}))

    def count(self):
        r = self._check(self.http.get(f"{self.url}/{self.table}", params={"select": "id", "limit": "1"},
                                      headers=self._headers(Prefer="count=exact")))
        total = r.headers.get("content-range", "*/0").split("/")[-1]
        return int(total) if total.isdigit() else 0

    def clear(self):
        if self.table == "agent_memory":  # only this user's rows (the database would refuse others anyway)
            self._check(self.http.delete(f"{self.url}/{self.table}", headers=self._headers(),
                                         params={"user_id": f"eq.{self.user}"}))

    def drop(self):
        pass  # permanent memory: closing a tab keeps it


def supabase_ready() -> bool:
    return all(os.getenv(n) for n in ("SUPABASE_URL", "SUPABASE_ANON_KEY", "SUPABASE_JWT_SECRET"))


# ======================================================================
# 3. the shared tier: only generic methods, never data values
# ======================================================================
def generic_code(code: str, columns) -> tuple:
    """
    (code without data values, the columns it uses). Comments are removed and every text value
    that is not a column name or a plain lowercase word ('median', 'left', 'coerce') becomes '<value>',
    so 'Cairo', 'Yes', 'Q3 2024' or a customer name never reach the shared tier.
    """
    cols = set(map(str, columns))
    used, out = set(), []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return "", []
    fstring_middle = getattr(tokenize, "FSTRING_MIDDLE", -1)
    prev = None
    for tok in tokens:
        if tok.type == tokenize.NAME and prev == "." and tok.string in cols:
            used.add(tok.string)  # df.city
        prev = tok.string
        if tok.type == tokenize.COMMENT:
            tok = tok._replace(string="")
        elif tok.type == tokenize.STRING:
            try:
                value = eval(tok.string, {"__builtins__": {}})  # a plain literal, nothing runs
            except Exception:
                value = None
            if isinstance(value, str) and value in cols:
                used.add(value)
            elif not (isinstance(value, str) and re.fullmatch(r"[a-z_]{1,20}", value)):
                tok = tok._replace(string="'<value>'")
        elif tok.type == fstring_middle:  # the fixed text inside f"...": keep only punctuation
            tok = tok._replace(string=re.sub(r"[^\s:.,%=()\-]+", "…", tok.string))
        out.append(tok)
    text = tokenize.untokenize(out)
    text = "\n".join(line.rstrip() for line in text.splitlines() if line.strip())
    return text, sorted(used)


# ======================================================================
# 4. the memory the agent talks to
# ======================================================================
class CodeMemory:
    def __init__(self, path: str = "agent_memory", max_distance: float = 0.6, store=None, shared=None,
                 can_share: bool = False):
        self.store = store if store is not None else ChromaStore(path)
        self.shared = shared              # shared tier store, or None
        self.can_share = can_share        # True only for the Space owner
        self.max_distance = max_distance  # farther than this = not similar enough to help
        self.secrets = []                 # keys this session knows about (e.g. a visitor's Groq key)
        self.col = getattr(self.store, "col", None)  # old code and lessons use memory.col

    def add_secret(self, key: str) -> None:
        """a key that must never be saved (called when a visitor pastes their key)"""
        if key and key not in self.secrets:
            self.secrets.append(key)

    @staticmethod
    def _columns_key(columns) -> str:
        return "|".join(sorted(map(str, columns)))

    def _id(self, question: str, columns) -> str:
        return hashlib.md5(f"{question.strip().lower()}::{self._columns_key(columns)}".encode()).hexdigest()

    def add(self, question: str, code: str, columns, result_preview: str = "", level: str = "approved") -> bool:
        """save one answer. Same question on the same columns replaces the old one.
        An "auto" save never downgrades an answer a person already approved.
        Returns False, and saves nothing, if a key or token appears anywhere in it."""
        if find_secret([question, code, result_preview], self.secrets):
            return False
        doc_id = self._id(question, columns)
        if level == "auto" and self.store.get_level(doc_id) == "approved":
            return False
        self.store.upsert(doc_id, question, {"code": code[:3000], "columns": self._columns_key(columns),
                                             "result": result_preview[:300], "level": level})
        return True

    def share(self, question: str, code: str, columns) -> bool:
        """owner only: copy a method to the shared tier, without values, comments or results"""
        if not self.can_share or self.shared is None:
            return False
        generic, used = generic_code(code, columns)
        if not generic or find_secret([question, code, generic], self.secrets):
            return False
        self.shared.upsert(self._id(question, used), question,
                           {"code": generic[:3000], "columns": self._columns_key(used), "level": "shared"})
        return True

    def _hits(self, store, question, columns, level=None):
        current = set(map(str, columns))
        found = []
        for doc, meta, dist in store.query(question, 10):
            if dist > self.max_distance:
                continue  # not similar enough: a wrong example is worse than none
            if not set(filter(None, meta["columns"].split("|"))) <= current:
                continue  # the old code used columns this data does not have
            found.append({"question": doc, "code": meta["code"], "distance": round(dist, 3),
                          "level": level or meta.get("level", "approved")})
        return found

    def search(self, question: str, columns, k: int = 2, include_shared: bool = True) -> list:
        """the k most similar answers whose columns all exist in the current data"""
        found = self._hits(self.store, question, columns)
        if include_shared and self.shared is not None:
            try:
                found += self._hits(self.shared, question, columns, level="shared")
            except Exception:
                pass  # the shared tier must never break a private answer
        # a person's own 👍 first, then owner-approved shared methods, then automatic ones
        rank = {"approved": 0, "shared": 1, "auto": 2}
        found.sort(key=lambda f: (rank.get(f["level"], 3), f["distance"]))
        return found[:k]

    def examples(self, question: str, columns, k: int = 2) -> str:
        """ready-to-paste prompt section, or "" when nothing similar is remembered"""
        found = self.search(question, columns, k)
        if not found:
            return ""
        parts = [f"Question: {f['question']}\n```python\n{f['code']}\n```" for f in found]
        return ("## Similar questions answered correctly before (reuse the approach only if it fits; "
                "the data may have changed; '<value>' marks a value to take from the current data)\n"
                + "\n\n".join(parts))

    def forget(self, question: str, columns) -> None:
        self.store.delete(self._id(question, columns))

    def closest(self, question: str, columns):
        """(saved question, distance) of the nearest saved answer of THIS user, or None"""
        found = self.search(question, columns, k=10, include_shared=False)
        return min(((f["question"], f["distance"]) for f in found), key=lambda x: x[1], default=None)

    def count(self) -> int:
        return self.store.count()

    def clear(self) -> None:
        """delete everything this user saved (never touches other users or the shared tier)"""
        self.store.clear()
        self.col = getattr(self.store, "col", None)

    def close(self) -> None:
        """the tab closed: RAM-only memory is deleted, a logged-in user's memory is kept"""
        self.store.drop()


SIGN_IN_NUDGE = "Sign in to keep your questions and notes."


def make_memory(user=None, path: str = "agent_memory", owner: bool = False):
    """
    (CodeMemory, text for the page) for one visitor:
      user=None -> private to this tab, deleted when it closes
      user="x"  -> private to that Hugging Face account, permanent when Supabase is set up
    The shared tier is read by everyone and written only by the owner.
    """
    if supabase_ready():
        shared = SupabaseStore(user or "anonymous", table="shared_patterns", owner=owner and bool(user))
    else:
        shared = ChromaStore(path, "shared_patterns")
    if user is None:
        store = SessionStore()
        label = "🧠 Memory for this tab only: it is deleted when you close it. " + SIGN_IN_NUDGE
    elif supabase_ready():
        store = SupabaseStore(user)
        label = f"🔒 Private memory for **{user}**: only you can see it, and it is kept."
    else:
        store = LocalStore(user, path)
        label = f"🔒 Private memory for **{user}**: only you can see it (kept until the app restarts)."
    return CodeMemory(store=store, shared=shared, can_share=owner and user is not None), label
