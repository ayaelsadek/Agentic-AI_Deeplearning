# Which model answers which step, and what happens when a model's daily limit runs out.
#
# Every free tier limits each MODEL separately (Groq, Gemini, OpenRouter), so instead of stopping at the
# first "daily limit used up", each step walks its own chain of models:
#
#   code    : writes and fixes the analysis code -> ONLY strong coding models. When all of them are used
#             up the agent stops honestly; it never hands the code to a weaker model.
#   explain : writes the answer, reports, plain chat -> starts with a small model (saves the big ones)
#   review  : the self-check -> small models
#
# A used-up model is skipped until its reset time; a model that does not exist (renamed, removed) or a
# key that is missing is skipped for the session. Each answer records the model of each step.
#
# Keys (Codespaces / Space secrets): GROQ_API_KEY, GEMINI_API_KEY (or GOOGLE_API_KEY), OPENROUTER_API_KEY.
# Any of them may be missing: its links are skipped.
# Change a chain without editing code:  MODEL_CHAIN_CODE="groq:openai/gpt-oss-120b,gemini:gemini-2.5-pro"
# Check which links work with your keys:  python llm_router.py --check
import os
import re
import sys

PROVIDERS = {
    "groq": {"keys": ["GROQ_API_KEY"], "base": None},  # called with the groq package
    "gemini": {"keys": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
               "base": "https://generativelanguage.googleapis.com/v1beta/openai"},
    "openrouter": {"keys": ["OPENROUTER_API_KEY"], "base": "https://openrouter.ai/api/v1"},
}

# A link is "provider:model". A model with * is a PATTERN: it is matched against the provider's live model
# list (names change: gemini-2.5-pro and llama-3.3-70b were retired in Nov 2026) and expands to EVERY
# matching model, newest first, down to the floor written after it:
#   >=3.5      the version in the name (gemini-3.8-flash -> 3.8)
#   size>=100  billions of parameters in the name (nemotron-3-ultra-550b -> 550)
#   active>=20 billions of ACTIVE parameters (gemma-4-26b-a4b -> 4; with no "aNb" it equals size)
# A pattern with a size floor skips models whose name gives no size. An exact name has no floor.
CHAINS = {
    # code: strong coding models only. Gemini flash from 3.5, OpenRouter free models from 100B
    "code": ["groq:openai/gpt-oss-120b",
             "groq:moonshotai/kimi-k2*",
             "groq:qwen/qwen3-coder*",
             "gemini:gemini-*-pro* >=3",
             "gemini:gemini-*-flash* >=3.5",
             "openrouter:qwen/qwen3-coder*:free",
             "openrouter:mistralai/devstral*:free",
             "openrouter:*:free size>=100"],
    # explain: the answer, reports, chat. Gemini flash from 2.5, others from 20B active
    "explain": ["groq:openai/gpt-oss-20b",
                "gemini:gemini-*-flash* >=2.5",
                "groq:qwen/qwen3* active>=20",
                "groq:*llama* active>=20",
                "openrouter:openai/gpt-oss-20b:free",
                "openrouter:*:free active>=20",
                "groq:openai/gpt-oss-120b"],
    # review (self-check): judging needs reasoning. Gemini flash from 3.0, others from 20B active
    "review": ["groq:openai/gpt-oss-20b",
               "gemini:gemini-*-flash* >=3",
               "groq:qwen/qwen3* active>=20",
               "groq:*llama* active>=20",
               "openrouter:openai/gpt-oss-20b:free",
               "openrouter:*:free active>=20"],
}
MAX_TRIES_PER_CALL = 6  # models tried for ONE call before the step gives up (busy days cost seconds each)

# never picked by a pattern: not chat models, small or special purpose, or an alias of another model
# ("gemini-flash-latest" shares the quota of a model already in the list)
_NOT_CHAT = re.compile(r"lite|image|tts|audio|live|embed|vision|guard|whisper|robotics|computer-use|native|"
                       r"learnlm|nano|banana|orpheus|compound|allam|safeguard|thinking-exp|aqa|\bvl\b|-vl\b|"
                       r"latest|transcribe|translate|customtools|omni|lyria|deep-research|antigravity|"
                       r"openrouter/free|:free:", re.IGNORECASE)


def list_models(provider: str, key: str, timeout: float = 20) -> list:
    """the provider's live model list: [{"id", "created"}]; OpenRouter keeps only the free models"""
    import httpx
    base = PROVIDERS[provider]["base"] or "https://api.groq.com/openai/v1"
    r = httpx.get(base + "/models", timeout=timeout, headers={"Authorization": f"Bearer {key}"})
    r.raise_for_status()
    data = r.json().get("data", [])
    out = []
    for m in data:
        mid = str(m.get("id", "")).removeprefix("models/")
        if provider == "openrouter":
            price = m.get("pricing") or {}
            if not (mid.endswith(":free") or (str(price.get("prompt")) == "0" and str(price.get("completion")) == "0")):
                continue
        out.append({"id": mid, "created": m.get("created") or 0})
    return out


def version_of(name: str) -> float:
    """the first number of the model name after the maker: gemini-3.8-flash -> 3.8, qwen3.8-27b -> 3.8"""
    v = re.search(r"(\d+(?:\.\d+)?)", re.sub(r"^[^/]*/", "", name))
    return float(v.group(1)) if v else 0.0


def size_of(name: str) -> tuple:
    """(total, active) billions of parameters from the name: "nemotron-3-ultra-550b-a55b" -> (550, 55),
    "gemma-4-31b-it" -> (31, 31); (None, None) when the name does not say"""
    base = re.sub(r"^[^/]*/", "", name).lower()
    active = re.search(r"(?:^|[-_])a(\d+(?:\.\d+)?)b(?![a-z0-9])", base)
    sizes = [float(x) for x in re.findall(r"(?:^|[-_x])(\d+(?:\.\d+)?)b(?![a-z0-9])", base)]
    if not sizes:
        return None, None
    total = max(sizes)
    return total, float(active.group(1)) if active else total


def _rank(m: dict) -> tuple:
    """best first: the higher version (gemini-3.8 > gemini-3.7), a stable model before a preview, the
    larger model (more active parameters), then the newer release"""
    preview = bool(re.search(r"preview|exp|beta", m["id"], re.IGNORECASE))
    active = size_of(m["id"])[1] or 0
    return (-version_of(m["id"]), preview, -active, -(m.get("created") or 0))


def _floors(spec: str) -> tuple:
    """"gemini-*-flash* >=3.5" -> ("gemini-*-flash*", {"version": 3.5})"""
    parts = spec.split()
    floors = {}
    for p in parts[1:]:
        m = re.fullmatch(r"(size|active)?>=([\d.]+)", p)
        if m:
            floors[m.group(1) or "version"] = float(m.group(2))
    return parts[0], floors


def _passes(name: str, floors: dict) -> bool:
    if "version" in floors and version_of(name) < floors["version"]:
        return False
    total, active = size_of(name)
    if "size" in floors and (total is None or total < floors["size"]):
        return False
    if "active" in floors and (active is None or active < floors["active"]):
        return False
    return True


def resolve(links: list, lists: dict) -> list:
    """turn patterns into real model names with the live lists ({provider: [models] or None}): each
    pattern gives EVERY matching model that passes its floor, best first. A pattern whose provider has no
    list (no key, list failed) gives nothing; an exact name is dropped only when the list was read and
    does not have it."""
    import fnmatch
    out = []
    for link in links:
        provider, spec = split_link(link)
        model, floors = _floors(spec)
        if "*" not in model:
            known = lists.get(provider)
            if known is None or model in {m["id"] for m in known}:  # no list: keep it and let the call tell
                out.append(f"{provider}:{model}")
            continue
        found = [m for m in lists.get(provider) or []
                 if fnmatch.fnmatch(m["id"], model) and not _NOT_CHAT.search(m["id"]) and _passes(m["id"], floors)]
        out += [f"{provider}:{m['id']}" for m in sorted(found, key=_rank)]
    return list(dict.fromkeys(out))


class QuotaUsed(Exception):
    """this model's limit is used up; `seconds` = when to try it again"""

    def __init__(self, message: str, seconds: float):
        super().__init__(message)
        self.seconds = seconds


class ModelUnavailable(Exception):
    """the model does not exist for this key, or the key was rejected: skip it for the session"""


class LinkFailed(Exception):
    """this call failed on this model (too large, empty reply, server error): try the next model"""


def split_link(link: str) -> tuple:
    """"gemini:gemini-2.5-pro" -> ("gemini", "gemini-2.5-pro"); a bare model name is a Groq model"""
    provider, _, model = link.partition(":")
    return (provider, model) if provider in PROVIDERS and model else ("groq", link)


def as_link(name: str) -> str:
    """"openai/gpt-oss-20b" -> "groq:openai/gpt-oss-20b"; a name with a provider stays as it is"""
    return name if name.split(":", 1)[0] in PROVIDERS else "groq:" + name


def chain(role: str) -> list:
    """the models of a step, best first (MODEL_CHAIN_<ROLE> overrides it)"""
    env = os.getenv(f"MODEL_CHAIN_{role.upper()}")
    if env:
        return [x.strip() for x in env.split(",") if x.strip()]
    return list(CHAINS.get(role, CHAINS["code"]))


def provider_key(provider: str):
    for name in PROVIDERS[provider]["keys"]:
        if os.getenv(name):
            return os.getenv(name)
    return None


def reset_seconds(text: str, default: float) -> float:
    """seconds until a limit resets, read from the error text: "try again in 1h2m3.5s", "retry in 34s",
    "retryDelay": "34s"; default when none is given"""
    m = re.search(r"(?:try again|retry) in ((?:\d+h)?(?:\d+m(?!s))?(?:[\d.]+s)?)", text or "", re.IGNORECASE)
    if m and m.group(1):
        h = re.search(r"(\d+)h", m.group(1))
        mi = re.search(r"(\d+)m(?!s)", m.group(1))
        s = re.search(r"([\d.]+)s", m.group(1))
        return (int(h.group(1)) * 3600 if h else 0) + (int(mi.group(1)) * 60 if mi else 0) + (float(s.group(1)) if s else 0)
    m = re.search(r"retryDelay\"?\s*:\s*\"?([\d.]+)s", text or "")
    return float(m.group(1)) if m else default


_DAILY = re.compile(r"per day|perday|\bRPD\b|\bTPD\b|daily|free-models-per-day|exceeded your current quota",
                    re.IGNORECASE)


STEP_TIMEOUT = {"code": 120, "explain": 45, "review": 45}  # seconds one model may take to answer
SLOW_SKIP = 300  # a model that timed out (or is overloaded) is skipped for 5 minutes, not only for one call


def call_compatible(provider: str, model: str, key: str, system: str, user: str,
                    temperature: float = 0.3, max_tokens: int = 8192, timeout: float = 120) -> str:
    """one chat call to an OpenAI-compatible API (Gemini, OpenRouter) with httpx (already installed with
    the groq package, so no new requirement). Raises QuotaUsed / ModelUnavailable / LinkFailed."""
    import httpx
    url = PROVIDERS[provider]["base"] + "/chat/completions"
    body = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    try:
        r = httpx.post(url, json=body, timeout=timeout, headers={"Authorization": f"Bearer {key}"})
    except httpx.TimeoutException:
        raise QuotaUsed(f"{provider} `{model}` did not answer within {timeout:.0f}s", SLOW_SKIP)
    except httpx.HTTPError as e:
        raise LinkFailed(f"{type(e).__name__}: {e}")
    text = r.text[:600]
    if r.status_code == 429 and re.search(r"limit\W{0,3}0\b|free_tier\w*,? limit: 0", text, re.IGNORECASE):
        raise ModelUnavailable(f"`{model}` is not in the free tier of {provider} (its limit is 0)")
    if r.status_code in (502, 503, 529):  # overloaded for now: skip it for a few minutes
        raise QuotaUsed(f"{provider} is overloaded ({r.status_code})", SLOW_SKIP)
    if r.status_code == 429:
        daily = bool(_DAILY.search(text))
        raise QuotaUsed(("daily limit used up" if daily else "rate limit") + f": {text[:200]}",
                        reset_seconds(text, 3600 if daily else 60))
    if r.status_code in (401, 403):
        raise ModelUnavailable(f"key rejected by {provider} ({r.status_code})")
    if r.status_code == 404 or (r.status_code == 400 and re.search(r"model", text, re.IGNORECASE)
                                and re.search(r"not found|not a valid|invalid|unknown|not supported", text, re.IGNORECASE)):
        raise ModelUnavailable(f"`{model}` is not available on {provider}: {text[:200]}")
    if r.status_code >= 400:
        raise LinkFailed(f"{provider} error {r.status_code}: {text[:300]}")
    try:
        msg = r.json()["choices"][0]["message"]
        content = msg.get("content") or ""
    except (ValueError, KeyError, IndexError, TypeError):
        raise LinkFailed(f"{provider} returned an unreadable reply: {text[:200]}")
    content = re.sub(r"<think>.*?(</think>|$)", "", content, flags=re.DOTALL).strip()
    if not content:
        raise LinkFailed(f"{provider} `{model}` returned an empty reply")
    return content


def check_links() -> None:
    """python llm_router.py --check : one tiny call to every model of every chain with your keys"""
    from dotenv import load_dotenv
    load_dotenv()
    from data_analyst_agent import DataAnalystAgent
    agent = DataAnalystAgent()
    for provider in PROVIDERS:
        names = [m["id"] for m in agent.model_lists().get(provider) or []]
        print(f"{provider}: {len(names)} models" + (" (free only)" if provider == "openrouter" else "")
              + (f": {', '.join(sorted(n for n in names if provider != 'gemini' or n.startswith('gemini-')))}"
                 if names else " (no key, or the list could not be read)"))
    seen = set()
    for role in CHAINS:
        print(f"\n{role}:")
        for link in agent.chain_of(role):
            if link in seen:
                print(f"  (same as above) {link}")
                continue
            seen.add(link)
            try:
                agent.call_link(link, "Reply with the single word OK.", "OK?", 0.0)
                print(f"  ok   {link}")
            except Exception as e:
                print(f"  FAIL {link}: {type(e).__name__}: {str(e)[:160]}")
    print("\nPatterns (*) pick the newest matching model from the live lists; FAIL links are skipped when the agent runs.")


if __name__ == "__main__" and "--check" in sys.argv:
    check_links()
