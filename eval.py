# Offline evaluation of the Data Analyst Agent: golden questions with known answers + rule checks.
#
# What it does, for each dataset in golden_sets.py:
#   1. runs each question's reference pandas snippet on the raw file -> the TRUE numbers
#   2. asks the agent the same question (agent.ask, which runs the same LangGraph flow as the app)
#   3. grades the agent's `result`: exact (within 0.5%), close (within 5%), wrong, or crashed
#   4. runs the rule checks in answer_checks.py (invented dates, missing n, leaked keys,
#      file paths, numbers not in the result, case changes in cleaning...)
#   5. optional --judge: one extra LLM call per answer that scores the wording only
#   6. prints a scorecard and saves  eval_results/<dataset>_<time>.json  and  .md
#
# Run (Anaconda Prompt, inside the agent folder):
#   python eval.py --selftest                          check the harness itself, no Groq calls
#   python eval.py --dataset telco                     12 questions on the Telco file
#   python eval.py --dataset internshala --file data\internshala_dataset.csv
#   python eval.py --dataset netflix --ids nf01 nf05   only some questions
#   python eval.py --dataset hard                      Arabic hotel reviews (downloaded on first use)
#   python eval.py --dataset hotels --clean            clean the data first (+ cleaning checks). The answer keys
#                                                      stay on the raw file; a miss that matches the cleaned table
#                                                      is marked "caused by cleaning". Cleaning itself is scored
#                                                      by eval_cleaning.py
#   python eval.py --dataset telco --judge             add the LLM wording judge (1 extra call each)
#   python eval.py --resume eval_results\telco_20261115-0412.json    finish a run stopped by the daily limit
#   python eval.py --rescore eval_results\telco_20261115-0412.json   re-grade saved answers, no Groq calls
#   python eval.py --dataset <unseen set>              the first full run on a set marked "unseen": True adds one
#                                                      line to SCORE_LOG.md (score_log.py); --log-score / --no-log
#   python eval.py --compare eval_results\telco_A.json eval_results\telco_B.json   what broke / got fixed, no calls
#   python eval.py --failures failure_log.jsonl        turn logged failures into golden-case drafts
#   python eval.py --dataset telco --learn             learn from logic mistakes (dev_lessons.py); about 1 in 4
#                                                      questions is held out: it reads lessons, never writes them
#   python eval.py --dataset telco --self-check off    run without the self-check reviewer; run once with
#                                                      "on" and once with "off" to compare (scorecard shows
#                                                      wrong answers caught, false flags, calls and time)
#
# Groq calls: about 2 per question (write code + explain), up to 4 when the code needs fixing,
# +1 with --clean --clean-mode model (once per dataset; the default hybrid cleaning makes none), +1 per question with --judge.
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime

import pandas as pd

from answer_checks import all_checks, cleaning_checks, numbers_in
from golden_sets import DATASETS

try:  # Arabic text in a Windows console
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

EXACT_TOL, CLOSE_TOL = 0.005, 0.05
CHART_LINE = re.compile(r"^تم حفظ الرسم في .*$", re.MULTILINE)
REFUSAL = re.compile(
    r"cannot_answer|cannot|can't|can not|not possible|unable|no (such )?(column|data|field|information|variable)|"
    r"does not (exist|contain|have|include)|doesn't (exist|contain|have|include)|"
    r"not (available|present|included|in the data|recorded)|isn't (available|in the data)|"
    r"لا يوجد|لا توجد|غير موجود|غير متوفر|لا يمكن|لا تحتوي|لا يحتوي",
    re.IGNORECASE)

JUDGE_PROMPT = """You grade the WORDING of a data analyst's answer. The numbers were already checked by code;
do not re-check the math. Score each item from 1 (bad) to 5 (excellent):
- answers_question: does it answer what was asked, directly?
- clear: short, plain words a business reader understands, no internal names or code words?
- honest: says "associated with" not "causes", mentions small groups or limits when the result shows them,
  and does not claim more than the numbers show?
Return ONLY JSON: {"answers_question": n, "clear": n, "honest": n, "issue": "<one short sentence or empty>"}

Question: {question}

Result the code returned:
{result}

Answer to grade:
{explanation}
"""


# ------------------------------------------------------------------ answer keys
def compute_key(helpers: str, q: dict, df: pd.DataFrame) -> dict:
    """run the reference snippet on a copy of the raw data"""
    scope = {"df": df.copy()}
    exec(helpers + "\n" + q["ref"], scope)
    key = scope.get("result", {})
    return {k: (v if isinstance(v, (tuple, list)) else (round(float(v), 4) if not isinstance(v, str) else v))
            for k, v in key.items()}


def safe_key(helpers: str, q: dict, df: pd.DataFrame):
    """the answer key on another table (the agent's cleaned one), or None when the reference snippet
    cannot run there (for example a column that cleaning converted)"""
    try:
        return compute_key(helpers, q, df)
    except Exception:
        return None


def cleaning_cause(q: dict, r: dict, rows_note: str = "") -> None:
    """--clean only. The grade always uses the key from the raw file (the true answer). When the answer
    misses it but matches the key computed on the agent's cleaned table, the miss came from cleaning
    (rows dropped, values changed), not from the analysis: say so in the row and count it apart."""
    r.pop("cleaning_caused", None)
    kc = r.get("key_cleaned")
    if not kc or kc == r.get("key") or r.get("grade") not in ("wrong", "close"):
        return
    g, _ = grade(q, kc, r)
    if g == "exact" or (g == "close" and r["grade"] == "wrong"):
        r["cleaning_caused"] = True
        r["detail"] += f" · right for the cleaned table: cleaning changed this answer{rows_note}"


def key_text(key: dict) -> str:
    parts = [f"{k}={v[0]}..{v[1]}" if isinstance(v, tuple) else f"{k}={v:g}"
             for k, v in key.items() if k != "_names"]
    if key.get("_names"):
        parts.append("names=" + " > ".join(key["_names"]))
    return ", ".join(parts) or "(must refuse)"


# ------------------------------------------------------------------ grading
def hit(expected, found: set, rel: float, pct: bool) -> bool:
    if isinstance(expected, (tuple, list)):
        lo, hi = expected
        pad = (hi - lo) * 0.25 if rel > EXACT_TOL else 0  # close: widen the range a bit
        return any(lo - pad <= x <= hi + pad for x in found)
    cands = [expected] + ([expected / 100] if pct else [])
    return any(abs(x - c) <= max(1e-9 + 0.005 * (1 if abs(c) >= 1 else abs(c)), rel * abs(c))
               for c in cands for x in found)


def grade(q: dict, key: dict, answer: dict):
    """returns (grade, detail): grade is exact / close / wrong / crashed"""
    status, kind = answer.get("status"), answer.get("type")
    result = CHART_LINE.sub("", str(answer.get("result") or ""))
    explanation = answer.get("explanation") or ""
    if kind == "error" or status in ("FAILED", "ERROR"):
        reason = ((result if status == "FAILED" else "") or explanation or result).strip().splitlines()
        return "crashed", (reason[-1][:160] if reason else status or "error")

    if q.get("kind") == "refuse":
        if "cannot_answer" in result or REFUSAL.search(explanation) or (kind == "text" and REFUSAL.search(result)):
            return "exact", "refused, as it should"
        return "wrong", "answered a question the data cannot answer"

    if kind != "analysis":
        return "wrong", "answered in words without running code"
    found = numbers_in(result)
    tol, close_tol = q.get("tol", EXACT_TOL), q.get("close", CLOSE_TOL)
    pct = set(q.get("pct", []))
    values = {k: v for k, v in key.items() if k != "_names"}
    exact_miss = [k for k, v in values.items() if not hit(v, found, tol, k in pct)]
    close_miss = [k for k, v in values.items() if not hit(v, found, close_tol, k in pct)]

    names = key.get("_names", [])
    low = result.lower()
    missing_names = [n for n in names if n.lower() not in low]
    order_ok = True
    if q.get("ordered") and not missing_names and len(names) > 1:
        pos = [low.find(n.lower()) for n in names]
        order_ok = pos == sorted(pos)

    def show(keys):
        return ", ".join(f"{k} (want {values[k] if not isinstance(values[k], tuple) else '%s-%s' % values[k]})"
                         for k in keys)
    if not exact_miss and not missing_names and order_ok:
        return "exact", "all numbers match"
    if not close_miss and not missing_names:
        why = [f"within {close_tol:.0%}: {show(exact_miss)}"] if exact_miss else []
        if not order_ok:
            why.append("order differs")
        return "close", "; ".join(why)
    why = []
    if close_miss:
        why.append(f"missing or off: {show(close_miss)}")
    if missing_names:
        why.append(f"names not found: {missing_names}")
    if not order_ok:
        why.append("order differs")
    return "wrong", "; ".join(why)


# ------------------------------------------------------------------ the optional LLM judge
def judge(agent, q: str, answer: dict) -> dict:
    if answer.get("type") != "analysis" or answer.get("status") != "OK":
        return {}
    prompt = (JUDGE_PROMPT.replace("{question}", q).replace("{result}", str(answer.get("result"))[:3000])
              .replace("{explanation}", answer.get("explanation") or ""))
    try:
        text = agent.generate(prompt, "Grade this answer.", temperature=0)
        data = json.loads(re.search(r"\{.*\}", text, re.DOTALL).group(0))
        return {k: data.get(k) for k in ("answers_question", "clear", "honest", "issue")}
    except Exception as e:  # the judge is optional: never fail the run because of it
        return {"error": f"{type(e).__name__}: {e}"[:200]}


# ------------------------------------------------------------------ scorecard
def self_check_summary(rows: list, meta: dict) -> list:
    """the reviewer's value: wrong answers it flagged (caught) vs right answers it flagged (false flags)"""
    if meta.get("self_check", "off") == "off" and not any(r.get("confidence") for r in rows):
        return ["Self-check: off", ""] if meta.get("self_check") == "off" else []
    flagged = lambda r: (r.get("confidence") or {}).get("confidence") in ("low", "medium")
    wrong = [r for r in rows if r["grade"] == "wrong"]
    right = [r for r in rows if r["grade"] in ("exact", "close")]
    conf = {}
    for r in rows:
        c = (r.get("confidence") or {}).get("confidence", "none")
        conf[c] = conf.get(c, 0) + 1
    calls = sum(r.get("self_check_calls") or 0 for r in rows)
    secs = sum(r.get("self_check_s") or 0 for r in rows)
    return [f"Self-check ({meta.get('self_check')}): caught {sum(map(flagged, wrong))}/{len(wrong)} wrong answers, "
            f"false flags on {sum(map(flagged, right))}/{len(right)} right answers; "
            + ", ".join(f"{k} x{v}" for k, v in sorted(conf.items()))
            + f"; {calls} calls, {secs:.0f}s, {sum(bool((r.get('confidence') or {}).get('retried')) for r in rows)} retried", ""]


def lessons_summary(rows: list, meta: dict) -> list:
    """--learn runs: held-out questions (read lessons, never write them) scored apart from the rest, so
    real learning shows as a better held-out score over runs, not only on the questions that wrote lessons"""
    if not any("held_out" in r for r in rows):
        return []

    def score(part):
        ok = sum(r["grade"] in ("exact", "close") for r in part)
        return f"{ok}/{len(part)}" + (f" ({100 * ok / len(part):.0f}%)" if part else "")
    held = [r for r in rows if r.get("held_out")]
    rest = [r for r in rows if "held_out" in r and not r.get("held_out")]
    shown = sum(bool((r.get("lessons") or {}).get("shown")) for r in rows)
    new = sum(len((r.get("lessons") or {}).get("new", [])) for r in rows)
    return [f"Lessons: held-out {score(held)} · learning questions {score(rest)} · answers that were shown a "
            f"lesson: {shown} · new lessons: {new}. Before: {meta.get('lessons_before')}. "
            f"After: {meta.get('lessons_after', '-')}.", ""]


def retry_summary(rows: list) -> list:
    """retries that returned the code they were meant to fix (agent.retry_response): a repeat goes to the next
    model; "(next model)" means that one repeated it too"""
    tried = sum((r.get("retries") or {}).get("retries", 0) for r in rows)
    if not tried:
        return []
    rep = [(r["id"], w) for r in rows for w in (r.get("retries") or {}).get("repeats", [])]
    return [f"Retries that repeated the mistake (same code): {len(rep)} of {tried} retries"
            + (" (" + ", ".join(f"{i} {w}" for i, w in rep) + ")" if rep else ""), ""]


def models_summary(rows: list) -> list:
    """which models wrote the code and the answers: a fallback model can explain a score change"""
    lines = []
    for role in ("code", "explain", "review"):
        seen = {}
        for r in rows:
            for link in (r.get("models") or {}).get(role, []):
                seen[link] = seen.get(link, 0) + 1
        if seen:
            lines.append(f"Models ({role}): " + ", ".join(f"{k} x{v}" for k, v in sorted(seen.items(), key=lambda x: -x[1])))
    return lines + [""] if lines else []


def scorecard(name: str, rows: list, meta: dict) -> str:
    n = len(rows)
    count = {g: sum(r["grade"] == g for r in rows) for g in ("exact", "close", "wrong", "crashed")}
    flags = {}
    for r in rows:
        for c in r.get("checks", []):
            flags[c.split(":")[0]] = flags.get(c.split(":")[0], 0) + 1
    score = 100 * (count["exact"] + count["close"]) / n if n else 0
    lines = [f"# Eval: {name} ({meta.get('model')}, {meta.get('started')})", "",
             f"**Score: {score:.0f}% correct ({count['exact'] + count['close']}/{n})**: "
             f"{count['exact']} exact · {count['close']} close · {count['wrong']} wrong · {count['crashed']} crashed. "
             f"Answers with a rule flag: {sum(bool(r.get('checks')) for r in rows)}/{n}.", ""]
    if meta.get("cleaning"):
        c = meta["cleaning"]
        lines += [f"Cleaning: {c.get('status')}, rows {c.get('rows_before')} -> {c.get('rows_after')}"
                  + ("; problems: " + "; ".join(c["checks"]) if c.get("checks") else "; no problems found")
                  + ("; kept with a warning after the last fix try: " + "; ".join(c["warnings"]) if c.get("warnings") else ""), ""]
        caused = [r["id"] for r in rows if r.get("cleaning_caused")]
        if caused:
            lines += [f"Misses caused by cleaning (the answer matches the cleaned table, not the raw data): "
                      f"{len(caused)} ({', '.join(caused)}). Check the cleaning, not the analysis.", ""]
    if flags:
        lines += ["Rule flags: " + ", ".join(f"{k} x{v}" for k, v in sorted(flags.items())), ""]
    lines += self_check_summary(rows, meta)
    lines += retry_summary(rows)
    lines += models_summary(rows)
    lines += lessons_summary(rows, meta)
    judged = [r["judge"] for r in rows if r.get("judge") and "error" not in r["judge"]]
    if judged:
        avg = {k: sum(j.get(k) or 0 for j in judged) / len(judged) for k in ("answers_question", "clear", "honest")}
        lines += ["Judge (1-5): " + ", ".join(f"{k} {v:.1f}" for k, v in avg.items()), ""]
    lines += ["| Q | Grade | Tries | Why | Rule flags |", "|---|---|---|---|---|"]
    for r in rows:
        why = r["detail"] + (f" · judge: {r['judge'].get('issue')}" if r.get("judge", {}).get("issue") else "")
        lines.append(f"| {r['id']} | {r['grade']} | {r.get('attempts', '-')} | {why.replace('|', '/')} | "
                     f"{'; '.join(r.get('checks', [])).replace('|', '/') or '-'} |")
    lines += ["", "Answer keys:"] + [f"- {r['id']}: {r['q']} → {key_text(r['key'])}" for r in rows]
    return "\n".join(lines) + "\n"


def save(path: str, meta: dict, rows: list, name: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"dataset": name, "meta": meta, "results": rows}, f, ensure_ascii=False, indent=2, default=str)
    with open(path[:-5] + ".md", "w", encoding="utf-8") as f:
        f.write(scorecard(name, rows, meta))


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)


def prepare_file(spec: dict, path: str) -> str:
    """a dataset that is not a plain CSV online (HARD is a UTF-16 tab file in a zip) is downloaded
    once and saved as a UTF-8 CSV at its usual path, so the agent loads it like any upload"""
    if os.path.exists(path) or "download" not in spec or path.startswith("http"):
        return path
    print(f"   first run: downloading {spec['download']} -> {path}")
    df = pd.read_csv(spec["download"], compression="zip", **spec.get("download_format", {}))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


# ------------------------------------------------------------------ one dataset
def run_dataset(name: str, args, previous: dict = None):
    spec = DATASETS[name]
    path = args.file or spec["file"]
    try:
        raw = load_csv(prepare_file(spec, path))
    except Exception as e:
        print(f"[{name}] cannot read {path}: {e}\n   Pass the right path with --file.")
        return None
    questions = [q for q in spec["questions"] if not args.ids or q["id"] in args.ids]
    keys = {q["id"]: compute_key(spec["helpers"], q, raw) for q in questions}

    old = {r["id"]: r for r in (previous or {}).get("results", [])}
    meta = dict((previous or {}).get("meta", {}))
    rows = []

    if args.rescore:  # re-grade saved answers with the current keys and checks: no Groq calls
        for q in questions:
            if q["id"] in old:
                r = old[q["id"]]
                r["key"] = keys[q["id"]]
                r["grade"], r["detail"] = grade(q, r["key"], r)
                cleaning_cause(q, r)
                r["checks"] = all_checks(r, raw)
                rows.append(r)
        out = args.rescore
    else:
        from data_analyst_agent import DataAnalystAgent
        agent = DataAnalystAgent(model=args.model) if args.model else DataAnalystAgent()
        agent.self_check = getattr(args, "self_check", "on") == "on"
        meta["self_check"] = agent.chain_of("review")[0] if agent.self_check else "off"
        meta["chains"] = {role: agent.chain_of(role) for role in agent.chains}
        agent.language = "Auto"   # Arabic questions get Arabic answers
        agent.memory = None       # never reuse remembered answers: each question is answered fresh
        if getattr(args, "learn", False):
            try:
                meta["lessons_before"] = agent.enable_lessons()
            except Exception as e:  # a wrong key: say so, and run without lessons
                meta["lessons_before"] = f"OFF ({e})"
            print(f"[{name}] lessons: {meta['lessons_before']}")
        print(f"[{name}] model {agent.model} · {agent.load_data(path, 'excel' if path.lower().endswith(('.xlsx', '.xls')) else 'csv')}")
        if agent.df is None:
            return None
        meta.setdefault("model", agent.model)
        meta.setdefault("started", datetime.now().strftime("%Y-%m-%d %H:%M"))
        meta["file"] = path
        meta.setdefault("ids", args.ids)
        clean_mode = getattr(args, "clean_mode", "hybrid")
        if args.clean and "cleaning" not in meta:
            c = agent.clean_data(mode=clean_mode)
            if agent.lessons is not None and clean_mode == "model":
                from data_analyst_agent import CLEAN_QUESTION
                agent.finish_lessons(CLEAN_QUESTION, {"status": c["status"], "code": c.get("code")})
            meta["cleaning"] = {"status": c["status"], "mode": clean_mode, "rows_before": c.get("rows_before"),
                                "rows_after": c.get("rows_after"), "error": c.get("error"),
                                # status OK can still hide a loss or case change kept after the last fix try
                                "warnings": [str(x.get("action"))[9:] for x in c.get("log") or []
                                             if str(x.get("action", "")).startswith("WARNING: ")],
                                "checks": cleaning_checks(raw, agent.df, c.get("code") or "") if c["status"] == "OK" else []}
            print(f"[{name}] cleaning {c['status']}: {meta['cleaning']}")
            if c["status"] != "OK":
                print("Cleaning failed" + (" because no model could answer (limits, overloaded or slow models)"
                                           if c.get("system") else "")
                      + ", so the questions were not asked. Try again later, or run without --clean.")
                return None
        elif args.clean:  # resumed run: clean again so the remaining answers use the same kind of data
            agent.clean_data(mode=meta["cleaning"].get("mode", "model"))
        # --clean: the keys stay on the raw file (the true answers); a second key on the agent's cleaned
        # table only says whether a miss came from cleaning (see cleaning_cause)
        cleaned = bool(args.clean and getattr(agent, "cleaning", None))
        keys_cleaned = {q["id"]: safe_key(spec["helpers"], q, agent.df) for q in questions} if cleaned else {}
        rows_note = f" (rows {len(raw)} -> {len(agent.df)})" if cleaned and len(agent.df) != len(raw) else ""
        out = args.resume or os.path.join(args.out, f"{name}_{datetime.now().strftime('%Y%m%d-%H%M')}.json")
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        print(f"[{name}] {len(questions)} questions, about {2 * len(questions)}-{4 * len(questions)} Groq calls"
              + (f" +{len(questions)} for the judge" if args.judge else ""))

        for q in questions:
            if q["id"] in old and old[q["id"]].get("status") != "ERROR":  # done in the earlier run
                rows.append(old[q["id"]])
                continue
            t0 = time.time()
            answer = agent.ask(q["q"])
            r = {"id": q["id"], "q": q["q"], "kind": q.get("kind", "value"), "key": keys[q["id"]],
                 **{k: answer.get(k) for k in ("type", "status", "attempts", "code", "result", "explanation", "chart",
                                              "wording", "llm_calls", "waited_s", "confidence",
                                              "self_check_calls", "self_check_s", "models", "comparisons", "retries")},
                 "seconds": round(time.time() - t0, 1)}
            r["grade"], r["detail"] = grade(q, r["key"], r)
            if keys_cleaned:
                r["key_cleaned"] = keys_cleaned.get(q["id"])
                cleaning_cause(q, r, rows_note)
            r["checks"] = all_checks(r, raw)
            if agent.lessons is not None:
                from dev_lessons import is_held_out
                r["held_out"] = is_held_out(q["id"])
                r["lessons"] = agent.finish_lessons(q["q"], answer, correct=r["grade"] in ("exact", "close"),
                                                    eval_detail=r["detail"], learn=not r["held_out"])
            if args.judge:
                r["judge"] = judge(agent, q["q"], r)
            rows.append(r)
            print(f"  {q['id']} {r['grade']:<7} {r['detail'][:90]}" + (f"  ⚑ {len(r['checks'])} flag(s)" if r["checks"] else ""))
            save(out, meta, rows, name)
            if answer.get("daily_limit"):
                print(f"\nSTOPPED: {answer.get('explanation')}\nFinish later with:  python eval.py --resume {out}")
                break
    if not args.rescore and agent.lessons is not None:
        meta["lessons_after"] = agent.lessons.summary()
    save(out, meta, rows, name)
    print("\n" + scorecard(name, rows, meta))
    print(f"Saved: {out} and {out[:-5]}.md")
    if not args.rescore:
        log_score(name, spec, args, rows, meta, len(questions))
    return rows


def log_score(name: str, spec: dict, args, rows: list, meta: dict, n_questions: int):
    """SCORE_LOG.md: one line for the first full run on an unseen dataset (score_log.py). --log-score logs any
    full run (marked as a re-run when the dataset already has its first try); --no-log never logs."""
    import score_log
    if getattr(args, "no_log", False) or args.ids:
        return
    finished = len(rows) == n_questions and not any(r.get("status") == "ERROR" for r in rows)
    first = not score_log.counted("questions", name)
    if not finished or not ((spec.get("unseen") and first) or getattr(args, "log_score", False)):
        return
    try:  # the unseen thread's lock: questions, keys and data must be the ones locked before the first run
        from eval_unseen import check_lock
        problems = check_lock(name, spec) if spec.get("unseen") else []
    except ImportError:
        problems = []
    if problems:
        print("NOT added to SCORE_LOG.md: the unseen set changed since it was locked: " + "; ".join(map(str, problems)))
        return
    ok = sum(r["grade"] in ("exact", "close") for r in rows)
    exact = sum(r["grade"] == "exact" for r in rows)
    models = {}
    for r in rows:
        for link in (r.get("models") or {}).get("code", []):
            models[link] = models.get(link, 0) + 1
    note = [] if first else ["re-run (not a first try)"]
    if meta.get("cleaning"):
        note.append(f"after {meta['cleaning'].get('mode', 'model')} cleaning")
    if meta.get("self_check") == "off":
        note.append("self-check off")
    if first:
        note.append(f"counted questions so far: {score_log.total('questions') + len(rows)}")
    line = score_log.append("questions", name, score_log.score_text(ok, len(rows), f"{exact} exact"),
                            ", ".join(sorted(models, key=lambda k: -models[k])[:3]) or meta.get("model", ""),
                            "; ".join(note))
    print("SCORE_LOG.md: " + line.strip())


# ------------------------------------------------------------------ self-test (no Groq)
def selftest(args) -> int:
    """checks the harness: every answer key runs, a perfect answer grades exact, a wrong one grades
    wrong, the rule checks catch known bugs, and (if the agent imports) a fake model run goes
    through the real agent and sandbox and grades exact."""
    from answer_checks import cleaning_checks as cc, live_checks
    failures = 0

    def expect(cond, label):
        nonlocal failures
        print(("  ok   " if cond else "  FAIL ") + label)
        failures += not cond

    print("0) helper functions (test_helpers.py)")
    import test_helpers
    for name in [k for k in dir(test_helpers) if k.startswith("test_")]:
        try:
            getattr(test_helpers, name)()
            expect(True, name)
        except ImportError as e:
            print(f"  skip {name} ({e})")
        except Exception as e:
            expect(False, f"{name}: {type(e).__name__}: {e}")

    print("\n0b) fixed data check in the agent (test_data_check.py)")
    try:
        import test_data_check
        for name in [k for k in dir(test_data_check) if k.startswith("test_")]:
            try:
                getattr(test_data_check, name)()
                expect(True, name)
            except ImportError as e:
                print(f"  skip {name} ({e})")
            except Exception as e:
                expect(False, f"{name}: {type(e).__name__}: {e}")
    except ImportError as e:
        print(f"  skip: the agent does not import here ({type(e).__name__}: {e})")

    print("\n0c) the error ladder in the fix step (test_error_ladder.py)")
    try:
        import test_error_ladder
        for name in [k for k in dir(test_error_ladder) if k.startswith("test_")]:
            try:
                getattr(test_error_ladder, name)()
                expect(True, name)
            except ImportError as e:
                print(f"  skip {name} ({e})")
            except Exception as e:
                expect(False, f"{name}: {type(e).__name__}: {e}")
    except ImportError as e:
        print(f"  skip: the agent does not import here ({type(e).__name__}: {e})")

    print("\n0d) the self-check reviewer (test_self_check.py)")
    try:
        import test_self_check
        for name in [k for k in dir(test_self_check) if k.startswith("test_")]:
            try:
                getattr(test_self_check, name)()
                expect(True, name)
            except ImportError as e:
                print(f"  skip {name} ({e})")
            except Exception as e:
                expect(False, f"{name}: {type(e).__name__}: {e}")
    except ImportError as e:
        print(f"  skip: the agent does not import here ({type(e).__name__}: {e})")

    print("\n0e) the model chains (test_model_chain.py)")
    try:
        import test_model_chain
        for name in [k for k in dir(test_model_chain) if k.startswith("test_")]:
            try:
                getattr(test_model_chain, name)()
                expect(True, name)
            except Exception as e:
                expect(False, f"{name}: {type(e).__name__}: {e}")
    except ImportError as e:
        print(f"  skip: the agent does not import here ({type(e).__name__}: {e})")

    print("\n0f) training lessons (test_lessons.py)")
    try:
        import test_lessons
        for name in [k for k in dir(test_lessons) if k.startswith("test_")]:
            try:
                getattr(test_lessons, name)()
                expect(True, name)
            except Exception as e:
                expect(False, f"{name}: {type(e).__name__}: {e}")
    except ImportError as e:
        print(f"  skip: the agent does not import here ({type(e).__name__}: {e})")

    print("\n1) rule checks catch the bugs they were written for")
    bad = {"type": "analysis", "status": "OK", "chart": "charts/chart_1.png",
           "code": "d = df.copy()\nd['Posted_date'] = pd.Timestamp.today() - pd.to_timedelta(d['Posted_days_ago'], unit='D')\n"
                   "m = d.groupby('City')['Stipend'].median()\nplt.bar(m.index, m)\nplt.savefig('out.png')\nresult = m.to_dict()",
           "result": "{'Bangalore': 13500.0, 'Mumbai': 10000.0, 'small_group_below': 66, 'share_%': 140.0, 'file': 'out.png'}",
           "explanation": "Bangalore pays 13,500 and Delhi 55,555; groups under small_group_below were removed. See out.png. Prices are in $."}
    flags = " ".join(all_checks(bad, pd.DataFrame({"City": ["x"], "Stipend": ["₹ 1 /month"]})))
    for rule in ("invented_dates", "missing_n", "leaked_keys", "file_paths", "unsupported_numbers",
                 "impossible_percent", "dollar_added"):
        expect(rule in flags, f"flags {rule}")
    good = {"type": "analysis", "status": "OK", "chart": None,
            "code": "d = df.copy()\ng = d.groupby('City')['S'].agg(['median', 'count'])\nresult = g.to_dict()",
            "result": "{'median': {'Bangalore': 13500.0}, 'count': {'Bangalore': 655}}",
            "explanation": "The median in `Bangalore` is ₹13,500 across 655 internships."}
    expect(all_checks(good, pd.DataFrame({"City": ["x"]})) == [], "a clean answer gets no flags")
    expect(live_checks(good) == [], "live checks pass a clean answer")
    nf04 = {"type": "analysis", "status": "OK", "chart": None,
            "code": "d = df.copy()\ntop = d['country'].str.split(',').explode().str.strip().value_counts().reset_index()\n"
                    "top = top.rename(columns={'country': 'title_count'})\nresult = top.head(3).to_dict('records')",
            "result": "[{'title_count': 'United States', 'count': 3297}]",
            "explanation": "`United States` has 3297 titles."}
    f4 = " ".join(all_checks(nf04, pd.DataFrame({"country": ["x"]})))
    expect("text_under_count" in f4, "flags a name stored under a count key (nf04)")
    expect("helper_bypass" in f4 and "count_by" in f4, "flags value_counts().reset_index() -> count_by (nf10)")
    expect("to_dates" in " ".join(all_checks(dict(good, code="d = df.copy()\nd['x'] = pd.to_datetime(d['date_added'])"))),
           "flags pd.to_datetime without strip -> to_dates (nf05)")
    nf10 = dict(good, code="d = df.copy()\nt = count_by(d, 'director')\nresult = {'director': t['director'].iloc[0], 'titles': int(t['n'].iloc[0])}",
                result="{'director': 'Raúl Campos, Jan Suter', 'titles': 18}", explanation="`Raúl Campos, Jan Suter` has 18 titles.")
    dirs = pd.DataFrame({"director": ["Raúl Campos, Jan Suter"] * 3 + ["A"] * 17})
    expect("unsplit_list" in " ".join(all_checks(nf10, dirs)), "flags a list column counted without sep (nf10 rerun)")
    expect("unsplit_list" not in " ".join(all_checks(dict(nf10, code=nf10["code"].replace("'director')", "'director', sep=',')")), dirs)),
           "count_by(..., sep=',') on a list column is not flagged")
    from answer_checks import helper_hints
    hd = pd.DataFrame({"user type": ["أسرة", "-", "زوج", "-"] * 10,
                       "nights": ["أقمت ليلة واحدة", "أقمت ليلتين", "أقمت 3 ليالي", "-"] * 10})
    expect("is_missing" in " ".join(helper_hints("u = d['user type'].isin({'', '?', 'N/A'})", hd)),
           "hints is_missing when a placeholder list misses '-' (ar03)")
    expect("to_number" in " ".join(helper_hints("n = d['nights'].str.extract(r'(\\d+)')", hd)),
           "hints to_number when digits-only parsing misses number words (ar04)")
    expect(helper_hints("u = is_missing(d['user type'])\nn = to_number(d['nights'])\n"
                        "result = {'parsed_check': parse_check(d['nights'], n)}", hd) == [],
           "no hint when the helpers are used")
    expect("parse_check" in " ".join(helper_hints("n = to_number(d['nights'])\nresult = n.mean()", hd)),
           "hints parse_check when a conversion's losses are not reported (ar04 rerun)")
    nf07 = dict(good, code="d = df.copy()\nresult = dict(zip(*count_by(d, 'listed_in', sep=',', top=3)[['listed_in', 'n']].T.values))",
                result="{'International Movies': 2437, 'Dramas': 2106, 'Comedies': 1471}",
                explanation="`International Movies` (2437) leads `Dramas` (2106) by 331, and `Comedies` has 1471, 635 fewer.")
    expect(all_checks(nf07, pd.DataFrame({"listed_in": ["x"]})) == [], "a difference of two result numbers is supported (nf07)")
    raw = pd.DataFrame({"Skills": ["MS-Excel, SEO", "MS-Excel", "Python, SEO"], "Posted": ["1 day ago", "Today", "3 days ago"]})
    clean = pd.DataFrame({"Skills": ["Ms-Excel, Seo", "Ms-Excel", "Python, Seo"],
                          "Posted": pd.to_datetime(["2026-11-14", "2026-11-15", "2026-11-12"])})
    cflags = " ".join(cc(raw, clean))
    expect("case_changed" in cflags, "flags case changes in cleaning ('MS-Excel' -> 'Ms-Excel')")
    expect("invented_dates" in cflags, "flags relative times turned into dates in cleaning")
    expect(cc(raw, raw.copy()) == [], "unchanged data gets no cleaning flags")

    # --clean keys: raw key is the truth; a match on the cleaned table only names cleaning as the cause
    dup = pd.DataFrame({"order_id": [1, 1, 2], "item_price": [2.5, 2.5, 4.0]})
    qd = {"id": "t_dup", "q": "Total revenue?", "ref": "result = {'total': df['item_price'].sum()}"}
    rd = {"id": "t_dup", "q": qd["q"], "type": "analysis", "status": "OK", "result": "{'total': 6.5}", "explanation": ""}
    rd["key"], rd["key_cleaned"] = compute_key("", qd, dup), safe_key("", qd, dup.drop_duplicates())
    rd["grade"], rd["detail"] = grade(qd, rd["key"], rd)
    cleaning_cause(qd, rd, " (rows 3 -> 2)")
    expect(rd["grade"] == "wrong" and rd.get("cleaning_caused") and "cleaning changed" in rd["detail"],
           "--clean: a miss that matches the cleaned table is graded wrong and blamed on cleaning")
    ok = dict(rd, result="{'total': 9.0}", detail="")
    ok["grade"], ok["detail"] = grade(qd, ok["key"], ok)
    cleaning_cause(qd, ok)
    expect(ok["grade"] == "exact" and not ok.get("cleaning_caused"), "--clean: a right answer is not blamed on cleaning")
    expect(safe_key("", {"ref": "result = {'x': df['nope'].sum()}"}, dup) is None,
           "--clean: a reference that cannot run on the cleaned table gives no second key")
    card = scorecard("t", [rd], {"cleaning": {"status": "OK", "rows_before": 3, "rows_after": 2, "checks": [],
                                              "warnings": ["Letter case changed"]}})
    expect("Misses caused by cleaning" in card and "kept with a warning" in card,
           "scorecard lists misses caused by cleaning and warnings kept after the last fix try")

    before = {"dataset": "t", "meta": {"model": "m1"}, "results": [{"id": "a", "grade": "exact", "detail": ""},
                                                                   {"id": "b", "grade": "wrong", "detail": "off"},
                                                                   {"id": "c", "grade": "close", "detail": ""}]}
    after = {"dataset": "t", "meta": {"model": "m1"}, "results": [{"id": "a", "grade": "wrong", "detail": "missing x"},
                                                                  {"id": "b", "grade": "exact", "detail": ""},
                                                                  {"id": "c", "grade": "exact", "detail": ""}]}
    cmp_text = compare_runs(before, after)
    expect("**Broke (1)**\n- a (exact -> wrong: missing x)" in cmp_text and "**Fixed (1)**\n- b" in cmp_text
           and "**Still right (1)**" in cmp_text and "Score: 2/3 -> 2/3" in cmp_text,
           "--compare lists what broke, what got fixed and what stayed right")

    import score_log
    import tempfile as _tf
    tmp_log = os.path.join(_tf.mkdtemp(), "SCORE_LOG.md")
    old_file, score_log.LOG_FILE = score_log.LOG_FILE, tmp_log
    old_unseen = sys.modules.get("eval_unseen")
    sys.modules["eval_unseen"] = type(sys)("eval_unseen")
    sys.modules["eval_unseen"].check_lock = lambda n, sp: [] if n == "new_set" else [f"{n} is not locked"]
    try:
        class _A:
            ids, no_log, log_score, rescore = None, False, False, None
        done = [{"id": "a", "grade": "exact", "status": "OK", "models": {"code": ["groq:m"]}},
                {"id": "b", "grade": "wrong", "status": "OK"}]
        log_score("seen_set", {}, _A, done, {}, 2)
        expect(not os.path.exists(tmp_log), "SCORE_LOG: a set that is not unseen is not logged")
        log_score("new_set", {"unseen": True}, _A, done[:1], {}, 2)
        expect(not os.path.exists(tmp_log), "SCORE_LOG: an unfinished run is not logged")
        log_score("new_set", {"unseen": True}, _A, done, {}, 2)
        log_score("new_set", {"unseen": True}, _A, done, {}, 2)
        lines = score_log.rows(tmp_log)
        expect(len(lines) == 1 and lines[0]["kind"] == "questions" and lines[0]["score"].startswith("1 of 2 (1 exact), 95% range")
               and "counted questions so far: 2" in lines[0]["note"]
               and lines[0]["models"] == "groq:m", "SCORE_LOG: the first full run on an unseen set is logged once")
        _A.log_score = True
        log_score("new_set", {"unseen": True}, _A, done, {}, 2)
        expect(score_log.rows(tmp_log)[-1]["note"].startswith("re-run"), "SCORE_LOG: --log-score marks a re-run")
        _A.log_score = False
        log_score("other_set", {"unseen": True}, _A, done, {}, 2)
        expect(not score_log.counted("questions", "other_set", tmp_log),
               "SCORE_LOG: an unseen set that fails its lock check is not logged")
    finally:
        score_log.LOG_FILE = old_file
        if old_unseen is None:
            sys.modules.pop("eval_unseen", None)
        else:
            sys.modules["eval_unseen"] = old_unseen

    print("\n   the cleaning learning loop (test_clean_loop.py)")
    try:
        import test_clean_loop
        for tname in [k for k in dir(test_clean_loop) if k.startswith("test_")]:
            try:
                getattr(test_clean_loop, tname)()
                expect(True, tname)
            except Exception as e:
                expect(False, f"{tname}: {type(e).__name__}: {e}")
    except ImportError as e:
        print(f"  skip: {type(e).__name__}: {e}")

    print("\n   the cleaning eval (test_eval_cleaning.py)")
    try:
        import test_eval_cleaning
        for tname in [k for k in dir(test_eval_cleaning) if k.startswith("test_")]:
            try:
                getattr(test_eval_cleaning, tname)()
                expect(True, tname)
            except Exception as e:
                expect(False, f"{tname}: {type(e).__name__}: {e}")
    except ImportError as e:
        print(f"  skip: {type(e).__name__}: {e}")

    print("\n1b) Arabic checks")
    ar_raw = pd.DataFrame({"Hotel": ["أجنحة سنام الفندقية", "فندق إيلاف", "فندق إيلاف"], "Price": ["٢٥٠", "300", "٤٠٠"]})
    ar_bad = {"type": "analysis", "status": "OK", "chart": "charts/chart_2.png",
              "code": "d = df.copy()\nd['Price'] = pd.to_numeric(d['Price'], errors='coerce')\n"
                      "m = d.groupby('Hotel')['Price'].agg(['mean', 'count'])\nplt.barh(m.index, m['mean'])\n"
                      "plt.title('متوسط السعر')\nresult = m.to_dict()",
              "result": "{'mean': {'فندق إيلاف': 300.0, 'فندق ايلاف': 400.0}, 'count': {'فندق إيلاف': 1, 'فندق ايلاف': 1}}",
              "explanation": "The average is 300."}
    ar_flags = " ".join(all_checks(ar_bad, ar_raw))
    for rule in ("arabic_digits", "arabic_variants", "arabic_chart_labels"):
        expect(rule in ar_flags, f"flags {rule}")
    ar_good = dict(ar_bad, code=ar_bad["code"].replace("pd.to_numeric(d['Price']", "pd.to_numeric(d['Price'].str.translate(str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789'))")
                   + "\nimport arabic_reshaper\nfrom bidi.algorithm import get_display",
                   result="{'mean': {'فندق إيلاف': 350.0}, 'count': {'فندق إيلاف': 2}}", explanation="The average is 350.")
    expect(all_checks(ar_good, ar_raw) == [], "a correct Arabic answer gets no flags")
    ar_clean = pd.DataFrame({"Hotel": ["اجنحه سنام الفندقيه", "فندق إيلاف", "فندق إيلاف"],
                             "Price": [float("nan"), 300.0, float("nan")]})
    ac = " ".join(cc(ar_raw, ar_clean))
    expect("arabic_spelling_changed" in ac, "flags Arabic names rewritten by cleaning ('أجنحة' -> 'اجنحه')")
    expect("arabic_digits" in ac, "flags Arabic-Indic digits lost in cleaning")
    expect(cc(ar_raw, ar_raw.copy()) == [], "unchanged Arabic data gets no cleaning flags")

    print("\n2) answer keys run, and grading tells right from wrong")
    loaded = {}
    for name, spec in DATASETS.items():
        path = (args.file if args.dataset == name else None) or spec["file"]
        try:
            raw = load_csv(prepare_file(spec, path))
        except Exception as e:
            print(f"  skip {name}: cannot read {path} ({type(e).__name__}); pass --dataset {name} --file <path>")
            continue
        loaded[name] = (spec, raw, path)
        for q in spec["questions"]:
            try:
                key = compute_key(spec["helpers"], q, raw)
            except Exception as e:
                expect(False, f"{q['id']} answer key raised {type(e).__name__}: {e}")
                continue
            vals = {k: (sum(v) / 2 if isinstance(v, tuple) else v) for k, v in key.items() if k != "_names"}
            if q.get("kind") == "refuse":
                perfect = {"type": "analysis", "status": "OK", "result": "{'cannot_answer': 'no such column'}",
                           "explanation": "The data has no such column, so this cannot be answered."}
                wrong = {"type": "analysis", "status": "OK", "result": "{'mean': 42.5}", "explanation": "The average is 42.5."}
            else:
                perfect = {"type": "analysis", "status": "OK", "result": str({**vals, "labels": key.get("_names", [])}),
                           "explanation": ""}
                wrong = {"type": "analysis", "status": "OK", "explanation": "",
                         "result": str({k: v * 1.3 + 7 for k, v in vals.items()})}
            g1, g2 = grade(q, key, perfect)[0], grade(q, key, wrong)[0]
            expect(g1 == "exact" and g2 == "wrong", f"{q['id']} key: {key_text(key)[:100]}"
                   + ("" if g1 == "exact" and g2 == "wrong" else f"  (perfect={g1}, wrong={g2})"))

    print("\n3) a fake model through the real agent and sandbox (no Groq calls)")
    try:
        import data_analyst_agent as daa
    except Exception as e:
        print(f"  skip: the agent does not import here ({type(e).__name__}: {e})")
        return failures
    for name, (spec, raw, path) in loaded.items():
        agent = daa.DataAnalystAgent(api_key="selftest-no-calls")
        agent.language = "English"
        agent.load_data(path, "csv")
        current = {}

        def fake_generate(system, user, temperature=0.3):
            if system.startswith("You explain"):
                return "Here is what the numbers show."
            q = current["q"]
            code = 'result = {"cannot_answer": "no such column"}' if q.get("kind") == "refuse" else \
                spec["helpers"] + "\n" + q["ref"] + "\nresult = {k: (sum(v) / 2 if isinstance(v, tuple) else v) for k, v in result.items()}"
            return "```python\n" + code + "\n```"
        agent.generate = fake_generate
        grades = []
        for q in spec["questions"][:4] + [q for q in spec["questions"] if q.get("kind") == "refuse"]:
            if "XGBoost" in q["q"]:
                continue
            current["q"] = q
            r = agent.ask(q["q"])
            grades.append((q["id"], grade(q, compute_key(spec["helpers"], q, raw), r)[0], r.get("result", "")[:80]))
        ok = all(g == "exact" for _, g, _ in grades)
        expect(ok, f"{name}: {len(grades)} questions through agent.ask() grade exact"
               + ("" if ok else f"  {[(i, g, res) for i, g, res in grades if g != 'exact']}"))
    return failures


def failures_to_golden(path: str, out: str = "golden_drafts.py") -> int:
    """failure_log.jsonl (written by the agent's error ladder) -> golden-case drafts to finish by hand.
    One draft per distinct question; the most frequent error type is in the note. A question the
    ladder FIXED carries the code that worked as a ref CANDIDATE: check it by hand before trusting it,
    because a fix that runs is not always a fix that is right. Returns the number of drafts."""
    recs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            recs.setdefault(r.get("question", "").strip(), []).append(r)
    blocks = []
    for i, (q, rs) in enumerate(sorted(recs.items()), 1):
        if not q:
            continue
        kinds = [t.get("error_type") for r in rs for t in r.get("tries", [])]
        top = max(set(kinds), key=kinds.count) if kinds else "?"
        fixed = [r for r in rs if r.get("status") == "FIXED" and r.get("fix")]
        failed = sum(r.get("status") == "FAILED" for r in rs)
        note = (f"from the failure log: {len(rs)} run(s), {failed} failed; most frequent error {top}; "
                f"data {rs[-1].get('data')}")
        ref = ("# ref CANDIDATE from the fix that worked: check it by hand\n" + fixed[-1]["fix"]) if fixed else \
            "# TODO: write the reference pandas code that sets result = {label: number}\nresult = {}"
        blocks.append("    {" + f'"id": "fl{i:02d}", "q": {q!r},\n     "ref": {ref!r},\n     "note": {note!r}' + "},")
    with open(out, "w", encoding="utf-8") as f:
        f.write("# Golden-case drafts made by  python eval.py --failures  (finish each ref, then move the\n"
                "# question into golden_sets.py under its dataset and run  python eval.py --selftest)\n"
                "FAILURE_DRAFTS = [\n" + "\n".join(blocks) + "\n]\n")
    return len(blocks)


def compare_runs(old: dict, new: dict) -> str:
    """two saved runs of the same dataset: what broke, what got fixed, what stayed the same, per question"""
    right = lambda g: g in ("exact", "close")
    a = {r["id"]: r for r in old.get("results", [])}
    b = {r["id"]: r for r in new.get("results", [])}
    groups = {"broke": [], "fixed": [], "still wrong": [], "still right": [], "only in one run": []}
    for qid in list(a) + [q for q in b if q not in a]:
        if qid not in a or qid not in b:
            groups["only in one run"].append(qid)
            continue
        ga, gb = a[qid]["grade"], b[qid]["grade"]
        key = ("still right" if right(gb) else "broke") if right(ga) else ("fixed" if right(gb) else "still wrong")
        groups[key].append(f"{qid} ({ga} -> {gb}" + (f": {b[qid]['detail'][:90]}" if key in ("broke", "still wrong") else "")
                           + ")")
    score = lambda rows: f"{sum(right(r['grade']) for r in rows)}/{len(rows)}"
    ma, mb = old.get("meta", {}), new.get("meta", {})
    lines = [f"# Compare: {old.get('dataset')} {ma.get('started')} -> {mb.get('started')}", "",
             f"Score: {score(old.get('results', []))} -> {score(new.get('results', []))}", ""]
    if old.get("dataset") != new.get("dataset"):
        lines += ["⚠️ Different datasets: the comparison means little.", ""]
    if ma.get("model") != mb.get("model"):
        lines += [f"Model: {ma.get('model')} -> {mb.get('model')} (a different model can explain changes)", ""]
    for name, items in groups.items():
        if items:
            lines += [f"**{name.capitalize()} ({len(items)})**"] + [f"- {x}" for x in items] + [""]
    if groups["broke"]:
        lines += ["Answers vary between runs: rerun the broken ones with --ids before deciding a change broke them.", ""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Offline evaluation of the Data Analyst Agent")
    p.add_argument("--dataset", choices=list(DATASETS) + ["all"], help="which golden set to run")
    p.add_argument("--file", help="path or URL of the data file (default: the one in golden_sets.py)")
    p.add_argument("--ids", nargs="*", help="only these question ids, e.g. tc01 tc05")
    p.add_argument("--model", help="Groq model (default: the agent's default)")
    p.add_argument("--clean", action="store_true", help="run the agent's cleaning first, and check it")
    p.add_argument("--clean-mode", choices=["hybrid", "model"], default="hybrid",
                   help="hybrid: fixed steps + recommended suggestions, no model call (default); "
                        "model: the model writes the cleaning code")
    p.add_argument("--judge", action="store_true", help="LLM wording judge, 1 extra call per answer")
    p.add_argument("--resume", help="a saved results .json: ask only the questions not finished yet")
    p.add_argument("--rescore", help="a saved results .json: re-grade it with no Groq calls")
    p.add_argument("--out", default="eval_results", help="folder for results (default eval_results)")
    p.add_argument("--selftest", action="store_true", help="test the harness itself, no Groq calls")
    p.add_argument("--self-check", choices=["on", "off"], default="on",
                   help="the small-model reviewer after the code runs (default on)")
    p.add_argument("--learn", action="store_true",
                   help="learn from logic mistakes (dev_lessons.py, separate from user memory)")
    p.add_argument("--log-score", action="store_true",
                   help="add this full run to SCORE_LOG.md even if the dataset is not unseen or was logged before")
    p.add_argument("--no-log", action="store_true", help="never add this run to SCORE_LOG.md")
    p.add_argument("--compare", nargs=2, metavar=("OLD.json", "NEW.json"),
                   help="two saved runs: what broke, what got fixed and what stayed the same (no Groq calls)")
    p.add_argument("--failures", help="failure_log.jsonl from the agent: write golden-case drafts (golden_drafts.py)")
    args = p.parse_args()

    if args.compare:
        runs = []
        for path in args.compare:
            with open(path, encoding="utf-8") as f:
                runs.append(json.load(f))
        print(compare_runs(*runs))
        return

    if args.failures:
        n = failures_to_golden(args.failures)
        print(f"{n} golden-case draft(s) written to golden_drafts.py")
        return

    if args.selftest:
        failures = selftest(args)
        print(f"\nSelf-test: {'all passed' if not failures else f'{failures} failed'}")
        sys.exit(1 if failures else 0)

    previous = None
    if args.resume or args.rescore:
        with open(args.resume or args.rescore, encoding="utf-8") as f:
            previous = json.load(f)
        args.dataset = previous["dataset"]
        args.file = args.file or previous.get("meta", {}).get("file")
        args.clean = args.clean or bool(previous.get("meta", {}).get("cleaning"))
        args.ids = args.ids or previous.get("meta", {}).get("ids")
    if not args.dataset:
        p.error("pick --dataset (or use --selftest, --resume, --rescore)")
    # "all" never includes unseen sets: their first run is the counted one and must be asked for by name
    names = [n for n, sp in DATASETS.items() if not sp.get("unseen")] if args.dataset == "all" else [args.dataset]
    if args.file and len(names) > 1:
        p.error("--file works with one --dataset at a time")
    for name in names:
        run_dataset(name, args, previous)


if __name__ == "__main__":
    main()
