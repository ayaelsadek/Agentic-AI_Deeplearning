# The cleaning learning loop: learn from the cleaning eval's failures, with the same gate as learn_loop.py.
#
#   python clean_loop.py                       hybrid cleaning (the default, no model): failures -> proposals
#   python clean_loop.py --mode model          the model writes the cleaning: failures -> rules, verified
#   python clean_loop.py --mode model --budget 30
#   python clean_loop.py --rules               list the cleaning rules (no calls)
#   python learn_loop.py --cleaning [...]      the same, from learn_loop.py
#   python test_clean_loop.py                  the whole loop with a fake model: no API quota
#
# What happens, in order:
#   1. RUN       every cleaning case that may be learned from (eval_cleaning.py). Held-out cases are NEVER used
#                until their first run is counted in SCORE_LOG.md: they measure, they do not teach.
#   2. DIAGNOSE  each failing case already has failure classes from fixed code (missed_trim, dropped_good_rows,
#                damaged_cells ...). A system failure (no model answered) is never a lesson.
#   3. RULE      (mode model) each class becomes a candidate rule from a fixed template, shown in the cleaning
#                prompt and in its retries. (mode hybrid) there is no prompt to teach: the class goes straight to a
#                proposal for a change in cleaning.py, for a person.
#   4. VERIFY    the failed case again with the rule (that class must be gone and the case must pass), then up to
#                2 cases that passed (they must still pass). Pass -> active. Otherwise -> rejected. About 3-6 calls.
#   5. TRACK     an active rule on later runs: case passed -> helped; same class again -> repeated. Shown twice with
#                the same mistake and never helped -> rejected.
#   6. PROMOTE   helped 3+ times -> proposals/clean_<class>.md with the evidence, for a person to turn into fixed
#                code in cleaning.py (or a change in CLEAN_PROMPT).
#   7. REPORT    eval_results/clean_loop_<mode>_<time>.md
#
# The loop never edits cleaning.py, data_analyst_agent.py or the cases. Rules live in learned_clean_rules.json
# (or LEARNED_CLEAN_RULES_FILE); the app never loads them, like learn_loop.py's rules.
import argparse
import json
import os
import sys
import time
from datetime import datetime

import eval_cleaning as ec

PROMOTE_AFTER = 3
DROP_AFTER = 2
SYSTEM = {"cleaning_failed_system"}

# one rule per failure class, written for the cleaning prompt
TEMPLATES = {
    "missed_trim": "Trim spaces in EVERY text column: clean[col] = merge_case_variants(clean[col]) also trims, "
                   "so run it on all text columns, not only the ones with case problems.",
    "missed_case_variant": "Values that differ only by letter case ('Yes' / 'yes' / 'YES') are one value: run "
                           "merge_case_variants on every text column; it keeps the most common spelling as written.",
    "missed_placeholder": "Words like '-', 'N/A', 'not rated' in a column that is otherwise numbers mean 'no value': "
                          "set those cells to missing (NaN); never fill them with a number.",
    "missed_column_name": "Strip spaces from every column name first: clean.columns = [str(c).strip() for c in clean.columns].",
    "missed_duplicates": "Remove exact copies of a row when a column NAMED as an id (customerID, order_no...) repeats "
                         "with identical values: the same record twice.",
    "dropped_good_rows": "Keep rows that repeat exactly when no column named as an id is unique: they can be real "
                         "(the same item ordered twice in one order). Only drop copies of a unique id; never drop "
                         "rows for a blank value.",
    "damaged_cells": "Change only the values you fix: never upper/lower/title-case a column, never rewrite Arabic "
                     "letters (أ/ا, ة/ه, ى/ي), never convert or split text like '5000-8000 /month' or '$ 913', "
                     "never fill or invent values.",
    "lost_column": "Never drop or rename a column (only strip the spaces around its name).",
    "missed_total_row": "A row that says Total / الإجمالي and whose numbers are the sum of the rows above is not data: "
                        "remove it (a product that is only NAMED Total stays).",
    "missed_header_row": "When most column names are 'Unnamed: n', the real names are in one of the first rows: use that "
                         "row as the column names and drop the title above it.",
    "missed_empty_row": "Remove rows where every cell is empty.",
    "warning_kept": "Your cleaning changed values it should not (see the warning): change only trimmed spaces, "
                    "letter-case variants and exact copies of an id.",
    "cleaning_failed": "Return ONE ```python block that defines `clean` (a DataFrame) and `log` (a list of dicts), "
                       "using only pandas, numpy and the loaded helpers.",
}
FIXED_CODE_HINTS = {  # what a proposal suggests for cleaning.py (hybrid) or CLEAN_PROMPT (model)
    "missed_trim": "cleaning.safe_steps: trim every text column (check the column type test covers this table)",
    "missed_case_variant": "cleaning.safe_steps: merge_case_variants on every text column",
    "missed_placeholder": "cleaning._placeholders: recognise this word, or recommend the suggestion for this column",
    "missed_column_name": "cleaning.safe_steps: the column-name trim (a name clash makes it skip)",
    "missed_duplicates": "cleaning._unique_ids: this id column was not recognised (name or uniqueness)",
    "dropped_good_rows": "never drop repeats without a unique id: in hybrid it is a suggestion; in CLEAN_PROMPT rule 2 "
                         "still says to drop every exact duplicate",
    "damaged_cells": "find which step changed the cells in the examples and narrow it",
    "lost_column": "no step may drop a column",
    "missed_total_row": "cleaning.total_rows: this total word or layout was not recognised",
    "missed_header_row": "cleaning.header_suggestion: this title layout was not recognised",
    "missed_empty_row": "cleaning.empty_rows: a cell that looks empty was not counted as empty",
    "warning_kept": "the model's cleaning kept a warning after its last fix try",
    "cleaning_failed": "the cleaning step itself failed",
}


class CleanRuleBook:
    def __init__(self, path: str = None):
        self.path = path or os.getenv("LEARNED_CLEAN_RULES_FILE", "learned_clean_rules.json")
        self.rules = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                self.rules = {r["id"]: r for r in json.load(f)}

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(list(self.rules.values()), f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)

    def candidate(self, cls: str, failure: dict) -> dict:
        rid, now = "clean:" + cls, time.strftime("%Y-%m-%d %H:%M:%S")
        r = self.rules.get(rid)
        if r is None:
            r = self.rules[rid] = {"id": rid, "cls": cls, "text": TEMPLATES[cls], "status": "candidate",
                                   "failures": [], "verify": [], "shown": 0, "helped": 0, "repeated": 0,
                                   "promoted": None, "created": now, "updated": now}
        r["failures"] = (r["failures"] + [failure])[-10:]
        r["updated"] = now
        return r

    def shown(self, force=()) -> list:
        return [r for r in self.rules.values() if r["status"] == "active" or r["id"] in force]

    def prompt_text(self, force=()) -> str:
        rules = self.shown(force)
        if not rules:
            return ""
        return ("\n\n## Rules learned from earlier cleaning mistakes (follow them)\n"
                + "\n".join(f"- {r['text']}" for r in rules) + "\n")


def learnable_cases(data_dir=None, ids=None) -> tuple:
    """(cases the loop may use, ids of held-out cases kept out because their first run is not counted yet)"""
    import score_log
    cases, locked = [], []
    for c in ec.build_cases(data_dir, ids):
        if c.get("held_out") and not score_log.counted("cleaning", c["id"]):
            locked.append(c["id"])
        else:
            cases.append(c)
    return cases, locked


def model_cleaner(book: CleanRuleBook, agent=None, force=()):
    """the agent's model cleaning with the book's rules in the cleaning prompt and in every retry"""
    from data_analyst_agent import CLEAN_QUESTION, DataAnalystAgent
    a = agent or DataAnalystAgent()
    a.memory = None
    orig_text, orig_retry = a.lesson_text, getattr(a, "retry_lessons", None)

    def lesson_text(question, step, *args, **kw):
        base = orig_text(question, step, *args, **kw) or ""
        return base + (book.prompt_text(force) if question == CLEAN_QUESTION and step == "code" else "")

    def retry_lessons(clean: bool = False, *args, **kw):
        base = orig_retry(clean, *args, **kw) if orig_retry else ""
        return (base or "") + (book.prompt_text(force) if clean else "")
    a.lesson_text = lesson_text
    if orig_retry:
        a.retry_lessons = retry_lessons

    def run(path: str) -> dict:
        a.load_data(path, "csv")
        a.llm_calls = 0
        c = a.clean_data(mode="model")
        return {"status": c.get("status"), "clean": a.df if c.get("status") == "OK" else None,
                "calls": getattr(a, "llm_calls", 0), "log": c.get("log") or [], "code": c.get("code") or "",
                "error": c.get("error"), "system": c.get("system"), "daily_limit": c.get("daily_limit")}
    return run


class CleanLoop:
    def __init__(self, mode: str = "hybrid", book: CleanRuleBook = None, cleaner_factory=None, data_dir=None,
                 ids=None, budget: int = 40, out_dir: str = "eval_results", proposals_dir: str = "proposals",
                 log=print):
        self.mode, self.book = mode, book or CleanRuleBook()
        self.cases, self.locked = learnable_cases(data_dir, ids)
        self.factory = cleaner_factory or self._default_factory
        self.budget, self.out_dir, self.proposals_dir, self.log = budget, out_dir, proposals_dir, log
        self.calls = 0
        self.report = {"mode": mode, "started": datetime.now().strftime("%Y-%m-%d %H:%M"), "rows": [], "failures": [],
                       "verify": [], "promoted": [], "proposals": [], "skipped": [], "locked": self.locked}

    def _default_factory(self, force=()):
        if self.mode == "hybrid":
            return ec.agent_cleaner(mode="hybrid")
        return model_cleaner(self.book, force=force)

    def run_case(self, case, force=()):
        r = ec.run_case(case, self.factory(force))
        self.calls += int(r.get("calls") or 0)
        return r

    # ---- 1-3
    def run(self) -> dict:
        new = {}
        shown = [r["id"] for r in self.book.shown()] if self.mode == "model" else []
        for case in self.cases:
            r = self.run_case(case)
            self.report["rows"].append(r)
            self.log(f"  {case['id']:<18} {'pass' if r['passed'] else 'FAIL'} {r.get('classes') or ''}")
            self.track(shown, r)
            if r.get("daily_limit"):
                self.report["skipped"].append("stopped: daily model limit")
                break
            if r["passed"]:
                continue
            for cls in r.get("classes") or {}:
                if cls == "cleaning_failed" and r.get("system"):
                    continue  # no model answered: a system failure, never a lesson
                failure = {"case": case["id"], "cls": cls, "examples": r.get("examples", [])[:3],
                           "code": (r.get("code") or "")[:1500]}
                self.report["failures"].append(failure)
                if cls not in TEMPLATES:
                    continue
                if self.mode == "hybrid":
                    self.report["proposals"].append(failure)
                    continue
                rule = self.book.candidate(cls, failure)
                if rule["status"] != "active":
                    new[rule["id"]] = rule
        self.book.save()
        return new

    # ---- 5
    def track(self, shown_ids, row):
        for rid in shown_ids:
            r = self.book.rules.get(rid)
            if not r or r["status"] != "active":
                continue
            r["shown"] += 1
            if row["passed"]:
                r["helped"] += 1
            elif r["cls"] in (row.get("classes") or {}):
                r["repeated"] += 1
                if r["helped"] == 0 and r["repeated"] >= DROP_AFTER:
                    r["status"], r["why"] = "rejected", "shown twice, same mistake both times, never helped"

    # ---- 4
    def verify(self, rule: dict) -> bool:
        ev = {"when": time.strftime("%Y-%m-%d %H:%M"), "failed": [], "regression": []}
        by_id = {c["id"]: c for c in self.cases}
        failed_ids = list(dict.fromkeys(f["case"] for f in rule["failures"][-2:] if f["case"] in by_id))
        for cid in failed_ids:
            if self.calls >= self.budget:
                ev["stopped"] = "budget"
                break
            r = self.run_case(by_id[cid], force={rule["id"]})
            ev["failed"].append({"case": cid, "passed": r["passed"], "classes": r.get("classes") or {}})
        fixed = bool(ev["failed"]) and all(x["passed"] and rule["cls"] not in x["classes"] for x in ev["failed"])
        broke = []
        if fixed:
            passing = [r["id"] for r in self.report["rows"] if r["passed"]][:2]
            for cid in passing:
                if self.calls >= self.budget:
                    ev["stopped"] = "budget"
                    break
                r = self.run_case(by_id[cid], force={rule["id"]})
                ev["regression"].append({"case": cid, "passed": r["passed"]})
                if not r["passed"]:
                    broke.append(cid)
        if ev.get("stopped") and not (fixed and ev["regression"]):
            rule["verify"] = (rule["verify"] + [ev])[-5:]
            self.report["verify"].append({"rule": rule["id"], "result": "not finished (budget)", **ev})
            return False
        keep = fixed and not broke
        rule["status"] = "active" if keep else "rejected"
        rule["why"] = ("fixed the failed case, no regression" if keep else
                       "did not fix the failed case" if not fixed else f"broke {', '.join(broke)}")
        if keep:
            rule["helped"] += len(ev["failed"])
        rule["verify"] = (rule["verify"] + [ev])[-5:]
        rule["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.report["verify"].append({"rule": rule["id"], "result": rule["status"], "why": rule["why"], **ev})
        return keep

    # ---- 6
    def promote(self) -> list:
        out = []
        os.makedirs(self.proposals_dir, exist_ok=True)
        for r in self.book.rules.values():
            if r["status"] != "active" or r["helped"] < PROMOTE_AFTER or r.get("promoted"):
                continue
            path = os.path.join(self.proposals_dir, r["id"].replace(":", "_") + ".md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(proposal_text(r["cls"], r["failures"], f"active rule, helped {r['helped']} times, "
                                                               f"shown {r['shown']}", r["text"]))
            r["promoted"] = path
            out.append(path)
        if self.mode == "hybrid":  # no prompt to teach: each failure class is a proposal for cleaning.py
            by_cls = {}
            for f in self.report["proposals"]:
                by_cls.setdefault(f["cls"], []).append(f)
            for cls, fails in by_cls.items():
                path = os.path.join(self.proposals_dir, f"clean_hybrid_{cls}.md")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(proposal_text(cls, fails, "hybrid cleaning, seen in this run"))
                out.append(path)
        self.book.save()
        self.report["promoted"] = out
        return out

    # ---- 7
    def write_report(self) -> str:
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, f"clean_loop_{self.mode}_{datetime.now().strftime('%Y%m%d-%H%M')}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(report_text(self.report, self.book, self.calls, self.budget))
        return path

    def cycle(self) -> str:
        new = self.run()
        for rid, rule in new.items():
            if self.calls >= self.budget:
                self.report["skipped"].append(f"{rid}: not verified (budget of {self.budget} calls used)")
                continue
            self.log(f"verifying {rid} ...")
            self.verify(rule)
        self.book.save()
        self.promote()
        return self.write_report()


def proposal_text(cls: str, failures: list, status: str, rule_text: str = "") -> str:
    lines = [f"# DRAFT proposal: cleaning class \"{cls}\"", "",
             "Status: waiting for review. Nothing here is in the agent yet.", f"Seen as: {status}.", ""]
    if rule_text:
        lines += [f"> {rule_text}", ""]
    lines += [f"Suggested change: {FIXED_CODE_HINTS.get(cls, 'a fixed step in cleaning.py')}.", "", "## Evidence", ""]
    for f in failures[-10:]:
        lines.append(f"- case {f['case']}: " + "; ".join(map(str, f.get("examples") or []))[:300])
    lines += ["", "## Draft test (test_eval_cleaning.py)", "", "```python",
              f"def test_{cls}_fixed():",
              f"    case = _by_id(ec.build_cases(ids=[{failures[-1]['case']!r}]))[{failures[-1]['case']!r}]",
              "    r = ec.run_case(case, ec.agent_cleaner(mode=\"hybrid\"))",
              f"    assert {cls!r} not in r[\"classes\"], r[\"examples\"]", "```", ""]
    return "\n".join(lines)


def report_text(rep: dict, book: CleanRuleBook, calls: int, budget: int) -> str:
    rows = rep["rows"]
    lines = [f"# Cleaning learning loop ({rep['mode']}, {rep['started']})", "",
             f"Cases passed {sum(r['passed'] for r in rows)}/{len(rows)} · model calls about {calls} (budget {budget})", ""]
    if rep["locked"]:
        lines += [f"Held out, not used until their first run is in SCORE_LOG.md: {', '.join(rep['locked'])}", ""]
    lines += ["## Failures", "", "| Case | Class | Example |", "|---|---|---|"]
    lines += [f"| {f['case']} | {f['cls']} | {'; '.join(map(str, f['examples']))[:160].replace('|', '/')} |"
              for f in rep["failures"]] or ["| none | | |"]
    lines += ["", "## Rules verified this run", ""]
    for v in rep["verify"]:
        lines.append(f"- **{v['rule']}: {v['result']}** — {v.get('why', '')}. Failed case again: "
                     f"{[(x['case'], x['passed']) for x in v['failed']]}; regression: "
                     f"{[(x['case'], x['passed']) for x in v['regression']]}")
    if not rep["verify"]:
        lines.append("- none" + (" (hybrid cleaning has no prompt to teach: failures become proposals)"
                                 if rep["mode"] == "hybrid" else ""))
    lines += ["", "## Proposals waiting for review", ""] + ([f"- {p}" for p in rep["promoted"]] or ["- none"])
    if rep["skipped"]:
        lines += ["", "## Skipped", ""] + [f"- {s}" for s in rep["skipped"]]
    lines += ["", "## All cleaning rules", "", "| Rule | Status | Shown | Helped | Repeated | Why |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['status']} | {r['shown']} | {r['helped']} | {r['repeated']} | {r.get('why', '')} |"
              for r in book.rules.values()] or ["| none | | | | | |"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="The cleaning learning loop")
    p.add_argument("--mode", choices=["hybrid", "model"], default="hybrid",
                   help="hybrid: the default cleaning, failures become proposals (no calls); model: rules, verified")
    p.add_argument("--cases", nargs="*", help="only these case ids")
    p.add_argument("--data-dir", help="folder with the cleaning eval's data files")
    p.add_argument("--budget", type=int, default=40, help="stop verifying after about this many model calls")
    p.add_argument("--rules", action="store_true", help="list the cleaning rules (no calls)")
    args = p.parse_args(argv)
    book = CleanRuleBook()
    if args.rules:
        for r in book.rules.values():
            print(f"{r['id']:<28} {r['status']:<10} shown {r['shown']} helped {r['helped']} repeated {r['repeated']}  {r.get('why', '')}")
        return 0
    loop = CleanLoop(args.mode, book, data_dir=args.data_dir, ids=args.cases, budget=args.budget)
    if loop.locked:
        print(f"held out (first run not counted yet): {', '.join(loop.locked)}")
    path = loop.cycle()
    print(f"\nReport: {path}\nCalls used: about {loop.calls}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
