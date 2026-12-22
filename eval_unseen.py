# Lock and check the unseen-data sets (golden_unseen.py + cleaning_cases_unseen.py). No model calls.
#
# Only the FIRST full run of an unseen set counts (eval.py writes that line in SCORE_LOG.md). For that to mean
# anything, the questions, answer keys, cleaning cases and data must be fixed BEFORE that run. --lock writes their
# hashes to unseen_lock.json; --check shows whether anything changed since. A set that changed after its lock
# is no longer the locked set: its run must not be quoted.
#
# Run (Anaconda Prompt, inside the agent folder):
#   python eval_unseen.py --check               before the counted runs: lock OK, every key and case runs
#   python eval_unseen.py --check --show-keys   the same, and print the answer keys
#   python eval_unseen.py --lock                only when a NEW month's sets are written: lock the new ones
#
# The counted runs themselves (one per day on the Groq free tier):
#   python eval.py --dataset unseen_bakery
#   python eval.py --dataset unseen_saudi_sales
#   python eval_cleaning.py --cases unseen_bakery_clean unseen_saudi_clean
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime

import pandas as pd

try:  # Arabic text in a Windows console
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
LOCK = os.path.join(HERE, "unseen_lock.json")
CACHE = os.path.join(HERE, "data", "unseen")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def set_sha(spec: dict) -> str:
    """the questions and the answer-key code, exactly as written"""
    qs = [{k: q.get(k) for k in ("id", "q", "ref", "kind", "pct", "tol", "close", "ordered")} for q in spec["questions"]]
    return _sha(json.dumps({"helpers": spec["helpers"], "questions": qs}, ensure_ascii=False, sort_keys=True).encode())


def case_sha(case: dict) -> str:
    """the dirty table, the right table and the faults of a cleaning case"""
    blob = json.dumps({"dirty": case["dirty"].astype(str).values.tolist(), "cols": [str(c) for c in case["dirty"].columns],
                       "truth": case["truth"].astype(str).values.tolist(), "faults": case["faults"],
                       "keep": [int(k) for k in case["keep"]]}, ensure_ascii=False, default=str)
    return _sha(blob.encode())


def local_copy(spec: dict) -> str:
    """download the pinned file's exact bytes once into data/unseen/ (eval.py itself reads the URL)"""
    import urllib.request
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, os.path.basename(spec["file"]).replace("%20", " "))
    if not os.path.exists(path):
        print(f"   downloading {spec['file']}")
        with urllib.request.urlopen(spec["file"], timeout=120) as r, open(path, "wb") as f:
            f.write(r.read())
    return path


def fingerprint(name: str, spec: dict) -> dict:
    from eval import compute_key
    from cleaning_cases_unseen import BY_SET
    path = local_copy(spec)
    with open(path, "rb") as f:
        data_sha = _sha(f.read())
    raw = pd.read_csv(path)
    keys = {q["id"]: compute_key(spec["helpers"], q, raw) for q in spec["questions"]}
    case = BY_SET[name](CACHE)
    return {"month": spec["month"], "field": spec["field"], "file": spec["file"], "rows": len(raw),
            "data_sha256": data_sha, "pandas": pd.__version__,
            "questions": len(spec["questions"]), "questions_sha256": set_sha(spec),
            "keys_sha256": _sha(json.dumps(keys, ensure_ascii=False, sort_keys=True, default=str).encode()),
            "cleaning_case": case["id"], "cleaning_sha256": case_sha(case)}


def read_lock() -> dict:
    if not os.path.exists(LOCK):
        return {}
    with open(LOCK, encoding="utf-8") as f:
        return json.load(f)


def check_lock(name: str, spec: dict) -> list:
    """what changed since the lock (empty list = nothing changed)"""
    lock = read_lock().get("sets", {}).get(name)
    if not lock:
        return [f"{name} is not locked"]
    now = fingerprint(name, spec)
    changed = [f"{k[:-7]} changed since the lock of {lock['locked']}"
               for k in ("data_sha256", "questions_sha256", "keys_sha256", "cleaning_sha256") if now[k] != lock[k]]
    if changed and now["pandas"] != lock.get("pandas") and "questions changed" not in " ".join(changed) \
            and "data changed" not in " ".join(changed):
        changed.append(f"(the lock was made with pandas {lock.get('pandas')}, you have {now['pandas']}: a key or "
                       "case hash can differ only because of that. The questions and data are unchanged, and git "
                       "history shows whether golden_unseen.py changed)")
    return changed


def lock_sets():
    from golden_unseen import UNSEEN
    lock = read_lock()
    lock.setdefault("note", "Hashes of the unseen sets, written before their first run. Do not edit by hand.")
    lock.setdefault("sets", {})
    for name, spec in UNSEEN.items():
        if name in lock["sets"]:
            print(f"[{name}] already locked on {lock['sets'][name]['locked']}: left as it is")
            continue
        fp = fingerprint(name, spec)
        fp["locked"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        lock["sets"][name] = fp
        print(f"[{name}] locked: {fp['questions']} questions, {fp['rows']} rows, cleaning case {fp['cleaning_case']}")
    with open(LOCK, "w", encoding="utf-8") as f:
        json.dump(lock, f, ensure_ascii=False, indent=2)


def check_sets(show_keys: bool = False) -> int:
    from eval import compute_key, key_text
    from eval_cleaning import AnyOf, score_case
    from cleaning_cases_unseen import BY_SET
    from golden_unseen import UNSEEN
    bad = 0
    for name, spec in UNSEEN.items():
        raw = pd.read_csv(local_copy(spec))
        print(f"\n[{name}] {len(raw)} rows · {spec['field']}")
        changed = check_lock(name, spec)
        print("   lock: " + ("OK, nothing changed" if not changed else "; ".join(changed)))
        bad += bool(changed)
        for q in spec["questions"]:
            try:
                k = compute_key(spec["helpers"], q, raw)
                if show_keys:
                    print(f"   {q['id']}: {key_text(k)}")
            except Exception as e:
                bad += 1
                print(f"   {q['id']}: KEY FAILED {type(e).__name__}: {e}")
        print(f"   {len(spec['questions'])} answer keys computed")
        case = BY_SET[name](CACHE)
        for pick in (0, -1):  # two perfect cleaners: one keeps text as written, one converts where allowed
            right = case["truth"].copy()
            for c in right.columns:
                right[c] = [v.values[pick] if isinstance(v, AnyOf) else v for v in right[c]]
            s = score_case(case, right)
            ok = s["fixed"] == s["faults"] and not s["damaged"] and not s["rows_off"]
            bad += not ok
            print(f"   cleaning case {case['id']} ({'keeps text' if pick == 0 else 'converts'}): a perfect cleaner "
                  f"scores fixed {s['fixed']}/{s['faults']}, damaged {s['damaged']}, rows off {s['rows_off']} -> "
                  f"{'OK' if ok else 'HARNESS PROBLEM ' + str(s['examples'][:3])}")
    print(f"\n{'All checks passed' if not bad else f'{bad} problem(s)'}")
    return bad


def main():
    p = argparse.ArgumentParser(description="Lock and check the unseen-data sets (no model calls)")
    p.add_argument("--check", action="store_true", help="lock unchanged, every answer key and cleaning case runs")
    p.add_argument("--show-keys", action="store_true", help="with --check: print the answer keys")
    p.add_argument("--lock", action="store_true", help="lock the sets that are not locked yet")
    args = p.parse_args()
    if args.lock:
        lock_sets()
    elif args.check:
        sys.exit(1 if check_sets(args.show_keys) else 0)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
