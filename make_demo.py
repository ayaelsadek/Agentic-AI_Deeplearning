# Makes the "👀 See example answers (free)" button in app.py work.
# Run it ONCE with your key; it asks a few questions, keeps only the good answers and saves them,
# so visitors can see real results without a key and without spending your Groq limit.
#
#   python make_demo.py data/internshala_dataset.csv
#   python make_demo.py data/internshala_dataset.csv --model openai/gpt-oss-20b
#   python make_demo.py data/internshala_dataset.csv --learn     also learn from logic mistakes (dev_lessons.py)
#   python make_demo.py data/internshala_dataset.csv --only 1     run question 1 only (or --only 1,3): its new
#        answer replaces the old one in demo/answers.json; the other answers and charts stay as they are
#
# Creates:  demo/data.csv, demo/answers.json, demo/charts/*.png   (commit the demo/ folder)
# Low-confidence answers are dropped automatically (listed at the end). Still read each answer in
# demo/answers.json before you publish it: delete any item that is wrong.
import json
import os
import shutil
import sys

from agent_graph import ask_graph, build_graph
from data_analyst_agent import DataAnalystAgent

QUESTIONS = [
    "Which 10 cities have the most internships, and what is the median monthly stipend in each?",
    "ارسم رسم بياني أفقي لأعلى 15 مهارة مطلوبة مرتبة من الأكبر للأصغر.",
    "What share of internships are work from home, and how does their median stipend compare with the rest?",
    "Plot the median monthly stipend by internship duration in months.",
    "How will internship stipends change over the next 12 months?",  # shows the agent refuses to guess
]


def main():
    args = sys.argv[1:]
    model = None
    if "--model" in args:
        i = args.index("--model")
        model = args[i + 1]
        del args[i:i + 2]
    only = None
    if "--only" in args:
        i = args.index("--only")
        try:
            only = sorted({int(x) for x in args[i + 1].split(",") if x.strip()})
        except (IndexError, ValueError):
            sys.exit("--only needs question numbers, e.g. --only 1 or --only 1,3")
        if not only or min(only) < 1 or max(only) > len(QUESTIONS):
            sys.exit(f"--only: question numbers go from 1 to {len(QUESTIONS)}")
        del args[i:i + 2]
    learn = "--learn" in args
    args = [a for a in args if a != "--learn"]
    if not args:
        sys.exit("usage: python make_demo.py <data.csv> [--model MODEL] [--learn] [--only 1,3]")
    path = args[0]

    agent = DataAnalystAgent(language="Auto", **({"model": model} if model else {}))
    print(agent.load_data(path, "csv"))
    if agent.df is None:
        sys.exit("could not load the data")
    if learn:
        try:
            print("lessons:", agent.enable_lessons())
        except Exception as e:  # a wrong key: say so, and run without lessons
            print(f"lessons: OFF ({e})")
    agent.models_used = {}
    c = agent.clean_data()
    print("cleaning:", c["status"])
    if learn:
        from data_analyst_agent import CLEAN_QUESTION
        lessons = agent.finish_lessons(CLEAN_QUESTION, {"status": c["status"], "code": c.get("code")})
        if lessons:
            print("  lessons:", {k: len(v) if isinstance(v, list) else v for k, v in lessons.items()})
    print("  models used:", agent.models_used.get("code"))  # always: a fallback model writes other code
    if c["status"] != "OK":  # the reason, and the last code it tried; the questions run on the raw data
        for line in c.get("try_errors", []):  # why each try of the cleaning code failed
            print("  ", line)
        print("  cleaning error:", str(c.get("error", ""))[-1500:])
        if c.get("system"):  # no model could answer: answers on raw data would only use up what is left
            sys.exit("\nSTOPPED: cleaning failed because no model could answer (limits, overloaded or slow "
                     "models), not because of its code. Run again later; python llm_router.py --check shows "
                     "which models answer now.")
    else:
        print(f"  rows {c['rows_before']} -> {c['rows_after']}")
    graph = build_graph(agent)

    old = {}  # with --only: the answers already in demo/answers.json, kept for the questions not run
    if only:
        try:
            with open("demo/answers.json", encoding="utf-8") as f:
                old = {it["q"]: it for it in json.load(f).get("items", [])}
        except FileNotFoundError:
            print("  no demo/answers.json yet: only the questions you named will be in it")
    else:
        shutil.rmtree("demo", ignore_errors=True)
    os.makedirs("demo/charts", exist_ok=True)
    shutil.copy(path, "demo/data.csv")
    new, dropped = {}, []
    for qi, q in enumerate(QUESTIONS, 1):
        if only and qi not in only:
            continue
        print("\n?", q)
        r = ask_graph(agent, graph, q)
        if learn:
            lessons = agent.finish_lessons(q, r)
            if lessons:
                print("  lessons:", {k: len(v) if isinstance(v, list) else v for k, v in lessons.items()})
        if r.get("status") != "OK":
            print("  skipped:", r.get("status"), str(r.get("explanation", ""))[:150])
            print("  error:", str(r.get("result", "")).strip()[-400:])  # the real reason
            if r.get("daily_limit"):
                break
            continue
        conf = (r.get("confidence") or {}).get("confidence")
        if r.get("reliable") is False or conf == "low":  # a visitor would read it as a real answer
            print(f"  DROPPED (confidence {conf}): {(r.get('confidence') or {}).get('reason', '')[:200]}")
            dropped.append(q)
            continue
        chart_file = f"demo/charts/{qi}.png"  # named by question number, so --only replaces the right one
        old_chart = ((old.get(q) or {}).get("r") or {}).get("chart")
        if old_chart and os.path.exists(old_chart):
            os.remove(old_chart)
        if r.get("chart") and os.path.exists(r["chart"]):
            shutil.copy(r["chart"], chart_file)
            r["chart"] = chart_file
        keep = ("type", "status", "code", "result", "explanation", "chart", "attempts", "models", "confidence")
        new[q] = {"q": q, "r": {k: r[k] for k in keep if k in r}}
        print("  ok:", r["explanation"][:150])
        print("  models:", r.get("models"))

    # question order; a question not run (or dropped this time) keeps its old answer
    items = [new.get(q) or old.get(q) for q in QUESTIONS if new.get(q) or old.get(q)]
    for q in dropped:
        if q in old:
            print("  kept the OLD answer of:", q)
    with open("demo/answers.json", "w", encoding="utf-8") as f:
        json.dump({"data": "demo/data.csv", "items": items}, f, ensure_ascii=False, indent=2)
    print(f"\nKept {len(items)} of {len(QUESTIONS)} answers in demo/answers.json.")
    for q in dropped:
        print("  dropped (low confidence, not published):", q)
    if learn:
        print("\n" + agent.lessons.summary())
    print(f"\nSaved {len(items)} answers to demo/answers.json. Read them before you publish.")


if __name__ == "__main__":
    main()
