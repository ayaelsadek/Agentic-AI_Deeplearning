# The question flow of DataAnalystAgent: agent.ask() runs this graph (the only flow, used by the app,
# make_demo, eval and the tests).
#
#   START -> route --(no data)----------------------> general -> END
#                  --(report request)---------------> report  -> END
#                  --(analysis)--> write_code -> run_code --(error, attempts left)--> fix_code -> run_code
#                                                         --(answered in words)----> words    -> END
#                                                         --(still error)----------> failed   -> END
#                                                         --(ok)--> check -> self_check -> explain -> END
#   fix_code = one rung of the error ladder (agent.fix_prompt): 1 error + traceback, 2 (same error
#           again) + a targeted hint, 3 (last try) rewrite from scratch; then failed = an honest
#           plain-language stop with a narrower question. Every error is logged (agent.log_failure).
#   check = the fixed helper check (agent.helper_check): code that ran but did by hand what a tested
#           helper does better gets ONE retry; the first answer is kept if the retry fails
#   self_check = a small model reviews question + code + result (agent.confidence_check): low confidence
#           gets one fix retry, still low -> the answer opens with a low-confidence notice
#   explain = writes the answer, then the fixed wording check (answer_checks.wording_checks) rewrites
#           it ONCE when it claims more than the numbers show
#
# usage:
#   from data_analyst_agent import DataAnalystAgent
#   from agent_graph import build_graph
#   agent = DataAnalystAgent(); agent.load_data("data/x.csv", "csv")
#   graph = build_graph(agent)
#   r = graph.invoke({"question": "What is the churn rate?"})["answer"]   # same dict as agent.ask()
from typing import Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from data_analyst_agent import (GENERAL_PROMPT, REPORT_PATTERN, LLMError, DailyLimitError,
                                failure_message)


class State(TypedDict, total=False):
    question: str
    route: str              # general / report / analysis
    response: str           # last raw model reply
    code: Optional[str]
    output: Optional[str]
    error: Optional[str]
    attempts: int           # number of fixes done
    tries: list             # failed runs so far: {"rung", "error", "code"} (the error ladder)
    verdict: Optional[dict] # the self-check reviewer's verdict (confidence high/medium/low)
    answer: dict            # final result, same keys as agent.ask()


def build_graph(agent):
    # ---------- nodes: each one reads the state and returns only what it changes ----------
    def route(s: State):
        agent.add_to_history("user", s["question"])
        if agent.df is None:
            return {"route": "general"}
        if REPORT_PATTERN.search(s["question"]):
            return {"route": "report"}
        return {"route": "analysis", "attempts": 0, "tries": []}

    def general(s: State):
        with agent.using("explain"):
            text = agent.generate(GENERAL_PROMPT.format(language=agent.answer_language(s["question"])), s["question"])
        agent.add_to_history("assistant", text)
        return {"answer": {"type": "text", "explanation": text}}

    def report(s: State):
        return {"answer": {"type": "report", "explanation": agent.report(s["question"])}}

    def write_code(s: State):
        system = agent.code_prompt(s["question"])  # core rules + only the groups this question needs
        return {"response": agent.generate(system, s["question"], temperature=0.1)}

    def run_code(s: State):
        code, output, error = agent.execute_code(s["response"])
        return {"code": code, "output": output, "error": error}

    def fix_code(s: State):  # one rung of the error ladder (agent.fix_prompt)
        system, rung = agent.fix_prompt(s["question"], s["code"], s["error"], s["tries"])
        # the same code as the failed one goes to the next model at once (agent.retry_response, no extra run)
        return {"response": agent.retry_response("error", system, s["question"], s["code"]),
                "attempts": s["attempts"] + 1,
                "tries": s["tries"] + [{"rung": rung, "error": s["error"], "code": s["code"]}]}

    def check(s: State):  # fixed step: always runs before explain
        code, output, attempts = agent.helper_check(s["question"], s["code"], s["output"], s["attempts"])
        return {"code": code, "output": output, "attempts": attempts}

    def self_check(s: State):  # fixed step: a small model flags a result that does not answer the question
        code, output, attempts, verdict = agent.confidence_check(s["question"], s["code"], s["output"], s["attempts"])
        return {"code": code, "output": output, "attempts": attempts, "verdict": verdict}

    def words(s: State):  # the model answered without code
        agent.add_to_history("assistant", s["response"])
        return {"answer": {"type": "text", "explanation": s["response"]}}

    def failed(s: State):
        q, code, error, n = s["question"], s["code"], s["error"], s["attempts"] + 1
        if s.get("tries"):
            agent.log_failure(q, s["tries"], code, error)
        agent.record_step({"question": q, "status": "FAILED", "code": code,
                           "result": error.strip().splitlines()[-1]})
        agent.add_to_history("assistant", f"```python\n{code}\n```\n\nFAILED: {error}")
        return {"answer": {"type": "analysis", "status": "FAILED", "code": code, "result": error,
                           "explanation": failure_message(error, n, agent.df, agent.answer_language(q)),
                           "chart": None, "attempts": n}}

    def explain(s: State):
        q, code, output = s["question"], s["code"], s["output"]
        if s.get("tries"):
            agent.log_failure(q, s["tries"], code, None)
        from answer_checks import says_cannot
        if says_cannot(agent.last_struct):  # cannot be answered: no unasked chart next to the refusal
            agent.last_chart = None
        agent.record_step({"question": q, "status": "OK", "code": code, "result": output,
                           "chart": agent.last_chart})
        text, wording = agent.explain_with_check(q, code, output, s.get("verdict"))  # + the fixed wording check
        agent.steps[-1]["explanation"] = text
        if getattr(agent, "last_gated", False):  # not reliable: no chart, not ticked for the report, no 👍 memory
            agent.last_chart = None
            agent.steps[-1].update(status="LOW", chart=None)
        agent.add_to_history("assistant", f"```python\n{code}\n```\n\n{output}\n\n{text}")
        return {"answer": {"type": "analysis", "status": "OK", "code": code, "result": output,
                           "explanation": text, "chart": agent.last_chart, "attempts": s["attempts"] + 1,
                           "wording": wording, "confidence": s.get("verdict"),
                           "comparisons": agent.comparisons(code),
                           "reliable": not getattr(agent, "last_gated", False)}}

    # ---------- decisions (conditional edges) ----------
    def after_route(s: State):
        return s["route"]

    def after_run(s: State):
        if s["error"] and s["attempts"] < agent.max_fix_attempts:
            return "fix_code"
        if s["code"] is None:
            return "words"
        return "failed" if s["error"] else "check"

    # ---------- wiring ----------
    g = StateGraph(State)
    for name, fn in [("route", route), ("general", general), ("report", report),
                     ("write_code", write_code), ("run_code", run_code), ("fix_code", fix_code),
                     ("check", check), ("self_check", self_check), ("words", words), ("failed", failed), ("explain", explain)]:
        g.add_node(name, fn)

    g.add_edge(START, "route")
    g.add_conditional_edges("route", after_route,
                            {"general": "general", "report": "report", "analysis": "write_code"})
    g.add_edge("write_code", "run_code")
    g.add_conditional_edges("run_code", after_run, ["fix_code", "words", "failed", "check"])
    g.add_edge("fix_code", "run_code")
    g.add_edge("check", "self_check")
    g.add_edge("self_check", "explain")
    for end in ("general", "report", "words", "failed", "explain"):
        g.add_edge(end, END)
    return g.compile()


def ask_graph(agent, graph, question: str) -> dict:
    """kept for app.py / app_gradio.py / make_demo.py: the same as agent.ask(question), which runs this graph
    (one flow for the app, eval and the tests). `graph` is used as the agent's graph."""
    agent._graph = graph
    return agent.ask(question)
