"""
main.py — The Composition Root (the "pass", where the dish goes out).

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
Wires the five layers together and runs the agent. It registers a few tools,
builds the LLM + registry + state + sandbox, hands them to the Agent, and runs
either a fixed demo scenario (one-shot) or an interactive prompt loop. It prints
every step with a timestamp so you can watch perceive->think->act->observe.

Restaurant analogy: the pass — the counter where all the stations come together
and the finished plate goes out to the customer. main.py owns no cooking logic;
it just assembles the kitchen and calls "service".

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
This is your deployment/composition layer: Bicep/Terraform + the app entrypoint
that injects dependencies (which model endpoint, which DB, which tool gateway).
In prod the wiring is config-driven and per-environment, not hardcoded here.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
Config-driven dependency injection deployed on Cloud Run or GKE, expressed as an
ADK app definition that declares which model, tools, and memory backend each
agent uses — rather than wiring them imperatively in a main(). DeepMind has no
single main(): each request hits a handler that resolves dependencies from
service discovery, runs one turn, and returns the worker to the pool.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- There's no single main(). The entrypoint is a server handler per request that
  resolves dependencies from config/service-discovery and runs ONE turn, then
  returns the pod to the pool.
- The fixed demo becomes integration/eval suites; the interactive loop becomes
  an API. The ScriptedLLM below is exactly how you'd write a deterministic eval
  — pin the model's decisions so you test the LOOP, not the model.

================================================================================
## INTERVIEW ANGLE
================================================================================
Point out the dependency injection: nothing above main knows which model, DB, or
sandbox it got — that's what makes the platform testable and vendor-neutral. The
ScriptedLLM is the tell of someone who's tested agents: to test orchestration you
must make the model deterministic, otherwise you're testing the model's mood.
"""

import ast
import operator
import sys
from datetime import datetime

import sandbox
from agent import Agent
from llm import LLM
from state import State
from tools import ToolRegistry

# ---- tool handlers ----------------------------------------------------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg}


def _calc(expression):
    def ev(n):
        if isinstance(n, ast.Constant):  return n.value
        if isinstance(n, ast.BinOp):     return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp):   return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")
    return {"expression": expression, "value": ev(ast.parse(expression, mode="eval").body)}


def _fetch_url(url):
    return {"url": url, "status": 200, "body": f"<dummy payload for {url}>"}


def build_registry():
    r = ToolRegistry()
    r.register("calculator", "Evaluate an arithmetic expression.",
               {"expression": "arithmetic string e.g. '47*89'"}, _calc)
    r.register("fetch_url", "Fetch a URL (returns simulated data).",
               {"url": "the URL to fetch"}, _fetch_url)
    r.register("run_code", "Run a short Python snippet in an isolated sandbox.",
               {"code": "python source to execute"},
               lambda code: sandbox.submit_code(code), auth_enabled=True)
    return r


# ---- deterministic model for the demo (tests the LOOP, not the model) -------
class ScriptedLLM:
    def __init__(self, decisions):
        self._d, self._i = decisions, 0

    def decide(self, system, messages):
        if self._i >= len(self._d):
            return {"action": "final_answer", "answer": "Done."}
        d = self._d[self._i]
        self._i += 1
        return d


def _ts():
    return datetime.now().strftime("%H:%M:%S")


def _tracer(event, payload):
    if event == "llm_decision":
        a = payload.get("action")
        extra = payload.get("tool") if a == "tool_call" else "(answer ready)"
        print(f"  [{_ts()}] THINK  -> {a}: {extra}")
    elif event == "tool_result":
        print(f"  [{_ts()}] ACT    -> {payload['tool']} => {payload['result']}")
    elif event == "resume":
        print(f"  [{_ts()}] RESUME <- turn {payload['turn']}, {payload['steps_done']} steps already done")
    elif event == "final":
        print(f"  [{_ts()}] ANSWER -> {payload}")


def run_demo(live=False):
    mode = "LIVE local model" if live else "deterministic ScriptedLLM"
    print("=" * 70, f"\nAGENT RUNTIME DEMO ({mode})\n", "=" * 70, sep="")
    state = State("agent.db")
    registry = build_registry()
    if live:
        llm = LLM()  # real model via llama-swap @ :8080
        print(f"(model: {llm.model})")
    else:
        llm = ScriptedLLM([
            {"action": "tool_call", "tool": "calculator", "args": {"expression": "47*89"}},
            {"action": "tool_call", "tool": "run_code",   "args": {"code": "print(sum(range(10)))"}},
            {"action": "tool_call", "tool": "fetch_url",  "args": {"url": "https://example.com/data"}},
            {"action": "final_answer",
             "answer": "47*89=4183; sandbox summed 0..9 = 45; fetched example.com/data."},
        ])
    agent = Agent(llm, registry, state)
    sid = state.new_session()
    prompt = ("Compute 47*89 with the calculator, then run a tiny python snippet "
              "that prints sum(range(10)), then fetch https://example.com/data, "
              "then give me a one-line summary.")
    print(f"\nsession: {sid}\nuser: {prompt!r}\n")
    agent.run(sid, prompt, tracer=_tracer)

    print("\n" + "-" * 70 + "\nFULL PERSISTED SESSION (read back from state.py):\n" + "-" * 70)
    snap = state.get_session(sid)
    print(f"session {snap['session']['session_id']}  status={snap['session']['status']}")
    for t in snap["turns"]:
        print(f"  turn {t['turn_number']}: {len(t['tool_calls'] or [])} tool calls -> {t['output']}")


def interactive():
    print("Interactive mode (real LLM via Ollama; Ctrl-C to quit).")
    state, registry, agent = State("agent.db"), build_registry(), None
    agent = Agent(LLM(), registry, state)
    sid = state.new_session()
    try:
        while True:
            msg = input("\nyou> ").strip()
            if msg:
                print(agent.run(sid, msg, tracer=_tracer))
    except (KeyboardInterrupt, EOFError):
        print("\nbye.")


if __name__ == "__main__":
    if "-i" in sys.argv:
        interactive()                       # real model, interactive prompt loop
    else:
        run_demo(live="--live" in sys.argv)  # --live = real model; default = scripted
