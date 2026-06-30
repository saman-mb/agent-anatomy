"""
demo_multiagent.py — Bundle D multi-agent demo.

Demonstrates four patterns in order:
  1. SUB-AGENTS   — lead agent delegates to a specialist via spawn_agent tool
  2. A2A          — peer A delegates to peer B via AgentCard + TaskRequest/Response
  3. RALPH        — autonomous loop with done_check
  4. PLAN/REFLECT — Agent with enable_planning=True generates an upfront plan

All sections use ScriptedLLM for deterministic, offline-safe execution. If a
real model is reachable at localhost:8080, swap ScriptedLLM for LLM() — the
protocol structures are identical; only the reasoning quality changes.

Run with:
    cd python-toy && python3 demo_multiagent.py
"""

import os
import tempfile

# We need the python-toy directory on the path so imports resolve regardless
# of which directory the user runs from.
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.agent import Agent
from core.state import State
from core.tools import ToolRegistry
from core.main import ScriptedLLM, build_registry

from orchestration.subagents import make_spawn_agent_tool
from orchestration.a2a import AgentCard, A2APeer
from orchestration.ralph import ralph_run


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _tmp_db():
    """Return a throwaway SQLite path in the system temp directory."""
    fd, path = tempfile.mkstemp(suffix=".db", prefix="demo_bundle_d_")
    os.close(fd)
    return path


def _section(title):
    width = 70
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width + "\n")


# ===========================================================================
# SECTION 1 — SUB-AGENTS
# Demonstrate the lead-delegates-to-specialist pattern.
# The lead agent calls spawn_agent like any other tool; the specialist runs
# in its own isolated session and returns its result.
# ===========================================================================

def demo_subagents():
    _section("1. SUB-AGENTS — lead delegates to specialist via spawn_agent tool")

    db_path = _tmp_db()
    parent_registry = build_registry()  # the full tool pool

    # The sub-agent (researcher) will use a ScriptedLLM that produces a
    # direct final_answer — it simulates a specialist that answers without
    # needing any tool calls.
    researcher_llm = ScriptedLLM([
        {"action": "final_answer",
         "answer": (
             "RESEARCH FINDINGS: Python was created by Guido van Rossum and "
             "first released in 1991. It emphasises code readability and "
             "supports multiple programming paradigms."
         )},
    ])

    # The lead agent's ScriptedLLM forces it to:
    #   1. Call spawn_agent (delegate to researcher)
    #   2. Then produce its own final_answer using the researcher's result
    lead_llm = ScriptedLLM([
        {
            "action": "tool_call",
            "tool": "spawn_agent",
            "args": {
                "role": "researcher",
                "task": "What is Python and who created it? Give a brief summary.",
            },
        },
        {
            "action": "final_answer",
            "answer": (
                "Based on my researcher specialist's findings: Python is a "
                "high-level, readable programming language created by Guido van "
                "Rossum and released in 1991. It supports multiple paradigms "
                "and is renowned for its clean syntax."
            ),
        },
    ])

    # Build the spawn_agent tool. Note: we pass researcher_llm here so the
    # sub-agent uses the scripted decisions. In a real system all agents share
    # the same model adapter (it's stateless); here we script them separately
    # for demo clarity.
    name, desc, schema, handler = make_spawn_agent_tool(
        llm=researcher_llm,
        state_path=db_path,
        parent_registry=parent_registry,
    )

    # Register spawn_agent on the LEAD's registry.
    lead_registry = ToolRegistry()
    lead_registry.register(name, desc, schema, handler)

    lead_state = State(db_path)
    lead_agent = Agent(
        llm=lead_llm,
        tools=lead_registry,
        state=lead_state,
        system_prompt="You are a lead agent that coordinates specialist sub-agents.",
    )

    session_id = lead_state.new_session()
    task = "Research Python's origin and give me a polished summary."
    print(f"Lead agent task: {task!r}\n")

    result = lead_agent.run(session_id, task)
    print(f"\nLEAD AGENT FINAL ANSWER:\n  {result}")

    # Clean up throwaway DB.
    try:
        os.unlink(db_path)
    except OSError:
        pass


# ===========================================================================
# SECTION 2 — A2A
# Demonstrate peer-to-peer agent delegation via AgentCard + TaskRequest/Response.
# Peer A delegates a task to Peer B; we print the full message exchange.
# ===========================================================================

def demo_a2a():
    _section("2. A2A — peer delegation via AgentCard + TaskRequest/TaskResponse")

    db_a = _tmp_db()
    db_b = _tmp_db()

    # Peer B is a "data analyst" specialist. Its ScriptedLLM produces a
    # direct final_answer — simulates a domain-expert answer.
    llm_b = ScriptedLLM([
        {"action": "final_answer",
         "answer": (
             "DATA ANALYSIS RESULT: The dataset has 3 columns (name, age, score). "
             "Mean age = 28.4, mean score = 74.2. No nulls detected. "
             "Recommendation: normalise the 'score' column before modelling."
         )},
    ])
    registry_b = build_registry()
    state_b = State(db_b)
    agent_b = Agent(
        llm=llm_b,
        tools=registry_b,
        state=state_b,
        system_prompt="You are a data analyst specialist. Answer data questions concisely.",
    )
    card_b = AgentCard(
        name="DataAnalyst",
        description="Specialist in dataset profiling and statistical analysis.",
        skills=["data-analysis", "statistics", "profiling"],
        endpoint="in-process://data-analyst",
    )
    peer_b = A2APeer(card=card_b, agent=agent_b, state=state_b)

    # Peer A is an orchestrator. It has no tools of its own in this demo —
    # it delegates entirely to peer B via A2A (not via the tool registry).
    # In a full system Peer A's lead agent would have spawn_agent OR use
    # A2A delegation — they're complementary patterns.
    llm_a = ScriptedLLM([
        {"action": "final_answer",
         "answer": "I have delegated the analysis to our DataAnalyst peer agent."},
    ])
    registry_a = ToolRegistry()   # empty — A delegates via A2A, not via tools
    state_a = State(db_a)
    agent_a = Agent(
        llm=llm_a,
        tools=registry_a,
        state=state_a,
        system_prompt="You are an orchestrator agent. Delegate tasks to specialist peers.",
    )
    card_a = AgentCard(
        name="Orchestrator",
        description="Top-level orchestrator that coordinates specialist agents.",
        skills=["orchestration", "planning"],
        endpoint="in-process://orchestrator",
    )
    peer_a = A2APeer(card=card_a, agent=agent_a, state=state_a)

    # Print the AgentCards so the reader can see what /.well-known/agent.json
    # would look like for each peer.
    print("AgentCard for Orchestrator (Peer A):")
    for k, v in card_a.to_dict().items():
        print(f"  {k}: {v}")

    print("\nAgentCard for DataAnalyst (Peer B):")
    for k, v in card_b.to_dict().items():
        print(f"  {k}: {v}")

    # Peer A delegates a task to Peer B via the A2A protocol.
    print("\n--- Message exchange begins ---")
    response = peer_a.delegate(
        peer=peer_b,
        input_text=(
            "Analyse this CSV dataset: name,age,score / Alice,29,80 / Bob,27,68 / "
            "Carol,29,75. Give a statistical summary and data quality notes."
        ),
    )

    print(f"\nTaskResponse received by Orchestrator:")
    print(f"  task_id : {response.task_id}")
    print(f"  status  : {response.status}")
    print(f"  output  : {response.output}")
    print(f"  metadata: {response.metadata}")

    for path in (db_a, db_b):
        try:
            os.unlink(path)
        except OSError:
            pass


# ===========================================================================
# SECTION 3 — RALPH
# Demonstrate the autonomous outer loop.
# The done_check becomes True after the agent produces an output that contains
# a specific marker word — simulating a "task complete" signal.
# ===========================================================================

def demo_ralph():
    _section("3. RALPH — autonomous loop with done_check")

    db_path = _tmp_db()

    # The scripted LLM produces different outputs on each call, simulating an
    # agent that makes incremental progress over multiple iterations.
    # Iteration 1: produces an incomplete answer (no "COMPLETE" marker).
    # Iteration 2: produces an answer with "COMPLETE", triggering done_check.
    # We need enough decisions to cover potential plan/reflect calls too, but
    # since enable_planning and enable_reflection are False, 2 is enough.
    scripted_decisions = [
        # Iteration 1 — first step (tool call to show some activity)
        {"action": "tool_call", "tool": "calculator", "args": {"expression": "6*7"}},
        # Iteration 1 — second step (intermediate answer, not yet "COMPLETE")
        {"action": "final_answer",
         "answer": "Progress: I calculated 6*7=42. Still working on the full answer."},
        # Iteration 2 — direct final answer with "COMPLETE" marker
        {"action": "final_answer",
         "answer": "COMPLETE: The answer is 42. Task finished."},
    ]

    llm = ScriptedLLM(scripted_decisions)
    registry = build_registry()
    state = State(db_path)
    agent = Agent(llm=llm, tools=registry, state=state)

    # done_check: the task is done when the output contains "COMPLETE".
    # This simulates a domain-specific completeness criterion — in a real task
    # it might be "the output is valid JSON" or "the output contains a summary
    # section and a recommendations section".
    def done_check(output: str, latest_turn) -> bool:
        return "COMPLETE" in (output or "")

    print("Starting ralph_run. done_check = True when output contains 'COMPLETE'.\n")

    result = ralph_run(
        agent=agent,
        task="Calculate 6*7 and give a complete final answer.",
        done_check=done_check,
        max_iters=5,
    )

    print(f"\nRALPH RESULT:")
    print(f"  done       : {result['done']}")
    print(f"  iterations : {result['iterations']}")
    print(f"  session_id : {result['session_id']}")
    print(f"  final      : {result['final']}")

    try:
        os.unlink(db_path)
    except OSError:
        pass


# ===========================================================================
# SECTION 4 — PLAN/REFLECT
# Demonstrate Agent(enable_planning=True) generating an upfront plan and
# Agent(enable_reflection=True) critiquing its own answer.
# ===========================================================================

def demo_plan_reflect():
    _section("4. PLAN/REFLECT — upfront plan + self-critique")

    db_path = _tmp_db()

    # ScriptedLLM for plan+reflect demo.
    # The planning call fires first (one decide() call for the plan),
    # then the main loop runs, then the reflection call fires.
    # We need to script enough decisions to cover:
    #   [0] planning call   -> returns a numbered plan as a final_answer
    #   [1] main loop step  -> returns the agent's actual final_answer
    #   [2] reflection call -> returns {"adequate": true, "reason": "..."} as final_answer
    scripted_decisions = [
        # [0] Planning call: produce a short numbered plan.
        {"action": "final_answer",
         "answer": (
             "1. Understand the task: summarise the history of Python.\n"
             "2. Recall key facts: creator, year, key features.\n"
             "3. Draft a 2-sentence summary."
         )},
        # [1] Main loop: the actual agent answer (following the plan).
        {"action": "final_answer",
         "answer": (
             "Python was created by Guido van Rossum and first released in 1991. "
             "It emphasises readability, supports multiple paradigms, and has "
             "become one of the most popular programming languages in the world."
         )},
        # [2] Reflection call: critique the answer.
        {"action": "final_answer",
         "answer": '{"adequate": true, "reason": "Answer covers creator, year, and key traits."}'},
    ]

    llm = ScriptedLLM(scripted_decisions)
    registry = build_registry()
    state = State(db_path)

    agent = Agent(
        llm=llm,
        tools=registry,
        state=state,
        system_prompt="You are a helpful history expert.",
        enable_planning=True,
        enable_reflection=True,
    )

    session_id = state.new_session()
    task = "Give me a brief history of the Python programming language."
    print(f"Task: {task!r}\n")
    print("(enable_planning=True: one planning LLM call fires before the main loop)")
    print("(enable_reflection=True: one critique LLM call fires after the final answer)\n")

    result = agent.run(session_id, task)
    print(f"\nFINAL ANSWER:\n  {result}")

    try:
        os.unlink(db_path)
    except OSError:
        pass


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    print("\n" + "#" * 70)
    print("#  BUNDLE D — Multi-Agent & Autonomy Demo")
    print("#  All sections use ScriptedLLM for deterministic offline execution.")
    print("#" * 70)

    demo_subagents()
    demo_a2a()
    demo_ralph()
    demo_plan_reflect()

    print("\n" + "=" * 70)
    print("  All four demos complete.")
    print("=" * 70 + "\n")
