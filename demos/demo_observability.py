"""
demo_observability.py — Runnable demo for Bundle G: spans + training flywheel.

Run with:
    cd python-toy && python3 demo_observability.py

What this does:
    PART 1 — SPANS
        Runs the agent with a ScriptedLLM (deterministic, no network, no Docker
        needed) while collecting OTel-style spans via SpanTracer. Prints the
        span tree with durations, token estimates, and cost. Prints the summary
        dict and the trace_id.

    PART 2 — FLYWHEEL
        Runs a few more agent turns so the state DB has several completed turns.
        Calls export_trajectories() to write a JSONL file. Pretty-prints one
        sample record. Calls summarise_dataset() and prints the stats.

All state goes into a throwaway DB (agent_obs_demo.db) that is created fresh each
run. The JSONL output goes to trajectories_demo.jsonl.

No new pip dependencies — stdlib only (plus the existing `requests` that is
already required by llm.py, which we never import here since we use ScriptedLLM).
"""

import json
import os
import sys

# Make sure we can import from the same directory regardless of where the
# script is invoked from.
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from core.agent import Agent
from core.state import State
from core.main import ScriptedLLM, build_registry
from observability.trace import SpanTracer
from observability.flywheel import export_trajectories, summarise_dataset

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DB_PATH = os.path.join(_HERE, "agent_obs_demo.db")
JSONL_PATH = os.path.join(_HERE, "trajectories_demo.jsonl")

# Pricing used by SpanTracer for cost estimates (GPT-4o-mini class, 2024 rates).
# In prod: read from a config service keyed on the model being used.
PRICE_IN_PER_1K  = 0.00015   # USD per 1k input tokens
PRICE_OUT_PER_1K = 0.00060   # USD per 1k output tokens


# ---------------------------------------------------------------------------
# Scripted scenarios
# ---------------------------------------------------------------------------

def _decisions_calc_and_fetch():
    """Two tool calls then final answer."""
    return [
        {"action": "tool_call",   "tool": "calculator",
         "args": {"expression": "47*89"}},
        {"action": "tool_call",   "tool": "fetch_url",
         "args": {"url": "https://example.com/data"}},
        {"action": "final_answer",
         "answer": "47*89=4183; fetched example.com/data successfully."},
    ]


def _decisions_single_answer():
    """Immediate answer, no tools."""
    return [
        {"action": "final_answer",
         "answer": "The capital of France is Paris."},
    ]


def _decisions_multi_step():
    """Three tool calls to exercise a richer span tree."""
    return [
        {"action": "tool_call",   "tool": "calculator",
         "args": {"expression": "12*12"}},
        {"action": "tool_call",   "tool": "calculator",
         "args": {"expression": "144+1"}},
        {"action": "tool_call",   "tool": "fetch_url",
         "args": {"url": "https://api.example.com/verify"}},
        {"action": "final_answer",
         "answer": "12*12=144, 144+1=145, and the verify endpoint responded."},
    ]


# ---------------------------------------------------------------------------
# Helper: run one agent turn and return the SpanTracer
# ---------------------------------------------------------------------------

def _run_with_tracer(state, decisions, user_input):
    """Wire up Agent + ScriptedLLM + SpanTracer for one turn.

    Returns the completed SpanTracer so the caller can inspect the tree.
    """
    registry = build_registry()
    llm      = ScriptedLLM(decisions)
    # SpanTracer is callable (__call__) so it satisfies the
    #   tracer: Callable[[str, Any], None]
    # signature that Agent.run expects.
    tracer   = SpanTracer(price_per_1k_in=PRICE_IN_PER_1K,
                          price_per_1k_out=PRICE_OUT_PER_1K)
    agent    = Agent(llm, registry, state)

    sid = state.new_session()
    # tracer IS the callable — pass it directly (no .tracer property needed).
    agent.run(sid, user_input, tracer=tracer)
    return tracer


# ---------------------------------------------------------------------------
# PART 1 — SPANS
# ---------------------------------------------------------------------------

def demo_spans(state):
    print("=" * 70)
    print("PART 1 — OTel-STYLE SPANS + TOKEN/COST ACCOUNTING")
    print("=" * 70)

    user_input = (
        "Compute 47*89 with the calculator, then fetch https://example.com/data, "
        "then give me a one-line summary."
    )
    print(f"\nUser input: {user_input!r}\n")

    tracer = _run_with_tracer(state, _decisions_calc_and_fetch(), user_input)

    # Print the full span TREE with durations and cost.
    tracer.print_tree()

    # Print the machine-readable summary.
    s = tracer.summary()
    print("SUMMARY DICT:")
    print(json.dumps(s, indent=2))
    print()

    # The trace_id is the key piece that ties every span to a single request
    # across all services in production. Print it prominently.
    print(f"TRACE ID: {s['trace_id']}")
    print(
        "  (In prod this is propagated in the W3C 'traceparent' header across\n"
        "   every service the agent touches — LLM gateway, tool pods, safety\n"
        "   classifier, state DB — so a SRE can reconstruct the full causal\n"
        "   chain of a single request in Jaeger / Prometheus / any OTLP backend.)"
    )
    print()
    return tracer


# ---------------------------------------------------------------------------
# PART 2 — TRAINING FLYWHEEL
# ---------------------------------------------------------------------------

def demo_flywheel(state):
    print("=" * 70)
    print("PART 2 — TRAJECTORY EXPORT (THE TRAINING FLYWHEEL)")
    print("=" * 70)
    print()

    # Run a few more agent turns so the DB has multiple completed sessions.
    print("Running additional agent turns to populate the state DB...\n")

    _run_with_tracer(
        state,
        _decisions_single_answer(),
        "What is the capital of France?",
    )

    _run_with_tracer(
        state,
        _decisions_multi_step(),
        "What is 12*12 + 1? Verify at https://api.example.com/verify then summarise.",
    )

    # ---- Define a simple reward function ------------------------------------
    # This is a heuristic reward — real reward functions are trained models.
    # Three criteria here, weighted equally:
    #   1. Did the agent produce any output at all?    (binary 0/1)
    #   2. Did it use at least one tool?               (binary 0/1, scaled 0.5)
    #   3. Is the answer longer than 20 characters?    (proxy for detail)
    # In prod: a reward model evaluates correctness, safety, efficiency,
    # verbosity, etc. and produces a continuous score. Human raters provide
    # preference labels for the hardest cases.
    def _reward(record):
        score = 0.0
        if record.get("output"):
            score += 0.5                    # agent completed the turn
        if record.get("steps"):
            # Count actual tool-call steps (not the final_answer step).
            tool_steps = [s for s in record["steps"]
                          if s.get("decision", {}).get("action") == "tool_call"]
            if tool_steps:
                score += 0.3               # agent used at least one tool
        output = record.get("output", "")
        if len(output) > 20:
            score += 0.2                   # answer has some substance
        return min(score, 1.0)             # clamp to [0, 1]

    # ---- Export trajectories to JSONL ---------------------------------------
    print(f"Exporting trajectories to: {JSONL_PATH}\n")
    result = export_trajectories(state, JSONL_PATH, reward_fn=_reward)
    print(f"Exported {result['count']} trajectory records.")
    print()

    # ---- Pretty-print ONE sample record -------------------------------------
    print("SAMPLE TRAJECTORY RECORD (first line of JSONL):")
    print("-" * 70)
    with open(JSONL_PATH, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                sample = json.loads(line)
                print(json.dumps(sample, indent=2))
                break   # just the first record
    print("-" * 70)
    print()

    # ---- Dataset summary ----------------------------------------------------
    stats = summarise_dataset(JSONL_PATH)
    print("DATASET SUMMARY:")
    print(json.dumps(stats, indent=2))
    print()
    print(
        "This JSONL file is the raw training substrate.\n"
        "The platform team owns producing it (complete, versioned, schema-stable).\n"
        "The research team consumes it for SFT / RLHF / RLAIF / DPO training.\n"
        "Prod backends: Argilla, LangSmith, BigQuery, Vertex AI Experiments.\n"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    # Fresh DB for every run — keeps the demo idempotent and the output clean.
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    state = State(DB_PATH)

    demo_spans(state)
    demo_flywheel(state)

    print("=" * 70)
    print("DEMO COMPLETE")
    print(f"  DB:   {DB_PATH}")
    print(f"  JSONL:{JSONL_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
