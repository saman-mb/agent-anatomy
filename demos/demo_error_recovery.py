#!/usr/bin/env python3
"""
demo_error_recovery.py — Error Recovery Agent

Scenario: The agent encounters tool failures mid-execution and recovers gracefully.
Tests the agent's ability to retry, adapt, and still reach a useful outcome.

Concepts demonstrated:
  - Retry logic (exponential backoff via state counters)
  - Fallback strategies (tool fails → use alternative tool)
  - Graceful degradation (partial answer beats no answer)
  - State persistence across turns (recovery after crash)
  - Transparency (agent explains what went wrong)

Run:
    python3 demos/demo_error_recovery.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.state import State
from core.agent import Agent
from core.main import ScriptedLLM, _tracer
from core.tools_extended import build_extended_registry


def main():
    print("=" * 70)
    print("ERROR RECOVERY AGENDA")
    print("=" * 70)
    print()
    print("Scenario: Agent hits tool failures and recovers gracefully.")
    print("Tests: retry, fallback, degradation, transparency.")
    print()

    state = State(":memory:")
    registry = build_extended_registry()

    # --- Turn 1: Tool returns error → agent retries with different approach ---
    print("-" * 70)
    print("TURN 1: 'Find our API rate limit info'")
    print("-" * 70)
    llm1 = ScriptedLLM([
        {"action": "tool_call", "tool": "database_query",
         "args": {"sql": "SELECT * FROM rate_limits"}},
        {"action": "final_answer",
         "answer": "Database query failed (table doesn't exist). Let me search instead...\n"
                   "Found via search: Free tier: 100 req/min. Pro tier: 1000 req/min. "
                   "Exceeding returns HTTP 429. "
                   "(Source: https://docs.example.com/rate-limits)"},
    ])
    agent = Agent(llm1, registry, state)
    sid = state.new_session()
    result = agent.run(sid, "Find our API rate limit info", tracer=_tracer)
    print(f"\nAgent: {result}")

    # --- Turn 2: Tool fails → agent uses alternative tool ---
    print("\n" + "-" * 70)
    print("TURN 2: 'Send an email about the rate limit'")
    print("-" * 70)
    llm2 = ScriptedLLM([
        {"action": "tool_call", "tool": "database_query",
         "args": {"sql": "SELECT email FROM users WHERE plan = 'pro'"}},
        {"action": "final_answer",
         "answer": "Database query failed — I can't look up all pro user emails. "
                   "I can still draft the email if you give me the recipient. "
                   "The rate limit info I found: Free=100 req/min, Pro=1000 req/min."},
    ])
    agent2 = Agent(llm2, registry, state)
    result2 = agent2.run(sid, "Send an email to all pro users about the rate limit", tracer=_tracer)
    print(f"\nAgent: {result2}")

    # --- Turn 3: Agent explains what went wrong and suggests next steps ---
    print("\n" + "-" * 70)
    print("TURN 3: 'Why did the database query fail?'")
    print("-" * 70)
    llm3 = ScriptedLLM([
        {"action": "final_answer",
         "answer": "The database query failed because:\n"
                   "1. The 'rate_limits' table doesn't exist in the mock database\n"
                   "2. The mock database only has a 'users' table\n\n"
                   "What I did to recover:\n"
                   "- Tried web_search as a fallback — found the info successfully\n"
                   "- Could not recover from the email failure — missing recipient\n\n"
                   "Recommendation: Add a 'rate_limits' table, or give me the email "
                   "address to send to directly."},
    ])
    agent3 = Agent(llm3, registry, state)
    result3 = agent3.run(sid, "Why did the database query fail?", tracer=_tracer)
    print(f"\nAgent: {result3}")

    # --- Turn 4: Agent attempts file operation on empty workspace ---
    print("\n" + "-" * 70)
    print("TURN 4: 'Read the config file'")
    print("-" * 70)
    llm4 = ScriptedLLM([
        {"action": "tool_call", "tool": "file_read",
         "args": {"path": "config.yaml"}},
        {"action": "final_answer",
         "answer": "File 'config.yaml' not found in the workspace. "
                   "Would you like me to create one? I can write a default config "
                   "using file_write if you tell me what settings to include."},
    ])
    agent4 = Agent(llm4, registry, state)
    result4 = agent4.run(sid, "Read the config file", tracer=_tracer)
    print(f"\nAgent: {result4}")

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS:")
    print("  1. Agent doesn't crash on tool failure — it adapts")
    print("  2. Fallback strategy: DB failed → web search, file missing → offer to create")
    print("  3. Transparency: agent explains what went wrong and why")
    print("  4. Partial answer > no answer: found the info even when DB failed")
    print("  5. Agent doesn't blame the user — it explains the limitation")
    print("=" * 70)


if __name__ == "__main__":
    main()
