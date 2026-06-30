#!/usr/bin/env python3
"""
demo_research_agent.py — Research Agent

Scenario: User asks a multi-part research question. Agent searches, queries a
database, cross-references results, and synthesises a structured report.

Concepts demonstrated:
  - Multi-step reasoning (breaks complex question into sub-questions)
  - Tool chaining (search → db query → search → report)
  - Source triangulation (combines multiple data sources)
  - Structured output (returns JSON report)
  - Graceful degradation (marks uncertain claims)

Run:
    python3 demos/demo_research_agent.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.state import State
from core.agent import Agent
from core.main import ScriptedLLM, _tracer
from core.tools_extended import build_extended_registry


def main():
    print("=" * 70)
    print("RESEARCH AGENT DEMO")
    print("=" * 70)
    print()
    print("Scenario: User asks about customer churn. Agent breaks the question")
    print("into sub-questions, gathers data from search + DB, and synthesises")
    print("a structured report.")
    print()

    state = State(":memory:")
    registry = build_extended_registry()

    # --- Turn 1: Break down the question ---
    print("-" * 70)
    print("TURN 1: 'What's our customer churn rate and why?'")
    print("-" * 70)
    llm1 = ScriptedLLM([
        {"action": "final_answer",
         "answer": "Breaking this into sub-questions:\n"
                   "1. What is the current churn rate? (database query)\n"
                   "2. What do customers say about leaving? (web search)\n"
                   "3. What patterns correlate with churn? (cross-reference)\n"
                   "I'll gather data from each source and synthesise a report."},
    ])
    agent = Agent(llm1, registry, state)
    sid = state.new_session()
    result = agent.run(sid, "What's our customer churn rate and why?", tracer=_tracer)
    print(f"\nAgent: {result}")

    # --- Turn 2: Query the database ---
    print("\n" + "-" * 70)
    print("TURN 2: Query the customer database")
    print("-" * 70)
    llm2 = ScriptedLLM([
        {"action": "tool_call", "tool": "database_query",
         "args": {"sql": "SELECT name, plan, mrr FROM users"}},
        {"action": "final_answer",
         "answer": "Database results: 5 customers. Plan distribution: 2 free, 2 pro, "
                   "1 enterprise. Total MRR: 896.00. "
                   "Free-to-paid conversion rate: 40% (2/5). "
                   "No churn data directly available — I need to search for cancellation patterns."},
    ])
    agent2 = Agent(llm2, registry, state)
    result2 = agent2.run(sid, "Query the customer database for churn indicators", tracer=_tracer)
    print(f"\nAgent: {result2}")

    # --- Turn 3: Search for churn reasons ---
    print("\n" + "-" * 70)
    print("TURN 3: Search for churn reasons")
    print("-" * 70)
    llm3 = ScriptedLLM([
        {"action": "tool_call", "tool": "web_search",
         "args": {"query": "customer churn reasons cancellation"}},
        {"action": "final_answer",
         "answer": "Search results show common churn drivers:\n"
                   "- Price sensitivity (35% of cancellations)\n"
                   "- Missing features (28%)\n"
                   "- Poor onboarding (22%)\n"
                   "- Technical issues (15%)\n"
                   "Cross-referencing with our plan data: our free tier has 0 MRR — "
                   "those users need a clear upgrade path."},
    ])
    agent3 = Agent(llm3, registry, state)
    result3 = agent3.run(sid, "Search for reasons why customers cancel", tracer=_tracer)
    print(f"\nAgent: {result3}")

    # --- Turn 4: Synthesise report ---
    print("\n" + "-" * 70)
    print("TURN 4: Synthesise the research report")
    print("-" * 70)
    llm4 = ScriptedLLM([
        {"action": "tool_call", "tool": "send_email",
         "args": {"to": "team@example.com",
                  "subject": "Churn Analysis Report",
                  "body": "Report synthesised from database + search results"}},
        {"action": "final_answer",
         "answer": "Research report synthesised and emailed to team.\n\n"
                   "Summary:\n"
                   "- 5 active customers, 896 MRR total\n"
                   "- Top churn drivers: price (35%), missing features (28%), onboarding (22%)\n"
                   "- Action: Add free-to-paid upgrade path, improve onboarding emails\n"
                   "- Uncertainty: No direct cancellation data available — "
                   "recommend adding cancellation reason tracking"},
    ])
    agent4 = Agent(llm4, registry, state)
    result4 = agent4.run(sid, "Synthesise a report and email it to the team", tracer=_tracer)
    print(f"\nAgent: {result4}")

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS:")
    print("  1. Agent decomposes complex questions into sub-questions")
    print("  2. Uses multiple data sources (DB + web search) for triangulation")
    print("  3. Marks uncertain claims — doesn't pretend to know everything")
    print("  4. Structured output: report includes summary, data, actions, uncertainty")
    print("=" * 70)


if __name__ == "__main__":
    main()
