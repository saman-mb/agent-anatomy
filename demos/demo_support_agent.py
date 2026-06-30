#!/usr/bin/env python3
"""
demo_support_agent.py — Customer Support Agent

Scenario: A user asks support questions. The agent searches a knowledge base,
drafts responses, and escalates to a human when it can't find a definitive answer.

Concepts demonstrated:
  - RAG (retrieval-augmented generation)
  - Source citation
  - Graceful degradation (admits uncertainty)
  - HITL escalation (creates a ticket when unsure)
  - Tool chaining (search → draft → ticket → email)

Run:
    python3 demos/demo_support_agent.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.state import State
from core.agent import Agent
from core.main import ScriptedLLM, _tracer
from core.tools_extended import build_extended_registry


def main():
    print("=" * 70)
    print("CUSTOMER SUPPORT AGENT DEMO")
    print("=" * 70)
    print()
    print("Scenario: User asks support questions. Agent searches KB, drafts")
    print("responses, and escalates when unsure.")
    print()

    state = State(":memory:")
    registry = build_extended_registry()

    # --- Turn 1: Easy question — agent finds answer in KB ---
    print("-" * 70)
    print("TURN 1: 'How do I reset my password?'")
    print("-" * 70)
    llm1 = ScriptedLLM([
        {"action": "tool_call", "tool": "web_search",
         "args": {"query": "reset password"}},
        {"action": "final_answer",
         "answer": "To reset your password, go to Settings > Security > Reset Password. "
                   "You'll receive an email with a link valid for 24 hours. "
                   "(Source: https://help.example.com/reset-password)"},
    ])
    agent = Agent(llm1, registry, state)
    sid = state.new_session()
    result = agent.run(sid, "How do I reset my password?", tracer=_tracer)
    print(f"\nAgent: {result}")

    # --- Turn 2: Hard question — agent escalates ---
    print("\n" + "-" * 70)
    print("TURN 2: 'Why was I charged twice last month?'")
    print("-" * 70)
    llm2 = ScriptedLLM([
        {"action": "tool_call", "tool": "web_search",
         "args": {"query": "charged twice billing"}},
        {"action": "tool_call", "tool": "create_ticket",
         "args": {"title": "Double charge investigation",
                  "description": "Customer reports being charged twice last month. "
                                 "Needs billing team review.",
                  "priority": "high"}},
        {"action": "final_answer",
         "answer": "I couldn't find a definitive answer in our knowledge base. "
                   "I've created a high-priority ticket (TICKET-XXXXXX) for our "
                   "billing team to investigate. You'll receive an update within "
                   "24 hours."},
    ])
    agent2 = Agent(llm2, registry, state)
    result2 = agent2.run(sid, "Why was I charged twice last month?", tracer=_tracer)
    print(f"\nAgent: {result2}")

    # --- Turn 3: IT question — agent finds answer ---
    print("\n" + "-" * 70)
    print("TURN 3: 'How do I set up VPN access?'")
    print("-" * 70)
    llm3 = ScriptedLLM([
        {"action": "tool_call", "tool": "web_search",
         "args": {"query": "VPN setup"}},
        {"action": "final_answer",
         "answer": "To set up VPN access: Download the VPN client from the IT portal, "
                   "then use your SSO credentials to connect. If you need the activation "
                   "code, contact IT support. "
                   "(Source: https://it.example.com/vpn-setup)"},
    ])
    agent3 = Agent(llm3, registry, state)
    result3 = agent3.run(sid, "How do I set up VPN access?", tracer=_tracer)
    print(f"\nAgent: {result3}")

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS:")
    print("  1. Agent searches before answering — no hallucination from stale memory")
    print("  2. Agent cites sources — user can verify the answer")
    print("  3. Agent escalates when unsure — doesn't guess on billing issues")
    print("  4. All tool calls are checkpointed — full audit trail")
    print("=" * 70)


if __name__ == "__main__":
    main()
