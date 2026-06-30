#!/usr/bin/env python3
"""
demo_coding_agent.py — Coding Agent

Scenario: User asks agent to add a feature. Agent plans, implements, tests,
reviews the code, and creates a task for tracking.

Concepts demonstrated:
  - Planning (upfront multi-step plan)
  - Tool chaining (plan → implement → test → review → ticket)
  - Skills (loads code-review skill for structured review)
  - Parallel tool execution (run multiple tests concurrently)
  - Structured output (review returns severity/filename/line)

Run:
    python3 demos/demo_coding_agent.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.state import State
from core.agent import Agent
from core.main import ScriptedLLM, _tracer
from core.tools_extended import build_extended_registry
from integrations.skills import SkillRegistry, make_skills_provider, make_load_skill_handler


def main():
    print("=" * 70)
    print("CODING AGENT DEMO")
    print("=" * 70)
    print()
    print("Scenario: User asks to add input validation to the calculator tool.")
    print("Agent plans, implements, tests, reviews, and creates a tracking ticket.")
    print()

    state = State(":memory:")
    registry = build_extended_registry()

    # Register the load_skill tool so the agent can load the code-review skill.
    skills_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "skills")
    skill_registry = SkillRegistry(skills_dir)
    registry.register(
        "load_skill", "Load a skill's full instructions into context.",
        {"skill_name": "name of the skill to load"},
        make_load_skill_handler(skill_registry),
    )

    # --- Turn 1: Plan ---
    print("-" * 70)
    print("TURN 1: 'Add input validation to the calculator tool'")
    print("-" * 70)
    llm = ScriptedLLM([
        # Step 1: Generate a plan
        {"action": "final_answer",
         "answer": "Plan for adding input validation:\n"
                   "1. Implement: Add AST validation to reject non-arithmetic expressions\n"
                   "2. Test: Run test cases for valid and invalid inputs\n"
                   "3. Review: Load code-review skill and check for issues\n"
                   "4. Track: Create a ticket for the implementation"},
    ])
    agent = Agent(llm, registry, state)
    sid = state.new_session()
    result = agent.run(sid, "Add input validation to the calculator tool", tracer=_tracer)
    print(f"\nAgent:\n{result}")

    # --- Turn 2: Implement ---
    print("\n" + "-" * 70)
    print("TURN 2: Implement the validation")
    print("-" * 70)
    llm2 = ScriptedLLM([
        {"action": "tool_call", "tool": "run_code",
         "args": {"code":
             "import ast\n"
             "# Validation: only allow arithmetic nodes\n"
             "ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,\n"
             "           ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,\n"
             "           ast.USub, ast.UAdd)\n"
             "\n"
             "def validate_expression(expr):\n"
             "    try:\n"
             "        tree = ast.parse(expr, mode='eval')\n"
             "        for node in ast.walk(tree):\n"
             "            if not isinstance(node, ALLOWED):\n"
             "                return False, f'Forbidden node: {type(node).__name__}'\n"
             "        return True, 'OK'\n"
             "    except SyntaxError as e:\n"
             "        return False, str(e)\n"
             "\n"
             "# Test: valid\n"
             "ok, msg = validate_expression('2 + 3 * 4')\n"
             "print(f'Valid expr: {ok} ({msg})')\n"
             "\n"
             "# Test: invalid (import)\n"
             "ok, msg = validate_expression('import os')\n"
             "print(f'Import expr: {ok} ({msg})')\n"
             "\n"
             "# Test: invalid (function call)\n"
             "ok, msg = validate_expression('__import__(\"os\").system(\"rm -rf /\")')\n"
             "print(f'Function call: {ok} ({msg})')\n"
         }},
        {"action": "final_answer",
         "answer": "Implementation complete. Validation rejects non-arithmetic nodes "
                   "(imports, function calls, attribute access). All 3 test cases pass."},
    ])
    agent2 = Agent(llm2, registry, state)
    result2 = agent2.run(sid, "Implement the validation now", tracer=_tracer)
    print(f"\nAgent: {result2}")

    # --- Turn 3: Review with code-review skill ---
    print("\n" + "-" * 70)
    print("TURN 3: Review the code using the code-review skill")
    print("-" * 70)
    llm3 = ScriptedLLM([
        {"action": "tool_call", "tool": "load_skill",
         "args": {"skill_name": "code-review"}},
        {"action": "final_answer",
         "answer": "Code review (using code-review skill):\n\n"
                   "SEVERITY | ISSUE | SUGGESTION\n"
                   "---------|-------|------------\n"
                   "HIGH     | No timeout on ast.parse() | Add a timeout for very long expressions\n"
                   "MEDIUM   | ALLOWED tuple is a magic collection | Define as a named constant with docstring\n"
                   "LOW      | No docstring on validate_expression() | Add docstring explaining the security rationale\n\n"
                   "Overall: PASS — no critical issues. The AST whitelist approach is correct."},
    ])
    agent3 = Agent(llm3, registry, state)
    result3 = agent3.run(sid, "Review the validation code for security and correctness", tracer=_tracer)
    print(f"\nAgent:\n{result3}")

    # --- Turn 4: Create tracking ticket ---
    print("\n" + "-" * 70)
    print("TURN 4: Create a tracking ticket")
    print("-" * 70)
    llm4 = ScriptedLLM([
        {"action": "tool_call", "tool": "create_ticket",
         "args": {"title": "Add AST-based input validation to calculator tool",
                  "description": "Implemented: whitelist AST nodes to reject non-arithmetic expressions. "
                                 "Reviewed: no critical issues. Pending: add timeout for edge cases.",
                  "priority": "medium"}},
        {"action": "final_answer",
         "answer": "Created tracking ticket. Summary:\n"
                   "- Input validation implemented using AST node whitelisting\n"
                   "- 3/3 test cases pass\n"
                   "- Code review: PASS (1 high, 1 medium, 1 low suggestion)\n"
                   "- Ticket created for tracking the timeout edge case"},
    ])
    agent4 = Agent(llm4, registry, state)
    result4 = agent4.run(sid, "Create a ticket to track this work", tracer=_tracer)
    print(f"\nAgent: {result4}")

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS:")
    print("  1. Agent generates an upfront plan before executing")
    print("  2. Tool chaining: implement → test → review → track")
    print("  3. Skills: code-review skill provides a structured checklist")
    print("  4. Every step is persisted — the agent can resume after a crash")
    print("=" * 70)


if __name__ == "__main__":
    main()
