"""
demo_reliability.py — Reliability Gateway + HITL + Context Compaction (Bundle F).

Runs FULLY OFFLINE: no real LLM, no real model endpoint, no internet. Every
model call is a deterministic Python function. `python3 demo_reliability.py`
should complete in a few seconds and print five labelled sections.

This file demonstrates, in order:
  1. RETRY + FALLBACK:  ResilientLLM wrapping a flaky primary + a good fallback.
  2. CACHE:             Identical calls are served from the cache, not the model.
  3. BUDGET:            A token budget is exceeded; the gateway short-circuits.
  4. HITL:              An Agent with a before_tool approval hook; approve vs deny.
  5. COMPACTION:        A long message list is compressed by the before_llm hook.
"""

import sys
import os

# ---------------------------------------------------------------------------
# Path setup: let us import from the same directory regardless of cwd.
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchestration.gateway import ResilientLLM
from safety.hitl import make_approval_hook, auto_approve, deny_all, make_allowlist_approver
from memory.context_window import make_compaction_hook

from core.agent import Agent
from observability.hooks import HookRegistry
from core.state import State
from core.main import ScriptedLLM, build_registry


# ===========================================================================
# Tiny deterministic fake LLMs used throughout the demo
# ===========================================================================

class FlakyLLM:
    """Raises an exception for the first `fails` calls, then returns a good answer.

    Used to verify that ResilientLLM retries and eventually succeeds when the
    primary model is intermittently unavailable (e.g. a transient 503).
    """

    def __init__(self, fails: int = 2, name: str = "FlakyLLM"):
        self._fails_remaining = fails
        self._name = name
        self._call_count = 0

    def decide(self, system, messages):
        self._call_count += 1
        if self._fails_remaining > 0:
            self._fails_remaining -= 1
            raise ConnectionError(
                f"{self._name}: simulated transient failure "
                f"({self._fails_remaining} failures left)"
            )
        return {"action": "final_answer", "answer": f"{self._name} succeeded after failures."}


class AlwaysFailLLM:
    """Always raises. Used to test the full-chain-exhausted fallback path."""

    def __init__(self, name: str = "AlwaysFailLLM"):
        self._name = name
        self._call_count = 0

    def decide(self, system, messages):
        self._call_count += 1
        raise RuntimeError(f"{self._name}: permanent failure.")


class GoodLLM:
    """Always returns a clean final answer. Used as the fallback in the chain."""

    def __init__(self, name: str = "GoodLLM"):
        self._name = name
        self._call_count = 0

    def decide(self, system, messages):
        self._call_count += 1
        return {"action": "final_answer", "answer": f"{self._name}: I have the answer!"}


class CountingLLM:
    """Records every decide() call. Used to verify cache behaviour.

    If the cache is working, the second identical call must NOT increment
    the count — the gateway returned the cached result instead of calling us.
    """

    def __init__(self, answer: str = "cached answer"):
        self._answer = answer
        self.call_count = 0

    def decide(self, system, messages):
        self.call_count += 1
        return {"action": "final_answer", "answer": self._answer}


class SummariseLLM:
    """A deterministic summariser for the compaction demo.

    In a real system this would call a real model (possibly a cheaper/faster
    one than the agent's primary). Here we return a fixed summary string so
    the demo stays offline and deterministic.
    """

    def decide(self, system, messages):
        # Inspect the user message to produce a plausible deterministic summary.
        # In prod this calls the real model with the summarisation system prompt.
        content = messages[0].get("content", "") if messages else ""
        return {
            "action": "final_answer",
            "answer": (
                f"[Deterministic summary] Prior conversation covered: "
                f"{len(content.split(chr(10)))} transcript lines. "
                f"Key facts: tool results observed, user goals noted."
            ),
        }


# ===========================================================================
# Helpers
# ===========================================================================

def _header(title: str) -> None:
    """Print a clear section header so demo output is easy to read."""
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def _sub(label: str) -> None:
    print(f"\n--- {label} ---")


# ===========================================================================
# Demo 1: RETRY + FALLBACK
# ===========================================================================

def demo_retry_and_fallback():
    _header("DEMO 1: RETRY + FALLBACK")

    # ----------------------------------------------------------------
    # Scenario A: primary fails twice, then succeeds within retry budget.
    # ----------------------------------------------------------------
    _sub("Scenario A — primary flaky (2 failures), succeeds on 3rd attempt")
    flaky = FlakyLLM(fails=2, name="FlakyPrimary")
    gateway = ResilientLLM(
        primary=flaky,
        fallbacks=[],         # no fallback needed — primary recovers
        max_retries=3,
        base_delay=0.01,      # tiny delay so the demo is fast
    )
    result = gateway.decide("system", [{"role": "user", "content": "hello"}])
    print(f"  Result: {result['answer']}")
    print(f"  Attempts log:")
    for line in gateway._attempts:
        print(f"    {line}")
    print(f"  Total model calls: {gateway._total_calls}")

    # ----------------------------------------------------------------
    # Scenario B: primary always fails, fallback (GoodLLM) takes over.
    # ----------------------------------------------------------------
    _sub("Scenario B — primary always fails, fallback GoodLLM takes over")
    always_fail = AlwaysFailLLM("AlwaysFail")
    good = GoodLLM("Fallback")
    gateway2 = ResilientLLM(
        primary=always_fail,
        fallbacks=[good],
        max_retries=2,        # try primary twice, then move to fallback
        base_delay=0.01,
    )
    result2 = gateway2.decide("system", [{"role": "user", "content": "hello"}])
    print(f"  Result: {result2['answer']}")
    print(f"  Attempts log:")
    for line in gateway2._attempts:
        print(f"    {line}")
    print(f"  Total model calls: {gateway2._total_calls}")

    # ----------------------------------------------------------------
    # Scenario C: ALL models fail. Gateway returns graceful final_answer.
    # ----------------------------------------------------------------
    _sub("Scenario C — all models fail, gateway returns graceful '[all models unavailable]'")
    gateway3 = ResilientLLM(
        primary=AlwaysFailLLM("Primary"),
        fallbacks=[AlwaysFailLLM("Fallback1"), AlwaysFailLLM("Fallback2")],
        max_retries=1,
        base_delay=0.01,
    )
    result3 = gateway3.decide("system", [{"role": "user", "content": "hello"}])
    print(f"  Result: {result3['answer']}")
    print(f"  Total model calls: {gateway3._total_calls}")


# ===========================================================================
# Demo 2: CACHE
# ===========================================================================

def demo_cache():
    _header("DEMO 2: CACHE (exact-match)")

    counting_llm = CountingLLM(answer="Paris is the capital of France.")
    gateway = ResilientLLM(primary=counting_llm, max_retries=1, base_delay=0.0)

    system = "You are a geography assistant."
    messages = [{"role": "user", "content": "What is the capital of France?"}]

    _sub("First call — cache miss, model is called")
    result1 = gateway.decide(system, messages)
    print(f"  Answer:          {result1['answer']}")
    print(f"  Model call count: {counting_llm.call_count}")
    print(f"  Cache hits:       {gateway._cache_hits}")

    _sub("Second call — identical inputs, should be a cache HIT")
    result2 = gateway.decide(system, messages)
    print(f"  Answer:          {result2['answer']}")
    print(f"  Model call count: {counting_llm.call_count}  (should still be 1)")
    print(f"  Cache hits:       {gateway._cache_hits}  (should be 1)")

    # Sanity assertion (fails loudly if cache is broken)
    assert counting_llm.call_count == 1, "BUG: cache missed — model was called twice!"
    assert gateway._cache_hits == 1, "BUG: cache_hits counter not incremented!"
    print("  [OK] Cache working correctly — model call count did not increase.")

    _sub("Third call — different messages, cache miss, model called again")
    result3 = gateway.decide(system, [{"role": "user", "content": "What is the capital of Germany?"}])
    print(f"  Answer:          {result3['answer']}")
    print(f"  Model call count: {counting_llm.call_count}  (should be 2)")
    print(f"  Cache hits:       {gateway._cache_hits}  (should still be 1)")


# ===========================================================================
# Demo 3: BUDGET
# ===========================================================================

def demo_budget():
    _header("DEMO 3: TOKEN BUDGET")

    # Budget scenario:
    #   - We set a generous-enough budget for ONE short call (200 tokens).
    #   - After the first call the spend is tracked; we then feed a VERY LONG
    #     prompt that pushes the running total past the ceiling.
    #   - The estimator is len(text)//4 — predictable for demo purposes.
    #
    # Why not set budget=5? A budget of 5 is breached by the pre-call input
    # estimate alone, so the first call short-circuits too, making the "first
    # call succeeds" label confusing. 200 tokens lets the first (short) call
    # go through, then a 1000-character prompt on the second call easily trips it.
    BUDGET_TOKENS = 200  # tokens — enough for one short call, not two large ones

    _sub(f"Budget = {BUDGET_TOKENS} tokens; first (short) call should succeed")
    good = GoodLLM("BudgetedModel")
    gateway = ResilientLLM(
        primary=good,
        max_retries=1,
        base_delay=0.0,
        max_tokens=BUDGET_TOKENS,
    )

    short_msg = "Hi."  # very short — well under the 200-token budget
    result1 = gateway.decide("You are helpful.", [{"role": "user", "content": short_msg}])
    print(f"  Answer:  {result1['answer']}")
    print(f"  Spend:   {gateway.spent()}")

    _sub("Second call — very long prompt pushes cumulative spend past budget ceiling")
    # ~1200 characters -> ~300 estimated tokens -> total spend exceeds 200-token budget.
    long_message = (
        "Please analyse the following extensive dataset in great detail: " +
        "A" * 1100  # pad to ~1200 chars total -> ~300 tokens
    )
    result2 = gateway.decide("You are helpful.", [{"role": "user", "content": long_message}])
    print(f"  Answer:  {result2['answer']}")
    print(f"  Spend:   {gateway.spent()}")
    print(f"  Model was actually called on 2nd call: {good._call_count > 1}")

    # After budget exceeded, ALL future calls should be blocked immediately.
    assert result2["answer"] == "[budget exceeded]", \
        f"BUG: expected '[budget exceeded]', got {result2['answer']!r}"
    print("  [OK] Budget gate working — '[budget exceeded]' returned, model not called.")


# ===========================================================================
# Demo 4: HITL (Human-in-the-Loop)
# ===========================================================================

def demo_hitl():
    """Demonstrate the approval hook gating the `run_code` tool.

    We build a real Agent (using ScriptedLLM + build_registry from main.py)
    and register the approval hook. We run two scenarios:
      A) auto_approve  -> the tool executes and the agent gets its result.
      B) deny_all      -> the tool is blocked; the agent gets a denial ToolResult.

    Using State with a throwaway DB path (agent_reliability_demo.db) as
    instructed, so we don't pollute the main agent.db.
    """
    _header("DEMO 4: HITL — Human-in-the-Loop Approval")

    # Shared registry (with run_code registered as auth_enabled=True in main.py)
    registry = build_registry()
    state = State("agent_reliability_demo.db")

    # ScriptedLLM decisions: ask for run_code, then produce a final answer.
    # We use the same script for both scenarios — only the hook differs.
    scripted_decisions = [
        {"action": "tool_call", "tool": "run_code", "args": {"code": "print('hello from sandbox')"}},
        {"action": "final_answer", "answer": "Code execution attempted; proceeding."},
    ]

    # ----------------------------------------------------------------
    # Scenario A: APPROVE path — auto_approve says yes
    # ----------------------------------------------------------------
    _sub("Scenario A — auto_approve: run_code is APPROVED, tool executes")
    hook_a = HookRegistry()
    # make_approval_hook(auto_approve) uses DEFAULT_RISKY_TOOLS which includes "run_code"
    hook_a.register("before_tool", make_approval_hook(auto_approve, require_for={"run_code"}))

    agent_a = Agent(
        ScriptedLLM(list(scripted_decisions)),  # fresh copy — ScriptedLLM is stateful
        registry,
        state,
        hooks=hook_a,
        auto_authorize=True,  # allow the tool itself; approval is the hook's job
    )
    sid_a = state.new_session()
    answer_a = agent_a.run(sid_a, "Run some Python code.")
    print(f"  Final answer: {answer_a}")

    # ----------------------------------------------------------------
    # Scenario B: DENY path — deny_all says no
    # ----------------------------------------------------------------
    _sub("Scenario B — deny_all: run_code is DENIED, agent gets denial ToolResult")
    hook_b = HookRegistry()
    hook_b.register("before_tool", make_approval_hook(deny_all, require_for={"run_code"}))

    agent_b = Agent(
        ScriptedLLM(list(scripted_decisions)),  # fresh copy
        registry,
        state,
        hooks=hook_b,
        auto_authorize=True,
    )
    sid_b = state.new_session()
    answer_b = agent_b.run(sid_b, "Run some Python code.")
    print(f"  Final answer: {answer_b}")

    # ----------------------------------------------------------------
    # Scenario C: Allowlist approver — allow only specific code snippets
    # ----------------------------------------------------------------
    _sub("Scenario C — allowlist approver: only approved code snippets pass")
    allowlist_approver = make_allowlist_approver({
        "run_code": [{"code": "print(42)"}],  # only this exact code is pre-approved
    })
    hook_c = HookRegistry()
    hook_c.register("before_tool", make_approval_hook(allowlist_approver, require_for={"run_code"}))

    # The scripted LLM asks for different code — should be denied by the allowlist.
    agent_c = Agent(
        ScriptedLLM(list(scripted_decisions)),  # asks for print('hello from sandbox'), not print(42)
        registry,
        state,
        hooks=hook_c,
        auto_authorize=True,
    )
    sid_c = state.new_session()
    answer_c = agent_c.run(sid_c, "Run some Python code.")
    print(f"  Final answer: {answer_c}")


# ===========================================================================
# Demo 5: CONTEXT COMPACTION
# ===========================================================================

def demo_compaction():
    """Demonstrate the before_llm compaction hook directly.

    We build a long message list (more than max_messages), run it through the
    hook function directly, and print the before/after message counts plus the
    summary note content. This avoids needing to wire a full Agent loop just to
    show compaction — the hook is a plain callable and can be tested in isolation.
    """
    _header("DEMO 5: CONTEXT COMPACTION (before_llm hook)")

    MAX_MESSAGES = 6
    KEEP_RECENT = 2

    summariser = SummariseLLM()
    compact_hook = make_compaction_hook(
        summariser_llm=summariser,
        max_messages=MAX_MESSAGES,
        keep_recent=KEEP_RECENT,
    )

    # Build a realistic-ish message list simulating a multi-turn conversation.
    long_messages = [
        {"role": "user",      "content": "Can you help me analyse our sales data?"},
        {"role": "assistant", "content": '{"action":"tool_call","tool":"fetch_url","args":{"url":"http://sales-api/q1"}}'},
        {"role": "user",      "content": 'TOOL_RESULT fetch_url: {"ok":true,"result":"Q1 revenue: £1.2M"}'},
        {"role": "assistant", "content": '{"action":"tool_call","tool":"calculator","args":{"expression":"1200000*0.2"}}'},
        {"role": "user",      "content": 'TOOL_RESULT calculator: {"ok":true,"result":{"value":240000}}'},
        {"role": "assistant", "content": '{"action":"tool_call","tool":"fetch_url","args":{"url":"http://sales-api/q2"}}'},
        {"role": "user",      "content": 'TOOL_RESULT fetch_url: {"ok":true,"result":"Q2 revenue: £1.4M"}'},
        {"role": "assistant", "content": '{"action":"tool_call","tool":"calculator","args":{"expression":"1400000*0.2"}}'},
        {"role": "user",      "content": 'TOOL_RESULT calculator: {"ok":true,"result":{"value":280000}}'},
        # These two are the "recent" messages that must survive verbatim:
        {"role": "assistant", "content": "I've gathered Q1 and Q2 data. Now let me compare."},
        {"role": "user",      "content": "Great — what is the year-to-date profit margin?"},
    ]

    _sub(f"Before compaction: {len(long_messages)} messages (max_messages={MAX_MESSAGES})")
    for i, m in enumerate(long_messages):
        content_preview = m["content"][:60].replace("\n", " ")
        print(f"  [{i:2d}] {m['role']:10s}: {content_preview}...")

    system_prompt = "You are a financial analysis assistant."
    verdict = compact_hook(system_prompt, long_messages)

    if not verdict:
        print("\n  No compaction triggered (messages within limit).")
        return

    compacted = verdict["messages"]
    _sub(f"After compaction: {len(compacted)} messages "
         f"({len(long_messages)} -> {len(compacted)}; "
         f"kept last {KEEP_RECENT} verbatim)")

    for i, m in enumerate(compacted):
        content_preview = m["content"][:80].replace("\n", " ")
        label = "SUMMARY" if i == 0 else f"msg {i}"
        print(f"  [{label:7s}] {m['role']:10s}: {content_preview}...")

    _sub("Full summary note content")
    print(compacted[0]["content"])

    # Verify counts
    assert len(compacted) == 1 + KEEP_RECENT, \
        f"BUG: expected {1 + KEEP_RECENT} messages after compaction, got {len(compacted)}"
    print(f"\n  [OK] Compaction produced {len(compacted)} messages "
          f"(1 summary + {KEEP_RECENT} recent).")

    _sub("Short message list (below threshold) — no compaction")
    short_messages = long_messages[:3]  # only 3 messages, under MAX_MESSAGES=6
    verdict2 = compact_hook(system_prompt, short_messages)
    if not verdict2:
        print(f"  [OK] Correctly returned {{}} for {len(short_messages)} messages "
              f"(below max_messages={MAX_MESSAGES}).")
    else:
        print(f"  [UNEXPECTED] Compaction triggered on {len(short_messages)} messages?")


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    print("Bundle F — Reliability Gateway + HITL + Context Compaction")
    print("Fully offline: no real LLM, no network, no new dependencies.")

    demo_retry_and_fallback()
    demo_cache()
    demo_budget()
    demo_hitl()
    demo_compaction()

    print()
    print("=" * 70)
    print("  ALL DEMOS COMPLETE")
    print("=" * 70)
