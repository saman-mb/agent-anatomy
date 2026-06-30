"""
hooks.py — The Lifecycle Hook Pipeline (the "health inspector").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
A tiny event pipeline that sits INSIDE the agent loop and can BLOCK, MODIFY, or
OBSERVE things at five fixed points (hooks). Think of it as a series of
checkpoints the loop must pass through on every step. Each checkpoint can say
"yes, continue", "no, deny this", or "yes, but swap this out for something safer".

This is fundamentally different from the tracer in agent.py. The tracer is
read-only — it watches like a security camera. Hooks can HALT the kitchen.
That is the whole point: policy is ENFORCED here, not just recorded.

Five hook events fired by the loop (in the order they happen):
  before_llm    -> gate the model call; can modify prompts or short-circuit.
  before_tool   -> gate every tool invocation; can deny or rewrite args.
  after_tool    -> observe / modify every tool result before the loop sees it.
  before_final  -> output guardrail; can redact the answer before it is returned.
  after_turn    -> observe-only; the full turn record after everything completes.

Restaurant analogy: the health inspector who can halt service. The tracer
(agent.py) is a photographer who documents what happens. The health inspector
has a clipboard, a badge, and the authority to shut down any station — and the
inspector's verdict is BINDING, not advisory. Multiple inspectors arrive in
order; the first one who raises a red flag wins on deny decisions.

================================================================================
3. AT SCALE (1000s of agent instances)
================================================================================
At scale, hooks become a distributed policy pipeline. The HookRegistry runs
in-process per agent instance, but policy evaluation often centralises:

  - Shared policy store (distributed DB like etcd/Consul) holds rule sets.
    Agent instances watch for changes and hot-reload without restart.
  - Each hook evaluates locally first (fast path). On deny, it reports to a
    central audit log (message queue / streaming pipeline) for compliance.
  - before_llm / before_final often delegate to a sidecar or service-mesh
    filter — the agent pod calls a local endpoint that enforces content
    safety, rate limits, and PII redaction before reaching the model.
  - Hook ordering is critical: register deny hooks before modify hooks.
    At scale this is config-driven, not code-driven — a YAML/protobuf
    spec defines the pipeline per agent class or tenant.
  - Telemetry: each hook emits a span/metric. Aggregated across instances
    they feed a policy dashboard (deny rates, latency per hook, etc.).

The hook is still the integration point; at scale the implementation plugs
into shared infra rather than embedding logic in each agent process.

"""

from collections import defaultdict


# ---------------------------------------------------------------------------
# Event names — the five fixed points in the agent loop.
# ---------------------------------------------------------------------------
BEFORE_LLM   = "before_llm"    # gate the model call
BEFORE_TOOL  = "before_tool"   # gate a tool invocation
AFTER_TOOL   = "after_tool"    # observe/modify a tool result
BEFORE_FINAL = "before_final"  # output guardrail on the final answer
AFTER_TURN   = "after_turn"    # observe-only, fires after the turn completes

ALL_EVENTS = (BEFORE_LLM, BEFORE_TOOL, AFTER_TOOL, BEFORE_FINAL, AFTER_TURN)


# ---------------------------------------------------------------------------
# Return-value contracts for each event type.
#
# before_llm(system_prompt: str, messages: list) -> dict | None
#   None or {}        -> no change, proceed normally
#   {"system": .., "messages": ..} -> use these instead (either key optional)
#   {"abort": True, "answer": ..}  -> skip the LLM; return `answer` as final
#
# before_tool(name: str, args: dict) -> dict | None
#   None or {}                       -> treated as {"decision": "allow"}
#   {"decision": "allow"}            -> permit the tool call
#   {"decision": "deny", "reason": .} -> block; loop synthesises a failed result
#   {"decision": "modify", "args": .} -> swap args; loop uses the new args
#   NOTE: first "deny" verdict in registration order wins; later hooks skip.
#
# after_tool(name: str, args: dict, result: dict) -> dict | None
#   None or {}  -> no change; loop sees the original result
#   {..}        -> the returned dict becomes the new result (must be ok/error shape)
#
# before_final(answer: str) -> dict | None
#   None or {}             -> no change; answer is returned as-is
#   {"answer": ..}         -> replace the answer with this (redaction / rewrite)
#   {"blocked": True, "answer": ..} -> blocked; loop returns the replacement
#
# after_turn(record: dict) -> None
#   Observe-only. Return value is ignored.
# ---------------------------------------------------------------------------


class HookRegistry:
    """Ordered pipeline of callables per event. Register many; they run in order.

    The pipeline is intentionally SIMPLE: plain callables, no async, no threads.
    Complexity lives in the individual hook functions (guardrails.py), not here.
    The registry is just a list-of-lists and a dispatch table.
    """

    def __init__(self):
        # Each event maps to an ordered list of callables.
        # defaultdict means you never get a KeyError for a valid event name.
        self._hooks: dict[str, list] = defaultdict(list)

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, event: str, fn) -> None:
        """Append a hook callable to the pipeline for `event`.

        Hooks fire in registration order. Register the most restrictive /
        highest-priority hook last if you want it to have the final say on
        MODIFY decisions (last writer wins for modifications); register it
        FIRST if you want a deny from it to short-circuit the whole pipeline
        (first deny wins for BEFORE_TOOL deny verdicts).

        Args:
            event: one of the module-level constants (BEFORE_LLM, etc.)
            fn:    callable matching the event's signature (see module docstring)
        """
        if event not in ALL_EVENTS:
            raise ValueError(f"Unknown hook event {event!r}. "
                             f"Must be one of: {ALL_EVENTS}")
        self._hooks[event].append(fn)

    # ------------------------------------------------------------------
    # Dispatch — one method per event so the agent loop code is readable.
    # ------------------------------------------------------------------

    def run_before_llm(self, system_prompt: str, messages: list) -> dict:
        """Run all before_llm hooks in order. Returns a merged verdict dict.

        Possible returns:
          {}                                -> proceed unchanged
          {"system": .., "messages": ..}   -> use modified prompt/messages
          {"abort": True, "answer": ..}    -> skip LLM; use answer directly
        """
        current_system = system_prompt
        current_messages = messages

        for fn in self._hooks[BEFORE_LLM]:
            try:
                verdict = fn(current_system, current_messages) or {}
            except Exception as e:
                # A broken hook fails CLOSED: abort with an error answer so
                # the loop doesn't proceed with an uninspected prompt.
                return {"abort": True,
                        "answer": f"[hook error in before_llm: {type(e).__name__}: {e}]"}

            if verdict.get("abort"):
                # Short-circuit immediately — don't run remaining hooks.
                return verdict

            # Accumulate modifications for the next hook in the pipeline.
            if "system" in verdict:
                current_system = verdict["system"]
            if "messages" in verdict:
                current_messages = verdict["messages"]

        # Return the (possibly modified) values for the loop to use.
        result = {}
        if current_system != system_prompt:
            result["system"] = current_system
        if current_messages is not messages:
            result["messages"] = current_messages
        return result

    def run_before_tool(self, name: str, args: dict) -> dict:
        """Run all before_tool hooks. First deny verdict wins (skips remaining).

        Returns:
          {"decision": "allow"}              -> caller may proceed
          {"decision": "deny", "reason": ..} -> caller must NOT call the tool
          {"decision": "modify", "args": ..} -> caller should use the new args
        """
        current_args = args

        for fn in self._hooks[BEFORE_TOOL]:
            try:
                verdict = fn(name, current_args) or {}
            except Exception as e:
                # Fail CLOSED: treat a crashing hook as a deny.
                return {"decision": "deny",
                        "reason": f"[hook error in before_tool: {type(e).__name__}: {e}]"}

            decision = verdict.get("decision", "allow")

            if decision == "deny":
                # First deny wins — stop inspecting, return the block.
                return {"decision": "deny", "reason": verdict.get("reason", "denied by policy")}

            if decision == "modify":
                # Update args so subsequent hooks see the sanitised version.
                current_args = verdict.get("args", current_args)

        # If args were modified by one or more hooks, return the final args.
        if current_args is not args:
            return {"decision": "modify", "args": current_args}
        return {"decision": "allow"}

    def run_after_tool(self, name: str, args: dict, result: dict) -> dict:
        """Run all after_tool hooks. Each may replace the result; last writer wins.

        Returns the (possibly modified) result dict.
        """
        current_result = result

        for fn in self._hooks[AFTER_TOOL]:
            try:
                verdict = fn(name, args, current_result) or {}
            except Exception as e:
                # Non-critical hook; log but don't block. The original result
                # passes through so the loop can continue.
                # PROD: emit a metric/alert here; a broken after_tool hook is a
                # compliance gap (it was supposed to scrub a result and didn't).
                print(f"  [HOOK WARN] after_tool hook error ({type(e).__name__}: {e}); "
                      f"original result passed through.")
                continue

            if verdict:
                current_result = verdict

        return current_result

    def run_before_final(self, answer: str) -> dict:
        """Run all before_final hooks. Each may rewrite the answer; last writer wins.

        Returns:
          {}                              -> answer is unchanged
          {"answer": ..}                 -> use this answer instead
          {"blocked": True, "answer": ..} -> answer was blocked; use replacement
        """
        current_answer = answer
        blocked = False

        for fn in self._hooks[BEFORE_FINAL]:
            try:
                verdict = fn(current_answer) or {}
            except Exception as e:
                # Fail closed: treat a crashing output filter as a block so we
                # don't accidentally leak data through a broken redaction hook.
                return {"blocked": True,
                        "answer": f"[output filter error: {type(e).__name__}: {e}]"}

            if verdict.get("blocked"):
                blocked = True
            if "answer" in verdict:
                current_answer = verdict["answer"]

        if blocked:
            return {"blocked": True, "answer": current_answer}
        if current_answer != answer:
            return {"answer": current_answer}
        return {}

    def run_after_turn(self, record: dict) -> None:
        """Run all after_turn hooks. Observe-only; return values are ignored."""
        for fn in self._hooks[AFTER_TURN]:
            try:
                fn(record)
            except Exception as e:
                # Non-fatal. PROD: emit an alert — a broken audit hook is a
                # compliance gap (the event was not recorded).
                print(f"  [HOOK WARN] after_turn hook error ({type(e).__name__}: {e})")

    # ------------------------------------------------------------------
    # Generic run() — convenience dispatcher for callers who have the event
    # name as a string (e.g. tests, tooling). The agent loop uses the typed
    # methods above for clarity.
    # ------------------------------------------------------------------

    def run(self, event: str, *args):
        """Dispatch to the typed run_* method for `event`.

        This is the generic entry point for tests and tooling. The agent loop
        calls the typed methods (run_before_llm, run_before_tool, etc.) directly
        because explicit names make the loop readable.
        """
        dispatch = {
            BEFORE_LLM:   self.run_before_llm,
            BEFORE_TOOL:  self.run_before_tool,
            AFTER_TOOL:   self.run_after_tool,
            BEFORE_FINAL: self.run_before_final,
            AFTER_TURN:   self.run_after_turn,
        }
        if event not in dispatch:
            raise ValueError(f"Unknown event {event!r}")
        return dispatch[event](*args)
