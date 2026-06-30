"""
hitl.py — Human-in-the-Loop Approval (the "manager sign-off" at the pass).

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
Some tools are risky — running arbitrary code, sending emails, transferring
money, deleting data. Before the kitchen executes a risky tool, you want a human
to say "yes, do that" or "no, stop". This module provides that gate.

It produces a function you can plug into the hooks system (before_tool seam)
that intercepts any tool call matching a list of "risky" tool names and routes
it to an "approver" callback. The approver returns True (allow) or False (deny).
In this demo the approver is a Python function. In production it's a message to a
Slack channel, a button in a UI, or a ticket in an approval queue — and the
agent WAITS until a real human responds.

Restaurant analogy: the restaurant manager (maître d') who must personally
approve any item over £80 on the bill before the waiter brings it to the table.
The chef (agent) can prepare the dish, but the plate doesn't leave the pass until
the manager signs off. If the manager says no, the dish goes back and the waiter
explains why. The agent gets the denial as a tool result and decides what to do
next — just like a chef deciding whether to suggest an alternative.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure AI Foundry "Human in the loop" pattern — there's no single managed service,
but the canonical implementation is:

  Agent suspends         → writes a "pending approval" record to Cosmos DB
  Approval UI/Slack bot  → queries Cosmos for pending items; human clicks Approve
  Approval triggers      → Azure Function or Event Grid event
  Function resumes agent → updates the Cosmos record; agent reads it and continues

In the Azure AI Agent Service this maps to a "run" that pauses at a "required
action" step, waiting for tool output to be submitted externally.

In LangGraph this is the `interrupt` node (LangGraph Cloud) + `resume` call:
the graph checkpoints its state, returns control to the caller, and is resumed
with the approval result. In HumanLayer (OSS) this is a decorator on the tool
that makes the agent block on an HTTP callback. All of these share the same
fundamental pattern: DURABLE PAUSE + external event + RESUME.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
On GCP, Cloud Workflows callbacks implement the durable-pause pattern natively:
the workflow suspends at a wait_callback step and publishes an approval request
to Pub/Sub; a Cloud Function or Slack bot delivers the human response back as a
callback event that resumes the workflow. Vertex AI Agent Engine provides
durable session pause-and-resume so the agent state survives the suspension
without manual checkpointing code. At DeepMind, the loop checkpoints its full
state and suspends on an approval event; a separate worker process, triggered by
the approval, resumes the saved session — threads are never blocked waiting for
human latency.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
  - The agent CANNOT block a thread waiting for human input. At 1000 concurrent
    agents, blocking threads is catastrophic (thread pool exhaustion). Instead:
    the agent checkpoint-saves its full state (tools called so far, messages,
    pending tool name + args), publishes an approval request to a queue or DB,
    and TERMINATES the run. A separate worker (or a scheduler) resumes the
    saved session when the approval event arrives.

  - Approval requests need EXPIRY: if a human doesn't respond within N minutes,
    the request auto-denies or escalates. This prevents stalled agents from
    accumulating indefinitely.

  - Approval events need an AUDIT TRAIL: who approved, what they saw, when —
    stored in an append-only log (not in the main state DB). This is a compliance
    requirement for high-risk actions.

  - You need IDEMPOTENCY: if the agent crashes after receiving approval but
    before executing the tool, the resume must not ask for approval again.
    The approval record must be written to durable storage BEFORE the tool runs.

================================================================================
## INTERVIEW ANGLE
================================================================================
Lead with: "HITL is not a checkbox — it's an architectural pattern. The
synchronous version in this demo is fine for teaching but wrong in production."

Then explain the durable-pause model: "In prod, the agent doesn't block a thread.
It saves its full state — every tool result it accumulated, the pending tool
call, the original message — checkpoints (which we already do in state.py), then
EXITS. The runtime platform receives an 'approval needed' event, notifies the
human (Slack, email, web UI), and when the human responds, it RESUMES the saved
session. The agent picks up exactly where it left off. This is why checkpoint-
at-every-step is so important: the HITL pause is just a longer-lived version of
the same recovery mechanism you need for crash resilience."

If pressed on the agent's perspective: "From the agent's point of view, the
denied tool call looks exactly like a tool error — the loop receives a failed
ToolResult, the model reads the reason string, and decides whether to retry with
different args, ask the user, or give a final answer. The agent doesn't need a
special code path for HITL. The hook layer handles it transparently."
"""

from typing import Callable


# ---------------------------------------------------------------------------
# Type aliases (documentation only — stdlib typing, no external deps)
# ---------------------------------------------------------------------------

# An approver is any callable that takes (tool_name, tool_args) and returns
# True (allow the call) or False (reject it). In prod this is an async call
# to an approval service; here it's a synchronous Python function.
ApproverFn = Callable[[str, dict], bool]

# The hook function signature expected by HookRegistry.register("before_tool"):
#   (name: str, args: dict) -> {"decision": "allow"} | {"decision": "deny", "reason": str}
BeforeToolHookFn = Callable[[str, dict], dict]


# ---------------------------------------------------------------------------
# Default risky tool names
# ---------------------------------------------------------------------------

# Tools whose names suggest they cause side effects: code execution, network
# writes, file operations, messaging. This is a conservative default list;
# callers can override via the require_for parameter.
DEFAULT_RISKY_TOOLS = frozenset({
    "run_code",         # arbitrary code execution — highest risk
    "execute",          # common alias for the above
    "shell",            # direct shell access
    "delete",           # data destruction
    "send_email",       # irreversible external communication
    "send_message",     # messaging (Slack, Teams, etc.)
    "create_payment",   # financial action
    "transfer",         # financial action
    "write_file",       # filesystem mutation
    "deploy",           # infrastructure change
})


# ---------------------------------------------------------------------------
# Factory: make_approval_hook
# ---------------------------------------------------------------------------

def make_approval_hook(
    approver: ApproverFn,
    require_for: frozenset | set | None = None,
) -> BeforeToolHookFn:
    """Build a before_tool hook function that gates risky tools on human approval.

    The returned function is suitable for direct registration:
        registry.register("before_tool", make_approval_hook(my_approver))

    The hook checks whether the requested tool is in the require_for set. If it
    is, it calls approver(name, args) and routes the verdict. If the tool is not
    in the set, the hook returns "allow" immediately — it is completely transparent
    to safe tool calls.

    Args:
        approver:    A callable (name, args) -> bool. Return True to allow the
                     tool call; False to deny it. Typical implementations:
                       - auto_approve: always returns True (testing, low-risk tools)
                       - deny_all:     always returns False (audit-only mode)
                       - allowlist_approver(set): allows specific tool+arg combos
                       - In prod: calls an approval queue and blocks until resolved.
                     Note: in prod, this function is ASYNC and the agent suspends
                     while waiting. See module docstring for the durable-pause model.

        require_for: Set of tool names that require approval. Defaults to
                     DEFAULT_RISKY_TOOLS — a conservative list of tools that
                     cause side effects. Pass an empty set to disable HITL for
                     all tools (useful for testing). Pass {"run_code"} to only
                     gate code execution, etc.

    Returns:
        A before_tool hook function with signature:
          (name: str, args: dict) -> {"decision": "allow"} | {"decision": "deny", "reason": str}

    Example:
        # Only ask for approval on code execution; auto-approve everything else.
        hook = make_approval_hook(auto_approve, require_for={"run_code"})
        hooks = HookRegistry()
        hooks.register("before_tool", hook)
        agent = Agent(llm, tools, state, hooks=hooks)
    """
    # Resolve the set of tools that need approval.
    # If the caller passes None, use the default conservative list.
    gated_tools: frozenset = frozenset(require_for) if require_for is not None else DEFAULT_RISKY_TOOLS

    def _approval_hook(name: str, args: dict) -> dict:
        """The hook function registered with HookRegistry.

        Logic:
          1. If the tool is not in gated_tools -> allow immediately (no-op).
          2. Call the approver to get a human decision.
          3. Map True -> "allow"; False -> "deny" (with a human-readable reason).

        In production this function does NOT return immediately after calling
        the approver. Instead it:
          a) Writes a "pending approval" record with (session_id, tool, args, timestamp)
             to a durable store (Cosmos DB, Postgres, Redis).
          b) Sends a notification (Slack block kit message, email, webhook) with
             Approve / Reject buttons whose callbacks carry the approval record ID.
          c) SUSPENDS the agent run (LangGraph interrupt / checkpoint + exit).
          d) A separate service process resumes the session when the button is clicked.
        Here we simulate this synchronously: the approver function is called and
        returns immediately, standing in for the full async approval flow.
        """

        # ---- Fast path: tool is not gated ----
        if name not in gated_tools:
            return {"decision": "allow"}

        # ---- Slow path: ask the approver ----
        # In prod: publish to approval queue; suspend; resume on callback.
        # Here: call synchronously (simulates human decision).
        try:
            approved: bool = approver(name, args)
        except Exception as exc:
            # A broken approver is a DENY (fail closed). If the approval
            # mechanism is down, we do not allow risky actions by default.
            # PROD: log this to the security audit stream, not just stderr.
            return {
                "decision": "deny",
                "reason": f"[approval system error: {type(exc).__name__}: {exc}]",
            }

        if approved:
            return {"decision": "allow"}
        else:
            return {
                "decision": "deny",
                "reason": "human rejected this tool call",
            }

    return _approval_hook


# ---------------------------------------------------------------------------
# Bundled example approvers
# ---------------------------------------------------------------------------

def auto_approve(name: str, args: dict) -> bool:
    """Approver that always says yes.

    Use for:
      - Testing the "approved" code path without needing a human.
      - Tools that are flagged as risky but are safe in a specific context.
      - Development environments where you trust all tool calls.

    PROD: never use this in production for genuinely risky tools. The whole
    point of HITL is to have a human in the loop; auto-approving defeats it.
    """
    print(f"  [HITL] AUTO-APPROVE: {name}({args})")
    return True


def deny_all(name: str, args: dict) -> bool:
    """Approver that always says no.

    Use for:
      - Testing the "denied" code path.
      - Audit-only mode where you want to observe what the agent WOULD do
        without allowing it to do anything.
      - Emergency kill switch: register this for all tools to halt a runaway
        agent without stopping the process.
    """
    print(f"  [HITL] DENY-ALL:     {name}({args})")
    return False


def make_allowlist_approver(allowed: dict[str, list[dict] | None]) -> ApproverFn:
    """Build an approver that allows specific (tool, args) combinations.

    Args:
        allowed: A mapping of {tool_name: list_of_allowed_arg_dicts | None}.
                 - None means "allow this tool regardless of args".
                 - A list means "allow this tool only if args match one of
                   these dicts exactly (subset match: allowed dict keys must
                   all be present in actual args with the same values)".

    Returns:
        An approver function (name, args) -> bool.

    Example:
        approver = make_allowlist_approver({
            "run_code": [{"code": "print('hello')"}],   # only this exact code
            "fetch_url": None,                           # any URL is fine
        })
    """
    def _allowlist_approver(name: str, args: dict) -> bool:
        if name not in allowed:
            print(f"  [HITL] ALLOWLIST: {name} not in allowlist -> DENY")
            return False

        allowed_patterns = allowed[name]
        if allowed_patterns is None:
            # Tool is in the allowlist with no arg restriction.
            print(f"  [HITL] ALLOWLIST: {name} -> ALLOW (unconditional)")
            return True

        # Check whether args match any of the allowed patterns (subset match).
        # A pattern matches if every key in the pattern is present in args
        # with the same value. Extra keys in args are ignored.
        for pattern in allowed_patterns:
            if all(args.get(k) == v for k, v in pattern.items()):
                print(f"  [HITL] ALLOWLIST: {name} matched pattern {pattern} -> ALLOW")
                return True

        print(f"  [HITL] ALLOWLIST: {name} args {args} matched no pattern -> DENY")
        return False

    return _allowlist_approver
