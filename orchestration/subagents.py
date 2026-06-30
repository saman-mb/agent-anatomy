"""
subagents.py — Orchestrator/Worker Pattern (the "expeditor + station chefs").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
In a real restaurant kitchen, the expeditor (head of the pass) coordinates the
stations: "Table 12 needs a fish and two steaks — fish station, you're on the
sea bass; meat station, fire the ribeyes." Each station works independently and
hands their result back to the expeditor, who plates the complete dish.

This module gives your agent the same power: a LEAD agent can delegate sub-tasks
to SPECIALIST agents by calling a tool called "spawn_agent". The specialist runs
in its own isolated session, produces a result, and returns it. The lead agent
then uses that result — just like any other tool output — to form its final answer.

The key insight: delegation is JUST ANOTHER TOOL. The lead agent learns about
"spawn_agent" from the tool catalogue (injected into its prompt) and calls it
exactly like it would call "calculator" or "fetch_url". No special orchestration
code needed in the main loop — the loop is already general.

================================================================================
3. AT SCALE (1000s of agent instances)
================================================================================
At thousands of instances, orchestrator/worker becomes a distributed task
orchestration problem:

  TASK QUEUES — The lead agent publishes sub-tasks to a message queue (Redis
  Streams, Kafka, NATS). Worker agents pull from topic-based queues filtered by
  role/skill. This decouples the lead from knowing which specific worker runs
  the task — workers are fungible. Back-pressure from queue length prevents the
  lead from overwhelming workers.

  WORKER POOL — Workers are stateless microservices behind a load balancer, or
  Kubernetes pods with HPA scaling on queue depth. Each worker registers its
  allowed tools and roles in a service registry on startup. The orchestrator
  queries the registry to find capable workers; no hardcoded role-to-endpoint
  mapping.

  CONNECTION POOLING — The orchestrator reuses a pool of gRPC connections to
  workers instead of opening a new connection per sub-task. A sidecar or service
  mesh (Envoy, Istio) manages the pool, retries, and circuit breaking per
  worker endpoint.

  RESULT AGGREGATION — Workers write results to a shared DB keyed by task_id.
  The orchestrator polls or subscribes to a results topic. Fan-in is bounded:
  the orchestrator sets a deadline; incomplete results timeout to a safe default
  rather than blocking forever.

  LEAST-PRIVILEGE — Tool permissions are enforced by a policy engine (OPA, Cedar)
  at the worker side, not just filtered at the orchestrator. Workers verify each
  incoming task's claimed role against the policy before executing.

Our in-process spawn is the simplest possible version of this — one process,
no network hops, no queue.

"""

import uuid
from core.agent import Agent
from core.state import State
from core.tools import ToolRegistry


# ---- role-specific system prompts ------------------------------------------
# Each role gets a distinct personality and instruction set. The lead agent
# picks the role string; we map it to a detailed prompt here. In production
# this mapping lives in a config file or a roles registry service, not hardcoded.

_ROLE_PROMPTS = {
    "researcher": (
        "You are a research specialist. Your job is to gather and summarise "
        "information relevant to the given task. Be thorough, cite your sources "
        "(or note if you're using general knowledge), and structure your findings "
        "clearly. Use available read-only tools if helpful."
    ),
    "coder": (
        "You are a coding specialist. Your job is to write correct, clear Python "
        "code for the given task. Use run_code to test your snippets if available. "
        "Return the final code and a brief explanation of what it does."
    ),
    "summariser": (
        "You are a summarisation specialist. Condense the given content into a "
        "clear, concise summary. Preserve the most important facts and discard "
        "filler. Aim for 3-5 sentences unless instructed otherwise."
    ),
    # Fallback: any unknown role gets a generic helpful agent prompt.
    "_default": (
        "You are a helpful specialist agent. Complete the given task to the best "
        "of your ability using the tools available to you."
    ),
}


def _role_system_prompt(role: str) -> str:
    """Return the system prompt for a given role string.

    Unknown roles fall back to the generic specialist prompt — the lead agent
    can invent new roles and they'll still get a sensible starting point.
    """
    return _ROLE_PROMPTS.get(role.lower().strip(), _ROLE_PROMPTS["_default"])


# ---- tool subset factory ---------------------------------------------------
# In production, this is a permissions table: role -> allowed tool names.
# Here it's a simple dict of role -> list of tool names.

_ROLE_TOOLS = {
    "researcher":  ["calculator", "fetch_url"],     # read-only tools only
    "coder":       ["calculator", "run_code"],       # calculation + sandboxed execution
    "summariser":  [],                               # no tools needed; pure language task
    "_default":    None,                             # None = inherit all tools from parent
}


def _build_tool_subset(parent_registry: ToolRegistry, role: str) -> ToolRegistry:
    """Build a restricted ToolRegistry for a given role.

    The specialist only sees (and can call) the tools in its allowed list.
    If the role has no entry or maps to None, it inherits the full registry.

    This is least-privilege: the model can't call a tool it doesn't know about,
    because the tool catalogue injected into its prompt won't list it.
    """
    allowed_names = _ROLE_TOOLS.get(role.lower().strip(), _ROLE_TOOLS["_default"])
    if allowed_names is None:
        # No restriction — return the full parent registry as-is.
        return parent_registry

    # Build a fresh registry containing only the allowed tools.
    subset = ToolRegistry()
    parent_tools = {t["name"]: t for t in parent_registry.list_tools()}
    for name in allowed_names:
        if name in parent_tools:
            # Re-register the tool by pulling its handler from the parent.
            # We access _tools directly because ToolRegistry has no get-by-name
            # public method — this is acceptable in a teaching runtime.
            original = parent_registry._tools[name]
            subset.register(
                original.name,
                original.description,
                original.input_schema,
                original.handler,
                original.auth_enabled,
            )
    return subset


# ---- public factory ---------------------------------------------------------

def make_spawn_agent_tool(llm, state_path: str, parent_registry: ToolRegistry):
    """Create a spawn_agent tool tuple suitable for ToolRegistry.register().

    Returns (name, description, input_schema, handler) — the four arguments
    that ToolRegistry.register() expects. The caller wires them together:

        name, desc, schema, handler = make_spawn_agent_tool(llm, "agents.db", registry)
        registry.register(name, desc, schema, handler)

    Why a factory? The handler closes over (llm, state_path, parent_registry) so
    each invocation of the tool can build a fresh sub-agent using the right
    infrastructure without any global state.

    Args:
        llm:             The LLM adapter to give to sub-agents. In production you
                         might give each sub-agent its own rate-limited client; here
                         we share the same adapter (it's stateless).
        state_path:      Path to the SQLite database for sub-agent state. Each
                         sub-agent session gets its own session_id, so sharing one
                         DB is fine — they write to separate rows.
        parent_registry: The full tool registry. Each role gets a restricted subset
                         (see _build_tool_subset). The lead agent uses whatever
                         registry you give IT separately; this is the pool to draw
                         from for specialists.

    Returns:
        tuple: (name: str, description: str, input_schema: dict, handler: callable)
    """

    def _spawn_agent_handler(role: str, task: str) -> dict:
        """Run a specialist agent for the given role and task.

        This is what runs when the lead agent calls the spawn_agent tool. It:
          1. Builds a fresh State + restricted ToolRegistry for the sub-agent.
          2. Creates an Agent with a role-specific system prompt.
          3. Runs the sub-agent in its own isolated session.
          4. Returns the sub-agent's output as a result dict.

        Context isolation: each call creates a NEW State session. The sub-agent
        has no access to the lead agent's session history, tool results, or
        message context. This is intentional — it prevents prompt contamination
        and makes sub-agent costs independently accountable.

        PROD: the sub-agent's session_id should be linked to the parent's
        session_id via a job_id column in the sessions table, so you can
        reconstruct the full agent tree for debugging or billing.
        """
        print(f"  [SPAWN] Spawning sub-agent: role={role!r} | task={task!r}")

        # Fresh state — the sub-agent writes to its own session rows in the DB.
        sub_state = State(state_path)
        sub_session_id = sub_state.new_session()

        # Restricted tool subset for this role (least-privilege).
        sub_registry = _build_tool_subset(parent_registry, role)

        # Role-specific system prompt (the sub-agent's personality).
        sub_system_prompt = _role_system_prompt(role)

        # Fresh agent — completely isolated context.
        sub_agent = Agent(
            llm=llm,
            tools=sub_registry,
            state=sub_state,
            system_prompt=sub_system_prompt,
            max_steps=6,          # sub-agents get a smaller step budget
            auto_authorize=True,  # PROD: gate on the role's permissions
        )

        print(f"  [SPAWN] Sub-agent session: {sub_session_id}")
        result_text = sub_agent.run(sub_session_id, task)
        print(f"  [SPAWN] Sub-agent returned: {repr(result_text[:80])}...")

        return {
            "role": role,
            "session_id": sub_session_id,  # so the lead can audit the sub-session
            "result": result_text,
        }

    # Return the four-tuple that ToolRegistry.register() expects.
    return (
        "spawn_agent",
        (
            "Delegate a sub-task to a specialist agent. The agent runs in its own "
            "isolated session and returns its result. Use this when a sub-task "
            "requires a specialist perspective (e.g. role='researcher' to gather "
            "information, role='coder' to write code, role='summariser' to condense "
            "content). Available roles: researcher, coder, summariser."
        ),
        {
            "role": "The specialist role for the sub-agent (e.g. 'researcher', 'coder', 'summariser')",
            "task": "The specific task description for the sub-agent to complete",
        },
        _spawn_agent_handler,
    )
