"""
a2a.py — Agent-to-Agent Protocol (the "hot-line between kitchens").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
Imagine two restaurants on the same street. Restaurant A is great at desserts
but its kitchen is swamped; restaurant B's pastry chef has spare capacity. If
they had a direct phone line, A's head chef could ring B and say "we need a
creme brulee for table 9 — here's the spec", and B would cook it and send it
over. That phone-line protocol — how they announce what they can do, how they
send a task, and how they send the result back — is A2A.

In agent-world:
  - Each agent advertises itself with an AgentCard: "I am Agent B; I specialise
    in data analysis; reach me at /agents/data-analyst".
  - When Agent A needs help, it sends a TaskRequest to B's endpoint.
  - B processes the task and returns a TaskResponse.

This is DIFFERENT from MCP (Model Context Protocol):
  - MCP connects an AGENT to its TOOLS (e.g. the agent calls a database tool
    via MCP). The relationship is vertical: agent -> capability.
  - A2A connects AGENTS to other AGENTS (peer delegation, possibly across
    organisations). The relationship is horizontal: agent <-> agent.
  - In a full system you'd use BOTH: an agent uses MCP to talk to its tools,
    and A2A to delegate subtasks to peer agents.

Restaurant analogy: MCP is the internal kitchen intercom ("station 3, fire the
fish"). A2A is the phone to the restaurant next door ("send over your pastry
chef for the wedding"). Different protocol, different trust boundary.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure AI Foundry's multi-agent framework is the managed version of this. Each
agent has an "endpoint" (an Azure AI Project endpoint + thread API); agents
coordinate by calling each other's endpoints with standardised message formats.

The real A2A specification (Google + partners, 2025) defines:
  - /.well-known/agent.json: the AgentCard served by every agent HTTP server.
  - POST /tasks: send a TaskRequest, receive a TaskResponse (or stream of events).
  - Agent discovery can be centralised (an agent registry) or decentralised
    (known card URLs, similar to OAuth /.well-known).

Our in-process version simulates the message exchange without the HTTP hop, so
you can study the protocol structure without needing a running server.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
A2A is Google's own open standard, so GCP is the reference platform: Vertex AI
Agent Engine and Agent Builder both support agent cards and A2A task delegation
natively, with agents discoverable via /.well-known/agent.json endpoints served
from Cloud Run or GKE. Agent Builder's agent registry acts as the centralised
card directory, removing the need for hardcoded endpoint references. At
DeepMind, native A2A delegation routes work across trust and billing boundaries
between research and product agents without bespoke integration code.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- AgentCards are served at real HTTP endpoints and registered in a central
  Agent Registry (think service mesh + service catalog). Agents discover peers
  via the registry, not hardcoded references.
- TaskRequest/TaskResponse travel over HTTP (or gRPC), with mTLS between agent
  pods for mutual authentication (SPIFFE workload identities).
- Each agent verifies the sender's identity before processing a task — you can't
  just impersonate agent A to trick agent B into running a task.
- Tasks are async at scale: the requester gets a task_id immediately and polls
  (or subscribes via SSE/WebSocket) for the response. Our synchronous in-process
  implementation blocks, which is fine for a demo but wrong at scale.
- A2A tasks carry a budget (max tokens, max wall-clock time) propagated from the
  root orchestrator. An agent that exceeds budget returns a status="budget_exceeded"
  TaskResponse, not an infinite loop.

================================================================================
## INTERVIEW ANGLE
================================================================================
Lead with the contrast: "MCP is agent-to-tool (vertical); A2A is agent-to-agent
(horizontal, peer delegation, possibly cross-org)." Then make the practical
point: in a real system you'd use both — MCP for the agent's own capabilities,
A2A when a task genuinely belongs to a different agent's domain. The boundary
matters for trust, billing, and SLO ownership: once you hand a task to peer B
via A2A, B owns its execution time and cost.

The AgentCard /.well-known pattern is the same as OIDC discovery: publish your
capabilities at a known URL so peers can discover them without a central registry.
"""

import uuid
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# AgentCard — the capability advertisement
# ---------------------------------------------------------------------------

@dataclass
class AgentCard:
    """Describes what an agent can do and how to reach it.

    In the real A2A spec this is served as JSON at /.well-known/agent.json on
    the agent's HTTP endpoint. Peers fetch it to discover capabilities before
    sending tasks. Here it's just a Python dataclass — no HTTP server needed.

    Fields:
        name:         Human-readable agent name (e.g. "Data Analyst").
        description:  What this agent is good at.
        skills:       List of capability tags (e.g. ["data-analysis", "sql"]).
                      Used by orchestrators to pick the right peer.
        endpoint:     The URL where task requests should be sent. In this
                      in-process implementation it's a string label (not a
                      real URL) so we can print it in demos.
        version:      Semver for the agent's API contract. Peers should check
                      this before assuming a specific request/response shape.
    """
    name: str
    description: str
    skills: list = field(default_factory=list)
    endpoint: str = "in-process"   # PROD: "https://agents.example.com/data-analyst"
    version: str = "1.0.0"

    def to_dict(self) -> dict:
        """Serialise to a dict — matches the JSON shape at /.well-known/agent.json."""
        return {
            "name": self.name,
            "description": self.description,
            "skills": self.skills,
            "endpoint": self.endpoint,
            "version": self.version,
        }


# ---------------------------------------------------------------------------
# TaskRequest / TaskResponse — the message exchange
# ---------------------------------------------------------------------------

@dataclass
class TaskRequest:
    """A unit of work sent from one agent to another.

    In the real A2A spec this is the POST body to /tasks.

    Fields:
        task_id:   Unique ID for this task (UUID). The requester uses this to
                   correlate async responses.
        from_agent: Name/ID of the requesting agent (for audit and trust checks).
        to_agent:  Name/ID of the target agent (matches AgentCard.name).
        input:     The task description or payload. Free-form string in our
                   simple version; real A2A supports structured parts (text,
                   file, data).
        metadata:  Optional key-value pairs for routing, budget, trace IDs, etc.
    """
    task_id: str
    from_agent: str
    to_agent: str
    input: str
    metadata: dict = field(default_factory=dict)

    @classmethod
    def new(cls, from_agent: str, to_agent: str, input_text: str, **metadata) -> "TaskRequest":
        """Convenience constructor: generates a task_id automatically."""
        return cls(
            task_id=uuid.uuid4().hex[:12],
            from_agent=from_agent,
            to_agent=to_agent,
            input=input_text,
            metadata=metadata,
        )


@dataclass
class TaskResponse:
    """The result of a task sent back from the worker agent to the requester.

    In the real A2A spec this is the response body from POST /tasks, or the
    final event in an SSE stream.

    Fields:
        task_id:  Mirrors the TaskRequest.task_id for correlation.
        status:   One of "complete", "failed", "budget_exceeded", "rejected".
        output:   The agent's answer / result. None if status is not "complete".
        error:    Error description if status is "failed".
        metadata: Optional key-value pairs (e.g. tokens used, latency).
    """
    task_id: str
    status: str                   # "complete" | "failed" | "budget_exceeded" | "rejected"
    output: Any = None
    error: str = ""
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# A2APeer — an Agent wrapped in the A2A protocol
# ---------------------------------------------------------------------------

class A2APeer:
    """Wraps an Agent with the A2A protocol: handle incoming tasks, delegate outgoing ones.

    An A2APeer has:
      - An AgentCard (what it advertises to peers)
      - An Agent (the underlying runtime that does the actual work)
      - handle_task(request) -> response  (inbound: process a task from a peer)
      - delegate(card, input_text) -> response  (outbound: send a task to a peer)

    In a real deployment each A2APeer would be a separate HTTP service. Here they
    share a process — we skip the network hop and call handle_task() directly.
    This keeps the demo self-contained while preserving the protocol structure.

    Restaurant analogy: the A2APeer is the restaurant's front-of-house manager.
    They receive orders from other restaurants (handle_task), relay them to the
    kitchen (agent.run), and also pick up the phone to order from peers
    (delegate). The kitchen (Agent) doesn't know or care whether the order came
    from a diner or a peer restaurant — it just cooks.
    """

    def __init__(self, card: AgentCard, agent, state):
        """
        Args:
            card:   This peer's AgentCard (its advertised identity + capabilities).
            agent:  An Agent instance that will handle the actual reasoning/tools.
            state:  A State instance for session management (passed to agent.run).
        """
        self.card = card
        self.agent = agent
        self.state = state

    def handle_task(self, request: TaskRequest) -> TaskResponse:
        """Process an incoming task request from a peer agent.

        This is the inbound side of A2A. In a real server this would be the
        POST /tasks HTTP handler. Here we call it directly (in-process).

        The agent runs in a fresh session so each task has isolated state.
        Exceptions are caught and returned as "failed" responses — the peer
        gets a structured error, not a Python traceback.

        Trust note: in production, validate request.from_agent against an
        allowlist before processing. An unauthenticated A2A endpoint is a
        prompt-injection surface — any agent could impersonate any other.
        """
        print(f"\n  [A2A] {self.card.name} received task {request.task_id!r} "
              f"from {request.from_agent!r}")
        print(f"  [A2A] Task input: {request.input!r}")

        try:
            # Each task gets its own fresh session — full context isolation.
            session_id = self.state.new_session()
            output = self.agent.run(session_id, request.input)
            print(f"  [A2A] {self.card.name} completed task {request.task_id!r}: "
                  f"{repr(output[:60])}...")
            return TaskResponse(
                task_id=request.task_id,
                status="complete",
                output=output,
                metadata={"worker": self.card.name, "session_id": session_id},
            )
        except Exception as e:
            # Never let a runtime error crash the protocol exchange.
            print(f"  [A2A] {self.card.name} FAILED task {request.task_id!r}: {e}")
            return TaskResponse(
                task_id=request.task_id,
                status="failed",
                error=f"{type(e).__name__}: {e}",
            )

    def delegate(self, peer: "A2APeer", input_text: str) -> TaskResponse:
        """Send a task to another peer agent and await its response.

        This is the outbound side of A2A. In a real client this would be an
        HTTP POST to peer.card.endpoint + "/tasks". Here we call handle_task
        directly — the protocol structure (TaskRequest/TaskResponse) is
        preserved even though the transport is in-process.

        PROD: replace the direct handle_task() call with:
            requests.post(peer.card.endpoint + "/tasks",
                          json=request.__dict__, timeout=30)
        Everything else stays the same.

        Args:
            peer:       The A2APeer to delegate to (simulates the remote endpoint).
            input_text: The task to send.

        Returns:
            TaskResponse from the peer.
        """
        request = TaskRequest.new(
            from_agent=self.card.name,
            to_agent=peer.card.name,
            input_text=input_text,
        )
        print(f"\n  [A2A] {self.card.name} delegating task {request.task_id!r} "
              f"to {peer.card.name!r}")
        print(f"  [A2A] TaskRequest: from={request.from_agent!r}, "
              f"to={request.to_agent!r}, input={repr(request.input[:60])}")

        # In-process: directly call the peer's handler.
        # PROD: HTTP POST to peer.card.endpoint + "/tasks".
        response = peer.handle_task(request)

        print(f"  [A2A] TaskResponse: task_id={response.task_id!r}, "
              f"status={response.status!r}, output={str(response.output)[:60]!r}")
        return response
