"""
tools.py — The Capabilities Layer (the "knife rack").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
A registry of things the agent is allowed to DO. Each tool has a name, a
human-readable description, a JSON schema for its arguments, and the Python
function that runs it. Tools register themselves at runtime; the agent loop
never hardcodes them. list_tools() produces the catalogue we inject into the
model's prompt — that is literally how the agent "discovers" what it can do.

Restaurant analogy: the knife rack. Every tool is a labelled knife. The label
(description) says what it's for; the card (schema) says how to hold it safely;
some knives sit in a locked case (auth_enabled). The chef reads labels and picks
— knives are not welded to the chef's hands.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure API Management (APIM). It fronts your backend APIs with a catalogue,
schema enforcement, per-API auth/keys, and rate limits — our auth_enabled flag
is the toy version of APIM's subscription/policy layer. In production an agent's
"tools" are very often just APIM-fronted REST APIs.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
Vertex AI function calling / tool config, or ADK (Agent Development Kit) tools,
with tool backends fronted by Apigee for schema enforcement, rate limits, and
per-API auth — the GCP counterpart to APIM. DeepMind runs a shared
tool/function registry service that the agent runtime discovers at runtime,
rather than each agent carrying its own catalogue.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- The registry is no longer an in-process dict; it's a shared service so 1000s
  of agents see the same catalogue and tools deploy independently of the engine.
- Schema validation gets strict (real JSON Schema lib), because the model WILL
  hallucinate args and a bad tool team WILL register a broken schema.
- VERSIONING becomes mandatory: a tool's schema is a contract. Changing it
  breaks in-flight agents AND resumed sessions (see state.py). You register
  fetch_url@v2 and keep @v1 alive until old sessions drain — never mutate in
  place. Tools are APIs; APIs have versions and deprecation windows.

================================================================================
4. PRODUCTION TOPOLOGY — why this is NOT an in-process dict at scale
================================================================================
Two things in this file are fake-for-the-demo: (a) the registry is an in-memory
dict, and (b) a tool's handler is a local Python function. Both change.

  THE REGISTRY becomes a shared service backed by a real DB (Postgres):
    table tools(name, version, description, input_schema JSONB, owner,
                auth_policy, status, deprecated_at)  PRIMARY KEY (name, version)
  Rows are IMMUTABLE — a new version is a new row, never an UPDATE. This is a
  schema registry (think Confluent Schema Registry for Kafka, but for tools).
  Agent pods don't each hold the truth; they hold an L1 cache (the in-mem dict
  here) of a catalogue fetched from the registry service, refreshed on a short
  TTL or pushed via a watch. New tool = INSERT a row + deploy a pod; the engine
  never redeploys.

  THE TOOLS become independent microservices, not functions:
    registry.call(name, args)  -->  authenticated RPC/HTTP to
    tool-<name>.tools.svc.cluster.local  (its own Deployment/pods)
  fronted by an API gateway (APIM / Envoy). So call() in prod is a network call
  with: a per-tool TIMEOUT, an IDEMPOTENCY KEY (so a retry doesn't run the side
  effect twice), per-tenant RATE LIMITS/QUOTAS, and real AUTHZ.

  AUTH stops being a bool: the agent pod presents a workload identity
  (SPIFFE/mTLS or OIDC); the gateway checks "may THIS agent call THIS tool
  version?" against centrally-stored policy. The tool can't authorise itself and
  neither can the agent — the gateway is the policy decision point.

  RESULT FLOW: every call emits a span (trace_id propagated from the LLM call)
  and structured success/failure that the loop persists to state.py — so a
  resumed agent on a DIFFERENT pod sees exactly what the original tried.

================================================================================
## INTERVIEW ANGLE
================================================================================
Make the decoupling point: a registry lets 1000 teams ship tools without ever
touching the core loop, and feeding list_tools() into the prompt means the model
learns new capabilities with zero retraining. The price is that the tool set is
now dynamic and untrusted, so arg validation and "tool not found" handling stop
being optional. If asked what bites you in prod, say tool VERSIONING — a schema
change silently breaks resumed sessions unless you version and deprecate.
"""

from dataclasses import dataclass
from typing import Callable, Any


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict          # {"arg_name": "type-or-description", ...}
    handler: Callable[..., Any]
    auth_enabled: bool = False  # locked-case knife: requires explicit permission


class ToolRegistry:
    def __init__(self):
        # PROD: not the source of truth. This dict is an L1 CACHE of a shared
        # registry service backed by Postgres (immutable rows keyed by
        # (name, version)), refreshed on a TTL or a watch. 1000s of agent pods
        # see one catalogue; tools deploy without touching the engine.
        self._tools: dict[str, Tool] = {}

    def register(self, name, description, input_schema, handler, auth_enabled=False):
        if name in self._tools:
            raise ValueError(f"tool {name!r} already registered (register a new "
                             f"version instead of mutating in place)")
        self._tools[name] = Tool(name, description, input_schema, handler, auth_enabled)

    def unregister(self, name):
        self._tools.pop(name, None)

    def list_tools(self):
        """Catalogue for the model's prompt — this IS runtime discovery."""
        return [{"name": t.name, "description": t.description,
                 "input_schema": t.input_schema, "auth_required": t.auth_enabled}
                for t in self._tools.values()]

    def call(self, name, args, authorized=False):
        """Invoke a tool by name. Returns a result dict the loop can persist.
        Never raises on user/model error — turns failures into structured data."""
        tool = self._tools.get(name)
        if tool is None:
            return {"ok": False, "error": f"unknown tool {name!r}"}
        if tool.auth_enabled and not authorized:
            return {"ok": False, "error": f"tool {name!r} requires authorization"}
        missing = [k for k in tool.input_schema if k not in (args or {})]
        if missing:
            return {"ok": False, "error": f"missing args {missing} for {name!r}"}
        try:
            # PROD: not a local call. This is an authenticated RPC/HTTP hop to
            # tool-<name>.tools.svc.cluster.local through an API gateway, with a
            # per-tool timeout, an idempotency key (retry-safe side effects),
            # per-tenant quotas, and gateway-enforced authz on workload identity.
            return {"ok": True, "result": tool.handler(**args)}
        except Exception as e:  # a tool bug must not crash the agent loop
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
