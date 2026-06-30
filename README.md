# Agent Anatomy

A teaching-grade agent runtime: the engine that sits between a language model and
the real world, deciding what the model may do, doing it safely, and remembering
what happened. Built to understand agent-platform architecture, not to ship.

## Start here — the core six

The platform starts with six files in `core/`. Read them in order; each docstring
explains the layer in plain English, how it works at scale with 1000s of agent
instances, and what changes when you move from 1 agent to a fleet.

| File | Layer | Kitchen analogy |
|---|---|---|
| [core/llm.py](core/llm.py) | reasoning — JSON-mode model adapter, graceful fallback | head chef |
| [core/tools.py](core/tools.py) | capabilities — runtime registry, per-tool auth, versioning | knife rack |
| [core/state.py](core/state.py) | durable memory — SQLite, checkpoint every step | order tickets |
| [core/agent.py](core/agent.py) | orchestration — the perceive→think→act→observe loop | kitchen workflow |
| [core/sandbox.py](core/sandbox.py) | isolation — Docker-isolated code execution | hygiene station |
| [core/main.py](core/main.py) | composition — wiring + demo runner | the pass |

## Then go deeper — the extended modules

Once the core clicks, the remaining modules show what production agent platforms
actually need. Each one is self-contained — read the ones that interest you.

| Package | Module | What it covers |
|---|---|---|
| `memory/` | [memory.py](memory/memory.py) | Long-term memory with hybrid search (vector + BM25) |
| `memory/` | [hybrid_search.py](memory/hybrid_search.py) | Vector + keyword search fusion |
| `memory/` | [context_window.py](memory/context_window.py) | Context window management — truncation, summarization |
| `safety/` | [guardrails.py](safety/guardrails.py) | Input/output guardrails — content filtering, PII redaction |
| `safety/` | [model_guardrail.py](safety/model_guardrail.py) | Model-level safety — refusal, topic blocking |
| `safety/` | [hitl.py](safety/hitl.py) | Human-in-the-loop — approval gates, escalation |
| `safety/` | [verifier.py](safety/verifier.py) | Output verification — fact-checking, consistency |
| `safety/` | [circuit_breaker.py](safety/circuit_breaker.py) | Reliability — circuit breaker pattern for failing services |
| `orchestration/` | [router.py](orchestration/router.py) | Request routing — load balancing, model selection |
| `orchestration/` | [gateway.py](orchestration/gateway.py) | API gateway — auth, rate limiting, request shaping |
| `orchestration/` | [subagents.py](orchestration/subagents.py) | Multi-agent orchestration — delegation, result merging |
| `orchestration/` | [a2a.py](orchestration/a2a.py) | Agent-to-agent communication protocol |
| `orchestration/` | [ralph.py](orchestration/ralph.py) | Ralph — the recursive agent loop |
| `orchestration/` | [parallel_tools.py](orchestration/parallel_tools.py) | Concurrent tool execution |
| `orchestration/` | [tree_search.py](orchestration/tree_search.py) | Planning — tree-of-thought reasoning |
| `orchestration/` | [agent_graph.py](orchestration/agent_graph.py) | Agent graph — state machine orchestration |
| `observability/` | [trace.py](observability/trace.py) | Structured traces, spans, latency tracking |
| `observability/` | [flywheel.py](observability/flywheel.py) | Feedback loop — logging, metrics, continuous improvement |
| `observability/` | [hooks.py](observability/hooks.py) | Lifecycle hooks — pre/post execution callbacks |
| `integrations/` | [mcp_client.py](integrations/mcp_client.py) | MCP client — connecting to external tool servers |
| `integrations/` | [mcp_server.py](integrations/mcp_server.py) | MCP server — exposing tools via Model Context Protocol |
| `integrations/` | [skills.py](integrations/skills.py) | Skill registry — dynamic capability loading |
| `ops/` | [tenant.py](ops/tenant.py) | Multi-tenancy — isolation, per-tenant config |
| `ops/` | [prompt_registry.py](ops/prompt_registry.py) | Prompt management — versioning, A/B testing |
| `ops/` | [evals.py](ops/evals.py) | Evaluation pipeline — grading agent outputs against test cases |

Demos and walkthroughs live in `demos/`. See [demos/README.md](demos/README.md)
for a learning path — start with `demo_platform.py`.

Architecture diagrams (toy vs. production) are in [docs/architecture.md](docs/architecture.md).

---

## Prerequisites

- **Python 3.11+** and `pip install requests` (everything else is stdlib).
- **Docker** — required only for the `run_code` tool (the sandbox). Without it,
  `run_code` returns a structured "docker not available" error and the rest of
  the runtime carries on.
- **A local LLM** for live mode — any OpenAI-compatible server. Defaults in
  [llm.py](llm.py) point at `http://localhost:8080/v1`, model
  `qwen3.6-35b-a3b-ud` (llama-swap). Change the constructor args for a different
  host/model. **Scripted mode needs no model at all.**

---

## Running the demo

There are three modes. Start with scripted — it always works, no model needed.

**Important:** all commands must be run from the project root directory
(`/path/to/agent-anatomy/`), not from `core/`. The runtime uses `core.*`
package imports.

### 1. Scripted demo (deterministic, offline)
```bash
python3 -m core.main
```
Runs a fixed scenario with a hardcoded sequence of model decisions
(`ScriptedLLM`). Use this to watch the loop and to test orchestration without a
model in the way. It still calls the real tools and the real sandbox.

### 2. Live demo (your local model drives the loop)
```bash
python3 -m core.main --live
```
Same scenario, but the **model** decides each step. You'll see it choose
`calculator`, then `run_code` (executed in Docker), then `fetch_url`, then write
its own summary. Requires your LLM host to be up.

### 3. Interactive mode (chat with the agent)
```bash
python3 -m core.main -i
```
Prompts you for input and runs a full agent turn per message. Ctrl-C to quit.
**Requires a running LLM** — defaults to `http://localhost:8080/v1` via
llama-swap. Without a live model, this mode fails immediately.

---

## Reading the trace

Every step prints a timestamped line showing the loop phase:

```
  [17:40:01] THINK  -> tool_call: calculator      # model decided
  [17:40:01] ACT    -> calculator => {...}          # tool ran, result observed
  [17:40:04] THINK  -> tool_call: run_code
  [17:40:04] ACT    -> run_code => {'stdout': '45\n', ...}   # ran in Docker
  [17:40:11] THINK  -> final_answer: (answer ready)
  [17:40:11] ANSWER -> 47 times 89 is 4183, ...
```

- **THINK** = `llm.decide()` returned a decision (`tool_call` or `final_answer`).
- **ACT** = a tool was invoked via the registry; its result is fed back in.
- **ANSWER** = the loop finished and persisted the final output.
- **RESUME** (if shown) = the turn was picked up from a saved checkpoint.

After the run, the full session is read back **out of SQLite** to prove it was
persisted.

---

## The tools

Defined in [main.py](main.py) `build_registry()`:

| Tool | What it does | Notes |
|---|---|---|
| `calculator` | Evaluates an arithmetic expression | Safe AST eval, no `eval()` |
| `fetch_url` | Returns simulated data for a URL | Stub — no real network |
| `run_code` | Runs a Python snippet in a Docker sandbox | `auth_enabled=True` (gated) |

Add your own: call `registry.register(name, description, input_schema, handler)`.
The new tool appears in the model's prompt immediately — that's runtime
discovery. No engine change needed.

---

## State and resume

Every step is checkpointed to `agent.db` (SQLite). Because the loop's entire
state lives in the database, not in memory, a crashed run can be resumed: call
`agent.run(session_id)` with the **same session id and no new message**. The loop
reads the last turn, sees it has no final output, rebuilds the message history
from the saved tool calls, and continues. This is the toy version of "any pod
resumes any session" — the property that lets orchestrators be stateless.

Inspect saved sessions:
```bash
sqlite3 agent.db "SELECT session_id, status FROM sessions;"
sqlite3 agent.db "SELECT turn_number, output FROM turns;"
```

---

## Experiments

1. **Kill it mid-run and resume.** Add `raise SystemExit` in [agent.py](agent.py)
   right after the `run_code` checkpoint, run once (dies mid-turn, 2 calls
   saved), remove the line, then `agent.run(sid)` with the same `sid` and no
   message — it finishes the turn. Proves stateless resumability.
2. **Prompt injection.** In `-i` mode, ask it to run malicious code. Watch the
   `auth_enabled` flag and the sandbox (`--network none`, read-only fs) contain
   it. Flip `auto_authorize=False` to see the tool refused outright.
3. **Break the sandbox.** Feed `run_code` a fork bomb, an infinite loop, a file
   write, a network call — each is stopped by one flag in [sandbox.py](sandbox.py).
   What it does *not* stop is a kernel exploit (shared host kernel) — which is
   why production uses gVisor/Firecracker.

---

## Troubleshooting

- **`[LLM unavailable: ...]` in the output** — the model host returned an error
  or is down. The adapter degrades gracefully instead of crashing; fix the host
  and retry, or use scripted mode. Repeated HTTP 500s usually mean the LLM
  backend OOM'd/crashed — restart it.
- **`run_code` says "docker not installed/available"** — Docker isn't running or
  isn't on PATH. Everything else still works.
- **First `run_code` is slow** — it pulls `python:3.11-slim` once; subsequent
  runs are instant.
- **Mermaid diagrams blank in the editor** — reload the preview pane; the
  renderer caches stale state.
