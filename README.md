# Agent Runtime — a minimal agent platform in 6 files

A teaching-grade agent runtime: the engine that sits between a language model and
the real world, deciding what the model may do, doing it safely, and remembering
what happened. Built to understand agent-platform architecture, not to ship.

The whole platform is six files. Read them in order; each docstring explains the
layer in plain English, its Azure equivalent, and what changes at scale.

| File | Layer | Kitchen analogy |
|---|---|---|
| [llm.py](llm.py) | reasoning — JSON-mode model adapter, graceful fallback | head chef |
| [tools.py](tools.py) | capabilities — runtime registry, per-tool auth, versioning | knife rack |
| [state.py](state.py) | durable memory — SQLite, checkpoint every step | order tickets |
| [agent.py](agent.py) | orchestration — the perceive→think→act→observe loop | kitchen workflow |
| [sandbox.py](sandbox.py) | isolation — Docker-isolated code execution | hygiene station |
| [main.py](main.py) | composition — wiring + demo runner | the pass |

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

### 1. Scripted demo (deterministic, offline)
```bash
python3 main.py
```
Runs a fixed scenario with a hardcoded sequence of model decisions
(`ScriptedLLM`). Use this to watch the loop and to test orchestration without a
model in the way. It still calls the real tools and the real sandbox.

### 2. Live demo (your local model drives the loop)
```bash
python3 main.py --live
```
Same scenario, but the **model** decides each step. You'll see it choose
`calculator`, then `run_code` (executed in Docker), then `fetch_url`, then write
its own summary. Requires your LLM host to be up.

### 3. Interactive mode (chat with the agent)
```bash
python3 main.py -i
```
Prompts you for input and runs a full agent turn per message. Ctrl-C to quit.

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
