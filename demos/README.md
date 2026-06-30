# Demos

Each demo is a self-contained, runnable walkthrough. Start with `demo_platform.py`
— it covers the core loop and the most common platform patterns.

Run any demo with:
```bash
python3 demos/demo_platform.py          # scripted (offline, no LLM needed)
python3 demos/demo_platform.py --live   # uses your local LLM
```

## Learning Path

### 1. Core Platform — start here

| Demo | What you'll learn |
|------|-------------------|
| [demo_platform.py](demo_platform.py) | The agent loop, tools, state, circuit breaker, model router, prompt registry, multi-tenancy |

### 2. Safety & Control

| Demo | What you'll learn |
|------|-------------------|
| [demo_safety.py](demo_safety.py) | Input/output guardrails, prompt injection detection, SSRF blocking, secret redaction |
| [demo_evals.py](demo_evals.py) | Evaluation pipeline — exact match, contains, LLM judge, best-of-N verifier, regression gates |

### 3. Memory & Retrieval

| Demo | What you'll learn |
|------|-------------------|
| [demo_memory.py](demo_memory.py) | RAG end-to-end — vector store, hybrid search (BM25 + dense), reranking, context providers |
| [demo_observability.py](demo_observability.py) | Structured tracing, span trees, training flywheel — turning production traces into training data |

### 4. Reliability & Production Patterns

| Demo | What you'll learn |
|------|-------------------|
| [demo_reliability.py](demo_reliability.py) | Resilient gateway (retry, fallback, budget), human-in-the-loop approval, context window compaction |
| [demo_protocols.py](demo_protocols.py) | Skill registry (progressive disclosure), MCP client/server (Model Context Protocol) |

### 5. Advanced Reasoning & Multi-Agent

| Demo | What you'll learn |
|------|-------------------|
| [demo_reasoning.py](demo_reasoning.py) | Tree-of-thought beam search, agent graph (state machine), hybrid search reranking |
| [demo_multiagent.py](demo_multiagent.py) | Sub-agent delegation, A2A protocol, Ralph autonomous loop |
