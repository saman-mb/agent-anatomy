# Agent Anatomy Docs

Teaching artifacts for the agent runtime.

## Contents

| File | Description |
|------|-------------|
| [`sequence-diagrams.md`](sequence-diagrams.md) | 29 Mermaid sequence diagrams covering every major scenario |
| [`eval-pipeline.md`](eval-pipeline.md) | How the eval pipeline works — scoring ladder, regression gate, best-of-N verifier, the flywheel |

## Diagram Index

### Section 1 — Core Loop and Configurations
1. Base ReAct Turn (scripted, `main.py run_demo`)
2. Live Turn (`main.py --live`)
3. Tool Call Routing to Sandbox (`run_code`)
4. Resume from Checkpoint
5. Plan-and-Execute + Reflexion

### Section 2 — Safety and Control
6. `before_tool` DENY — Guardrail blocks sandbox escape / SSRF
7. `before_llm` Injection ABORT — Hard refusal
8. `before_final` Output Redaction
9. HITL Approval — approve and deny paths
10. Context Compaction (`context_window` `before_llm` hook)

### Section 3 — Memory
11. RAG via Context Provider — hit and miss branches
12. `remember` / `recall` Tools Writing and Reading Mid-Loop

### Section 4 — Protocols
13. Skills Progressive Disclosure
14. MCP — Initialize, Discover, Register, Call

### Section 5 — Multi-Agent and Autonomy
15. Sub-Agent Delegation via `spawn_agent` Tool
16. A2A — Peer Agent Delegation
17. Ralph Autonomous Loop

### Section 6 — Eval, Reliability, and Observability
18. Best-of-N + Verifier (and Self-Consistency Variant)
19. Eval Suite + Regression Gate
20. Gateway Resilience — retry, fallback, cache, budget
21. Observability — SpanTracer span tree + flywheel export

### Section 7 — Platform, Routing, and Advanced Reasoning
22. Parallel Tool Calls — Fan-Out / Fan-In
23. Circuit Breaker — CLOSED to OPEN to HALF_OPEN
24. Model Router — Complexity-Aware Routing
25. Prompt Registry — Version, Render, A/B
26. Tenant Isolation — Budget and Rate Limit
27. Beam Search — Tree of Thought
28. Agent Graph — State Machine Execution
29. Hybrid Search — BM25 + Dense + Rerank

## How to Render

Any Markdown viewer with Mermaid support renders these directly — GitHub,
GitLab, VS Code with the Mermaid extension, or the Mermaid live editor at
[mermaid.live](https://mermaid.live).
