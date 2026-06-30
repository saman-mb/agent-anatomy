# 🧠 1-Page Cram — read this last, right before the interview

*Everything that matters, distilled. Full detail in [interview-quickref.md](interview-quickref.md) and [interview-angles.md](interview-angles.md).*

---

## Me in 30 seconds (open with this)
Head of Engineering for **L&G's retail app**; I also **lead the org's AI strategy**. Built the permanent team **0→1** — ~24 people (12 direct + 12 contractors), managing **staff engineers and EMs**. Still ship code. Currently building **agent platforms in prod**: a self-service tool for teams to install **agentic GitHub workflows** from a shared catalogue, and a **LangGraph + Azure RAG** agent over Jira/Confluence. *I turn research into production agentic systems — and build the teams that keep them running.*

## What I've shipped — DEFEND THESE (✅ only)
- **Shared agent/skill/tool catalogue**, self-service install across the org (`gh-aw`) → *tool-use infra · primary POC for teams on the platform · scaling intelligent workflows*
- **LangGraph agent loop** in prod → *agent orchestration*
- **Azure AI Search RAG** (hybrid + rerank) over Jira/Confluence → *RAG / knowledge*
- **Istio circuit breaking / mesh reliability** → *SRE, reliable systems*
- **AI gateway** (retries, fallback, routing, budgets) → *reliability*
- **Multi-tenant platform** serving many teams → *platform-as-product*
- **Human PR approval** (agent opens PR, human merges) → *HITL / control*
- **Team 0→1**, lead staff engineers + EMs → *leading teams, growth*
- **k8s / Argo CD / Helm / GitHub Actions / CloudFront** → *infra track record*

## My stack → GCP (say: *"I ran X; on GCP that's Y — same primitives"*)
| I used | GCP |
|---|---|
| Azure OpenAI | **Vertex AI** (Gemini) |
| Azure AI Search | **Vertex AI Search / Vector Search** |
| LangGraph | **ADK + Vertex AI Agent Engine** *(DeepMind hand-rolls its own)* |
| Content Safety / Prompt Shields | **Model Armor** + DLP |
| Entra ID · Key Vault | **Cloud IAM** · **Secret Manager** |
| App Insights | **Cloud Trace + Monitoring** |
| EKS / k8s | **GKE** |
| **Istio** | **Cloud Service Mesh** ← *Istio came out of Google — lead with this* |
| Argo CD · GitHub Actions | **Cloud Deploy** · **Cloud Build** |
| CloudFront · AI gateway | **Cloud CDN** · **Apigee** |
| k8s sandbox | **GKE Sandbox** (= gVisor) |

## The 6 lines that win
1. *"An agent is a while-loop around a model; the platform makes that loop reliable — checkpoint every step, keep it stateless, bound it with deadlines."*
2. *"The loop is stable infra; safety and knowledge plug in at seams without touching it."*
3. *"Retries assume transient failure, breakers assume sustained — you need both, or a retry storm cascades a partial outage to total."*
4. *"Offline eval gates the deploy; online eval watches prod async; the only eval in the user's hot path is guardrails — plus a verifier if you pay for test-time compute."*
5. *"Prod telemetry feeds two things — training data and the eval set — so every real failure becomes a regression test that can't silently come back."*
6. *"Platform produces the trajectory substrate and runs the gates; research owns the reward model and the RL. The handoff is the trajectory schema."*

## My headline story — consistency (the eval gap, with a plan)
*"Agents are non-deterministic — a code-reviewer nails the bug one run, misses it the next. You don't chase determinism; you **measure the distribution and gate on pass-rate**. My platform's gap is a scored eval pipeline, and here's the design: golden fixtures with known-good outcomes, deterministic checks + an **Azure OpenAI judge** against a rubric, each fixture run **N times**, a **regression gate** in GitHub Actions that blocks a prompt change if quality drops, prod failures fed back as new fixtures. Designed, not yet shipped — honest beats bluffing, and it's exactly the JD's 'evaluation frameworks'."*

## Curveballs — Q → the one-line answer
- **Exactly-once execution?** → No — **at-least-once**; make tools idempotent or checkpoint intent before the side-effect.
- **Agent loops forever?** → **Loop detection** on repeated (tool, args) + a hard step budget. Never trust the model to stop.
- **Lethal trifecta?** → private data + untrusted content + external comms = exfiltration; **remove one leg** (usually egress).
- **Fail open or closed?** → **Hooks fail closed** (safety); the aux model-classifier **fails open** (don't black-hole the platform).
- **Guarantee no sandbox escape?** → No absolute with Docker; **defence-in-depth** + gVisor/Firecracker for a hardware boundary.
- **What breaks first at 10k agents?** → **single-writer state store** + synchronous model hops; partition state, async hops, fairness in the gateway.
- **Retries vs circuit breaker?** → retries = transient, breaker = sustained (stops calling to shed load). Both.
- **Eval quality, not latency?** → **LLM-as-judge + trajectory eval**, a *different* judge model family, sampled online.
- **Eval up but users complain?** → **Goodhart / reward hacking** — the agent gamed it; rotate in fresh hidden tests.
- **Fine-tune or RAG for fresh facts?** → **RAG** for facts that change; fine-tune for behaviour/format. Usually both.
- **Best SLO for an agent?** → No clean one — commit to **latency + completion-rate** SLIs; quality is **eval-gated**, not a live SLO.
- **30–50% hands-on as a Lead?** → own the **load-bearing seams** (loop, schema, safety gates); delegate breadth.
- **Why you, not a researcher?** → *"I turn research into production and build the team that runs it — that's the JD."*

## Honest gaps → the reframe
- **Not frontier-scale agents** → *"That's the step up I'm here for; I bring prod discipline + leadership applied to agents today."*
- **AWS/Azure, not GCP** → *"Partnership/dependency patterns transfer — and Istio, which I run, is Google's own project."*
- **Eval pipeline not built** → *"Designed, here's exactly how — honesty + a concrete plan beats a hollow ✅."*

## DON'T
- ❌ Defend a ✅ I can't back — **verify every marker first** (esp. `ralph`, `subagents`, MCP/A2A, `flywheel`).
- ❌ Oversell agents-at-frontier-scale — I haven't, and they'll know.
- ❌ Bluff a GCP service name — **describe the capability** if the name escapes me.
- ✅ Lead with the **prod work** (the two platforms); the toy is depth-on-tap, not the headline.
- ✅ On a curveball, **name the trade-off** — don't invent a number.

---

*1-page cram · Google DeepMind Agent Platform · 2026-06-08*
