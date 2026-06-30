# Interview Quick-Ref (scan in 5 minutes)

The one-page version of [interview-angles.md](interview-angles.md). One line per file: **what it is** → *the sentence to say*. Gotchas at the bottom.

---

## The 8 layers in one breath

**Core loop** (reason → act → observe) sits in the middle. Everything else plugs into its **seams** or sits **in front** of it: *control* (block/modify), *knowledge* (recall), *protocols* (talk to tools/agents), *autonomy* (delegate), *reliability* (stay up), *platform* (serve many teams), *learning* (measure + improve). The loop is the dependable part; the model is the smart part.

---

Each row gives **what the file does**, **the line to say**, and **my L&G version** — tagged ✅ *I built it* · 🟡 *I used the managed version* · ⚪ *concept (the toy is my understanding)*. **Tighten every marker to the truth before the interview — never defend a ✅ I can't back.**

## Layer 1 — Core loop

| File | What it does | Say it plainly | At L&G — my version |
|---|---|---|---|
| `llm.py` | Talks to the model; turns a prompt into a structured decision | *The only place that knows the vendor; output is JSON so the loop can branch on it.* | 🟡 Azure OpenAI (GPT-4o) behind our **AI gateway** |
| `tools.py` | The registry of what the agent can do; the model picks from it | *Tools in the prompt = new capabilities with zero retraining; tools are APIs, so version them.* | ✅ the **shared tools catalogue** teams install from in my GitHub agent platform |
| `state.py` | Saves every step so a crash resumes instead of restarting | *Checkpoint every step → crash loses one step; state outside the pod → stateless, scalable.* | 🟡 **LangGraph checkpointing** / conversation state |
| `agent.py` | The loop — think, act, observe, repeat until done | *An agent is a while-loop around a model; the platform's job is to make that loop reliable.* | ✅ the **LangGraph agent loop** itself — the graph *is* the loop |
| `sandbox.py` | Runs model-written code isolated from the host | *Highest-stakes capability — isolate on a spectrum: Docker (shares host kernel) → gVisor (Google's syscall sandbox, = GKE Sandbox) → Firecracker (AWS microVM).* | ✅ agents run in **GitHub Actions runners / containers** on k8s *(GKE Sandbox = gVisor is the hardening)* |

## Layer 2 — Control seams

| File | What it does | Say it plainly | At L&G — my version |
|---|---|---|---|
| `hooks.py` | Fixed points in the loop where policy can block or modify | *Hooks enforce policy (block/modify); a tracer just photographs. Fail closed.* | 🟡 CI pipeline gates + LangGraph callbacks |
| `guardrails.py` | The actual rules — screen input, police tools, scrub output | *Defence-in-depth: input screen + tool policy + output scrub. Regex isn't production-grade.* | ✅ input/output policy + the **validation gate in CI** |
| `model_guardrail.py` | A classifier model that catches unsafe input/output | *Regex catches what you listed; a classifier generalises. Run both — latency is the whole game.* | 🟡 **Azure AI Content Safety / Prompt Shields** |
| `hitl.py` | Pause for a human to approve a risky action, then resume | *Not a checkbox — a durable pause: checkpoint, exit, resume on approval. A denial looks like a tool error.* | ✅ **human PR approval** — agent opens the PR, human approves before merge |

## Layer 3 — Knowledge & memory

| File | What it does | Say it plainly | At L&G — my version |
|---|---|---|---|
| `memory.py` | Retrieve relevant facts at query time and inject into the prompt (RAG) | *Retrieve chunks at query time and paste into the prompt — no retraining to update facts.* | ✅ **Azure AI Search RAG** over Jira/Confluence |
| `hybrid_search.py` | Combine keyword + vector search, then rerank for precision | *Dense = recall on meaning, BM25 = precision on keywords; hybrid + rerank gets both.* | ✅ Azure AI Search **hybrid + semantic ranker** |
| `skills.py` | Instruction packs loaded on demand so the agent knows *how* to do a task | *Tools are callables; skills are instructions loaded on demand (progressive disclosure).* | ✅ the **shared skills catalogue** agents install agentically |
| `context_window.py` | Summarise old turns so the conversation still fits the window | *Window is finite: summarise old turns, keep recent in full. Watch for context rot.* | 🟡 LangGraph context management / summarisation |

## Layer 4 — Protocols & interop

| File | What it does | Say it plainly | At L&G — my version |
|---|---|---|---|
| `mcp_client.py` | Connects the agent to external tool servers over a standard protocol | *Bridge makes remote MCP tools indistinguishable from local ones; loop never knows.* | ⚪ tool integration in the platform *(MCP if/where we use it)* |
| `mcp_server.py` | Exposes tools to any agent over that same standard protocol | *USB-C for tools: initialize / tools/list / tools/call. The seam is the schema contract.* | ⚪ tool integration *(MCP if/where we use it)* |
| `a2a.py` | Lets one agent hand a task to another agent (peer delegation) | *MCP = agent→tools (vertical); A2A = agent→agent (horizontal, cross-trust). Card + task req/resp.* | ⚪ catalogue agents delegating to one another |

## Layer 5 — Multi-agent & autonomy

| File | What it does | Say it plainly | At L&G — my version |
|---|---|---|---|
| `subagents.py` | A lead agent spawns specialist sub-agents as if calling a tool | *Delegation is just another tool; same ReAct loop at every level of the hierarchy.* | 🟡 **LangGraph multi-agent** orchestration |
| `ralph.py` | Re-run the agent in a loop, reading state each pass, until done | *Re-run the agent, re-reading state each pass, until done. Cheap; needs a budget + done-check.* | 🟡 autonomous CI agents iterating on a repo until done |
| `agent_graph.py` | Model the agent as an explicit state machine, not a free loop | *Graph over while-loop buys auditability, testable nodes, and resume-at-exact-node durability.* | ✅ **LangGraph** — literally what I run |
| `parallel_tools.py` | Fire independent tool calls at once instead of one-by-one | *Latency is the slowest tool, not the sum — but only for independent calls.* | 🟡 parallel tool calls in the LangGraph flow |
| `tree_search.py` | Explore several reasoning branches, score them, keep the best | *Beam search scores partial steps and prunes early — MCTS without the backprop.* | ⚪ test-time search (concept — from the toy) |

## Layer 6 — Reliability & gateway

| File | What it does | Say it plainly | At L&G — my version |
|---|---|---|---|
| `gateway.py` | Front the model with retries, fallback, budgets, and caching | *Retries, fallback, budget, cache live here — change reliability policy without touching the loop.* | ✅ my **AI gateway** — retries, fallback, routing, budgets |
| `circuit_breaker.py` | Stop calling a failing dependency until it recovers | *Retries assume transient; breakers assume sustained and stop calling. Both, or you get a retry storm.* | ✅ **Istio circuit breaking / outlier detection** in the mesh |
| `router.py` | Send simple queries to a cheap model, hard ones to a powerful one | *Routing is proactive by complexity; fallback is reactive by failure. 60–80% of queries are simple.* | 🟡 model routing in the gateway (cheap vs powerful) |

## Layer 7 — Platform & multi-tenancy

| File | What it does | Say it plainly | At L&G — my version |
|---|---|---|---|
| `prompt_registry.py` | Version, A/B, and roll back prompts like code | *Prompts are code: version, diff, rollback, A/B. The fastest lever on agent behaviour.* | 🟡 prompt management — Azure AI Foundry / versioned prompts |
| `tenant.py` | Isolate teams and cap usage so one can't starve the rest | *One team's runaway agent must not starve the rest: namespace + daily budget + rate limit.* | ✅ my GitHub agent platform serves **many teams** — multi-tenancy |

## Layer 8 — Eval, learning & observability

| File | What it does | Say it plainly | At L&G — my version |
|---|---|---|---|
| `evals.py` | Score agent quality (answer + trajectory) and gate releases | *Trajectory eval scores the path, not just the answer — catches the lucky hallucination.* | 🟡 structural validation + e2e fixture in CI today; **scored eval pipeline designed, not yet built** (see eval-pipeline section) |
| `verifier.py` | Generate several answers and pick/vote the best (test-time compute) | *Best-of-N / self-consistency: spend more inference compute for quality, no model change.* | ⚪ best-of-N / verification (concept) |
| `flywheel.py` | Export run traces as training data to improve the next model | *Trajectories + rewards → training data. Platform captures; research trains. Schema is the contract.* | 🟡 capturing agent runs to improve the catalogue over time |
| `trace.py` | Record spans with a trace_id + token/cost for observability | *One trace_id across every hop reconstructs a turn; cost per span tells you what to optimise.* | ✅ **App Insights / Azure Monitor** + AWS/Istio observability |

> **The meta-line:** *"I can walk this whole stack through what I've actually shipped — the catalogue is my tool/skill registry, LangGraph is my agent loop, Azure AI Search is my RAG layer, Istio is my reliability layer, and structural CI is my quality gate today (the scored eval pipeline is my next build). The toy is where I hand-rolled the bits I run as managed services, so I understand what's happening underneath."*

---

## The 6 lines that win the interview

1. *"An agent is a while-loop around a model; the platform makes that loop reliable — checkpoint every step, keep it stateless, bound it with deadlines."*
2. *"The loop is stable infrastructure; safety (hooks) and knowledge (context providers) plug in at seams without touching it."*
3. *"Retries assume transient failure, circuit breakers assume sustained — you need both, or partial outage cascades to total via a retry storm."*
4. *"Offline eval gates the deploy; online eval watches prod async; the only eval in the user's hot path is guardrails — plus a verifier if you're paying for test-time compute."*
5. *"Production telemetry feeds two things — training data and the eval set — so every real failure becomes a regression test that can't silently come back."*
6. *"The platform produces the trajectory substrate and runs the gates; research owns the reward model and the RL. The handoff contract is the trajectory schema."*

---

## Gotcha curveballs — be ready for these

The questions designed to find the edge of what you know. Pause, name the trade-off, don't bluff a number.

### Architecture & loop
- **"At-least-once or exactly-once execution?"** → Honest answer is **at-least-once**: a crash between tool-run and checkpoint replays the step. Make tools **idempotent** (idempotency keys) or checkpoint **intent before side-effect**. Nobody gets true exactly-once across a network.
- **"Your agent loops forever calling the same tool — what stops it?"** → **Loop detection** on repeated (tool, args) hashes + a hard **step budget**. The loop must be self-limiting; never trust the model to give up.
- **"Two pods resume the same session simultaneously — what happens?"** → **Per-session partition key + single-writer or optimistic concurrency** (version check on write). Last-writer-wins silently drops a turn otherwise.
- **"Why hand-roll the loop instead of using LangGraph / Vertex Agent Engine?"** → When **the loop logic IS the product** (it is, at DeepMind) you own, version, and operate it. Managed runtimes are right when the loop is undifferentiated.

### Safety & security
- **"The lethal trifecta — what is it and how do you defuse it?"** → Private data + untrusted content + external comms = exfiltration risk. **Remove any one leg** — usually lock down the egress channel.
- **"Indirect prompt injection via a fetched document — how do you catch it?"** → Input screening won't help; the payload is in tool output. You need an **`before_final` / output-side** classifier and to treat tool output as untrusted.
- **"Fail open or fail closed?"** → **Hooks fail closed** (deny on error — safety infra must fail safe). The **auxiliary model-guardrail fails open** (a flaky classifier shouldn't black-hole the platform). Know which and why — they'll push on the inconsistency.
- **"Can you guarantee the sandbox can't be escaped?"** → No absolute guarantee with shared-kernel (Docker). Be honest: **defence-in-depth** + the isolation spectrum; Firecracker micro-VMs for a hardware boundary at high stakes.

### Reliability & scale
- **"Walk me through what breaks first at 10k concurrent agents."** → The **single-writer state store** and **synchronous model hops**. Move state to partitioned Postgres/Cosmos, make every hop async with per-step deadlines, push fairness into the gateway.
- **"How do you set a circuit-breaker threshold?"** → Not a magic number — a **rolling error-rate window with a minimum request volume**, else a low-traffic 2am blip trips it falsely.
- **"Per-pod breaker state — isn't that wrong?"** → Yes; in prod the eject decision moves to the **service mesh (Envoy outlier detection)** so all pods agree which backend is unhealthy.
- **"Retry storms — how do you prevent them?"** → **Exponential backoff + jitter**, a **circuit breaker** to shed load, and **budget caps**. Retries without a breaker amplify an outage.

### Eval & learning (the DeepMind-shaped questions)
- **"How do you eval answer quality, not just latency?"** → That's the hard SLO. **LLM-as-judge against a rubric** + **trajectory eval**, sampled online, with a **different model family** as judge to avoid shared blind spots.
- **"Your eval score went up but users complain — what happened?"** → **Goodhart / reward hacking**: the agent gamed the metric. Rotate in **fresh hidden test cases**, keep humans in the loop, watch for distribution shift.
- **"How does prod telemetry actually improve the next model?"** → Two loops: **fast** (prompt/retrieval/guardrail change, no retrain, hours–days) and **slow** (retrain on curated trajectories, weeks). Most fixes ship in the fast loop.
- **"Where's the line between your team and the research team?"** → **Platform captures trajectories + runs the gates; research owns the reward model + training recipe.** The **trajectory schema is the contract** — neither side changes it unilaterally.

### Platform leadership (it's a Lead role — expect these)
- **"How do you stop one team starving the platform?"** → **Namespaced sessions + daily token budget + per-minute rate limit**, enforced at the gateway tier with **429 + Retry-After** backpressure, not a hard cut.
- **"How do you version the platform API without breaking 20 downstream teams?"** → **Immutable versioned contracts**, deprecation windows, never silently rebind `latest`. The contract is a product.
- **"What's toil and how do you reduce it across functional lines?"** → Manual, repetitive, automatable ops work that scales with growth. Measure it, bound it, automate it — that's the SRE mandate in the JD.
- **"You're 30–50% hands-on-keyboard as a Lead — how do you split your time?"** → Own the **load-bearing seams personally** (the loop, the trajectory schema, the safety gates); delegate breadth; review at the contract boundaries.

### Curveballs with no clean answer (say the trade-off, not a fake answer)
- **"Best SLO for an agent?"** → There isn't one — quality SLOs are open research. Commit to **latency + completion-rate** SLIs you can measure; treat quality as an **eval-gated** metric, not a live SLO.
- **"Cheapest reliable model setup?"** → Depends on traffic shape — but the **router is the biggest lever**: send the simple 60–80% to a small model, reserve the big one for genuinely hard queries.
- **"Would you fine-tune or RAG for fresh facts?"** → **RAG** for facts that change (updatable, no retrain); **fine-tune** for behaviour/format. Usually both. The mistake is fine-tuning to inject knowledge.


---

## Bonus round — DeepMind-specific angles (not in the code, but they'll ask)

### Tool calling mechanics
- **Structured output vs free-form** → Constrain tool selection to a JSON schema; validate before execution. Catches tool hallucination (model invents a tool).
- **Parallel vs sequential** → Independent tool calls batched (latency = slowest, not sum). Dependent calls chain. Don't parallelise dependencies.
- **Tool hallucination** → Model calls a tool that doesn't exist. Schema validation before execution catches it. Treat it as a tool error, not a model error.

### Context engineering
- **Long-context vs RAG** → 128K window = brute force, but quality degrades past 70% fill. RAG = precision, but misses what you don't index. Both, with RAG as primary.
- **KV cache reuse** → Cache the system prompt + early turns across turns. Biggest latency win nobody talks about. Stateless pods lose this — trade-off.
- **Context rot** → Retrieved docs go stale mid-conversation. Refresh retrieval periodically, not just at turn 1.

### Multi-agent coordination
- **Hierarchy vs peer-to-peer** → Hierarchy scales depth (orchestrator → worker → specialist). Peer scales breadth. Diminishing returns past 3–5 agents — coordination overhead dominates.
- **Conflict resolution** → Two sub-agents produce contradictory outputs. Orchestrator needs a tie-breaker: self-consistency, verifier score, or human escalation.

### Safety evals & alignment (DeepMind shaped)
- **Automated red teaming** → Systematically generate adversarial prompts (template + mutation). Catch jailbreaks: direct, indirect (tool output), multi-turn escalation.
- **Safety vs capability** → Tighter guardrails kill capability. The trade-off is a dial, not a switch. Measure both — capability SLO *and* safety rate.
- **RLHF / RLAIF basics** → Trajectory data from your platform feeds reward model training. Fast loop = prompt/guardrail change; slow loop = retrain on curated trajectories.

### Research → Production handoff
- **Shadow deploy** → New model runs in parallel, no user impact, metrics compared. Canary first, never swap cold.
- **Feature flags for agents** → Not just model swaps — prompt variants, tool sets, safety configs all behind flags. Roll back in seconds, not deploys.

### Compute & inference
- **Continuous batching (vLLM)** → Pack requests into the same forward pass. Throughput win, not latency win per request.
- **Speculative decoding** → Small model drafts tokens, big model verifies. 2–3× throughput for compatible workloads.
- **TPU vs GPU** → TPUs favour large batch sizes, fixed compute graphs. GPUs more flexible for dynamic agent workloads.

### Real-world failure modes
- **Distribution shift** → Agent works in eval, fails in prod. Tool APIs change, user queries drift. Rotate eval set from prod traffic weekly.
- **Silent degradation** → Model update changes behaviour without breaking tests. Compare trajectory distributions, not just pass/fail.
- **Friday deploy problem** → Tool endpoint changes response format → agent loops forever. Contract tests on tool schemas, not just unit tests.

### Eval methodology
- **Inter-annotator agreement** → If human evaluators only agree 60% of the time, your eval is noise. Measure agreement before trusting scores.
- **Statistical power** → How many eval samples before you trust a score change? Usually hundreds, not dozens.
- **The eval gap** → Offline eval never matches online user satisfaction. Use offline as gate, online as truth.

---

## My story — L&G → GDM Agent Platform

**The one-liner.** I'm Head of Engineering for L&G's retail app and I lead the org's AI strategy. I built the permanent team from zero to a high-functioning, self-sufficient org of ~24 (12 direct reports plus ~12 contractors), managing staff engineers and engineering managers, I still ship code, and I'm currently building **agent platforms in production** — a self-service tool for teams to bootstrap agentic GitHub workflows, and an internal LangGraph + Azure RAG agent over Jira/Confluence.

**The pitch in one breath:** *"I turn research into production agentic systems, and I build the teams and platforms that keep them running. I lead my org's AI strategy: I've shipped a self-service platform that lets any team install shared agents, skills and tools into their repos — with structural validation in CI today and a scored eval pipeline as my next build so they run consistently — and an internal LangGraph agent on Azure that does RAG over Jira and Confluence for BAs and architects. That's the JD almost word for word: tool-use infra, evaluation frameworks, scaling intelligent workflows across the org. I also built a full agent runtime from scratch to understand the internals cold."*

### Where I am now (the facts to land)
- **Head of Engineering, L&G retail app** — own the full-stack platform end to end.
- **Team built 0→1**: stood up the permanent team from nothing to what it is today; high-functioning and self-sufficient (the goal is a team that doesn't need me in the room).
- **Span**: 12 direct reports + ~12 indirect contractors; manage **staff engineers and engineering managers** (I lead leaders, not just ICs).
- **Stack**: AWS · React Native · GitHub Actions · **Kubernetes / Argo CD / Helm** · CloudFront · **AI gateway** · **Istio service mesh**.
- **Still hands-on**: built this entire agent runtime myself to learn the domain cold — that's the 30–50% coding mandate in action.

### What I'm building in AI right now — LEAD WITH THIS

Two production agent platforms. Both map directly to the JD — name them early.

**1. Self-service agentic workflows for engineering teams** *(this IS an agent platform)*
- A tool that lets any team **bootstrap and install agentic GitHub workflows** into their repos — agents doing real work on their codebases.
- A **catalogue of shared agents, skills, and tools**, installed *agentically* (the agent sets itself up).
- **Structural validation + an e2e fixture test** in CI today; a **scored eval pipeline** to guarantee consistency is my next build (designed — see the eval-pipeline section below).
- → JD match: *"primary technical point-of-contact for teams building on the platform"*, *"tool-use infra"*, *"evaluation frameworks"*, *"reduces toil across functional lines"*, *"scaling intelligent workflows across the organisation"*. This is the single most on-spec thing I've done — **a multi-tenant agent platform with a shared capability catalogue**, and a clear plan for the eval layer.

**2. Internal LangGraph + Azure agents for business use cases** *(RAG over enterprise knowledge)*
- Deploying agents for internal business use cases on a **LangGraph + Azure** stack.
- Agents plug into a **RAG vector DB** for efficient recall of indexed knowledge from **Atlassian Jira and Confluence**.
- Serves **BAs, POs, and architects** — natural-language recall over the org's own indexed information.
- → JD match: agent development, RAG, eval, prompt engineering, turning ambiguous business needs into shipped systems.

### The Azure stack, explained simply (pull this up if they probe project 2)

**What it does in one sentence:** a BA/PO/architect asks a question in plain English; a LangGraph agent retrieves the relevant indexed Jira/Confluence knowledge and answers **with citations**.

**Keep two pipelines straight** — *ingestion* builds the index offline; *query* answers the user online.

**INGESTION (scheduled / on-change — builds the searchable index)**
1. **Pull** from Atlassian REST APIs (Jira issues, Confluence pages) — *Azure Functions / Logic Apps / Data Factory*
2. **Parse & chunk** pages into retrievable pieces — *(optional) Azure AI Document Intelligence for messy docs*
3. **Embed** each chunk into a vector — *Azure OpenAI — text-embedding-3-large*
4. **Upsert** chunk + vector + metadata into the index — *Azure AI Search*

**QUERY (per question — answers the user)**
1. The **agent graph** runs the flow — *LangGraph (= `agent_graph.py` in the toy)*
2. **Embed** the question — *Azure OpenAI embeddings*
3. **Hybrid retrieve**: vector + keyword (BM25) + semantic rerank — *Azure AI Search (= `hybrid_search.py`)*
4. **Ground & generate**: top-k chunks into the prompt, call the model — *Azure OpenAI — GPT-4o / 4.1*
5. **Screen** input and output for safety — *Azure AI Content Safety + Prompt Shields (= `model_guardrail.py`)*
6. **Answer with citations** back to the source Jira/Confluence.

**CROSS-CUTTING (the grown-up bits)**
- **Identity/access**: Microsoft Entra ID (was Azure AD) — a user only retrieves what they're allowed to see.
- **Secrets**: Azure Key Vault — API keys, connection strings.
- **Hosting**: AKS or Azure Container Apps runs the LangGraph service.
- **Observability**: Application Insights / Azure Monitor — latency, cost, traces (= `trace.py`).
- **Eval + prompts**: Azure AI Foundry (was AI Studio) — prompt management + eval runs (= `evals.py` + `prompt_registry.py`).

**SERVICE → WHAT IT IS → GCP EQUIVALENT (memorise the middle and right columns)**

This is the table that matters: **what I used (Azure)** and **their equivalent (GCP)**, so I can bridge from my experience to their world in one sentence.

| Role in the stack | Azure — what I used at L&G | GCP equivalent (their world) |
|---|---|---|
| Models — chat + embeddings | **Azure OpenAI Service** (GPT-4o, text-embedding-3-large) | **Vertex AI** — Gemini + text-embedding |
| RAG store — hybrid vector + rerank *(the "vector DB")* | **Azure AI Search** | **Vertex AI Search** (managed) / **Vertex AI Vector Search** (raw vectors) |
| Agent orchestration | **LangGraph** (open-source) | **ADK** + **Vertex AI Agent Engine** *(DeepMind hand-rolls its own)* |
| Guardrails — injection/PII/toxicity | **Azure AI Content Safety / Prompt Shields** | **Model Armor** + **Sensitive Data Protection (DLP)** |
| Auth / access scoping | **Microsoft Entra ID** | **Cloud IAM** + Workload Identity / Identity Platform |
| Secrets | **Azure Key Vault** | **Secret Manager** |
| Observability — traces/latency/cost | **Application Insights / Azure Monitor** | **Cloud Trace** + **Cloud Monitoring** |
| Eval + prompt management | **Azure AI Foundry** | **Vertex AI Gen AI Evaluation** + prompt mgmt |
| Doc parsing (ingestion) | Azure AI Document Intelligence | **Document AI** |
| Ingestion compute | Functions / Logic Apps / Data Factory | Cloud Run / Workflows / Dataflow |
| Hosting | AKS / Container Apps | **GKE** / Cloud Run |

> **The line to say:** *"It's a LangGraph agent on Azure. Azure OpenAI gives us the model and embeddings; Azure AI Search is the hybrid vector store holding indexed Jira and Confluence; Entra ID scopes what each user can retrieve; Content Safety guards input and output; and we gate with an eval pipeline. On GCP that's the same shape — Vertex AI for the model and embeddings, Vertex AI Search as the vector store, Model Armor for the guard, IAM for scoping. Same RAG pattern — retrieve, ground, cite — managed services either way."*

**TWO THINGS THAT SHOW MATURITY (drop one if they dig):**
- **Security-trimmed retrieval is the hard part** — you filter the index by the user's Entra groups so RAG *can't* surface a restricted Confluence space. The retrieval layer has to be access-aware, not just relevance-aware.
- **Freshness/staleness** — the index lags the source; incremental indexers or change webhooks keep Jira/Confluence in sync, or the agent confidently cites a deleted page.

### Map my experience to their spec (rehearse these out loud)

| What they want | What I bring | The line to say |
|---|---|---|
| 8 yrs distributed systems + design | Production full-stack platform on k8s/Istio/Argo at L&G | *"I run a distributed system in prod today — mesh, GitOps, the works."* |
| 2 yrs leading technical teams | Built the team 0→1; manage staff engineers **and** EMs | *"I lead leaders. I've grown a team from zero to self-sufficient."* |
| LLMs / agent dev / eval / prompt eng | **Shipping two agent platforms in prod** (GitHub agentic workflows + LangGraph/Azure RAG) + built a full runtime | *"I lead my org's AI strategy — agents in prod today, with CI evals."* |
| SRE / safe, reliable systems | DevOps, Argo CD, Helm, mesh-level resilience, toil reduction | *"Reliability is my day job — GitOps and the mesh are how I reduce toil."* |
| Track record building infra systems | The L&G platform + this runtime, both from scratch | *"I build platforms from zero. That's the pattern of my career."* |
| Ambiguous org problems → elegant solutions | Turned a greenfield mandate into a self-sufficient team | *"Zero-to-one under ambiguity is exactly what I've done."* |
| Navigate upstream infra dependencies | Managed AWS capacity, cost, and platform dependencies | *"Dependency and partnership management transfers — the vendor changes, the discipline doesn't."* |
| 30–50% hands-on as a Lead | This runtime is my proof I still commit code | *"I never stopped shipping — I built this to prove it."* |

### The Istio card (play it — it's my strongest)
The agent-platform infra **is** the infra I already run:
- **Service mesh circuit breaking / outlier detection** → exactly `circuit_breaker.py` at fleet scale. *"I've done mesh-level load shedding in prod — the agent gateway is the same pattern with a model behind it."*
- **AI gateway** → `gateway.py` + `router.py`: retries, fallback, model routing, budgets.
- **k8s sandboxing** → `sandbox.py`: I run workloads on k8s; gVisor/Firecracker is the hardening step, not a new world.
- **Argo CD / Helm GitOps** → how you ship prompt/config/flag changes safely (the fast loop) without redeploying the engine.

### My L&G infra → GCP (so I can speak their language)

I've not worked in GCP — so for everything I *did* run, I keep the GCP twin ready. Bridge, don't bluff: *"I ran X; on GCP that's Y — same primitives."*

| What I run at L&G (AWS / Azure) | GCP equivalent |
|---|---|
| EKS / Kubernetes | **GKE** (Google Kubernetes Engine) |
| **Istio service mesh** | **Cloud Service Mesh** *(Istio came out of Google — lead with that)* |
| Argo CD / Helm (GitOps) | Config Sync / **Cloud Deploy** |
| GitHub Actions (CI) | **Cloud Build** |
| CloudFront (CDN) | **Cloud CDN** / Cloud Load Balancing |
| AI gateway | **Apigee** (+ Vertex AI) |
| k8s sandboxing | **GKE Sandbox** (= gVisor) |

> **The Istio bridge (use it):** *"Istio actually originated at Google — on GCP it's Cloud Service Mesh. The primitives I rely on in prod — circuit breaking, outlier detection, mTLS, traffic splitting — are identical. The mesh discipline transfers one-to-one; only the control-plane name changes."*

### Questions they'll likely ask ME (and my angle)

**Leadership**
- *"You manage 24 — this team is 4 staff engineers. Why the step change?"* → I want to be **hands-on at a frontier lab**, not further from the code. High-density senior teams are where I do my best work; I won't over-manage four staff engineers.
- *"How did you build the L&G team from zero?"* → Hired for slope not just skill, set the bar with the first few hires, made myself **removable** — the team is self-sufficient by design, which is the whole point of a platform org.
- *"How do you grow staff engineers and EMs?"* → Give them real ownership of a load-bearing surface, coach at the contract boundaries, let them fail safely. I've done both tracks.
- *"How do you do technical strategy AND stay hands-on?"* → I own the **load-bearing seams personally** (the loop, the schema, the safety gates) and delegate breadth. This runtime is how I keep my hands in.

**Technical (where they'll test the gap)**
- *"What have you actually shipped with agents?"* → Two platforms in prod: a **self-service tool for teams to install agentic GitHub workflows** from a shared agent/skill/tool catalogue, with **CI evals**; and an **internal LangGraph + Azure RAG agent** over Jira/Confluence for BAs and architects. Plus I built a full runtime from scratch to know the internals cold. *(Lead with the prod work; the toy is the depth behind it.)*
- *"Have you run agents at frontier-lab scale?"* → No — that's the step up I'm here for. What I bring is the **production discipline** (mesh, GitOps, evals, multi-tenant platform) applied to agents *today*, and the leadership to build the team that scales it. *(Honest about the scale gap; confident on the transfer.)*
- *"You're AWS, we're GCP/TPU. Problem?"* → No — **partnership and dependency patterns transfer**. I've managed capacity, cost, and upstream platform dependencies on AWS; navigating Google infra teams is the same job with different names. TPUs favour large fixed-graph batches, GPUs flex for dynamic agent workloads — the router decides which tier a query earns.
- *"React Native retail app → agent platform. That's a big jump."* → The product is different; the **platform engineering is the same** — mesh, GitOps, gateway, reliability, multi-team enablement. I'm applying for the part of my job I'm best at, aimed at a harder workload.

**The honest framing to hold onto:** *"My edge isn't research — it's turning research into production-grade agentic systems and building the team that keeps them running. That's literally the JD: bridge-technologies, tool-use infra, evaluation frameworks, reduce toil, primary technical point of contact, scale intelligent workflows across the org. I'm doing every one of those today — a self-service agent platform with CI evals, and a LangGraph/Azure RAG agent in prod. The step up is frontier scale and the depth of a research-adjacent platform; the discipline and the leadership are already there."*

> **Read the room on the toy.** Lead with the *prod* work (the two platforms) — that's the evidence. Bring the toy out only when they go deep on internals (loop design, eval, sandboxing, test-time compute). It's your depth, not your headline.

---

## Building the eval pipeline for my agent platform (my consistency problem, solved)

*This is the real gap in my own platform — and the JD literally asks for "evaluation frameworks". It's a strong story precisely because it's honest ("not built yet") and concrete ("here's exactly how, on the stack I already run").*

**The repo today** (`retail-shared-agentic-workflows`): 20+ **`gh-aw`** workflow templates (markdown + YAML frontmatter, compiled to `.lock.yml`), **`engine: copilot`**, distributed across the org via a **wizard agent** / `gh aw add`, running on self-hosted runners. CI already does **structural validation** (`validate.yml` — compiles, lock-file freshness, install simulation) and a **manual e2e** (`e2e-fixture-test` runs the real wizard/updater prompts against a React fixture repo).

**What's missing — the actual problem:** structural CI proves a workflow *compiles and installs*. It does **not** prove the agent *produces good output, consistently*. Agents are non-deterministic — the same code-reviewer prompt can nail the bug one run and miss it the next. That's the "getting agents to work consistently" pain.

> **The key insight (lead with this):** *You don't fix non-determinism by chasing determinism — you measure the distribution and gate on a pass-rate, not a single run.*

### The pipeline — 4 layers, cheap → expensive, all in GitHub Actions

| Layer | Checks | How | When |
|---|---|---|---|
| **0 · Structural** *(exists)* | Compiles, lock fresh, installs | `validate.yml` + scripts | every PR (free) |
| **1 · Golden-fixture outcome** | Did the agent *do the right thing*? | Run the workflow against a fixture repo with a known-good outcome; deterministic checks — PR raised? fixture tests pass? right label applied? | affected PRs (Copilot credits) |
| **2 · LLM-as-judge quality** | Is the output actually *good*? | Score the agent's review comment / generated fix against a **rubric** using **Azure OpenAI** as judge | affected PRs (Azure tokens) |
| **3 · Consistency** | Is it *reliable*? | Run each fixture **N times**, compute **pass-rate + variance**, flag flaky workflows | nightly / pre-release (N×) |

### How it wires to Azure + GitHub Actions

- **GitHub Actions = the harness *and* the gate.** A new `eval.yml` triggers on PRs touching `workflows/`, `.github/agents/`, or `skills/`, and runs the affected templates against their golden fixtures.
- **Azure OpenAI = the judge.** A scoring script sends *(task, rubric, agent output)* to GPT-4o, gets back a 0–1 score + reason. *The agents run on Copilot; the judge runs on my Azure stack — clean separation, and a different model family as judge avoids shared blind spots.*
- **OIDC federation via Entra ID, no static secrets.** GitHub Actions assumes an Azure workload identity to call Azure OpenAI — same auth model I already run.
- **Azure Blob Storage = trajectory + baseline store.** Archive every run's inputs/outputs/scores; the per-workflow **baseline pass-rate** lives here.
- **The regression gate.** Compare this PR's pass-rate to the baseline; **block merge if it drops** below threshold. Eval-driven development, but for prompts.
- **Azure AI Foundry Evaluation (optional, the "buy not build" path).** Instead of hand-rolling the judge, run the dataset through Foundry's evaluators (relevance, groundedness, coherence) for scoring + a dashboard.
- **Application Insights = drift watch.** Log scores over time; alert when a workflow's pass-rate trends down (a model update or prompt regression).

### The flywheel (closes the loop)

`collect-metrics.yml` already gathers usage. Extend it: in consumer repos, capture **production outcomes** — was the agent's PR merged, edited, or reverted? Sample those, judge them async on Azure OpenAI, and **promote real failures into new golden fixtures.** The eval set grows from real usage; every consistency bug becomes a permanent regression test.

### Consistency levers (the things that actually move the needle)

- **Pin everything**: `gh-aw` version (already pinned in `catalog.json` — good instinct), model version, prompt version. An unpinned model update is silent drift.
- **Constrain outputs**: the repo's `safe-outputs` already narrows what an agent can emit — tighten the schemas so there's less room to wander.
- **Pass-rate as the SLO**: *"code-reviewer catches the planted bug in ≥ 9/10 runs"* is a measurable, defensible target. Below the bar doesn't ship.
- **Lower temperature** for deterministic-ish tasks (triage, labelling); reserve variance for where you genuinely want it.

> **The interview line:** *"My platform is a catalogue of gh-aw workflows on Copilot, distributed across the org. The hard part is consistency — agents are non-deterministic, so a code-reviewer nails it one run and misses the next. So I'm building an eval pipeline in GitHub Actions: golden fixtures with known-good outcomes, deterministic checks plus an Azure OpenAI judge scoring against a rubric, each fixture run N times so I gate on pass-rate, not a single result. Baselines in Blob, a regression gate that blocks a prompt change if quality drops, and production outcomes fed back as new fixtures. I haven't shipped it yet — but that's the design, and it's exactly the 'evaluation frameworks' line in the JD."*

---

*Quick-ref companion to interview-angles.md · Google DeepMind Agent Platform · 2026-06-08*
