# Agent Runtime Interview Cheat Sheet

## The Mental Map

An agent platform is a stack of **eight layers**, each solving a distinct problem. The **core loop** (Layer 1) is a while-loop: perceive user input → ask the model → execute tools → observe results → repeat. Every other layer plugs into seams in that loop or sits in front of it, making the core loop reliable, extensible, and fair without ever touching its logic. From bottom to top: *reasoning* (LLM decides), *capabilities* (what tools exist), *durability* (state survives crashes), *orchestration* (the loop itself), plus seven layers of operational concerns: *control* (policies that block/modify things), *knowledge* (memory and retrieval), *protocols* (agents talking to tools and each other), *autonomy* (agents delegating to agents), *reliability* (retries, fallbacks, circuit breakers), *platform* (serving many teams fairly), and finally *learning* (measuring quality and improving). Each layer has a production equivalent—Azure services, GCP Vertex, DeepMind infrastructure—and a teaching toy. Master this stack, name it cleanly in the interview, and you've shown you understand how to build agent platforms at scale.

---

## Layer 1: The Core Loop

### `llm.py` — The Reasoning Layer (decision engine)

> The model is a function from text to text; this adapter is the **only place** in the platform that knows which vendor that function comes from.

- **Core responsibility**: Call a language model with a system prompt and message history; get back a structured decision ("call this tool" or "here is the final answer").
- **Key design**: Deterministic output via **constrained decoding** (JSON mode). The model becomes a typed contract the loop can branch on — that seam is where most platforms fail in production.
- **Trade-off**: Constrained decoding costs reasoning quality to buy boundary reliability. Worth it.
- **At DeepMind scale**: Points at an internal Gemini serving cluster, not localhost. Calls go through a **model-gateway Service** with admission control, priority queues, token budgets. Per-call timeout + circuit breaker so one slow node doesn't stall 10k agent loops.
- **Key production detail**: **PROD: this single hop becomes a call to a model-gateway Service that fronts an autoscaled GPU fleet, with admission control, retries+backoff, circuit breaker, and propagated trace_id.**

**🎯 They'll probe:**
- *"The model returns malformed JSON despite constrained decoding — what now?"* → **one bounded reparse/repair attempt**, then surface a typed error to the loop; never let a parse failure silently become a "final answer".
- *"Why not let the loop talk to the vendor SDK directly and skip the adapter?"* → because the adapter is the **single swap point**; without it, vendor lock-in leaks into every caller and you can't A/B two model families.
- *"How do you keep this provider-agnostic when vendors have incompatible tool-call formats?"* → normalise to **one internal decision schema** at the adapter boundary; the loop only ever sees your contract, not theirs.

### `tools.py` — The Capabilities Layer (what the agent can do)

> A registry lets 1000 teams ship tools without ever touching the core loop. Feeding `list_tools()` into the prompt means the model learns new capabilities with **zero retraining**.

- **Core insight**: Runtime capability discovery. The model sees "I have a pdf-summary skill" from the prompt, not training data.
- **Production trap**: Tool **versioning**. A schema change silently breaks resumed sessions unless you version and deprecate. Tools are APIs; APIs have versions.
- **At scale**: The registry is not an in-memory dict — it's a **shared service backed by Postgres** (immutable rows keyed by `(name, version)`). Tools become independent **microservices** behind an API gateway with per-tool timeout, idempotency keys, per-tenant rate limits, and real authz.
- **The price**: Dynamic + untrusted tool set means arg validation and "tool not found" handling stop being optional.

**🎯 They'll probe:**
- *"A resumed session references a tool version that no longer exists — what happens?"* → resolve against the **pinned `(name, version)`** captured at session start; never silently bind to `latest`, or the agent's history becomes a lie.
- *"The catalogue has 800 tools — won't the prompt blow up?"* → don't dump all of them; **filter the manifest by role/tenant** and rely on progressive disclosure, else you waste context and degrade tool selection.
- *"How do you stop a hallucinated tool name from crashing the loop?"* → registry returns a structured **"tool not found"** result the model can read and recover from — a miss is a normal observation, not an exception.

### `state.py` — The Memory Layer (durability)

> **Checkpoint at every step** turns a crash from "lost work" into "lost one step". State lives **outside the pod**, which is the single property that makes orchestrators stateless and horizontally scalable.

- **Two tables**: `sessions` (one row per conversation) and `turns` (one row per user input + model decision + tool results).
- **Key insight**: Session consistency (read-your-writes per agent) is the sweet spot — strong is too slow globally, eventual risks an agent not seeing its own last action.
- **At scale**: SQLite's single-writer lock falls over with 1000s of concurrent agents. Move to **Cosmos/Postgres with per-session partition keys** so writes spread across the cluster. Add **event-sourced/append-only option** so you can replay an agent's exact history.

**🎯 They'll probe:**
- *"The pod crashes mid-step, after the tool ran but before the checkpoint — what's the agent see on resume?"* → it re-executes the step, so tools must be **idempotent** (idempotency keys) or you checkpoint **intent before side-effect**; at-least-once is the honest default.
- *"Why not just keep conversation state in memory and snapshot occasionally?"* → in-memory state pins a session to one pod, kills horizontal scaling and loses everything on crash — **state-outside-the-pod** is the whole point.
- *"Two pods think they own the same session and both write — what stops corruption?"* → **per-session partition key + single-writer/optimistic concurrency** (version check on write); last-writer-wins without it silently drops a turn.

### `agent.py` — The Orchestration Loop (THE CORE)

> An agent is a **while-loop around a model** that can call tools and observe results. The platform's job is to make that loop **reliable** — checkpoint every step, bound it with deadlines, keep it stateless so it's resumable and horizontally scalable.

- **Two seams** (Bundle A):
  - **`hooks`**: Control points where policy is **enforced** (not just recorded). Five fixed points: before_llm, before_tool, after_tool, before_final, after_turn.
  - **`context_providers`**: Callables that append knowledge retrieval (RAG/skills) to the system prompt without coupling the loop to any specific retrieval system.
- **Three paradigms** (Bundle D):
  - **ReAct** (default): Model interleaves Thought + Action + Observation in one loop. Simple, cheap, can wander on multi-step tasks.
  - **Plan-and-Execute**: One planning call upfront produces a numbered plan; the ReAct loop executes it. Reduces meandering on 5+ step tasks.
  - **Reflexion** (Shinn et al. 2023): After a final answer, a critique call asks "was this adequate?" If not, loop once more. Single reflection pass (cost bomb guard).
- **Failure mode to prevent**: Uncapped reflection loop = token burn infinite loop.
- **At scale**: The loop is **stateless**. It holds NO state between steps in memory — everything goes through state.py. Any pod can resume any session. Model/tool calls become network hops with **per-step deadlines**, not just per-turn limits.

**🎯 They'll probe:**
- *"Your agent is stuck in a loop calling the same tool — what's your move?"* → **loop-detection** on repeated (tool, args) hashes + a **step budget**; the loop must be self-limiting, not rely on the model giving up.
- *"Why checkpoint every step instead of every turn?"* → a turn can be 8 tool calls; per-turn checkpointing loses all of them on crash — **per-step** makes recovery granular and resume cheap.
- *"Plan-and-Execute or ReAct — when do you reach for each?"* → ReAct for short/exploratory; **Plan-and-Execute** when steps are knowable upfront and you need to bound cost and reduce wandering.

### `sandbox.py` — The Isolation Layer

> A frontier model writing and running its own code is the **highest-stakes capability** you ship. Talk in terms of the **isolation spectrum**: Docker shares the host kernel (kernel exploit escapes); gVisor puts a userspace kernel in front of syscalls; **Firecracker gives each task its own micro-VM** (hardware-enforced boundary).

- **Three isolation tiers** (in order of strictness):
  - Docker (shared kernel, namespaces+cgroups)
  - gVisor (userspace kernel intercepts syscalls)
  - Firecracker (real micro-VM per task)
- **Production controls**: default-deny network, read-only fs, no Docker socket, hard CPU/mem/time caps, **warm pools** (pre-warmed executors, not cold-start per request).
- **At DeepMind scale**: No `docker run` per call — a **warm pool of pre-isolated executors** hand code to a ready pod. Kubernetes Sandbox (gVisor) or Firecracker, never shared-kernel at that scale.

**🎯 They'll probe:**
- *"The sandboxed code is fine but tries to exfiltrate data over the network — caught?"* → **default-deny egress** is the control that matters; CPU/mem caps stop runaway compute but only network policy stops exfiltration.
- *"Why pay for Firecracker when gVisor is cheaper and faster to start?"* → it's a **threat-model call**: gVisor's userspace kernel is a smaller attack surface but still software; Firecracker buys a **hardware boundary** for untrusted/adversarial code.
- *"A task hangs forever inside the sandbox — what happens to the warm pool?"* → **hard wall-clock kill + pool reclaim**; without a reaper, hung tasks exhaust the pool and you cold-start, which is the latency cliff you built the pool to avoid.

---

## Layer 2: Control Seams

### `hooks.py` — The Lifecycle Hook Pipeline

> **Hooks are deterministic control points where policy is ENFORCED; the tracer just photographs.**

- **Five events**: before_llm, before_tool, after_tool, before_final, after_turn.
- **Three design decisions**:
  1. **FAIL CLOSED**: On hook error, deny (treat as block). Safety infra must fail safe.
  2. **FIRST DENY WINS** for before_tool: run all hooks in order; first "deny" stops the pipeline.
  3. **MODIFY vs DENY**: Hooks can rewrite args, not just block. Sanitise instead of reject.
- **Not a substitute**: Defence-in-depth. Hooks + sandbox + auth + guardrails.
- **At scale**: Hooks become **async calls to a policy sidecar** (separate pod) so a slow classifier doesn't block the GPU. Hook configs live in **policy registry** (Postgres), not hardcoded, so policy updates don't redeploy the engine.

**🎯 They'll probe:**
- *"A before_tool hook itself throws — does the tool run?"* → no: **fail closed**, an errored safety hook is treated as a deny, because the alternative is shipping unsafe actions when your safety code is broken.
- *"Two hooks disagree — one allows, one denies — who wins?"* → **first-deny-wins**, run in order; safety is a veto system, not a vote, so any single block is authoritative.
- *"Why hooks at all instead of just inlining the checks in the loop?"* → hooks keep the loop **policy-agnostic**; you add/remove/reorder enforcement via config without ever touching orchestration logic.

### `guardrails.py` — Concrete Hook Functions

> Guardrails are **defence-in-depth** — no single layer is sufficient, and **regexes are NOT production-grade injection detection**.

- **Three layers**:
  1. **INPUT**: Screen user message for prompt-injection before calling model. Annotate or abort.
  2. **TOOL**: Deny dangerous tool invocations (os.system, subprocess, socket, file writes, SSRF).
  3. **OUTPUT**: Scrub secrets from final answer before it leaves.
- **Key insight**: interfaces vs policy. `hooks.py` is the plumbing (stable). `guardrails.py` is the rulebook (changes frequently). Separate files = easy to update policy without touching infrastructure.
- **Production defences**: Layer classifiers (Llama Guard, Model Armor) + regexes. Regexes catch obvious attacks (fast); classifiers catch paraphrased ones (accurate).

**🎯 They'll probe:**
- *"An attacker paraphrases the injection so your regex misses it — now what?"* → that's expected; regex is the **free fast-fail**, the **classifier** is the generaliser — you run both and treat regex as necessary-not-sufficient.
- *"You're blocking legitimate user requests — false positives are hurting product — how do you tune?"* → measure on a **labelled red-team + benign corpus**, tune the threshold per risk tier, and prefer **modify/sanitise over hard-deny** where possible.
- *"Where does the secret-scrubbing belong — input or output?"* → **output (before_final)**, because PII can leak from a benign prompt via a fetched doc; input screening alone misses indirect injection.

### `model_guardrail.py` — Model-Based Safety Classifier

> Dense retrieval has high recall on meaning; a classifier **generalises to the ones you didn't enumerate**. The attack surface is unbounded, so you need a model — but you run **BOTH**, because the regex is a free fast-fail.

- **Three sharp points**:
  1. **LATENCY IS THE WHOLE GAME**. Every guardrail call is another model hop (~50-200ms on a fast model, ~10ms on a 1B classifier on GPU). That's why production uses a **SMALL specialised model**, not a frontier one, in the hot path.
  2. **FAIL-OPEN here vs FAIL-CLOSED in hooks.py** is deliberate: a flaky auxiliary classifier shouldn't black-hole the whole platform. High-risk deployments flip to fail-closed and accept availability hit.
  3. **INPUT and OUTPUT are different threats**. before_llm catches the user jailbreaking; before_final catches the model leaking PII **regardless** of benign prompt (indirect injection via fetched doc). You need both ends.

**🎯 They'll probe:**
- *"The classifier service is down — do you fail open or closed?"* → **fail-open by default** so a flaky aux model doesn't black-hole the platform; **flip to fail-closed** for high-risk deployments and eat the availability hit knowingly.
- *"Won't a model in the hot path on every turn wreck latency?"* → that's why it's a **small specialised classifier** (~10ms on GPU), never a frontier model; latency is the binding constraint, not accuracy ceiling.
- *"How do you keep the classifier current as new jailbreaks appear?"* → treat it as a **retrainable model with its own eval set**, fed by flagged trajectories — the attack surface is unbounded so the defender must learn too.

### `hitl.py` — Human-in-the-Loop Approval

> HITL is not a checkbox — it's an **architectural pattern**. The synchronous version here is fine for teaching; **wrong in production**.

- **Durable-pause model** (prod): Agent saves full state → checkpoints → EXITS. Platform notifies human (Slack, email, UI). When human approves → platform **RESUMES** saved session. Agent picks up exactly where it left off.
- **Why checkpoint-at-every-step matters**: The HITL pause is just a longer-lived version of the same recovery mechanism you need for crash resilience.
- **From the agent's perspective**: A denied tool call looks exactly like a tool error. Loop receives a failed ToolResult, model reads the reason, decides whether to retry/ask/answer. No special code path needed.
- **At scale**: Approval events need **EXPIRY** (auto-deny if human doesn't respond in N minutes), **AUDIT TRAIL** (append-only log), **IDEMPOTENCY** (approval record written before tool runs).

**🎯 They'll probe:**
- *"The human never responds — does the agent block a pod forever?"* → no: the **durable-pause** model checkpoints and EXITS, freeing the pod; an **expiry timer auto-denies** so a ghosted approval can't hang the session indefinitely.
- *"The approval arrives twice (human double-clicks, retry) — does the tool fire twice?"* → no: write the **approval record idempotently before the tool runs**; the second event is a no-op against the existing record.
- *"How does the agent's code handle a denial without special-casing?"* → a denied call returns a normal **failed ToolResult**; the model reads the reason and re-plans — same path as any tool error, no branch in the loop.

---

## Layer 3: Knowledge & Memory

### `memory.py` — The Semantic Memory Layer

> Rather than fine-tuning the model on your private data, you **retrieve the relevant chunks at query time** and paste them into the prompt — the model does the reasoning, the retriever does the lookup.

- **Four kinds of memory**:
  - SHORT-TERM: current conversation (messages list). Exists only while turn is running.
  - EPISODIC: past turns. Already in state.py. Flat log, not searchable by meaning.
  - **SEMANTIC (THIS)**: Long-term facts ("capital of France is Paris"). Vectors, searchable by meaning.
  - PROCEDURAL: HOW to do things (skills, workflows, sub-agent blueprints). skills.py, future.
- **RAG in one sentence**: Retrieve relevant chunks at query time, inject into prompt, model reasons over them.
- **Trade-offs**: RAG keeps facts updatable in real time (no retraining). Fine-tuning bakes facts into weights (faster inference, but stale on update). Prod uses both.
- **At scale**: embed() points at an **internal embedding service**, not localhost. VectorStore becomes **pgvector** (Postgres) or dedicated vector DB (Pinecone, Qdrant) with **ANN (Approximate Nearest Neighbour)** index — O(log n) not O(n*dim). Embeddings are **cached** (if same document added twice, return stored vector).

**🎯 They'll probe:**
- *"Retrieval returns three confidently-wrong chunks and the model cites them — how do you catch that?"* → **grounding/faithfulness evals** and a relevance threshold that drops low-score hits; garbage retrieval is worse than empty retrieval because it looks authoritative.
- *"Why not just fine-tune the facts into the model?"* → fine-tuning bakes facts into weights — **stale on update, expensive to refresh**; RAG keeps the corpus live and auditable. Prod uses both for different reasons.
- *"You re-embed the whole corpus when you swap embedding models — how do you avoid a stop-the-world reindex?"* → version the index by **embedding-model id**, build the new index in the background, then cut over; mixing vectors from two models silently breaks distance.

### `hybrid_search.py` — Hybrid Retrieval + Reranking

> Dense retrieval has high **recall on meaning**; sparse (BM25) has high **precision on keywords**. Hybrid gets both. **Reranking** buys precision on top.

- **Three stages**: RETRIEVE wide (BM25 + vector, k=20-50) → FUSE (RRF in prod, min-max here) → RERANK to top 3 with cross-encoder.
- **Trade-offs**:
  - Min-max normalisation (here) vs **RRF** (prod): RRF is rank-based so it sidesteps incomparable score scales. Min-max simpler to teach, distorted by outliers.
  - Bi-encoder (embed+cosine, fast, coarse) vs cross-encoder (reranker, accurate, slow): that asymmetry is why you retrieve with one and rerank with the other.
  - Reranker **fails OPEN**: broken precision pass should degrade quality, not break the agent.
- **At scale**: Two retrievers merge at the **server**, not in-process. Reranker is a **dedicated cross-encoder on its own GPU tier**, batched, with timeout/circuit-breaker discipline. Never put a frontier model in rerank hot path.

**🎯 They'll probe:**
- *"The reranker GPU tier is overloaded — does the whole query fail?"* → no: reranker **fails open**, you return the fused top-k unreranked — degraded precision beats a dead retrieval path.
- *"Why RRF over just normalising and adding the scores?"* → BM25 and cosine scores live on **incomparable scales**; **RRF is rank-based** so it fuses without that distortion, and min-max gets wrecked by outliers.
- *"If the cross-encoder is so much better, why not use it for the first-stage retrieval too?"* → it scores **pairs, not an index** — O(n) per query; you can't run it over millions of docs, hence bi-encoder retrieve then cross-encoder rerank the shortlist.

### `skills.py` — The Skill Layer (progressive disclosure)

> Tools are CALLABLE functions (model passes args, code runs). **Skills are INSTRUCTION SETS** (model reads them to know HOW to tackle a class of task).

- **Three concepts**:
  - TOOL = a callable. Model passes args, gets result back. For DOING things.
  - SKILL = instructions loaded on demand. For KNOWING things. A recipe card.
  - MCP = open protocol for tool DISCOVERY + INVOCATION across process boundaries.
- **Progressive disclosure**: Show cheap manifest always (names + descriptions only). Load expensive body only when task demands it. MANIFEST every turn, SKILL body on-demand.
- **At scale**: Registry becomes **catalogue service** (DB not directory scan). Manifest is **query-filtered** (don't show data-science skills to customer-service agent). load_skill becomes **authenticated fetch** (different agents get different skill sets). Skills gain **version field + eval suite** (measure whether new recipe improves success before rollout).

**🎯 They'll probe:**
- *"Why progressive disclosure instead of just putting every skill body in the system prompt?"* → bodies are expensive context; **manifest always, body on-demand** keeps the prompt cheap and improves selection by not drowning the model in irrelevant recipes.
- *"You ship a new version of a skill and success rate drops — how would you have known first?"* → each skill carries a **version + eval suite**; you gate rollout on the eval, so a worse recipe never reaches prod silently.
- *"What stops a customer-service agent from loading the data-exfiltration-capable analytics skill?"* → load_skill is an **authenticated, role-filtered fetch**; the manifest itself is query-filtered, so the agent never even sees skills outside its grant.

### `context_window.py` — Context Compaction

> A model's context window is **finite**. When messages grow beyond threshold, we **SUMMARISE old messages** into a condensed note, replace with that note, keep recent messages in full.

- **The trade-off**: Lose fidelity in compressed history. That's fundamental: context that fits the window vs full fidelity.
- **Rolling summaries** (prod): Update incrementally after every N messages instead of summarising once when limit hit. Spreads cost evenly. Summary travels with session in state.py.
- **Memory services** (mem0, Zep, Agent Engine Memory Bank): Extract entities (people, dates, facts), store in graph/vector, inject only relevant memories per turn. Not flat summary, but retrieval-augmented snapshot.
- **Context rot risk**: Each summarisation round can introduce subtle errors. Over many rounds they compound — agent starts from slightly wrong premise. Mitigation: keep summaries short/factual (not interpretive), store originals in cold storage, run evals checking answers vs early-session ground-truth.

**🎯 They'll probe:**
- *"After ten summarisation rounds the agent contradicts something from turn 2 — what went wrong and how do you stop it?"* → **context rot**: errors compound across rounds; mitigate with **short factual summaries + originals in cold storage + ground-truth evals** against early turns.
- *"Why roll summaries incrementally instead of one big summarise when the window fills?"* → a single late summarisation is a **latency spike on one unlucky turn**; **rolling** spreads the cost and the summary travels with the session.
- *"Summarising throws away detail you later need — isn't a memory service strictly better?"* → for entity/fact recall yes — **retrieval-augmented memory (mem0/Zep/Memory Bank)** injects only relevant memories; summarisation is the cheap fallback when you can't run one.

---

## Layer 4: Protocols & Interop

### `mcp_client.py` — The MCP Client + Bridge Adapter

> MCP standardises the plug shape so **tool servers and agent runtimes evolve independently**. The **bridge adapter** (register_mcp_tools) makes external MCP capabilities indistinguishable from internal tools.

- **MCPClient**: Thin protocol driver. Sends JSON-RPC envelopes, unpacks them. initialize, tools/list, tools/call.
- **register_mcp_tools()**: The BRIDGE. Discovers tools from MCP server, registers synthetic handlers into our ToolRegistry. Loop is completely unaware some tools live on remote MCP server — just calls tool_registry.call("echo").
- **Key insight**: Isolation = extensibility. You can add an MCP server exposing 50 new tools without touching agent.py, tools.py, or llm.py. Loop is stable; capability surface grows at edges.
- **At scale**: MCPClient becomes **async client with connection pooling** (aiohttp/httpx). Server is NOT in-process — HTTP POST or subprocess pipes. Per-call timeout + retry-with-backoff + circuit breaker. **Authentication**: every call carries capability token (JWT/SPIFFE). **Observability**: trace_id propagated so full agent turn traceable end-to-end.

**🎯 They'll probe:**
- *"A remote MCP server hangs on tools/call — does the agent loop hang with it?"* → no: the bridge wraps each call in a **per-call timeout + circuit breaker**, returning a failed ToolResult so the loop stays alive.
- *"An MCP server is compromised and returns malicious tool results — what protects you?"* → the result is **untrusted input**: it flows through the same **after_tool guardrails** as any tool, and the server only holds a scoped capability token.
- *"Why make remote tools indistinguishable from local ones — doesn't that hide the trust difference?"* → the **invocation** is uniform (loop stays simple), but the **policy layer still tags origin**; isolation is at the seam, trust enforcement is at the hook.

### `mcp_server.py` — A Minimal MCP-Style Tool Server

> MCP is "**USB-C for AI tools**". Defines one JSON-RPC 2.0 protocol so **any agent plugs into any tool server** without bespoke glue.

- **Three mandatory methods**: initialize (handshake), tools/list (discovery), tools/call (invocation). That's the whole surface for tools.
- **Educational insight**: The seam is the **SCHEMA CONTRACT** on tools/list, not the transport. Get that right and transport can change from stdio to HTTP without breaking either side.
- **At scale**: Server is NOT in-process — separate Deployment (k8s pod set) with own autoscaler. Tool lives independently of engine. Auth: each tools/call carries capability token. **Tool schema versioning**: tools/list returns schema_version so agents can negotiate compatibility.

**🎯 They'll probe:**
- *"You change a tool's input schema — every connected agent breaks at once. How do you avoid that?"* → tools/list returns a **schema_version**; agents negotiate compatibility, and you deprecate old schemas with a window rather than swap in place.
- *"Why is the schema the seam and not the transport?"* → get the **schema contract** right and you can move stdio→HTTP→gRPC without either side noticing; the wire is replaceable, the contract isn't.
- *"How do you scale one hot tool without scaling the whole engine?"* → the server is its **own Deployment with its own autoscaler** — tools scale independently of the orchestrator, which is the point of putting them behind the protocol.

### `a2a.py` — Agent-to-Agent Protocol

> MCP connects **agent → tools** (vertical). **A2A connects agents → agents** (horizontal, peer delegation, possibly cross-org).

- **Three pieces**:
  - **AgentCard**: Advertises "I am Agent B; reach me at /agents/data-analyst; my skills are [data-analysis, sql]".
  - **TaskRequest**: "Agent A sends work to B via TaskRequest".
  - **TaskResponse**: "B returns TaskResponse (complete/failed/budget_exceeded)".
- **Trust boundary**: MCP is internal kitchen (agent → its own tools). A2A is phone to the restaurant next door (different trust boundary).
- **At scale**: Agents discover peers via **central Agent Registry** (think service mesh + catalogue). TaskRequest/TaskResponse travel over HTTP with **mTLS** between pods (SPIFFE workload identities). Each agent verifies sender before processing. Tasks are **async**: requester gets task_id, polls (or SSE) for response. Tasks carry **budget** (max tokens, max wall-clock time) propagated from orchestrator.

**🎯 They'll probe:**
- *"Agent A delegates to B, B delegates back to A — infinite cross-delegation. What stops it?"* → a **propagated budget + delegation-depth cap** in the TaskRequest; the task dies on exhaustion regardless of which agents are bouncing it around.
- *"A cross-org agent claims to be your trusted peer — how do you know it isn't?"* → **mTLS with SPIFFE workload identity**; each agent verifies the sender's identity before processing, so the AgentCard alone proves nothing.
- *"Why async task_id + poll instead of a blocking call to the peer?"* → peer work can take minutes; a **synchronous hop pins your pod and timeout-couples** two services — async with task_id keeps both sides resumable and independently scalable.

---

## Layer 5: Multi-Agent & Autonomy

### `subagents.py` — Orchestrator/Worker Pattern

> Delegation is **JUST ANOTHER TOOL**. Lead agent learns about "spawn_agent" from tool catalogue, calls it exactly like "calculator".

- **Core insight**: Making delegation a tool means orchestration is free from the same ReAct loop that handles tool calls. No new abstractions in the loop, no special casing. Same loop pattern at every level of hierarchy.
- **Least-privilege**: Specialist only sees (and can call) tools in allowed list. Model can't call tool it doesn't know about.
- **Context isolation**: Each sub-agent gets fresh State + restricted ToolRegistry. No cross-contamination. Independent retry. Cost visibility.
- **At scale**: Sub-agent parallelism — call workers concurrently (asyncio.gather, not sequential). **Cost accounting**: sub-agent's token cost visible via propagated job_id/trace_id. Prod enforces per-sub-agent spend caps via gateway.

**🎯 They'll probe:**
- *"A sub-agent silently burns 10x the tokens of its parent — how would you even see that?"* → **cost is attributed per job_id/trace_id**; the gateway enforces a **per-sub-agent spend cap** so one worker can't blow the whole turn's budget.
- *"Why make spawning a tool instead of a first-class orchestration primitive?"* → because then delegation reuses the **exact same ReAct loop** at every level — no new abstraction, no special-casing, recursion for free.
- *"A specialist sub-agent gets prompt-injected — how is the blast radius contained?"* → **context isolation + least-privilege**: fresh state, restricted tool registry; it can only call what it was granted, so a compromise can't reach the parent's tools.

### `ralph.py` — The Autonomous Loop

> Ralph is the simplest possible autonomous agent: run the agent, check if we're done, if not run it again.

- **The while-loop**: Brute-force outer loop around Agent.run(). No fancy plan or learning. Just state is the memory.
- **Why it works**: Each iteration the agent reads state from previous iteration (state.get_latest_turn). Builds on prior work. If task is "write report: gather facts → outline → draft → refine", Ralph runs agent 4+ times; each time agent picks up where last left off.
- **You don't need upfront decomposition** — agent improvises incrementally.
- **The safety valve**: done_check is YOUR definition of "done". Keep it cheap (runs every iteration).
- **At scale**: Cost risk — uncapped ralph_run with broken done_check burns infinite tokens. Add: **TOKEN BUDGET** (track input+output tokens across iterations), **WALL-CLOCK DEADLINE** (total time limit, not per-iteration), **ESCALATION** (if max_iters hit without done, alert human instead of silent fail).

**🎯 They'll probe:**
- *"done_check has a bug and never returns true — what's the failure?"* → unbounded token burn; that's why done_check is **defence-in-depth, not the only stop**: a **token budget + wall-clock deadline** must cap the run independently.
- *"It hits max_iters without finishing — what should happen?"* → **escalate to a human**, never silently return a half-done result; a silent failure here looks like success to the caller.
- *"Why does this brute-force loop work without upfront task decomposition?"* → each iteration reads the **previous iteration's state** and builds on it, so the agent improvises the plan incrementally — state is the memory.

### `agent_graph.py` — Explicit State Machine

> Why a graph over while-loop? **Three reasons**:
> 1. **AUDITABILITY**: With a while-loop you get data checkpoints but not control-flow checkpoints. You see messages, not "we were in REFLECTING". Graph logs which state you're in and exactly which transition fired.
> 2. **TESTABILITY**: Each node is a pure handler fn(ctx) → (next_state, updates). Unit-test in isolation without spinning up whole agent.
> 3. **DURABLE EXECUTION**: Persist current graph_state ALONGSIDE ctx and resume at exact node after crash, not just replay data.

- **Six states**: IDLE, PLANNING, EXECUTING, REFLECTING, DONE, ERROR.
- **GraphNode**: State + handler + label. Handler never raises — failure becomes ERROR transition.
- **Tradeoff**: More boilerplate. A four-node graph is a lot of ceremony for a three-line loop. Right when well-defined stages, you need auditability, or long runs where restarting from scratch is expensive.
- **At scale**: Current graph_state is **PERSISTED** alongside ctx. Crash resumes at exact node. Each node becomes **independently-deployable unit** with own timeout, retries. Edge conditions + topology become **CONFIGURATION** (YAML), not code — change workflow without redeploying engine.

**🎯 They'll probe:**
- *"The pod dies while in REFLECTING — where does it resume?"* → exactly at REFLECTING: the graph persists **control-flow state alongside ctx**, so you resume at the node, not replay data from the top.
- *"This is a lot of ceremony for a three-line loop — when is it actually worth it?"* → only with **well-defined stages + need for auditability or expensive long runs**; for short exploratory tasks the while-loop wins, the graph is over-engineering.
- *"A node handler throws an exception — does the whole agent crash?"* → no: handlers **never raise**; failure becomes an **ERROR transition**, which is what makes each node a pure, unit-testable function.

### `parallel_tools.py` — Fan-Out Tool Execution

> **Latency is the SLOWEST tool, not the SUM**. Three 200ms calls cost ~600ms sequential; ~200ms fanned out.

- **The catch**: Tools must be **INDEPENDENT**. If tool B needs tool A's output, can't parallelise.
- **parallel_invoke()**: Launch all tool calls in thread pool (toy), fan-in: gather results in ORIGINAL order.
- **make_parallel_tool_result_message()**: Fold list of parallel results into ONE TOOL_RESULT message for model.
- **At scale**: No ThreadPoolExecutor (threads don't scale). Use **asyncio.gather** (non-blocking I/O) over independent tool microservices. Per-tool timeout + overall deadline. One hung tool doesn't pin fan-in forever. Partial failure is norm — policy: all-or-nothing, best-effort, quorum. Concurrency cap becomes **per-tenant quota** enforced by gateway.

**🎯 They'll probe:**
- *"You fan out 5 tools, one hangs — does the whole turn stall on it?"* → no: **per-tool timeout + overall deadline**; the fan-in resolves on the slowest *successful* call or the deadline, never an indefinitely hung one.
- *"Two of the five fail — what do you return?"* → declare a **partial-failure policy upfront** (all-or-nothing / best-effort / quorum); silently dropping failures is the bug that bites later.
- *"Why asyncio over a thread pool here?"* → tool calls are **I/O-bound network hops**; threads add context-switch overhead and don't scale to thousands of concurrent fan-outs — async is the right primitive.

### `tree_search.py` — Test-Time Search

> Best-of-N samples N complete answers. **Beam search scores PARTIAL reasoning steps** and keeps top-k at each depth, so you **prune bad branches before you finish generating them** — it's MCTS without the backpropagation.

- **Three search strategies**:
  - **Beam search**: Keep top-k partial thoughts at each depth. Breadth-limited, depth-bounded tree walk.
  - **Best-first**: Priority queue over partial thoughts. Always expand globally-best node next.
  - **LLM thought scorer**: Callable thought_text → float in [0,1]. Default: length heuristic. Real: Process Reward Model (PRM).
- **Lineage** (one breath): "Best-of-N samples N complete answers — every wrong branch paid for in full. Beam search scores PARTIAL steps and keeps top-k at depth, prune bad branches before finishing — MCTS without backprop. Full MCTS adds value backprop + selection policy so search concentrates where model uncertain."
- **Test-time-compute headline** (Snell et al. 2024): A small model + beam search often beats model twice its size with greedy decoding on STRUCTURED tasks (maths, code, proofs) where verifier gives clean partial-credit signal.
- **Risk to name**: Search only as good as scorer. Noisy/game-able reward model makes search confidently wrong. Beam search also has no exploration term (MCTS's exploration bonus prevents collapse).

**🎯 They'll probe:**
- *"Your scorer is slightly wrong — what does search do with a noisy reward?"* → it amplifies the error: **search is only as good as the scorer**, and a game-able PRM makes the agent **confidently wrong**, worse than greedy.
- *"When does beam search beat plain best-of-N?"* → on **structured tasks with clean partial-credit signal** (maths, code, proofs) — it **prunes bad branches before finishing**, so you don't pay for full wrong completions.
- *"Beam search keeps collapsing onto one line of reasoning — why?"* → no **exploration term**; it greedily keeps top-k by score, so add MCTS-style exploration bonus when diversity matters.

---

## Layer 6: Reliability & Gateway

### `gateway.py` — The Reliability Gateway

> ALL these responsibilities live in the gateway layer, not the agent loop. Loop knows nothing about which model, how many retries, whether answer came from cache. **That separation lets you change reliability policy without touching orchestration code.**

- **Four responsibilities**:
  1. **RETRIES**: Automatic retry on failure, exponential backoff + jitter, no thundering herd.
  2. **FALLBACKS**: Primary exhausts retries → silently promote next model in list. Works through list in order.
  3. **BUDGET**: Max token spend for session. Estimate before calling (input), add after (output). Short-circuit call when cumulative would exceed limit.
  4. **CACHE**: Exact-match cache (system prompt, messages) answered instantly from dict. If exact same pair asked twice, free speed.
- **Production equivalent**: Azure APIM GenAI Gateway, Apigee, or LiteLLM (open-source).
- **At scale**: Cache moves to **shared Redis cluster with TTL**. Budget moves to **distributed quota store** (Redis INCR + TTL, or billing microservice). Retry/backoff becomes **async** (asyncio.sleep, not blocking threads). Fallback list fetched from **config service**. Token counting uses **API's reported usage**, not len(text)//4 approximation.

**🎯 They'll probe:**
- *"All your agents retry the failing model at once — what have you built?"* → a **retry storm**; that's why backoff carries **jitter** and a **circuit breaker** sits alongside, so synchronised retries don't hammer a recovering backend.
- *"The exact-match cache returns a stale answer after the underlying data changed — how do you bound that?"* → **TTL on cache entries** + key on the full (prompt, messages) tuple; exact-match is safe-but-narrow precisely because it never returns a near-miss.
- *"Why is all this in the gateway and not the agent loop?"* → so you can **change reliability policy without touching orchestration**; the loop must not know which model answered, how many retries ran, or whether it was cached.

### `circuit_breaker.py` — The Circuit Breaker

> Retries and breakers solve **OPPOSITE failure modes**. Retry assumes transient (blip), fix is try again. Breaker assumes sustained (dependency down), fix is STOP trying. **Retries make sustained outage WORSE** — multiply load onto drowning service — exactly how partial outage cascades to total (retry storm). Breaker sheds load instantly. Want both.

- **Three states**:
  - **CLOSED**: normal. Count consecutive failures.
  - **OPEN**: tripped. Calls fail INSTANTLY (CircuitOpenError). No call made.
  - **HALF_OPEN**: testing. After cool-down, let ONE call through to probe recovery. Success → CLOSED. Failure → back to OPEN.
- **State machine** is what makes breaker fundamentally different from retry loop — retry has no memory; breaker's whole job is memory.
- **At scale**: In-process state moves to **SHARED mesh** (Istio/Envoy outlier detection) so all pods eject same unhealthy backend. Trip decision moves from "N consecutive failures" to **rolling ERROR-RATE window** (e.g. >50% errors over 10s with minimum volume). HALF_OPEN admits **small percentage** of probe traffic, not exactly one call. State-changes emit **metrics + alerts** + trace_id.

**🎯 They'll probe:**
- *"A breaker is OPEN but the dependency recovered 2 minutes ago — what happens?"* → HALF_OPEN probe after the cool-down lets one call test recovery; tune **recovery_timeout** to balance fast-recovery vs probe-storm.
- *"How do you set the failure threshold?"* → not a magic number — derive it from a **rolling error-rate window with minimum volume**, else a 2am low-traffic blip trips it falsely.
- *"Breaker is per-pod — isn't that a problem?"* → yes; in prod the eject decision moves to the **service mesh (Envoy outlier detection)** so all pods agree which backend is unhealthy.

### `router.py` — Complexity-Aware Model Router

> Route to **fast model for simple**, **powerful for complex**, before anything fails (proactive). Gateway adds retries on top (reactive). **Distinguish cleanly**: routing is proactive by complexity; fallback is reactive by failure.

- **classify()**: "simple" or "complex" from cheap heuristic (length + keyword scan of last user message).
- **decide()**: Same interface as LLM.decide(). DROP-IN replacement. Picks model, calls it, tags result with "_routed_to".
- **Asymmetric risk**: Sending simple to powerful = wasted money. Sending complex to fast = wrong answer. **Tune classifier conservative**: when unsure, route UP.
- **Economics**: 60–80% of queries are simple. Routing to 7B instead of 70B cuts cost ~10× on majority of traffic. **Single biggest cost lever**.
- **At scale**: Heuristic becomes **trained classifier** (tiny model or logistic regression). Weights become CONFIG. Router considers current **LOAD + latency**, not just complexity. Every routed call emits metrics so you measure misroutes, retrain classifier.

**🎯 They'll probe:**
- *"Your classifier sends a complex query to the cheap model and the answer is wrong — how do you bias against that?"* → the risk is **asymmetric** (wrong answer >> wasted spend); **tune the classifier to route UP when unsure**, eat the cost on the margin.
- *"How is routing different from fallback — aren't they both 'pick a model'?"* → **routing is proactive by complexity** before any call; **fallback is reactive by failure** after retries exhaust — different triggers, different layers.
- *"How do you know your router isn't quietly misrouting half the traffic?"* → every routed call **emits metrics**; you measure misroute rate against outcomes and **retrain the classifier** — without that it's a black box optimising nothing.

---

## Layer 7: Platform & Multi-Tenancy

### `prompt_registry.py` — The Versioned Prompt Store

> **PROMPTS ARE CODE**. You version code, review code, rollback code, A/B test code. Prompt is the single most powerful lever on LLM agent behaviour and deserves same discipline.

- **Two concepts**:
  1. **VERSIONING**: register() never overwrites. Appends new version. Old wording survives so you can diff and rollback. Immutability.
  2. **DETERMINISTIC A/B**: assignment is hash(session_id) % len(variants), so given session ALWAYS lands in same bucket. Reproducible. Debuggable. One conversation uses one prompt, not flickering mid-session.
- **Why raise here, deliberately**: Rest of codebase returns error dicts, never raises. Registry is exception — unknown prompt name or missing template variable is PROGRAMMING error, caught in dev, not runtime condition agent recovers from. Failing loud is correct.
- **At scale**: Store moves to **globally-replicated catalogue** (Spanner/Firestore). "latest" stops being safe — PIN specific version per deployment. A/B assignment moves to **central experiment service** so one session's variant consistent across MANY services. Every render logged with (name, version, rendered_hash) so you replay exactly which prompt produced any trajectory months later for audit.

**🎯 They'll probe:**
- *"A bad prompt ships and quality tanks — how fast can you roll back?"* → instantly: versions are **immutable and append-only**, so you re-pin the previous version — no edit, no redeploy of the engine.
- *"A user reports a weird answer from three months ago — can you reproduce the exact prompt?"* → yes: every render is logged with **(name, version, rendered_hash)**, so you replay the precise prompt that produced any trajectory.
- *"Why does the registry RAISE when the rest of the codebase returns error dicts?"* → an unknown prompt name or missing variable is a **programming error caught in dev**, not a runtime condition the agent recovers from — **failing loud** is correct here.

### `tenant.py` — Per-Team Namespacing, Budgets & Rate Limits

> One agent platform serves many teams. If one team's agent goes runaway, it must NOT burn shared quota and starve everyone else.

- **Three guarantees**:
  1. **ISOLATION**: Each tenant's sessions in own namespace ("team-a::session-123"). Team A never reads team B's sessions.
  2. **DAILY BUDGET**: Token cap per tenant per day. Spend it, cut off until tomorrow.
  3. **RATE LIMIT**: Cap on requests-per-minute. Burst from one team can't monopolise model right now even under daily cap.
- **Why two different limits**: Daily bounds TOTAL spend (slow leak). Per-minute bounds BURST (sudden loop). Orthogonal.
- **Check-then-act IS A RACE**: check_and_record does both in one method because splitting them invites two requests to both see "budget OK" and jointly overspend. In one process with one SQLite writer serialised for free. **At scale you need atomic counter** (Redis INCR / transactional row).
- **At scale**: This MOVES OUT OF AGENT LOOP to **API GATEWAY tier** (shared service in front of every agent). Rate-limit window → **SHARED store** (Redis sliding-window). Daily budget → **atomic counter** (Redis INCR or Spanner row with transaction). Backpressure: 429 + Retry-After instead of hard cut.

**🎯 They'll probe:**
- *"Two concurrent requests both read 'budget OK' and both spend — how do you prevent the overspend?"* → **check-then-act is a race**; do it atomically — one SQLite writer here, **Redis INCR / transactional row** at scale — never split check and record.
- *"You have a daily cap already — why also a per-minute rate limit?"* → they're **orthogonal**: daily bounds a **slow leak (total spend)**, per-minute bounds a **sudden burst (runaway loop)** — one alone leaves a gap.
- *"A tenant hits its limit mid-flow — hard cut or something gentler?"* → **backpressure: 429 + Retry-After**, not a hard kill; let the caller slow down and retry rather than fail the whole session.

---

## Layer 8: Eval, Learning & Observability

### `evals.py` — The Quality Assurance Layer

> **Trajectory vs OUTCOME eval**: Scoring only final answer rewards getting right answer for wrong reason — lucky hallucination. Trajectory eval scores reasoning path (tool calls, order, args) so correct-but-fluke caught before shipped.

- **Three levels of scoring**:
  1. **CHEAP**: Exact string match or substring check. Zero cost, zero flexibility. Good for tool output.
  2. **MEDIUM**: Trajectory check. Did agent call right tools in right order? Score the WORK, not just result.
  3. **EXPENSIVE**: LLM-as-judge. Second model reads question, answer, rubric; returns 0-1 score. Slow, tokens, only way to evaluate subjective/open-ended.
- **LLM-as-judge risk**: Judge bias. Judge and agent share failure modes if same model family. **Prod solution**: Different model family as judge, or average across three judges.
- **Regression gate**: Eval suite without gate is dashboard. Gate turns it into contract — every merge must maintain or improve pass rate. Baseline is implicit SLA.

**🎯 They'll probe:**
- *"Your LLM-judge is the same model family as the agent — what's the risk?"* → **shared failure modes**: the judge blesses the agent's own blind spots; use a **different model family or average across three judges**.
- *"The agent got the right answer — why isn't that enough to pass?"* → it could be a **lucky hallucination**; **trajectory eval** scores the reasoning path (tools, order, args) to catch right-answer-wrong-method before it ships.
- *"You have a great eval dashboard but quality still regresses — why?"* → a dashboard nobody blocks on is theatre; you need a **regression gate** that fails the merge, making the baseline an **enforced SLA**.

### `verifier.py` — Test-Time Compute

> What if instead of asking agent once, ask it MULTIPLE TIMES with different seeds, pick best answer? **Test-time compute** — spend more inference budget at prediction time without changing model.

- **Best-of-N**: Generate N candidates, score each, return highest. Needs scorer (rule or verifier model).
- **Self-consistency**: Generate N, take majority vote. No scorer needed. Cheaper but fragile on open-ended text.
- **Verifier = Reward Model**: Outcome Reward Model (ORM, scores final answer) or Process Reward Model (PRM, scores each step).
- **At scale**: N calls in **PARALLEL** (asyncio.gather), not sequential. Scorer is **trained neural network** (reward model), not LLM judge. 10-100x cheaper per call. DeepMind: speculative decoding integrates verifier inline, prunes bad paths before they finish generating.

**🎯 They'll probe:**
- *"Best-of-N costs N times the inference — when is that actually worth it?"* → when you have a **cheap reliable verifier** and the task rewards quality over latency; you're trading **test-time compute** for accuracy without retraining.
- *"When do you pick self-consistency over best-of-N?"* → when you have **no scorer**: majority vote needs none, but it's **fragile on open-ended text** where there's no single canonical answer to converge on.
- *"Why a trained reward model instead of an LLM judge in the verifier path?"* → it's **10–100x cheaper per call** and runs inline; an LLM judge in a best-of-N hot path multiplies cost by N on both generation and scoring.

### `flywheel.py` — Trajectory Export for Training Data Flywheel

> The platform's job is to produce the **training substrate**. Every agent trajectory automatically captured (no copy-paste). **Reward signal** attached. Written to **versioned dataset store**. Research org trains on it.

- **Flywheel**: Deploy agent → agent generates trajectories → trajectories + rewards become training data → train better model → redeploy → better trajectories…
- **Reward is the hard part**: 1/0 success easy. Nuanced rewards (efficiency, safety, user satisfaction) require human labels or trained reward model — whole ML project itself, often longer than agent project.
- **Schema stability matters**: Downstream training pipelines break if you rename field. Treat JSONL schema like REST API — version it, deprecate old fields with migration.
- **Ownership split**:
  - PLATFORM TEAM: trajectory capture, schema, export pipeline, storage backend. Guarantee complete, deduplicated, versioned.
  - RESEARCH TEAM: reward model, training recipe (SFT/RLHF/RLAIF/DPO), eval harness. Consume data platform produces.
  - Contract: JSONL schema — both agree, neither changes unilaterally.
- **At scale**: Store → **BigQuery** (structured, queryable at petabyte scale). Reward → **separate reward model service**. Millions of trajectories/day don't fit in JSONL on local disk.

**🎯 They'll probe:**
- *"You rename one field in the trajectory schema — what breaks?"* → every downstream training pipeline; treat the **JSONL schema like a REST API** — version it, deprecate old fields with migration, never rename unilaterally.
- *"What's the genuinely hard part of the flywheel — capture or reward?"* → **reward**: 1/0 success is trivial, but nuanced signals (efficiency, safety, satisfaction) need human labels or a trained reward model — **an ML project in its own right**.
- *"Who owns what between platform and research here?"* → **platform owns capture/schema/export** (complete, deduplicated, versioned); **research owns reward + training recipe** — the JSONL schema is the contract neither changes alone.

### `trace.py` — OTel-style Span Tracing + Token/Cost Accounting

> Per-step spans with **shared trace_id** let you **reconstruct full causal chain** of one agent turn across every service it touched — without them you have logs from 8 services with no way to join them.

- **Span model**: Mirrors OpenTelemetry (simplified). trace_id (propagated from root), span_id (unique to operation), parent_id (enclosing span), name, attributes, timing.
- **Cost accounting at span level** (not just per-turn totals) tells you WHICH step is expensive — usually one long planning call or fat tool response that bloats next prompt. **Can't optimise what you can't attribute.**
- **At scale**: trace_id propagation becomes CRITICAL. When agent pod calls LLM gateway, tool service, safety classifier, state DB — each hop gets same trace_id in HTTP header (W3C traceparent). SRE finds single user request across 8 services in seconds. Spans NOT stored in memory — batched + sent to collector (OTel Collector) fanned to backend (Jaeger, Tempo, Cloud Trace). **Sampling**: don't record every span. Head-based (1% of all traces) or tail-based (100% errors, 1% healthy) keeps storage costs sane.

**🎯 They'll probe:**
- *"A request failed somewhere across 8 services — how do you find where, fast?"* → **trace_id propagated in the W3C traceparent header** at every hop; join the spans by trace_id and the causal chain reconstructs in seconds.
- *"You can't afford to store every span at this volume — what do you drop?"* → **tail-based sampling**: keep 100% of errors, ~1% of healthy traces — head-based 1% is cheaper but blind to the rare failures you actually need.
- *"Your turn is expensive but the per-turn total doesn't say why — how do you find the culprit?"* → **span-level cost accounting**; attribute tokens to each step and the fat planning call or bloated tool response shows up — can't optimise what you can't attribute.

---

## Quick-Fire Answers

| Question | One-sentence answer |
|---|---|
| What is an agent? | A while-loop around a model that can call tools and observe results, with reliability built in. |
| What's the difference between a hook and a tracer? | Hooks are **deterministic control points** where policy is enforced; the tracer just photographs. |
| Why does the loop checkpoint after every step? | Checkpoint-at-every-step turns a crash from "lost work" into "lost one step"; state survives restarts. |
| How do you scale from 1 agent to 1000? | State lives **outside the pod** (not in memory), which is the single property that makes orchestrators stateless and horizontally scalable. |
| What's the difference between a tool and a skill? | Tools are callables (model passes args, code runs); skills are instruction sets (model reads to know HOW to tackle a class of task). |
| Why separate the hook layer from guardrails.py? | hooks.py is **stable infrastructure**; guardrails.py is **frequently-changing policy**. One controls the plumbing; one controls the rulebook. |
| How do you make the agent safe? | **Defence-in-depth**: hooks enforce policy, sandbox isolates code, auth controls tools, guardrails screen input/output. No single layer sufficient. |
| Why use a circuit breaker when you already have retries? | Retries assume failure is transient; breakers assume failure is sustained and **stop calling to shed load**. Retry storm cascades outage; breaker prevents it. |
| What's the production version of this gateway? | Azure APIM GenAI Gateway or Apigee. **Shared service in front of all agent pods**, not in-process, so load-shedding is fair and global. |
| Why version prompts like code? | Prompt is the single most powerful lever on agent behaviour. You would never change a hyperparameter without tracking and measuring the effect. |
| How do you measure if the agent is working? | **Trajectory eval** scores the reasoning path (not just final answer), catching "right answer, wrong method" that outcome-only evals miss. |
| What's the trade-off with test-time compute? | Spend more inference compute at prediction time (best-of-N, beam search, tree search) to improve quality **without changing the model**. |
| Why capture trajectories for training? | Trajectories + rewards are the substrate for training the next model version. **Platform team owns the export pipeline; research team owns training.** |
| How do you trace one request across 8 services? | Propagate **trace_id in HTTP headers** (W3C traceparent). Per-step spans with shared trace_id let you join logs from every service. |
| What's the difference between multi-agent patterns? | **Spawn_agent**: lead agent calls sub-agent as tool. **A2A**: agents delegate to peer agents (horizontal, cross-org). **Ralph**: outer loop re-runs agent until done. |
| Why is MCP important? | **USB-C for tools**. Standardises the plug shape so tool servers and agent runtimes **evolve independently**. New tool = new server deploy, not engine redeploy. |
| How do you make agents resumable after a crash? | Persist full turn state (messages, tool calls, results) after every step. On crash, agent reads latest turn from state and continues exactly from there. |
| When do you need a graph instead of a while-loop? | When you need **control-flow auditability**, **isolated testability** per node, or **durable execution** (resume at exact node, not replay data). Trade-off: boilerplate. |
| What's the fastest way to improve an agent? | **Prompt iteration**, not retraining. A prompt is a hyperparameter. Version it, A/B test it, measure effect. Easy iteration loop. |
| How do context_providers work? | Callables that append knowledge to system prompt without coupling loop to retrieval. **Seam for RAG/skills injection**. Replace implementation, loop unchanged. |
| Why is session consistency the right choice? | **Read-your-writes per agent**: agent always sees its own latest writes. Strong consistency too slow globally; eventual consistency risks agent not seeing own action. |
| What does "fail closed" mean for safety? | On error, **DENY by default**. Safety infra must fail safe. Failing open because classifier crashed is worst possible outcome. |
| How do you distribute budget fairly across teams? | **Namespace session_id** with tenant_id ("team-a::session-123"), so queries for team A's sessions never return team B's. **Daily budget + rate limit**: total spend bound + burst bound. |
| What's the difference between exact-match and trajectory eval? | Exact-match: does answer == expected (cheap, brittle on prose). Trajectory: did agent call the right tools in the right order (catches lucky hallucinations). |
| Why use a small model for classification vs a big model? | **Latency is the binding constraint**. A 1B safety classifier on GPU takes ~10ms; a 35B model takes 500ms+. Both in hot path = choose speed. |

---

*Last updated: 2026-06-07 | Interview prep cheat sheet for Google DeepMind Agent Platform team*
