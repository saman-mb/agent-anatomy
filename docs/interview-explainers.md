# 🎓 Confidence Builders — explain it simply, in my own words

The concepts I want to be able to articulate cold tomorrow. Each one: **what it is · where it sits architecturally · when in the lifecycle · why it matters · how I'd build it at L&G · the line to say.**

My two projects, for reference:
- **Platform** = my GitHub agentic-workflows tool (`gh-aw` templates, `engine: copilot`, shared catalogue, self-service install across the org).
- **RAG agent** = the internal LangGraph + Azure agent doing RAG over Jira/Confluence for BAs, POs, architects.

**Lifecycle stages I tag against:** **Dev** (designing/writing the agent) · **CI/CD** (build, test, deploy pipeline) · **Runtime** (a live agentic-loop turn / the user's request) · **Prod/Ops** (ongoing operation, monitoring, async jobs).

---

## 1. LangGraph
**Where:** the RAG agent. · **Maps to:** `agent_graph.py`.

- **What:** A framework that models an agent as an **explicit graph** — *nodes* (steps) connected by *edges* (transitions) — instead of a free `while` loop. A shared **state object** flows through the nodes.
- **Architecture context:** the **orchestration layer / agent runtime** — it sits *behind the API gateway* and drives a single agent turn, calling the model, tools and retrieval, then persisting state to a **checkpointer**. **Where does LangGraph store state?** It saves the graph state at each node via a **checkpointer**, keyed by a **`thread_id`** (the conversation). In dev that's in-memory (`MemorySaver`); in prod it's a durable store — **Postgres** (`PostgresSaver`) or **Redis**, which on Azure means **Azure Database for PostgreSQL** or **Azure Cache for Redis**. (A separate long-term **store** holds cross-thread memory.) That checkpoint is exactly what makes **resume-after-crash, time-travel, and human-in-the-loop pauses** possible.
- **Lifecycle context:** **Dev + Runtime** — you *design* the graph at dev-time; it *executes* the agentic loop at runtime, checkpointing state on every node.
- **Why:** A free loop is a black box. A graph is **auditable** (you know which node you're in), **testable** (each node is a function you can unit-test), **resumable** (persist the state + node, resume after a crash), and supports **conditional branching, loops, and human pauses**. For business use cases you need debuggable, predictable flows.
- **How I'd build it at L&G:** My RAG agent is a graph: `retrieve` (query Azure AI Search) → `grade context` (is what I got good enough?) → `generate` (Azure OpenAI) → `guardrail` (Content Safety) → `answer with citations`. If the graded context is thin, an edge loops **back to re-retrieve** with a refined query — that's *agentic RAG*. State carries the question, retrieved chunks, and citations; I checkpoint it (Postgres) so a long query survives a restart.
- **Say it:** *"LangGraph models the agent as a state machine — nodes and edges — so it's auditable, testable and resumable. State is persisted by a checkpointer keyed by thread_id — Postgres in prod — which is what gives me resume and human-pause. My RAG agent is a graph: retrieve, grade the context, generate, guardrail, answer — with a loop back to re-retrieve when the context is thin."*

---

## 2. Service Mesh (Istio)
**Where:** core L&G infra; the reliability layer under any agent platform. · **Maps to:** `circuit_breaker.py`.

- **What:** An infra layer that puts a **sidecar proxy** (Envoy) next to every service, so all service-to-service networking — **mTLS, retries, timeouts, circuit breaking, traffic splitting, telemetry** — is handled *outside* the app code.
- **Architecture context:** the **network/infra layer beneath every service** — Envoy sidecars wrap each pod (agent runtime, retrieval, ingestion workers) on k8s. Transparent to app code; it sits *between your own services*, not between you and a managed PaaS endpoint.
- **Lifecycle context:** **CI/CD + Runtime/Ops** — provisioned and configured at deploy-time (Helm/ArgoCD); operates on **every live inter-service call** at runtime and is a primary source of ops telemetry.
- **Why:** At scale you don't want every service hand-rolling TLS and retries. The mesh enforces them uniformly and gives you security + observability for free. For agents, the model gateway, tool services and retrieval service all talk over the mesh — so a dead dependency gets **circuit-broken** instead of cascading.
- **How I'd build it at L&G:**
  - *Retail app / platform infra:* Istio runs in the k8s cluster. Sidecars do **mTLS** between services, **outlier detection** (eject a pod after N consecutive 5xx), **retry budgets**, and **canary traffic splits** for safe releases.
  - *AI platform (Azure + LangGraph):* the LangGraph app and any custom retrieval/ingestion workers run on **AKS**, so the same mesh gives them mTLS, retries and circuit breaking **between my own services**. Calls *out* to managed PaaS (Azure OpenAI, Azure AI Search) aren't in the mesh — they're HTTPS to managed endpoints — so there I lean on **resilient client patterns**: retry-with-backoff and a **circuit breaker around the Azure OpenAI call** so a slow model endpoint doesn't pin every agent.
- **Say it:** *"Istio puts an Envoy sidecar next to every service, so mTLS, retries, circuit breaking and canary splits live in the mesh, not the app. Outlier detection is mesh-wide so all pods agree which backend is unhealthy. It came out of Google — on GCP it's Cloud Service Mesh."*

---

## 3. Application Insights
**Where:** the RAG agent (observability). · **Maps to:** `trace.py`.

- **What:** Azure's **APM / observability** service — distributed tracing, metrics, logs, and dependency maps. A **correlation (trace) id** ties all the spans of one request together.
- **Architecture context:** the **observability backend**, off to the *side* of the request path — every component *exports* telemetry to it. It **wraps** the data flow rather than sitting inside it, so it's never on the critical path of answering a user.
- **Lifecycle context:** **Runtime + Prod/Ops** — spans are emitted during every live turn; the data is consumed in ops (dashboards, alerts, drift watch) and feeds the async eval loop.
- **Why:** You can't operate what you can't see. For agents you need latency, **token cost per step**, error rates, and the ability to **trace one question** across retrieve → generate → guardrail. It's also how you catch **drift** (a quality metric trending down).
- **How I'd build it at L&G:** Instrument each LangGraph node as a **span** carrying a correlation id, token counts, latency and cost. Dashboards for p95 latency and cost-per-query; alerts when error rate or a quality metric degrades. Same trace-id-across-hops idea as OpenTelemetry.
- **Say it:** *"App Insights is Azure's APM — distributed tracing, metrics, cost. I instrument each agent step as a span with a correlation id, so I can see token cost and latency per node and trace one question end to end. On GCP that's Cloud Trace plus Monitoring."*

---

## 4. Content Safety / Prompt Shields
**Where:** the RAG agent + the platform (the guardrail layer). · **Maps to:** `model_guardrail.py`, `guardrails.py`.

- **What:** **Azure AI Content Safety** = managed classifiers that score text for harmful content (hate, violence, self-harm, sexual) and PII. **Prompt Shields** = specifically detects **prompt-injection and jailbreaks**, including *indirect* injection hidden inside documents.
- **Architecture context:** a **guardrail seam** the agent runtime calls **synchronously at three points** — input, post-retrieval, pre-output. It's a managed classifier service the runtime invokes (a network hop), sitting *in front of and behind* the model call, not in the mesh.
- **Lifecycle context:** **Runtime (hot path)** — it runs *inside every live turn* and is the **one safety check the user actually waits on**. (Its thresholds are tuned with the eval pipeline at CI/CD.)
- **Why:** Regex only catches attacks you already listed; a classifier **generalises** to new ones. For a RAG agent the real danger is **indirect injection** — a malicious instruction hidden in a Confluence page the agent retrieves and obeys.
- **How I'd build it at L&G:** Wire Content Safety as a **guardrail node** in the LangGraph flow, screening in three places: the **user input** (jailbreak), the **retrieved documents** (indirect injection) before they reach the model, and the **output** (PII leak) before it returns. Log every flag; fail-open for the auxiliary scorer so an Azure blip doesn't down the agent (see #9).
- **Say it:** *"Content Safety scores text for harm and PII; Prompt Shields catches injection and jailbreaks — including indirect injection buried in a retrieved Confluence page, which is the real RAG risk. I screen on input, on retrieved docs, and on output. On GCP it's Model Armor."*

---

## 5. Vector Search
**Where:** the RAG agent (retrieval). · **Maps to:** `memory.py`, `hybrid_search.py`.

- **What:** Turn text into **embeddings** (vectors that capture meaning), then find the **nearest neighbours** to a query vector. A fast **ANN** (approximate nearest neighbour) index makes it scale.
- **Architecture context:** the **retrieval / memory layer** — the vector DB (Azure AI Search) sits *behind the RAG-retrieve tool*. It's **written by the ingestion pipeline** (offline) and **read by the agent** (at query time): the boundary between the two pipelines.
- **Lifecycle context:** **Prod/Ops (write) + Runtime (read)** — the index is *built and refreshed* by the offline ingestion job; it's *queried* inside the agentic loop on every question.
- **Why:** Keyword search misses meaning ("car" ≠ "automobile"); vector search finds by **semantic similarity**. It's the retrieval half of RAG.
- **How I'd build it at L&G:** Azure AI Search holds **embedded chunks** of Jira/Confluence. At query time I embed the question (Azure OpenAI embeddings) and pull the top-k closest chunks. But pure vectors miss exact terms (ticket IDs, product codes), so I run **hybrid** — vector + BM25 keyword — then the **semantic ranker** for precision, and **security-trim** results by the user's Entra groups.
- **Say it:** *"Vector search embeds text and finds nearest neighbours by meaning. Azure AI Search holds our embedded Jira and Confluence; I query hybrid — vector for meaning, BM25 for exact terms — then rerank, and trim by the user's access. On GCP it's Vertex AI Vector Search."*

---

## 6. RAG / GraphRAG
**Where:** the RAG agent (the core pattern). · **Maps to:** `memory.py` (RAG); GraphRAG is the upgrade path.

- **What:** **RAG (Retrieval-Augmented Generation)** = retrieve relevant chunks at query time, paste them into the prompt, and let the model answer **grounded in them with citations** — no retraining to update facts. **GraphRAG** = do it over a **knowledge graph** (entities + relationships) instead of flat chunks, so you can answer **multi-hop** questions.
- **⚠️ RAG vs vector DB — not two competing things** *(common confusion)*: the **vector DB is a component** ("find the chunks most similar to this query" — that's all it does); **RAG is the technique** that *uses* it ("retrieve → stuff into the prompt → generate a grounded, cited answer"). The DB is *part of* RAG, not an alternative — like an **oven** (vector DB) vs **cooking** (RAG). In my stack: **Azure AI Search = the vector DB** (retrieval); the **LangGraph flow = RAG** (retrieval + generation). Each can exist alone — a vector DB powers plain semantic search with no LLM; RAG can retrieve from keyword/SQL/an API instead of vectors (my **hybrid** search uses vector *and* BM25). You need **both** because they do different jobs: the DB *stores and finds*, RAG *turns what's found into an answer*.
- **Architecture context:** a **knowledge-layer *pattern*, not one component** — it spans the **ingestion** side (writes the index) and the **query** side (the retrieve tool reads it, the model grounds on it). The vector DB (#5) is the store it sits on top of.
- **Lifecycle context:** **Prod/Ops (ingestion) + Runtime (retrieve-ground-cite)** — index maintained offline; the retrieve→ground→cite flow happens live in the loop.
- **Why:** RAG keeps facts **fresh and citable** — the model reasons over retrieved truth, not stale weights. GraphRAG wins when an answer needs **connecting facts across documents** ("which epics block this release and who owns them") that flat chunk retrieval can't stitch together.
- **How I'd build it at L&G:** RAG over Jira/Confluence today — retrieve, ground, cite back to the source page. For multi-hop questions, flat RAG struggles; **GraphRAG is the natural next step because Jira is already a graph** — epics → stories → assignees → services. I'd build the graph from Jira's structured links and traverse relationships for those harder queries. *(Honest framing: I run RAG; GraphRAG is the upgrade I'd reach for on multi-hop.)*
- **Say it:** *"RAG retrieves chunks and grounds the answer with citations — fresh facts, no retraining. GraphRAG does the same over a knowledge graph, so it answers multi-hop questions across linked entities. Jira is already a graph of epics, stories and owners — so it's the obvious next step for the harder queries."*

### GraphRAG ingestion — what happens when a user clicks "Deploy"
*(Common gotcha: "are embeddings and the graph both computed by the LLM at the same time?" **No** — they're separate steps with **different model types**, run in the same ingestion job.)*

- **0 · Connect** — OAuth to the Atlassian org (3LO); capture the granted spaces/projects **and the user's permission scopes** (kept for security-trimming).
- **1 · Crawl** — a connector (Azure Function / Data Factory / AKS worker) pulls Confluence pages + Jira issues via REST: content + metadata + ACLs + the **native links** (epic→story→assignee, page tree, issue links).
- **2 · Chunk** — clean markup, split into chunks, tag each with source id + permission labels.
- **3 · Build TWO indexes** *(the key bit)*:
  - **(a) Vector index** — an **embedding model** (`text-embedding-3-large`, *cheap, not generative*) embeds each chunk → upsert to Azure AI Search.
  - **(b) Knowledge graph (GraphRAG)** — a **generative LLM** (GPT-4o, *expensive*) extracts **entities + relationships** from each chunk; **merge** with the structure Jira/Confluence already give for free; **community detection** (Leiden) clusters the graph; the **LLM summarises each community**; then the **embedding model** also embeds entities + summaries.
- **4 · Persist** — vector index + graph + community summaries stored, all tagged with source permissions. The agent is now "deployed" and pointed at them.
- **5 · Sync** — webhooks / scheduled delta re-index changed pages — **idempotent upserts keyed by source id** (#11), so re-indexing replaces rather than duplicates.

**So which model does what:** **embeddings = embedding model** (cheap, turns text→vector); **graph extraction + community summaries = generative LLM** (the expensive part). Same pipeline, same chunks, **two different models** — often run concurrently, but distinct steps.

**At query time the two indexes serve different questions:** **local search** (specific) embeds the query → finds entities → walks their neighbourhood; **global search** (broad/thematic, "main risks across these epics?") map-reduces over the **community summaries** — the thing flat vector RAG can't do.

**Two interview-ready points:** (1) **GraphRAG ingestion is expensive** — an LLM call per chunk + per community — so you reserve it for high-value corpora where multi-hop matters. (2) **Jira/Confluence are already graphs**, so I'd build a **"lite" graph from the native links cheaply** and layer LLM extraction on top only where richer semantic relationships pay off. *(Honest: I run vector RAG today; this is the GraphRAG upgrade path.)*

---

## 7. Exactly-once execution
**Where:** the platform (agents that open PRs, comment, apply labels). · **Maps to:** `state.py`.

- **What:** The guarantee an action happens **exactly one time** despite retries and crashes. Across a network this is effectively **impossible** — you really get **at-least-once** (might repeat) or at-most-once (might drop). The practical answer is **at-least-once + idempotency**.
- **Architecture context:** a **property of the side-effecting boundary**, not a component — it lives where the **tool layer writes to external systems** (Jira/GitHub) and where the **runtime checkpoints state**. It's the agent's egress to systems of record.
- **Lifecycle context:** **Designed at Dev, exercised at Runtime** — you build idempotency in at design-time; it earns its keep on every runtime retry/crash-resume of a side-effecting action.
- **Why:** An agent that retries after a crash might do the side-effect **twice** — open two PRs, post two comments. You make repeats **harmless** rather than chasing a guarantee you can't have.
- **How I'd build it at L&G:**
  - *Platform (GitHub workflows):* make actions **idempotent** — key each deterministically (issue number + workflow name) and **check-before-create** ("does this PR/comment already exist?"), or pass an **idempotency key**. `gh-aw`'s `safe-outputs` (staged/approved) helps — actions are *proposed*, not blindly re-fired.
  - *AI platform (Azure + LangGraph):* **LangGraph checkpoints state per node**, so a crashed run **resumes from the last completed node** — which means any node with a side-effect (writing an answer back into Jira, caching a result, posting a comment) must be **idempotent or guarded**, or the replay does it twice. I'd **checkpoint intent before the side-effect** and key writes deterministically (e.g. one cached answer per question hash) so resume is safe.
- **Say it:** *"True exactly-once doesn't exist across a network — you get at-least-once and make it safe with idempotency. My GitHub agents key their actions deterministically and check-before-create, so a retry after a crash never opens a second PR."*

---

## 8. Lethal trifecta
**Where:** security for both projects (especially the RAG agent). · **Maps to:** glossary, `guardrails.py`.

- **What:** Simon Willison's term: an agent with **all three** of {access to **private data**, exposure to **untrusted content**, ability to **communicate externally**} can be tricked into **exfiltrating data**. **Remove any one leg** and the attack is defused.
- **Architecture context:** a **security property of the whole data-flow**, not a component — it concerns three edges: **data access** at retrieval, **untrusted content** at ingestion/tool-output, and **egress** at the tool/network boundary. You defuse it at the **egress** edge.
- **Lifecycle context:** **Dev (threat model) → Runtime (exposure)** — you architect the legs apart at design-time; the attack itself would only land at runtime, via content the agent ingests live.
- **Why:** Indirect injection (malicious text in a retrieved doc) can tell the agent to take private data and send it out — e.g. encode it in a URL it fetches. A RAG agent has private data (Confluence) **and** untrusted content (any page could carry injected text), so the **third leg (external comms)** is the one you must control.
- **How I'd build it at L&G:** The Jira/Confluence agent has the first two legs, so I lock the **egress leg**: a **network allow-list** (the gh-aw workflows already use one — I'd point to that), **no arbitrary outbound calls**, output goes **only to the user / the PR**, never to an arbitrary URL. Prompt Shields screens retrieved docs for the injection itself.
- **Say it:** *"The lethal trifecta is private data plus untrusted content plus external comms — together they're an exfiltration path. My RAG agent has the first two, so I defuse the third: network allow-list, no arbitrary egress, output only to the user — plus Prompt Shields on the retrieved docs."*

---

## 9. Fail open or fail closed
**Where:** both — the guardrail/dependency design choice. · **Maps to:** `hooks.py` (closed), `model_guardrail.py` (open).

- **What:** When a check or dependency **fails**, do you **allow** the request through (*fail open* — available but risky) or **block** it (*fail closed* — safe but can break availability)?
- **Architecture context:** a **policy decision at every guardrail and dependency seam** — applied wherever the runtime calls a check (hooks/guardrails) or a dependency (model gateway). It's per-seam configuration, not a component you deploy.
- **Lifecycle context:** **Decided at Dev, takes effect at Runtime** — the open/closed choice is made per seam at design-time; it only matters the moment something *fails* in a live turn.
- **Why:** The right choice depends on **what's failing**. A **hard safety/policy gate** must **fail closed** — if it errors, deny. An **auxiliary quality classifier** can **fail open** — a flaky nice-to-have shouldn't take down the whole platform. Knowing which is which is the judgement they're testing.
- **How I'd build it at L&G:** The **hard gate** — "can this agent open a PR / call this tool?" — **fails closed**: if the check errors, deny the action. The **auxiliary Content Safety scorer fails open** in low-risk internal contexts (log and continue, so a transient Azure blip doesn't block every BA's query), but flips to **fail-closed** for anything high-risk. It's a **per-control decision, not a global switch**.
- **Say it:** *"Fail closed on hard safety gates — if the auth or policy check errors, deny. Fail open on auxiliary classifiers — a flaky quality scorer shouldn't black-hole the platform. Per control I ask: if this breaks, is the danger letting something through, or taking everything down?"*

---

## 10. Eval pipeline — GitHub Actions + Azure AI Evaluation SDK
**Where:** the platform — my **consistency** gap, with a plan. · **Maps to:** `evals.py`, `verifier.py`.

- **What:** Automated **quality testing for agents**. Because agents are **non-deterministic**, you test against **golden fixtures**, score the outputs, run each **N times** for a pass-rate, and **gate merges** on it.
- **Architecture context:** sits **outside the request path** — offline in **CI (GitHub Actions)** and **async in prod** (sampling telemetry). It reads agent outputs/trajectories and gates *shipping* (the merge/deploy), never the user's live request. The only quality check *in* the request is the guardrail seam (#4).
- **Lifecycle context:** **CI/CD + Prod/Ops (async)** — explicitly **not** the user's runtime loop. It's the regression gate in the pipeline plus the sampled scoring job in production.
- **Why:** My structural CI (`validate.yml`) proves a workflow **compiles and installs** — not that the agent's **output is good or consistent**. The eval pipeline measures quality and **blocks regressions**. *The key line: you don't fix non-determinism by chasing determinism — you measure the distribution and gate on pass-rate.*
- **How I'd build it at L&G:**
  1. **Golden fixtures** — a scenario per workflow with a known-good outcome (e.g. a PR with a *planted bug* for `code-reviewer`; an issue with a known fix for `issue-resolver`).
  2. **GitHub Actions `eval.yml`** — triggers on PRs touching `workflows/`, `.github/agents/`, or `skills/`; runs the affected workflow against its fixtures (`engine: copilot`) and captures the outputs.
  3. **Score with the Azure AI Evaluation SDK** (`azure-ai-evaluation`) — use built-in evaluators (**Groundedness, Relevance, Coherence**) plus a **custom prompt-based evaluator** with my rubric, judged by **Azure OpenAI (GPT-4o)**. `evaluate()` runs the dataset and returns per-row + aggregate scores.
  4. **Consistency** — run each fixture **N times**, compute **pass-rate + variance**, flag flaky workflows.
  5. **Regression gate** — store the **baseline pass-rate** (Azure Blob); **fail the Action** if it drops below threshold.
  6. **Auth** — GitHub Actions → Azure via **OIDC / Entra** (no static secrets). Results to **App Insights / AI Foundry** for dashboards.
  7. **Flywheel** — feed **production outcomes** (PR merged / edited / reverted, from `collect-metrics.yml`) back in as **new fixtures**.
- **For the Azure/LangGraph RAG agent specifically** *(different question — "is the answer right and grounded?")*: I'd eval the **RAG triad** with the Azure AI Evaluation SDK's RAG evaluators —
  - **Groundedness / faithfulness** — is the answer actually supported by the retrieved chunks, or hallucinated?
  - **Context relevance / retrieval recall** — did vector search pull the *right* Jira/Confluence chunks in the first place? (most RAG failures are retrieval failures, not generation failures)
  - **Answer relevance** — does the answer address the question?

  Run as a scheduled GitHub Actions job (or in the deploy pipeline) over a **labelled question→expected-answer set**, scored by the SDK against Azure OpenAI, gated the same way — block the release if groundedness drops. This separates "retrieval is broken" from "generation is broken", which is the key diagnostic for a RAG agent.
- **Say it:** *"For the platform workflows, GitHub Actions runs the agent against golden fixtures and the Azure AI Evaluation SDK scores them — groundedness and relevance plus a custom rubric judged by GPT-4o — run N times, gated on pass-rate. For the RAG agent I eval the RAG triad: groundedness, context relevance, answer relevance — so I can tell whether a bad answer is a retrieval problem or a generation problem. Either way it turns 'agents are flaky' into a measured, gated number."*

---

## 11. Idempotent / idempotency
**Where:** the platform (agents with side-effects); the practical half of #7. · **Maps to:** `state.py`, `tools.py`.

- **What:** An operation is **idempotent** if doing it **twice has the same effect as doing it once**. Retrying it is safe. (HTTP `PUT` is idempotent; `POST` usually isn't.)
- **Architecture context:** a **property of the write-side** — the tool layer's external writes (Jira/GitHub) and the state checkpointer. Same boundary as #7; it's how the agent's **egress to systems of record** stays safe under retry.
- **Lifecycle context:** **Designed at Dev, exercised at Runtime** — built into the write logic at design-time; matters on every runtime retry, resume, or duplicate delivery.
- **Why:** It's the **foundation that makes at-least-once safe** (see #7). Networks retry, agents crash and resume — so you can't stop repeats, you make them **harmless**. Idempotency is the *how*.
- **How I'd build it at L&G:** GitHub agents — **key each action deterministically** (issue number + workflow name) and **check-before-create** ("does this PR/comment already exist?"), or pass an **idempotency key**. RAG agent — **upserts to Azure AI Search keyed by chunk id**, so re-indexing a changed Confluence page **replaces** rather than **duplicates**. In HTTP terms: prefer `PUT` over `POST`, use **conditional requests** (ETag / `If-Match`).
- **Say it:** *"Idempotent means doing it twice equals doing it once — so a retry is safe. It's how you make at-least-once delivery harmless: my GitHub agents check-before-create and key actions deterministically, and my vector index upserts by chunk id so re-indexing replaces, not duplicates."*

---

## 12. Protobuf / gRPC (RPC)
**Where:** inter-service comms — the prod upgrade from REST between services. · **Maps to:** the `contracts` lib / inter-service calls in the Nx prod system.

- **What:** **RPC** = *remote procedure call* — call a function on another service as if it were local. **gRPC** = Google's high-performance RPC framework over **HTTP/2**. **Protobuf (Protocol Buffers)** = the **schema + binary serialisation format** — you define messages and services in a `.proto` file, compile it to **typed code** in any language, and send a compact binary payload (not JSON text).
- **Architecture context:** the **inter-service transport** between *internal* services (agent runtime ↔ retrieval / tool microservices) — the wire that runs *under* the mesh (#2). Not used to managed PaaS endpoints (those stay on their SDK/REST).
- **Lifecycle context:** **Build-time + Runtime** — the `.proto` contract is authored and **code-generated at build-time (CI)**; the typed binary calls happen at runtime on every inter-service hop.
- **Why:** Between microservices at scale, JSON/REST is **verbose, untyped, and slower to (de)serialise**. gRPC + protobuf gives you a **strict typed contract** (the `.proto` *is* the contract), **binary efficiency**, **HTTP/2 streaming** (great for token streaming), and **generated clients/servers**. It's how Google's own services talk — directly relevant to navigating GCP/GDM infra.
- **How I'd build it at L&G:**
  - *AI platform (Azure + LangGraph):* the LangGraph orchestrator talks to internal **retrieval / ingestion / tool microservices** — REST today, which is fine for low volume. For the high-throughput hops, **gRPC + protobuf is the upgrade**: define the `Question` / `RetrievedChunk` / `Answer` messages in a `.proto`, generate typed clients, get binary speed and **HTTP/2 streaming** (useful for streaming the answer back token-by-token). Calls to managed Azure PaaS (OpenAI, AI Search) stay on their **SDKs/REST** — you don't gRPC a managed endpoint.
  - *Retail / backend services:* same pattern between my microservices — contracts in `.proto`, generated typed clients, **versioned by adding fields with new numbers, never renumbering** (that's how backwards-compat works), changed deliberately not silently.
- **Say it:** *"gRPC is Google's RPC framework over HTTP/2; protobuf is the schema and binary wire format — you define services and messages in a `.proto`, compile to typed code, and get a strict contract plus streaming. Between microservices it beats JSON/REST on speed and type-safety, and the `.proto` is your versioned API contract. It's how Google's services talk to each other."*

---

## 13. Sandboxing
**Where:** both — any agent that runs code or acts on a repo. · **Maps to:** `sandbox.py`.

- **What:** Running **untrusted or model-generated code/actions in an isolated environment** so it can't harm the host or reach what it shouldn't. The isolation spectrum: **Docker** (shares the host kernel) → **gVisor** (userspace kernel intercepts syscalls) → **Firecracker** (a microVM with its own kernel).
- **Architecture context:** the **isolation boundary around the execution layer** — it wraps any code-exec tool or the Actions runner, at the edge where untrusted code actually runs. It's a containment ring *around* a tool, not a step in the agent flow.
- **Lifecycle context:** **CI/CD (provisioned) + Runtime (contains)** — the hardened box is built at deploy/infra-time; it does its job the moment the agent executes code at runtime.
- **Why:** An agent that writes and runs code, or changes a repo, is the **highest-stakes capability** you ship. Assume it could be compromised or hallucinating, and **cap the blast radius** — filesystem, network, secrets, compute, time.
- **How I'd build it at L&G:**
  - *Platform (GitHub workflows):* agents run inside **ephemeral GitHub Actions runners** — a fresh isolated box per job. I tighten it: **least-privilege token** (scoped `GITHUB_TOKEN` / GitHub App, no access to other repos' secrets), **network allow-list** (`gh-aw`'s `network: allowed:`), **`timeout-minutes`** caps, self-hosted runners that **reset per job**. Crucially, the agent **proposes** changes via staged `safe-outputs` (a PR a human approves) — it doesn't write to `main` directly.
  - *AI platform (Azure + LangGraph):* any tool that executes code runs in a **hardened pod on AKS** — `gVisor`/Kata sandbox, **read-only filesystem, dropped Linux capabilities, no host network, CPU/mem/pid limits, egress allow-list**. Secrets come from **Key Vault via managed identity**, never baked into the image. The RAG agent itself is lower-risk (it retrieves and generates), so the strict microVM tier is reserved for genuine code-exec tools.
- **Say it:** *"Sandboxing isolates untrusted or model-written code on a spectrum — Docker shares the host kernel, gVisor adds a userspace kernel, Firecracker gives a microVM. My GitHub agents run in ephemeral least-privilege Actions runners with a network allow-list and staged PR outputs; on Azure, any code-exec tool runs in a hardened, egress-restricted pod. The principle is blast radius: assume the agent is compromised and cap what it can touch."*

---

## 14. Governance / Security
**Where:** both — platform-wide. · **Maps to:** `tenant.py`, `guardrails.py`, `hooks.py`.

- **What:** The controls that make a **multi-team agent platform safe and accountable**: **identity & access** (who/what can do what), **secrets management**, **policy enforcement** (guardrails), **audit trails**, **cost/quota governance**, and **supply-chain trust** in the agents/skills/tools themselves.
- **Architecture context:** a **cross-cutting plane** spanning the whole stack — identity at the **gateway** (Entra), authz/trimming at **retrieval**, secrets in **Key Vault**, policy at the **guardrail seams**, audit at **observability**. It's not one box; it's a constraint applied at every layer.
- **Lifecycle context:** **All stages** — policy set at **Dev**, supply-chain trust enforced in **CI/CD** (CODEOWNERS, pinning, lock validation), identity/authz/guardrails enforced at **Runtime**, audit + cost reviewed in **Prod/Ops**.
- **Why:** A platform serving many teams, with agents that act on code and data, is a large attack and blast surface. You need provable identity (no shared creds), least privilege (scoped tokens), auditability (who ran what), policy-as-gate (what's allowed), cost guardrails (no runaway spend), and trust in the catalogue — **a malicious shared skill could hit every team at once**.
- **How I'd build it at L&G:**
  - *Platform (GitHub workflows):* **OIDC federation** (Actions → cloud, no static secrets) + scoped GitHub App permissions; the **shared catalogue is the trust boundary** — every agent/skill/tool change is **CODEOWNERS-reviewed**, **version-pinned** (`catalog.json`), and lock-file-validated in CI, so a malicious skill can't land unreviewed. Dedicated audit workflows (`iam-trust-auditor`, `workflow-auditor`, `policy-compliance-checker`) enforce org policy; every run is logged; sensitive actions are human-gated via `safe-outputs`.
  - *AI platform (Azure + LangGraph):* **Entra ID** for user auth + **managed identity** for service-to-service (no secrets in code); **Key Vault** for secrets. The load-bearing control is **security-trimmed retrieval** — the RAG agent filters Azure AI Search by the user's **Entra groups**, so it can't surface a Confluence space the user isn't allowed to see. **Content Safety / Prompt Shields** is the policy gate (input, retrieved docs, output); **App Insights** audits every query with a correlation id; **per-tenant token budgets + rate limits** stop one team exhausting the shared Azure OpenAI quota.
- **Say it:** *"Governance on a multi-team platform is identity, least privilege, audit, policy, cost, and supply-chain trust. On GitHub: OIDC not static secrets, scoped tokens, a CODEOWNERS-reviewed catalogue so a bad shared skill can't land, everything audited in Actions. On Azure: Entra ID plus managed identity, security-trimmed RAG so a user only retrieves what they're allowed to see, Key Vault for secrets, Content Safety as the policy gate, and per-team budgets so no one starves the shared quota. The model is least privilege, audit everything, and treat the catalogue as the trust boundary."*

---

## 15. Evaluation — the full picture (flavours × lifecycle stages)
**Where:** both projects; the heart of the JD's "evaluation frameworks". · **Maps to:** `evals.py`, `verifier.py`, `flywheel.py`. · *Cross-ref #10 for the concrete build.*

**The one mental model:** eval mostly runs **offline** (while you build + in CI) to gate *shipping*; in **production** you log and score a **sample async**; the **only** eval in the user's live request is **guardrails** (plus a verifier if you pay for test-time compute).

**Architecture context:** eval touches every stage of the lifecycle but lives **off the hot path** — the only piece inside the user's request is the **guardrail seam** (#4). CI eval runs in **GitHub Actions**; prod eval reads **sampled telemetry** from observability (#3/#16) and writes failures back to the fixture/training set (the flywheel).

**Lifecycle context:** this section **is** the lifecycle view — section C maps each eval flavour to its stage (Dev inner loop → CI gate → pre-release → rollout → inline/Runtime → Prod async → flywheel).

### A. Flavours — *what* you measure
| Flavour | Question it answers | Example from my work |
|---|---|---|
| **Outcome** | Is the final answer correct? | did `issue-resolver`'s PR actually fix the bug? |
| **Trajectory / process** | Did it take the right steps / call the right tools? | did the agent *retrieve before answering*, not hallucinate? |
| **RAG triad** | Grounded? right chunks? relevant? | the Jira/Confluence agent — groundedness, context recall, answer relevance |
| **Safety** | Harmful / injected / PII-leaking / jailbreakable? | Content Safety + Prompt Shields scores; red-team prompts |
| **Quality (task-specific)** | Is the output *good* by a rubric? | is the code-review comment sharp and correct? |
| **Cost / latency** | Is it efficient? | tokens + £ + p95 per workflow run |
| **Regression** | Did this change make it *worse*? | pass-rate vs the stored baseline |

### B. Flavours — *how* you score (cheap → expensive)
| Scorer | What | When |
|---|---|---|
| **Rule / deterministic** | exact-match, contains, schema valid, tests pass, PR raised | objective outcomes — free, instant |
| **Reference metric** | F1 / semantic similarity vs a gold answer | when a known-good answer exists |
| **LLM-as-judge** | a model scores against a rubric | open-ended output (reviews, summaries) |
| **Human** | expert review | the gold standard; use it to calibrate the judge |
| **Reward model / trained verifier** | a trained scorer | at scale, when judge calls get too expensive |

Two modifiers on top: **single-run vs N-run** (pass@k — measure *consistency*, because agents are non-deterministic) and **absolute score vs pairwise A/B** (pairwise is more reliable for an LLM judge).

### C. Stages — *where* eval plugs in, dev → runtime
| Stage | What runs | Flavour | Blocks | User waits? |
|---|---|---|---|---|
| **1 · Inner loop (dev)** | ad-hoc on a few examples while writing the prompt | quality, eyeball | nothing | no |
| **2 · CI gate (PR)** | regression suite on golden fixtures | outcome + trajectory + regression | the **merge** | no |
| **3 · Pre-release (staging)** | bigger sweep + safety/red-team + cost benchmark | safety, capability, cost | the **deploy** | no |
| **4 · Rollout** | canary / shadow / A-B vs baseline | outcome + quality on a slice | the **full rollout** | no |
| **5 · Inline (hot path)** | **guardrails** always; **verifier** if best-of-N | safety; outcome | the **response** | **yes** |
| **6 · Production (async)** | score a **sample** of real traffic; watch drift | quality, safety, cost | nothing | no |
| **7 · Flywheel** | failures → new fixtures + training data | all | next version | no |

### How I'd run it at L&G
- **Platform (GitHub workflows):** stages **1–2** are the priority — golden fixtures + a **regression gate in GitHub Actions** (Azure AI Evaluation SDK, judged by GPT-4o, run N times for consistency). Stage **6** = sample production runs (merged / edited / reverted, from `collect-metrics.yml`); stage **7** feeds failures back as new fixtures.
- **AI platform (Azure + LangGraph RAG):** stage **2–3** = the **RAG triad** offline on a labelled Q→A set; stage **5** = **Content Safety inline** (the only thing the user waits on); stage **6** = sample live questions, judge **groundedness async** in App Insights, alert on drift.

> **The line to say:** *"Eval isn't one thing. It's a set of flavours — outcome, trajectory, the RAG triad, safety, cost, regression — scored on a ladder from rule-based to LLM-judge to trained reward model. And it plugs in at every stage: the dev inner loop, a CI regression gate that blocks the merge, a pre-release safety sweep that blocks the deploy, canary rollout, inline guardrails in the hot path, and async sampling in prod that feeds the flywheel. The key line: only guardrails run in the user's request — everything else is offline or async."*

---

## 16. OpenTelemetry (OTel)
**Where:** the observability standard *under* App Insights (#3). · **Maps to:** `trace.py`.

- **What:** The **open, vendor-neutral standard** (APIs + SDKs + wire protocol) for generating and exporting **traces, metrics and logs**. You **instrument once** against OTel and **export anywhere** — App Insights, Cloud Trace, Jaeger, Datadog. Core concepts: a **span** (one unit of timed work), a **trace_id** that correlates spans across services, **context propagation** (passing trace context across hops via the **W3C `traceparent` header**), the **Collector** (receives → processes → exports), and **semantic conventions** — standard attribute names, including the newer **GenAI conventions** for LLM spans (model, prompt/completion tokens, cost).
- **Architecture context:** the **instrumentation layer *inside* every service** that feeds the observability backend (#3). The SDK runs in-process emitting spans; the **Collector/exporter sits between your services and the backend**; trace context rides across mesh and gRPC hops via the `traceparent` header.
- **Lifecycle context:** **Build-time + Runtime + Prod/Ops** — instrumentation added at build-time, spans emitted at runtime, data consumed in ops (and feeds async eval).
- **Why:** **No vendor lock-in** — one instrumentation, swap the backend freely. It's how you get **distributed tracing** across microservices, and the GenAI conventions mean every LLM call is captured the same way (model, tokens, cost) regardless of who's serving it.
- **How I'd build it at L&G:**
  - *AI platform (Azure + LangGraph):* instrument each **LangGraph node as an OTel span** with the **trace_id propagated** end to end and **GenAI attributes** (model, tokens, cost). **Export via OTel to App Insights** (Azure Monitor ships an OTel-based distro). Because it's OTel, I could **repoint the exporter at Cloud Trace if we moved to GCP — with zero re-instrumentation.** *(That portability is the bridge line for a Google interview.)*
  - *Platform (GitHub workflows):* agent runs emit OTel spans to a Collector so a single run is traceable across its steps with one correlation id, exported to the same backend.
- **Say it:** *"OpenTelemetry is the vendor-neutral standard for traces, metrics and logs — instrument once, export anywhere. Spans carry a trace_id propagated across every hop via the W3C traceparent header, and the GenAI semantic conventions standardise model, token and cost attributes. I'd instrument the LangGraph agent with the OTel SDK and export to App Insights — and because it's OTel, repointing at Cloud Trace on GCP needs no re-instrumentation. App Insights is the backend; OTel is the standard that feeds it."*

---

## 17. Logging, audit & retention
**Where:** both — observability *and* the FCA audit trail. · **Maps to:** `trace.py`; builds on App Insights (#3) + OTel (#16).

- **What:** **Two different kinds of "logging" that people conflate.** **Observability** (traces/metrics/logs so engineers can debug and monitor) and the **audit/compliance record** (the durable regulatory record of what actually happened). Different stores, different retention, different guarantees.
- **⚠️ "Is it Datadog or Azure?" — both, for different jobs:**

  | Plane | Purpose | Where (my stack) | Keyed by | Retention | Sampled? |
  |---|---|---|---|---|---|
  | **Observability** | debug, SLOs, alerting, drift | **Datadog** (app/platform) · **App Insights / Azure Monitor** (AI platform) | trace / correlation id | **short** (~15–30 days hot) | often **yes** |
  | **Audit / compliance** | regulatory proof of every interaction | durable **system of record** — **Azure SQL / Cosmos DB** (queryable) + **Blob with immutability / WORM** (archive) | correlation id **+ customer/interaction id** | **years** (FS record-keeping) | **never** |
  | **Agent state** | resume / replay | LangGraph **checkpointer → Postgres** | `thread_id` | per policy | no |

- **Architecture context (per plane):**
  - *Observability* sits **beside the request path** — services emit via OTel; Datadog / App Insights ingest. **Never the system of record** (short retention, sampled, not tamper-evident).
  - *Audit* sits **on the write path as a durable sink** — every interaction (input, retrieved sources, answer, **advice-guardrail verdict**, handoff events) is written to an **immutable, encrypted, Entra-scoped** store before/around responding. It's the source of truth for complaints and the regulator.
  - *State* = the checkpointer — operational, not audit.
  - **The correlation id is the join key** linking a Datadog trace ↔ its audit record ↔ the LangGraph thread, so one complaint pulls all three.
- **Lifecycle context:** **Runtime + Prod/Ops** — emitted/written live at runtime; consumed in ops (dashboards short-term; the audit store queried on demand, for years).
- **Why:** Regulators (**FCA record-keeping, DISP complaints, SM&CR accountability**) need a **durable, explainable, long-retention, tamper-evident** record. **Datadog is not that** — it's short-retention, sampled, and priced for hot telemetry, not multi-year compliance. **Observability ≠ audit**; separating them is the senior answer.
- **How I'd build it at L&G:**
  - *Observability:* **Datadog** for distributed tracing / SLOs / alerting on the app + platform (per my CV); **App Insights / Azure Monitor** for the AI platform's spans (token / cost / latency). Both ingest **OTel**, keyed by correlation id, sampled at volume.
  - *Audit:* every chatbot interaction written to a **durable store keyed by correlation id + customer id** — **Azure SQL / Cosmos** for queryable records, **Blob immutability (WORM / legal hold)** for the archive — retained for the regulatory period, **encrypted (Key Vault)**, **access-controlled (Entra)**, PII governed (**Microsoft Purview** for retention/governance policy). **Event Hubs** fans events to the archive; **Log Analytics archive tier** holds long-retention platform logs.
  - *Join:* the correlation id threads observability ↔ audit ↔ agent state.
- **Say it:** *"Two different logs, and people conflate them. Observability — traces and metrics — goes to Datadog and App Insights, keyed by correlation id, short retention, sampled; that's for engineers. The audit trail is a separate durable system of record — Azure SQL/Cosmos plus immutable Blob, keyed by correlation id and customer id, retained for years, tamper-evident and access-controlled; that's for the FCA. Datadog isn't a multi-year compliance store. The correlation id is the join key, so from a complaint I can pull the business record and the technical trace together."*

---

## 18. A2A (Agent-to-Agent protocol)
**Where:** multi-agent interop on both platforms. · **Maps to:** `a2a.py`.

- **What:** **Google's open protocol for agent-to-agent delegation** — the **horizontal** counterpart to MCP's *agent→tools* (vertical). An agent publishes an **Agent Card** (its capabilities, endpoint, auth) at a well-known URL; a peer **discovers** it and sends a **Task** request, gets a **Task** response back (with states, streamed over SSE, returning artifacts). It lets agents built by **different teams, frameworks, or trust boundaries** collaborate without bespoke glue.
- **Architecture context:** a **horizontal interop layer at the edge of the runtime** — agent↔agent across trust boundaries, peer to MCP's agent↔tools. An **A2A server** exposes the agent card + task endpoint; an **A2A client** discovers and delegates. Distinct from in-process sub-agents (one lead spawning workers *inside a single runtime*) — A2A is between **independently-deployed** agents.
- **Lifecycle context:** **Dev + Runtime** — you publish the agent card / wire the client at build-time (discovery can also be a registry lookup); the **delegation happens live** at runtime, often async (task id + poll/SSE).
- **Why:** As the org grows **many independent agents** (different teams, frameworks, trust boundaries), you need a **standard** for them to delegate to each other — exactly as MCP standardised tools. Cross-vendor and cross-org by design. It's **Google's protocol**, paired with **ADK** — directly relevant to the GDM agent stack.
- **How I'd build it at L&G:**
  - *Platform (GitHub workflows):* expose each catalogued agent with an **Agent Card** (capabilities, endpoint, auth); a lead agent **discovers peers via the catalogue/registry** and sends Task requests — e.g. the `code-reviewer` agent delegates a security question to the security team's agent. **mTLS / OIDC** between them, each verifying the caller; tasks carry a **budget + trace_id**.
  - *AI platform (Azure + LangGraph):* a PO's release-planning agent **delegates a specialist sub-question to an architect's agent over A2A** — horizontal, cross-team, between independently-built agents — rather than spawning an in-process sub-agent. Async tasks (task id, poll/SSE), caller verified via Entra, budget propagated.
- **Say it:** *"A2A is Google's open protocol for agent-to-agent delegation — the horizontal counterpart to MCP's agent-to-tools. Agents publish an Agent Card of capabilities at a well-known endpoint; a peer discovers it and sends a Task, gets a response, maybe streamed. In my platform it's how one team's catalogued agent delegates to another team's agent across a trust boundary — versus in-process sub-agents inside a single runtime. It's Google's standard, paired with ADK."*

---

## 19. The L&G AI Platform — how the whole thing fits together (capstone)
**Where:** the AI platform, end to end. · **Maps to:** the whole toy — `agent_graph` + `tools` + `memory`/`hybrid_search` + `guardrails` + `tenant` + `trace`.

- **What:** A **self-service platform** where business users — **BAs, POs, architects** — build their **own custom agents**, plug them into their **Atlassian (Jira/Confluence) or GitHub org**, and the agent **recalls org knowledge via tool calls** backed by **RAG over a vector DB**. They configure an agent (purpose, connected sources, tools, instructions) without writing the runtime themselves.
- **Architecture context:** this is the **umbrella over every other entry** — a **builder plane** (self-service config), an **ingestion plane** (connectors → embed → vector DB), a **query/runtime plane** (LangGraph + tools + model), and **cross-cutting planes** (governance #14, observability #3/#16, eval #10/#15). Every other concept in this doc is one box inside this picture.
- **Lifecycle context:** **All stages** — agent **configured** at builder-time (Dev), index **built** offline (Prod/Ops), the **query loop** runs at Runtime, and governance/observability/eval run across CI/CD and Prod/Ops.
- **Why:** It **scales intelligent workflows across the org** (straight off the JD) — non-engineers get grounded agents over *their own* live knowledge without a platform team hand-building each one. I provide the runtime, the connectors, the retrieval layer and the guardrails; they provide the use case. *That's the "primary technical point-of-contact for teams building on the platform" role in a sentence.*
- **How it fits together (two pipelines + a builder):**

  **① Builder (self-service):** a BA/PO/architect defines an agent — which **sources** to connect (a Jira project, a Confluence space, a GitHub org/repo), which **tools** it may call, and its **instructions/prompt**. No code.

  **② Ingestion pipeline (offline, builds the index):** connect to Atlassian/GitHub via their **APIs + OAuth** → **chunk** the content → **embed** (Azure OpenAI) → **upsert into the vector DB** (Azure AI Search), keyed by source id, syncing incrementally. Crucially, **source permissions are carried into the index** so retrieval can be security-trimmed.

  **③ Query pipeline (the agent runtime — LangGraph):** on a user question the agent **decides which tools to call**:
  - a **RAG-retrieve tool** → hybrid vector search over the indexed Jira/Confluence/GitHub content, then
  - optionally **live API tools** → query a specific Jira ticket or a GitHub PR in real time.

  It then **grounds and generates** the answer (Azure OpenAI) **with citations** back to the source. Deciding *when and what* to retrieve makes this **agentic RAG**, not a fixed one-shot pipeline.

  **Cross-cutting:** **Entra ID** auth + **security-trimmed retrieval** (a user only ever recalls what their Jira/Confluence/GitHub permissions allow); **Content Safety/Prompt Shields** on input, retrieved docs and output; **per-tenant budgets + rate limits** so one team can't starve the shared Azure OpenAI quota; **OTel → App Insights** for cost/latency per query; **RAG-triad eval** offline + async sampling in prod.

- **The one-line data flow:** *user question → agent (LangGraph) decides → RAG-retrieve tool (vector search) ± live Jira/GitHub tool → ground + generate (Azure OpenAI) → guardrail → answer with citations.*
- **Say it:** *"It's a self-service agent platform for the business — BAs, POs and architects build their own agents over their Jira, Confluence or GitHub. I provide the runtime, the connectors and the retrieval layer; they bring the use case. Under the hood: an ingestion pipeline embeds their connected sources into a vector DB carrying the source permissions, and a LangGraph agent answers questions by calling tools — a RAG-retrieve tool over the index plus live API tools — grounding the answer with citations. Entra ID and security-trimmed retrieval mean a user only ever recalls what they're allowed to see. That's how we scale intelligent workflows across the org without my team building every agent by hand."*

---

## The thread through all of them
Most of these are the **same handful of moves** in different clothes: **make the non-deterministic thing measurable** (eval, App Insights), **put a seam in front of the model** (guardrails, mesh, fail-open/closed), **don't trust the network** (idempotency, exactly-once, lethal trifecta), **make the contract explicit and versioned** (protobuf/gRPC, the `.proto`, the trajectory schema), and **assume compromise — cap the blast radius and audit everything** (sandboxing, least-privilege identity, security-trimmed retrieval). If I blank on a specific, I fall back to those principles and reason out loud.

**A clean way to close any answer:** name the **stage** it lives in (dev / CI/CD / runtime / ops) and the **plane** it sits in (runtime, wrapping, off-path, or cross-cutting). That shows I think in both space *and* time — which is exactly how you reason about a platform.

---

*Confidence builders · Google DeepMind Agent Platform · 2026-06-09*
