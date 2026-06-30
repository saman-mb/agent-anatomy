"""
demo_memory.py — RAG End-to-End Demo (the "specials board changes the order").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
Shows the full RAG pipeline in four acts:

  ACT 1 — SEED: We load a VectorStore with ~5 facts (the "specials board").
  ACT 2 — HIT:  We ask the agent a question whose answer IS in the store.
                The provider retrieves it and appends it to the system prompt.
                You can see the injected context block printed to the terminal.
                The model then answers using that fact.
  ACT 3 — MISS: We ask a question with no relevant fact in the store.
                The provider returns None; the system prompt stays clean.
                The model answers from its own knowledge (or says it doesn't know).
  ACT 4 — TOOLS: The agent uses "remember" and "recall" tools mid-loop to
                  write a new fact into the store and read it back.

The demo detects whether the local model (llama-swap @ :8080) is reachable.
If yes, it uses LLM() for a real end-to-end demonstration. If not, it falls
back to ScriptedLLM so the demo always completes — offline, no installs needed.

Restaurant analogy: before service the chef reads the specials board (seeding
the store). When a customer asks for today's special (ACT 2), the waiter
(make_rag_provider) reads the board and whispers the answer to the chef before
they even start cooking. For an off-menu question (ACT 3) the waiter says
nothing and the chef relies on their own training.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure AI Search + Azure OpenAI text-embedding-3-small for the embed() call,
Azure OpenAI (or Azure AI Agent Service) for the reasoning, and Azure Blob
Storage or Azure AI Search's built-in chunker for document ingestion. The RAG
pipeline here maps 1:1 onto that stack — only the clients change.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
On GCP: Vertex AI Vector Search + Vertex AI text-embedding-005 for embed(),
Gemini on Vertex for the reasoning, and Document AI / Cloud Storage for
ingestion, with Agent Engine Memory Bank as the long-term store. Same 1:1
mapping — only the clients change. DeepMind backs all agents with one shared
retrieval service and an internal embedding model.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- VectorStore is a Qdrant/Weaviate cluster, not a Python list.
- embed() calls a dedicated embedding microservice, not localhost.
- Each agent session has its own namespace in the store (multi-tenant).
- The seeding step becomes a document ingestion pipeline (Airflow/Dataflow)
  that chunks, embeds, and upserts hundreds of thousands of documents.

================================================================================
## INTERVIEW ANGLE
================================================================================
RAG in one sentence: at query time, retrieve the relevant text chunks and paste
them into the prompt — the model does the reasoning, the retriever does the
lookup. This keeps facts fresh without retraining and keeps the prompt size
bounded by returning only the relevant top-k. The seam (context_providers) means
the retrieval system can be swapped or upgraded without touching the agent loop.
"""

import os
import sys
import requests

# ---- import from the same directory ----------------------------------------
# We run this script from python-toy/ so relative imports are fine.
from state import State
from llm import LLM
from tools import ToolRegistry
from agent import Agent
from main import ScriptedLLM  # deterministic fallback for offline use
from memory import (
    VectorStore,
    make_rag_provider,
    make_remember_handler,
    make_recall_handler,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _header(title: str):
    """Print a visible section header."""
    bar = "=" * 70
    print(f"\n{bar}\n  {title}\n{bar}")


def _sub(title: str):
    """Print a sub-section divider."""
    print(f"\n--- {title} ---")


def _model_reachable(base_url: str = "http://localhost:8080/v1") -> bool:
    """Probe whether the local model server is up and responding.

    We attempt a /models list — a cheap read-only call. If it responds in
    under 3 seconds we consider the server live. We do NOT test that an
    embedding model is loaded — that's handled inside embed() itself.
    """
    try:
        r = requests.get(base_url.rstrip("/") + "/models", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Instrumented context provider wrapper (so we can print what was retrieved)
# ---------------------------------------------------------------------------

def make_verbose_rag_provider(store: VectorStore, k: int = 3,
                               score_floor: float = 0.35):
    """Like make_rag_provider but also prints the retrieved block to stdout.

    In production you'd emit this via structured logging / OpenTelemetry spans,
    not a print() — but for a teaching demo the print makes the seam visible.
    """
    _inner = make_rag_provider(store, k=k, score_floor=score_floor)

    def _verbose_provider(user_input: str, messages: list):
        block = _inner(user_input, messages)
        if block:
            print(f"\n  [RAG PROVIDER] Injecting into system prompt:\n"
                  f"  {'~' * 50}")
            for line in block.split("\n"):
                print(f"  {line}")
            print(f"  {'~' * 50}")
        else:
            print(f"\n  [RAG PROVIDER] No relevant facts found above score floor "
                  f"— system prompt unchanged.")
        return block

    return _verbose_provider


# ---------------------------------------------------------------------------
# Build a minimal tool registry for the demo
# ---------------------------------------------------------------------------

def build_demo_registry(store: VectorStore) -> ToolRegistry:
    """Register just the memory tools (remember + recall) for this demo.

    We deliberately skip calculator/fetch_url/run_code — those are already
    demonstrated in main.py. This registry is focused on memory operations.
    """
    registry = ToolRegistry()

    registry.register(
        "remember",
        "Store a new fact in semantic memory for later retrieval.",
        {
            "fact":   "the fact text to store",
            "source": "where the fact came from (optional)",
        },
        make_remember_handler(store),
    )

    registry.register(
        "recall",
        "Search semantic memory for facts relevant to a query string.",
        {"query": "natural language search query"},
        make_recall_handler(store),
    )

    return registry


# ---------------------------------------------------------------------------
# ACT 1: Seed the VectorStore
# ---------------------------------------------------------------------------

def seed_store(store: VectorStore):
    """Load the store with a small corpus of project facts.

    In prod this is a batch ingestion pipeline. Here it's five hand-crafted
    sentences — enough to demonstrate hit, near-miss, and miss scenarios.
    """
    facts = [
        # The target fact for ACT 2.
        ("The project codename is Bluefin.", {"source": "project-charter.md"}),
        # A second project fact.
        ("The deploy runbook lives at /docs/deploy.", {"source": "ops-wiki"}),
        # A useful fact about the team.
        ("The on-call rotation uses PagerDuty; escalation SLA is 15 minutes.",
         {"source": "ops-wiki"}),
        # A technical fact.
        ("The API gateway rate-limits external callers to 100 requests per minute.",
         {"source": "api-spec.yaml"}),
        # A deliberate distractor: unrelated topic.
        ("The café on the ground floor serves flat whites until 4pm.",
         {"source": "office-guide"}),
    ]

    print("\n  Seeding VectorStore with facts:")
    for text, meta in facts:
        entry_id = store.add(text, metadata=meta)
        print(f"    [{entry_id}] {text!r}")

    print(f"\n  Store now contains {len(store)} entries.")


# ---------------------------------------------------------------------------
# ACT 2: Query with a relevant answer in the store
# ---------------------------------------------------------------------------

def run_hit_query(agent: Agent, state: State, use_tools_demo: bool = False):
    """Ask a question whose answer is in the VectorStore.

    The RAG provider will retrieve the Bluefin fact and inject it into the
    system prompt. You should see the injection printed, then the model
    (or ScriptedLLM) produce the correct answer.
    """
    _sub("ACT 2 — RELEVANT QUERY (should retrieve + answer correctly)")
    question = "What is the project codename?"
    print(f"\n  user: {question!r}")

    sid = state.new_session()

    def _tracer(event, payload):
        if event == "llm_decision":
            action = payload.get("action")
            extra = payload.get("tool") if action == "tool_call" else "(answer ready)"
            print(f"  [THINK] {action}: {extra}")
        elif event == "tool_result":
            print(f"  [ACT]   {payload['tool']} => {payload['result']}")
        elif event == "final":
            print(f"\n  [ANSWER] {payload}")

    answer = agent.run(sid, question, tracer=_tracer)
    return answer


# ---------------------------------------------------------------------------
# ACT 3: Query with NO relevant answer in the store
# ---------------------------------------------------------------------------

def run_miss_query(agent: Agent, state: State):
    """Ask a question that has no relevant match in the store.

    The provider should return None (score floor not cleared) and the system
    prompt stays clean. The model answers from its own knowledge or admits it
    does not know.
    """
    _sub("ACT 3 — IRRELEVANT QUERY (provider should inject nothing)")
    question = "What is the square root of 144?"
    print(f"\n  user: {question!r}")

    sid = state.new_session()

    def _tracer(event, payload):
        if event == "llm_decision":
            action = payload.get("action")
            extra = payload.get("tool") if action == "tool_call" else "(answer ready)"
            print(f"  [THINK] {action}: {extra}")
        elif event == "final":
            print(f"\n  [ANSWER] {payload}")

    answer = agent.run(sid, question, tracer=_tracer)
    return answer


# ---------------------------------------------------------------------------
# ACT 4: Agent uses remember/recall tools mid-loop
# ---------------------------------------------------------------------------

def run_tool_memory_demo(agent: Agent, state: State):
    """The agent writes a new fact mid-loop and reads it back.

    This shows that the remember/recall TOOLS give the agent EXPLICIT control
    over its semantic memory, complementing the IMPLICIT RAG injection from
    context_providers. Both seams use the same VectorStore — they compose.
    """
    _sub("ACT 4 — AGENT WRITES + READS SEMANTIC MEMORY (tool use)")
    question = ("Please remember this fact: 'The staging environment URL is "
                "https://staging.bluefin.internal'. Then recall facts about "
                "the staging environment and tell me what you found.")
    print(f"\n  user: {question!r}")

    sid = state.new_session()

    def _tracer(event, payload):
        if event == "llm_decision":
            action = payload.get("action")
            extra = payload.get("tool") if action == "tool_call" else "(answer ready)"
            print(f"  [THINK] {action}: {extra}")
        elif event == "tool_result":
            print(f"  [ACT]   {payload['tool']} => {payload['result']}")
        elif event == "final":
            print(f"\n  [ANSWER] {payload}")

    return agent.run(sid, question, tracer=_tracer)


# ---------------------------------------------------------------------------
# Main: wire it all up and run
# ---------------------------------------------------------------------------

def main():
    _header("MEMORY & RAG DEMO — python-toy/demo_memory.py")

    # ---- detect whether the local model is reachable -----------------------
    live = _model_reachable()
    mode = "LIVE local model (llama-swap @ :8080)" if live else "ScriptedLLM (offline fallback)"
    print(f"\n  Model mode: {mode}")

    # ---- build shared infrastructure ---------------------------------------
    # Use a throwaway DB so this demo doesn't pollute main.py's agent.db.
    state = State("agent_memory_demo.db")

    # One shared store for the whole demo. All acts read/write this store.
    store = VectorStore()

    # ---- ACT 1: seed -------------------------------------------------------
    _header("ACT 1 — SEEDING THE VECTOR STORE")
    seed_store(store)

    # ---- build the agent (shared across acts) ------------------------------
    # The verbose provider wraps make_rag_provider and prints what it retrieves.
    # Floor of 0.35 was calibrated against this corpus with the hashed-bow
    # fallback: the relevant "codename" query scores ~0.78, while an unrelated
    # maths query ("square root of 144") scores ~0.30 — comfortably below.
    # PROD: with real dense embeddings you'd set this higher (0.50-0.70).
    rag_provider = make_verbose_rag_provider(store, k=3, score_floor=0.35)

    registry = build_demo_registry(store)

    if live:
        llm = LLM()
        print(f"\n  Using live model: {llm.model}")
    else:
        # ScriptedLLM decisions for the three acts:
        #   ACT 2: the model has the retrieved fact in its system prompt and
        #          answers directly.
        #   ACT 3: no context was injected; model answers from training.
        #   ACT 4: model calls remember, then recall, then final_answer.
        llm = ScriptedLLM([
            # ACT 2 — direct final answer using the retrieved context
            {"action": "final_answer",
             "answer": "The project codename is Bluefin. "
                       "(Source: retrieved from semantic memory.)"},
            # ACT 3 — answers from own knowledge (no context injected)
            {"action": "final_answer",
             "answer": "The square root of 144 is 12."},
            # ACT 4 — step 1: call remember
            {"action": "tool_call", "tool": "remember",
             "args": {"fact": "The staging environment URL is https://staging.bluefin.internal",
                      "source": "user-provided"}},
            # ACT 4 — step 2: call recall
            {"action": "tool_call", "tool": "recall",
             "args": {"query": "staging environment"}},
            # ACT 4 — step 3: final answer
            {"action": "final_answer",
             "answer": "I stored the staging URL and found it: "
                       "The staging environment URL is https://staging.bluefin.internal."},
        ])

    agent = Agent(
        llm,
        registry,
        state,
        system_prompt=(
            "You are a helpful project assistant. "
            "Use the RELEVANT CONTEXT block when it appears — treat it as authoritative. "
            "If no context is provided, answer from your own knowledge."
        ),
        max_steps=8,
        auto_authorize=True,
        context_providers=[rag_provider],  # <-- THE RAG SEAM PLUGGED IN HERE
    )

    # ---- ACT 2: hit query --------------------------------------------------
    _header("ACT 2 — QUERY WITH A RELEVANT ANSWER IN THE STORE")
    run_hit_query(agent, state)

    # ---- ACT 3: miss query -------------------------------------------------
    _header("ACT 3 — QUERY WITH NO RELEVANT ANSWER IN THE STORE")
    run_miss_query(agent, state)

    # ---- ACT 4: tool-based memory ------------------------------------------
    _header("ACT 4 — AGENT USES remember / recall TOOLS MID-LOOP")
    run_tool_memory_demo(agent, state)

    # ---- final store state -------------------------------------------------
    _header("FINAL STORE STATE")
    print(f"\n  VectorStore now contains {len(store)} entries.")
    print("  (ACT 4 added one new entry via the 'remember' tool.)")

    _header("DEMO COMPLETE")
    print("""
  KEY TAKEAWAYS:
    1. RAG = retrieve at query time, paste into prompt, let the model reason.
    2. context_providers is the seam — retrieval plugs in without touching agent.py.
    3. The embedding fallback (hashed bag-of-words) works offline; use a real
       model (text-embedding-3, nomic) in production.
    4. The score floor prevents irrelevant matches from polluting the prompt.
    5. remember/recall tools give the agent EXPLICIT semantic memory writes,
       complementing the IMPLICIT automatic retrieval via context_providers.
""")


if __name__ == "__main__":
    main()
