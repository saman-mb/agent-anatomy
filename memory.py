"""
memory.py — The Semantic Memory Layer (the "recipe book in the chef's head").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
Agents have four kinds of memory — think of them as four places a person stores
knowledge:

  SHORT-TERM  — the current conversation (the messages list in agent.py).
                Exists only while the turn is running. Like RAM.

  EPISODIC    — the diary. What happened in past turns: inputs, tool calls,
                outputs. Already implemented in state.py. Survives across
                sessions but is a flat log, not searchable by MEANING.

  SEMANTIC    — THIS FILE. Long-term facts: "The capital of France is Paris."
                "Our deploy runbook is at /docs/deploy." Stored as vectors so
                you can search by MEANING (not just exact text). The agent
                retrieves the relevant facts and the model reasons over them —
                that is Retrieval-Augmented Generation (RAG).

  PROCEDURAL  — HOW to do things: skills, workflows, sub-agent blueprints.
                A separate concern (skills.py, future file).

This file implements the SEMANTIC layer. Three exports:

  embed(text)              -> list[float]
    Convert text to a vector. Tries the local OpenAI-compatible embeddings
    endpoint first; falls back to a deterministic bag-of-words hashed vector
    so the demo always works offline.

  VectorStore              -> class
    In-memory list of {id, text, vector, metadata} rows. Methods: add, search.
    search uses cosine similarity and returns the k closest matches.

  make_rag_provider(store) -> callable
    Returns a context_provider function that plugs straight into
    Agent(context_providers=[...]). Each turn it searches the store with the
    latest user query and appends a "RELEVANT CONTEXT:" block to the system
    prompt. If no match clears the relevance floor, it returns None — no noise.

Bonus: remember() and recall() are bare handler functions you can register
as tools so the agent can WRITE to / READ FROM the semantic store mid-loop.

Restaurant analogy: the recipe book the chef memorised over years (semantic).
The chef's diary of what they cooked last week (episodic). Tonight's active
order tickets on the rail (short-term). The training manual for plating
techniques (procedural). All four live in different storage tiers because they
have different update frequencies, retention windows, and search semantics.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure AI Search (formerly Cognitive Search) with vector field support, or Azure
Cosmos DB for MongoDB with vector indexes. You'd use text-embedding-3-small (via
Azure OpenAI) to produce the vectors, store them in a search index, and query
with a hybrid search (vector + BM25 keyword) for best coverage. The equivalent
of make_rag_provider is an Azure AI Search "retriever" plugged into Semantic
Kernel or Azure AI Agent Service. The score floor becomes a minimum
@search.score threshold in the query.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
Vertex AI Vector Search (managed ANN index, HNSW-backed) replaces the in-memory
VectorStore; embeddings are produced by the Vertex AI text-embedding-005 model
or gemini-embedding via the Vertex AI API. Agent Engine's Memory Bank provides
the long-term, cross-session memory layer that make_rag_provider approximates.
DeepMind: a shared retrieval service backs all agents; embeddings are generated
by an internal model and cached centrally — not per-agent.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- embed() points at an internal embedding service (Gecko, GTE, or a fine-tuned
  domain model), not localhost. One service, 1000s of agent pods. Needs the same
  gateway/timeout/circuit-breaker pattern as llm.py.
- VectorStore becomes pgvector (Postgres extension) or a dedicated vector DB
  (Pinecone, Qdrant, Weaviate). The LINEAR SCAN in search() is O(n * dim) and
  acceptable for n<10,000; at millions of vectors you need an ANN (Approximate
  Nearest Neighbour) index — HNSW (Hierarchical Navigable Small World) is the
  current standard. HNSW turns O(n) scan into O(log n) with a quality trade-off
  you tune (ef_construction, M params).
- Hybrid search (dense vector + sparse BM25 keyword) consistently beats either
  alone; at scale you invest in a retrieval stack, not a cosine loop.
- The store must be multi-tenant partitioned so agents can't cross-read facts
  from other customers' corpora.
- Embeddings are expensive to recompute: cache them. If the same document is
  added twice (dedup by SHA-256 hash) return the stored vector — do not re-call
  the embedding service.

================================================================================
## INTERVIEW ANGLE
================================================================================
Name the taxonomy cleanly: short-term (context window), episodic (state log),
semantic (vector store + retrieval), procedural (skills/workflows). Then explain
RAG in one sentence: rather than fine-tuning the model on your private data, you
retrieve the relevant chunks at query time and paste them into the prompt — the
model does the reasoning, the retriever does the lookup. The seam is
context_providers: the retriever plugs in WITHOUT touching the loop. If pushed on
trade-offs: RAG keeps facts updatable in real time (no retraining); fine-tuning
bakes facts into weights (faster inference, but stale on update). Prod uses both.
"""

import hashlib
import math
import os

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# The base URL for the OpenAI-compatible local LLM/embedding server.
# Matches the default used in llm.py so one env var covers both.
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:8080/v1")

# Embedding model to request from the local server.
# Common choices for llama-swap: "nomic-embed-text", "all-minilm", "mxbai-embed-large".
# If none of these are loaded, the endpoint will 404/500 and we fall back gracefully.
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

# Short timeout for the embedding probe so a missing model fails fast.
# We do NOT want a 120-second hang just to discover the endpoint is absent.
EMBED_TIMEOUT = float(os.environ.get("EMBED_TIMEOUT", "3"))

# Fixed dimension of the LOCAL FALLBACK vector.
# 256 is large enough to separate short English facts but small enough for a
# demo scan to be instant. PROD: real embedding models use 768, 1024, or 1536.
FALLBACK_DIM = 256

# Minimum cosine similarity to include a result in make_rag_provider's output.
# 0 = include everything (noisy); 1 = exact duplicate only (too strict).
# 0.15 works well with the hashed bag-of-words fallback; real embeddings
# typically floor at 0.5-0.7.
DEFAULT_SCORE_FLOOR = 0.15


# ---------------------------------------------------------------------------
# Embedding: try local server first, fall back to deterministic local vector
# ---------------------------------------------------------------------------

def embed(text: str) -> list:
    """Convert text to a fixed-length float vector (L2-normalised).

    Strategy:
      1. POST to {LLM_BASE_URL}/embeddings with a short timeout.
         If the local server has an embedding model loaded, this returns a
         real dense vector that captures semantic meaning.
      2. If that call fails for any reason (connection refused, 404, 500,
         timeout, missing model), FALL BACK to _local_embed(text).
         The fallback is a DETERMINISTIC TOY — it hashes character n-grams
         into buckets and L2-normalises the resulting count vector. It has
         no semantic understanding (it can't know "Paris" ~ "capital of France"),
         but it IS consistent (same text always gives the same vector) and it
         captures some surface-form overlap (shared words boost similarity).
         That is enough for the demo to work offline and for teaching purposes.

    PROD NOTE: never ship the fallback. Use text-embedding-3-small (Azure
    OpenAI), nomic-embed-text (self-hosted), or a domain-tuned model and
    accept only real dense vectors. The fallback vector is a toy stand-in.

    Args:
        text: The string to embed. Should be a single sentence/paragraph.

    Returns:
        A list of FALLBACK_DIM floats, L2-normalised (unit vector).
        The dimension is the same whether the server path or fallback is used,
        so VectorStore comparisons always work.
    """
    # ---- attempt 1: real embedding from local OpenAI-compatible server ------
    url = LLM_BASE_URL.rstrip("/") + "/embeddings"
    try:
        response = requests.post(
            url,
            json={"model": EMBED_MODEL, "input": text},
            timeout=EMBED_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
        raw_vector = data["data"][0]["embedding"]
        # Project to FALLBACK_DIM so stores built with server vectors and
        # stores built with fallback vectors stay compatible inside one demo.
        # PROD: do NOT do this — keep the native dimension (768/1024/1536).
        projected = _project(raw_vector, FALLBACK_DIM)
        return _l2_normalise(projected)
    except Exception:
        # Silently fall through to the local fallback.
        # PROD: log this as a metric increment ("embedding_server_miss") so
        # the retrieval team knows the local model is absent.
        pass

    # ---- attempt 2: deterministic local fallback (no server required) -------
    return _local_embed(text)


def _local_embed(text: str) -> list:
    """Dependency-free deterministic bag-of-words + character n-gram vector.

    HOW IT WORKS:
      - Tokenise: split on whitespace, lowercase, strip punctuation.
      - Optionally also extract character 3-grams from each token for a little
        extra surface-form matching (helps: "deploy"/"deploying"/"deployment"
        share trigrams, boosting similarity).
      - For each token/ngram, hash it to a bucket in [0, FALLBACK_DIM) using
        Python's built-in hash seeded by SHA-256 so results are stable across
        Python versions (Python's built-in hash() is process-seeded).
      - Increment that bucket's count.
      - L2-normalise the resulting count vector.

    LIMITATIONS (intentional for a toy):
      - Synonyms get no boost ("fast" ≠ "quick" in this space).
      - Word order is ignored ("Paris is in France" ≈ "France is in Paris").
      - Rare words get the same weight as common ones (no IDF weighting).
    PROD: use a real dense embedding model. This fallback exists so the demo
    runs offline, not so you can ship it.

    Args:
        text: Input string.

    Returns:
        list[float] of length FALLBACK_DIM, L2-normalised.
    """
    tokens = _tokenise(text)
    # Build n-grams: character trigrams of each token for extra coverage.
    features = list(tokens)
    for tok in tokens:
        if len(tok) >= 3:
            features.extend(tok[i:i+3] for i in range(len(tok) - 2))

    # Accumulate counts into fixed-size buckets.
    # We use SHA-256 of the feature string so bucket assignment is stable
    # across Python interpreters and versions (unlike built-in hash()).
    counts = [0.0] * FALLBACK_DIM
    for feat in features:
        bucket = _stable_hash(feat) % FALLBACK_DIM
        counts[bucket] += 1.0

    return _l2_normalise(counts)


def _tokenise(text: str) -> list:
    """Lowercase, strip punctuation, split on whitespace."""
    cleaned = []
    for char in text.lower():
        if char.isalpha() or char.isspace():
            cleaned.append(char)
        else:
            cleaned.append(" ")  # replace punctuation with space
    return [tok for tok in "".join(cleaned).split() if tok]


def _stable_hash(s: str) -> int:
    """SHA-256 of a string -> an integer. Stable across Python sessions."""
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16)


def _l2_normalise(vec: list) -> list:
    """Scale a vector to unit length. Returns the zero vector unchanged."""
    mag = math.sqrt(sum(x * x for x in vec))
    if mag == 0.0:
        return vec
    return [x / mag for x in vec]


def _project(vec: list, target_dim: int) -> list:
    """Project an arbitrary-length vector to target_dim by folding/truncating.

    This is only used when we get a real embedding of dimension != FALLBACK_DIM.
    We fold it so information is spread rather than just truncated.
    PROD: never project real embeddings — keep them at native dimension.
    """
    if len(vec) == target_dim:
        return vec
    result = [0.0] * target_dim
    for i, v in enumerate(vec):
        result[i % target_dim] += v
    return result


# ---------------------------------------------------------------------------
# Cosine similarity (no numpy needed)
# ---------------------------------------------------------------------------

def _cosine(a: list, b: list) -> float:
    """Cosine similarity between two equal-length float lists.

    Returns a float in [-1, 1]. For L2-normalised vectors this is simply the
    dot product (the denominator is 1.0 * 1.0 = 1.0), but we compute it fully
    so the function is correct even if a caller skips normalisation.

    PROD: numpy np.dot(a, b) or a vector DB's built-in similarity function.
    """
    if len(a) != len(b):
        raise ValueError(f"vector dimension mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return dot / (mag_a * mag_b)


# ---------------------------------------------------------------------------
# VectorStore: in-memory document store with cosine search
# ---------------------------------------------------------------------------

class VectorStore:
    """In-memory semantic store: add text, search by meaning.

    Each entry is a dict:
        {
          "id":       str   — unique identifier (auto-generated),
          "text":     str   — the original text chunk,
          "vector":   list[float] — embedded representation,
          "metadata": dict  — arbitrary caller-supplied data (source, date, …),
        }

    PROD EQUIVALENT: pgvector (Postgres extension with an HNSW index),
    Pinecone, Qdrant, or Weaviate. All expose the same conceptual API:
    upsert(id, vector, metadata) + query(vector, top_k). The crucial difference
    from this class is that they use ANN (Approximate Nearest Neighbour) indexes
    so search is O(log n) not O(n * dim). The trade-off: ANN can miss the true
    nearest neighbour with a small probability tuned by index parameters.

    PROD ALSO: the store is persistent (not reset on process restart), shared
    across pods, and supports filtered search (e.g. "only search docs tagged
    project=Bluefin").
    """

    def __init__(self):
        # PROD: not a list. A client to a vector DB service. This list is an
        # educational stand-in; it breaks at ~10,000 entries due to O(n) scan.
        self._entries = []
        self._counter = 0  # simple monotonic id generator

    def add(self, text: str, metadata: dict = None) -> str:
        """Embed text and store it. Returns the assigned id.

        Args:
            text:     The text chunk to store (a sentence, paragraph, or fact).
            metadata: Optional dict of caller metadata: source file, date,
                      author, relevance scope, etc. Stored verbatim alongside.

        Returns:
            The auto-assigned string id of the new entry.
        """
        self._counter += 1
        entry_id = f"entry_{self._counter}"
        vector = embed(text)  # embed() handles server vs. fallback automatically
        self._entries.append({
            "id":       entry_id,
            "text":     text,
            "vector":   vector,
            "metadata": metadata or {},
        })
        return entry_id

    def search(self, query: str, k: int = 3) -> list:
        """Return the k most similar entries to query, sorted by score desc.

        This is an EXACT linear scan — we compare the query vector against
        every stored vector. Correct and simple; too slow at scale.

        PROD: replace with an ANN query to a vector DB:
          results = pinecone_index.query(vector=embed(query), top_k=k)
          # or: qdrant_client.search(collection, embed(query), limit=k)
          # or: pgvector: SELECT … ORDER BY vector <=> $1 LIMIT k

        Args:
            query: Natural language query string.
            k:     Number of top results to return.

        Returns:
            List of dicts, each with keys:
              "text"     — original stored text
              "score"    — cosine similarity (float, higher = more similar)
              "metadata" — stored metadata dict
            Sorted descending by score. May be shorter than k if the store
            has fewer entries.
        """
        if not self._entries:
            return []

        query_vec = embed(query)

        # Score every entry — O(n * dim). Fine for a demo/toy; not for prod.
        scored = []
        for entry in self._entries:
            score = _cosine(query_vec, entry["vector"])
            scored.append({
                "text":     entry["text"],
                "score":    score,
                "metadata": entry["metadata"],
            })

        # Sort descending, return top k.
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def __len__(self):
        return len(self._entries)


# ---------------------------------------------------------------------------
# make_rag_provider: bridge from VectorStore to Agent's context_providers seam
# ---------------------------------------------------------------------------

def make_rag_provider(store: VectorStore, k: int = 3,
                      score_floor: float = DEFAULT_SCORE_FLOOR):
    """Return a context_provider callable for Agent(context_providers=[...]).

    The returned function has the signature required by the seam:
        fn(user_input: str, messages: list) -> str | None

    On each call it:
      1. Takes the latest user message as the retrieval query.
         (If messages contains prior turns, it prefers the last user message
         over user_input, which may be the original turn opener.)
      2. Searches the VectorStore for the k most relevant facts.
      3. Filters out results below score_floor (likely-irrelevant matches).
      4. Formats them as a "RELEVANT CONTEXT:" block appended to the system
         prompt — the model sees them as ground-truth facts, not user text.
      5. Returns None if nothing clears the floor — no noise in the prompt.

    PROD NOTES:
      - At scale, this function is a call to a retrieval microservice
        (not an in-process method call), with a timeout and graceful fallback.
      - You'd also add a reranker step: retrieve top-20, then use a cross-
        encoder (BAAI/bge-reranker, Cohere Rerank) to pick the best 3. The
        bi-encoder (embed + cosine) is fast but noisy; the cross-encoder is
        accurate but slower. Two-stage retrieval is the standard prod pattern.
      - The score_floor needs calibration per embedding model. Real dense
        embeddings score 0.5-0.9 for genuinely relevant content; the fallback
        hashed-bow vectors score much lower, so the default floor is set low.

    Args:
        store:       The VectorStore to search.
        k:           How many candidates to retrieve per query.
        score_floor: Minimum cosine score to include a result.

    Returns:
        A callable: (user_input, messages) -> str | None
    """
    def _provider(user_input: str, messages: list):
        # Extract the most recent user message as the retrieval query.
        # The agent may have had several exchanges; we want the LATEST question.
        query = user_input  # default: the turn opener
        for msg in reversed(messages or []):
            if msg.get("role") == "user":
                query = msg["content"]
                break

        results = store.search(query, k=k)

        # Keep only results that clear the relevance floor.
        relevant = [r for r in results if r["score"] >= score_floor]
        if not relevant:
            return None  # nothing relevant — do NOT add noise to the prompt

        # Format as a clean block the model will treat as ground-truth context.
        lines = ["RELEVANT CONTEXT (retrieved from semantic memory):"]
        for r in relevant:
            score_pct = f"{r['score']:.2f}"
            lines.append(f"  - [{score_pct}] {r['text']}")

        return "\n".join(lines)

    return _provider


# ---------------------------------------------------------------------------
# Optional tool handlers: let the agent write to / read from the store
# ---------------------------------------------------------------------------
# These are plain functions; the caller registers them with ToolRegistry.
# They close over a specific VectorStore instance (see demo_memory.py).
#
# Usage pattern (in the demo or any composition root):
#
#   store = VectorStore()
#   registry.register(
#       "remember",
#       "Store a fact in semantic memory for later retrieval.",
#       {"fact": "the fact to remember", "source": "(optional) where it came from"},
#       make_remember_handler(store),
#   )
#   registry.register(
#       "recall",
#       "Search semantic memory for facts relevant to a query.",
#       {"query": "what to search for"},
#       make_recall_handler(store),
#   )

def make_remember_handler(store: VectorStore):
    """Return a tool handler that adds a fact to the given VectorStore.

    The handler has the signature required by ToolRegistry: **kwargs from args.
    """
    def _remember(fact: str, source: str = "agent"):
        """Embed and store a fact. Returns the assigned id."""
        entry_id = store.add(fact, metadata={"source": source})
        return {"stored": True, "id": entry_id, "fact": fact}
    return _remember


def make_recall_handler(store: VectorStore):
    """Return a tool handler that searches the VectorStore.

    Returns the top-k results as a list of {text, score} dicts so the model
    can reason over retrieved facts without them being silently injected.
    """
    def _recall(query: str, k: int = 3):
        """Search semantic memory and return matching facts."""
        results = store.search(query, k=k)
        return [{"text": r["text"], "score": round(r["score"], 4)}
                for r in results]
    return _recall
