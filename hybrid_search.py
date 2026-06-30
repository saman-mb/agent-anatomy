"""
hybrid_search.py — Hybrid Retrieval + Reranking (the "two cooks tasting every dish").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
memory.py retrieves by MEANING alone: it embeds your query into a vector and
finds the closest stored vectors (dense retrieval). That is brilliant at
synonyms — "automobile" matches "car" — but blind to EXACT keywords. A product
code like "BX-4471", a surname, or a rare technical term lives in a corner of
embedding space the model never learned well, so a pure-vector search can sail
right past the one document that literally contains the string you typed.

This file fixes that by running TWO retrievers and merging them:

  SPARSE (BM25Index)  — classic keyword scoring. Okapi BM25 ranks a document by
                        how many query WORDS it contains, weighted so rare words
                        count more (a document mentioning "BX-4471" once is more
                        relevant than one mentioning "the" fifty times) and so
                        very long documents don't win just by being long. This is
                        the algorithm behind Elasticsearch / Lucene defaults.

  DENSE (VectorStore) — memory.py's existing cosine-similarity search. Captures
                        semantic meaning the keyword index can't see.

  HybridStore         — adds a text to BOTH indexes, searches BOTH, normalises
                        each score set to [0,1], and blends them with an `alpha`
                        knob. alpha=1.0 is pure semantics, alpha=0.0 is pure
                        keywords, alpha=0.5 is balanced. This is the modern
                        default for production RAG — you almost never ship dense
                        alone once you have keyword-heavy queries.

  Reranker            — an OPTIONAL precision pass. Retrieval is recall-oriented:
                        cast a wide net, grab the top ~10 candidates fast. The
                        reranker then asks an LLM "rank THESE 10 by relevance to
                        the query" and keeps only the best 3. Slower per item but
                        far more accurate, and you only run it on the shortlist.

Restaurant analogy: dense retrieval is the chef who recognises a dish by taste
("this is basically a carbonara even though they called it something else").
Sparse retrieval is the chef who reads the ticket literally ("table 4 said
NO PARMESAN — those exact words matter"). You want both on the line. The
reranker is the expediter at the pass who re-checks the three plates that made
the cut before they go out — expensive attention, spent only where it counts.

This module is a DROP-IN extension of memory.py: make_hybrid_rag_provider()
returns the same (user_input, messages) -> str | None context_provider that
make_rag_provider() does, so Agent(context_providers=[...]) doesn't change.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure AI Search has hybrid search BUILT IN: one query runs a vector search and a
BM25 keyword search in parallel, then fuses the result lists with Reciprocal Rank
Fusion (RRF) — a rank-based merge that needs no score normalisation. Azure also
exposes a "semantic ranker" (an L2 reranking model) you flip on with
queryType=semantic; it is the managed equivalent of the Reranker class here.
The alpha knob is replaced by RRF's k constant plus optional field weights.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
Vertex AI Vector Search (dense ANN) paired with a sparse signal — either Vertex's
hybrid token-based embeddings (sparse + dense in one index) or Cloud Search for
keyword retrieval — fused server-side. Reranking is Vertex AI Ranking API (a
managed cross-encoder) or a bge-reranker / Cohere Rerank model. DeepMind: a
shared retrieval service does fusion centrally and a single reranker tier serves
all agents, so the cross-encoder GPU cost is amortised, not paid per agent.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- BM25Index's in-memory term/doc tables become a Lucene/OpenSearch inverted
  index on disk, sharded across nodes. The _tokeniser becomes a real analysis
  chain (stemming, stop-words, language detection) — not a regex split.
- Score fusion moves from min-max normalisation to Reciprocal Rank Fusion (RRF).
  Min-max is fragile: one outlier score squashes everything else into a narrow
  band. RRF fuses by RANK not raw score, so the two retrievers' incomparable
  score scales (BM25 is unbounded, cosine is [-1,1]) stop being a problem.
- alpha is not a constant — it is tuned per query type on an eval set, or learned
  (a small model predicts the best fusion weight from the query).
- The Reranker is a dedicated cross-encoder served on its own GPU tier, batched,
  with the same timeout / circuit-breaker discipline as the main model. You never
  put a frontier model in the rerank hot path — too slow, too expensive.
- Retrieval is multi-tenant partitioned: agent A cannot retrieve agent B's corpus.

================================================================================
## INTERVIEW ANGLE
================================================================================
Lead with: "Dense retrieval has high recall on meaning, sparse has high precision
on keywords; hybrid gets both, and reranking buys precision on top." Then name
the standard prod pipeline as three stages: RETRIEVE wide (BM25 + vector, k=20-50)
-> FUSE (RRF in prod, min-max here) -> RERANK to the top 3 with a cross-encoder.

Key trade-offs to volunteer:
  - Min-max normalisation (used here) vs RRF (used in prod): RRF is rank-based so
    it sidesteps the fact that BM25 and cosine scores live on different scales.
    Min-max is simpler to teach but distorted by score outliers.
  - alpha is a tunable, not a magic number — teams tune it on a labelled eval set.
  - Bi-encoder (embed+cosine) is fast but coarse; cross-encoder (reranker) reads
    query and passage TOGETHER so it is accurate but O(candidates) model calls.
    That asymmetry is exactly why you retrieve with one and rerank with the other.
  - The reranker fails OPEN: if the LLM gives junk, you return the retrieval order
    unchanged. A broken precision pass should degrade quality, not break the agent.
"""

import math
import re

# We extend memory.py rather than reimplement it: the dense half of the hybrid
# store IS the existing VectorStore, and we reuse the same embed() so server-vs-
# fallback behaviour stays identical across both retrieval paths.
from memory import VectorStore, embed


# ---------------------------------------------------------------------------
# BM25Index — classic sparse keyword retrieval (Okapi BM25)
# ---------------------------------------------------------------------------

# Standard BM25 hyperparameters. These two constants are the textbook defaults
# and almost never need changing for general text:
#   k1 controls term-frequency saturation — how fast extra occurrences of a word
#       stop adding relevance. 1.2-2.0 is the usual range; 1.5 is the common pick.
#   b  controls length normalisation — how much a long document is penalised for
#       its length. 0.0 = no penalty, 1.0 = full penalty; 0.75 is standard.
BM25_K1 = 1.5
BM25_B = 0.75


class BM25Index:
    """In-memory Okapi BM25 sparse index: add documents, score by keyword match.

    BM25 ranks a document d for a query q by summing, over each query term t:

        IDF(t) * ( f(t,d) * (k1 + 1) ) / ( f(t,d) + k1 * (1 - b + b * |d|/avgdl) )

    where f(t,d) is how often t appears in d, |d| is d's length in tokens, avgdl
    is the average document length, and IDF(t) rewards RARE terms (a word in few
    documents is more discriminating than one in every document).

    PROD EQUIVALENT: a Lucene / OpenSearch / Elasticsearch inverted index. They
    use the same BM25 formula but with a real analysis chain (stemming, stop-word
    removal, language-aware tokenisation) and an on-disk, sharded posting list
    instead of these Python dicts. The maths is identical; the plumbing scales.
    """

    def __init__(self):
        # term -> {doc_id -> term frequency in that doc}. The posting list.
        self._term_freqs: dict = {}
        # doc_id -> total token count for that document (its length |d|).
        self._doc_lengths: dict = {}
        # doc_id -> number of distinct/total tokens, used for avgdl. We track the
        # running sum so avgdl is O(1) to compute, not O(n) per query.
        self._total_length = 0.0
        # Count of documents in the index, for IDF and avgdl.
        self._doc_count = 0

    def _tokenise(self, text: str) -> list:
        """Lowercase, split on any run of non-alphanumeric chars, drop empties.

        Deliberately the SAME shape as memory._tokenise but split on alphanumeric
        boundaries (so "BX-4471" -> ["bx", "4471"]) because keyword retrieval
        wants the digits, not just the letters. PROD swaps this for a real
        analyser with stemming and stop-words.
        """
        return [tok for tok in re.split(r"[^a-z0-9]+", text.lower()) if tok]

    def add(self, doc_id: int, text: str) -> None:
        """Tokenise `text` and fold it into the term/length tables under doc_id.

        Idempotency note: this does NOT dedupe — re-adding the same doc_id will
        double-count it. The HybridStore that owns this index assigns each text a
        fresh monotonic doc_id, so that never happens in normal use.
        """
        tokens = self._tokenise(text)
        if not tokens:
            # Still register the (empty) document so doc_count / avgdl stay honest.
            self._doc_lengths[doc_id] = 0
            self._doc_count += 1
            return

        # Build this document's term-frequency map.
        local_tf: dict = {}
        for tok in tokens:
            local_tf[tok] = local_tf.get(tok, 0) + 1

        # Fold it into the global posting list.
        for tok, freq in local_tf.items():
            postings = self._term_freqs.setdefault(tok, {})
            postings[doc_id] = freq

        self._doc_lengths[doc_id] = len(tokens)
        self._total_length += len(tokens)
        self._doc_count += 1

    def _avgdl(self) -> float:
        """Average document length in tokens. Returns 1.0 on an empty index to
        avoid a divide-by-zero in the scoring formula."""
        if self._doc_count == 0:
            return 1.0
        return self._total_length / self._doc_count

    def _idf(self, term: str) -> float:
        """Inverse document frequency for `term` (BM25's probabilistic variant).

            idf = ln( 1 + (N - n + 0.5) / (n + 0.5) )

        where N is the total document count and n is how many documents contain
        the term. The +0.5 smoothing and the leading 1+ keep the value positive
        even for terms that appear in most documents (the classic BM25 IDF can go
        negative; the 1+ form used here cannot, which is the Lucene convention).
        """
        n = len(self._term_freqs.get(term, {}))
        if n == 0:
            return 0.0
        return math.log(1.0 + (self._doc_count - n + 0.5) / (n + 0.5))

    def score(self, query: str, doc_id: int) -> float:
        """BM25 score of `query` against the single document `doc_id`.

        Returns 0.0 if doc_id is not in the index. Summed over query terms; a
        term the document doesn't contain contributes nothing.
        """
        if doc_id not in self._doc_lengths:
            return 0.0

        doc_len = self._doc_lengths[doc_id]
        avgdl = self._avgdl()
        score = 0.0
        for term in self._tokenise(query):
            postings = self._term_freqs.get(term)
            if not postings or doc_id not in postings:
                continue
            f = postings[doc_id]
            idf = self._idf(term)
            # The BM25 term weight: TF saturates (numerator caps out as f grows)
            # and is normalised by how long this doc is relative to average.
            numerator = f * (BM25_K1 + 1)
            denominator = f + BM25_K1 * (1 - BM25_B + BM25_B * doc_len / avgdl)
            score += idf * (numerator / denominator)
        return score

    def search(self, query: str, k: int = 5) -> list:
        """Return the top-k (doc_id, score) pairs, highest score first.

        Only CANDIDATE documents — those containing at least one query term — are
        scored. This is the inverted-index optimisation: we never touch documents
        that share no words with the query, so cost scales with the query's
        postings, not with the whole corpus.
        """
        query_terms = self._tokenise(query)

        # Gather the candidate doc_ids: the union of postings for each query term.
        candidates = set()
        for term in query_terms:
            postings = self._term_freqs.get(term)
            if postings:
                candidates.update(postings.keys())

        if not candidates:
            return []

        scored = [(doc_id, self.score(query, doc_id)) for doc_id in candidates]
        # Drop zero/negative scores (a term present in every doc can yield ~0 IDF).
        scored = [(d, s) for d, s in scored if s > 0.0]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]

    def __len__(self):
        return self._doc_count


# ---------------------------------------------------------------------------
# Score normalisation helper — squash an arbitrary score set into [0, 1]
# ---------------------------------------------------------------------------

def _min_max_normalise(scores: dict) -> dict:
    """Min-max normalise a {doc_id: score} map into [0, 1].

    BM25 scores are unbounded and cosine scores live in [-1, 1]; you cannot add
    them directly. Min-max rescales each set onto a common [0,1] ruler so the
    alpha blend is meaningful.

    Edge cases handled:
      - empty input            -> empty output
      - single item            -> 1.0 (it is both the min and the max; treat as
                                  fully relevant within its own set)
      - all-equal scores       -> 1.0 for every item (no spread to stretch)

    PROD NOTE: production fusion prefers Reciprocal Rank Fusion (RRF) over min-max
    precisely because min-max is distorted by outliers — one runaway BM25 score
    compresses every other result toward 0. RRF fuses by rank, sidestepping the
    incomparable-scale problem entirely. Min-max is used here for teachability.
    """
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    spread = hi - lo
    if spread == 0.0:
        # Every score identical (incl. the single-item case): all equally relevant.
        return {doc_id: 1.0 for doc_id in scores}
    return {doc_id: (s - lo) / spread for doc_id, s in scores.items()}


# ---------------------------------------------------------------------------
# HybridStore — BM25 (sparse) + VectorStore (dense), blended by alpha
# ---------------------------------------------------------------------------

class HybridStore:
    """Combine sparse BM25 and dense vector retrieval over one shared corpus.

    Each text gets a monotonic integer doc_id (its insertion index) and is added
    to BOTH the BM25Index and a VectorStore. At search time we run both, rescale
    each score set to [0,1], and blend:

        combined = alpha * dense_score + (1 - alpha) * bm25_score

    alpha is the dial: 1.0 = pure semantics, 0.0 = pure keywords, 0.5 = balanced.

    GRACEFUL DEGRADATION: if one retriever returns nothing (e.g. the query shares
    no keywords with any document, so BM25 is empty), we fall back to the other
    rather than zeroing out the whole result. A query should never return empty
    just because one of the two retrievers had nothing to say.

    PROD EQUIVALENT: Azure AI Search hybrid (RRF fusion), OpenSearch
    vector + BM25, or Vertex hybrid embeddings. The owning class would also hold a
    tenant id so the two indexes only ever see one customer's corpus.
    """

    def __init__(self, alpha: float = 0.5):
        # alpha: weight on the DENSE (semantic) score. Clamp to [0,1] so a caller
        # passing a stray value can't invert the blend or push scores out of range.
        self.alpha = max(0.0, min(1.0, alpha))
        # The corpus, indexed by doc_id (the list position). doc_id is the int
        # index into this list — the single shared id space for both retrievers.
        self._texts: list = []
        self._bm25 = BM25Index()
        self._vectors = VectorStore()

    def add(self, text: str, embedding: list = None) -> int:
        """Add `text` to both indexes and return its doc_id (the list index).

        If `embedding` is None we let VectorStore.add() embed the text itself
        (which calls memory.embed under the hood). The `embedding` parameter
        exists so a caller who already has a vector — e.g. from a batch embedding
        job — can avoid a redundant embed call; we accept it but, to keep the two
        stores in lockstep on a single id space, still route the dense write
        through VectorStore.add (it re-embeds). PROD: VectorStore.upsert(id,
        vector) would take the precomputed vector directly.
        """
        doc_id = len(self._texts)
        self._texts.append(text)

        # Sparse half: fold the tokens into the BM25 posting list.
        self._bm25.add(doc_id, text)

        # Dense half: VectorStore assigns its own internal id, but we rely on
        # insertion order matching our doc_id (both append in the same call).
        # The `embedding` arg is accepted for interface parity; VectorStore.add
        # embeds internally so the fallback/server logic stays in one place.
        self._vectors.add(text)

        return doc_id

    def search(self, query: str, query_embedding: list = None, k: int = 5) -> list:
        """Hybrid search: run both retrievers, normalise, blend, return top-k.

        Args:
            query:           the natural-language query string.
            query_embedding: optional precomputed query vector. If None, the dense
                             search embeds the query itself via VectorStore.search.
            k:               number of final results to return.

        Returns:
            A list of dicts sorted by combined score descending, each:
              {"doc_id": int, "text": str, "score": float,
               "bm25_score": float, "dense_score": float}
            where bm25_score / dense_score are the NORMALISED [0,1] component
            scores (0.0 if that retriever didn't surface the doc), and score is
            the blended value.

        Over-fetch: we pull k*2 from each retriever before blending. A document
        that ranks 8th in BM25 but 1st in dense should still win overall, so we
        need a wider candidate pool than k from each side before merging.
        """
        if not self._texts:
            return []

        fetch = max(k * 2, k)

        # --- sparse half ----------------------------------------------------
        bm25_hits = self._bm25.search(query, k=fetch)  # list[(doc_id, score)]
        bm25_raw = {doc_id: score for doc_id, score in bm25_hits}

        # --- dense half -----------------------------------------------------
        # VectorStore.search takes the query STRING and embeds it internally; it
        # returns dicts keyed by text, not doc_id, so we map text -> doc_id. Texts
        # are unique by construction here (each add appends a new slot), and on the
        # rare duplicate we take the first matching index — good enough for a toy.
        dense_results = self._vectors.search(query, k=fetch)
        dense_raw: dict = {}
        for r in dense_results:
            doc_id = self._doc_id_for_text(r["text"])
            if doc_id is not None:
                dense_raw[doc_id] = r["score"]

        # --- graceful degradation ------------------------------------------
        # If a retriever found nothing, fall back to the other one alone rather
        # than blending against an empty set (which would halve every score).
        if not bm25_raw and not dense_raw:
            return []
        if not bm25_raw:
            return self._format(dense_raw, {}, dense_raw, k, dense_only=True)
        if not dense_raw:
            return self._format(bm25_raw, bm25_raw, {}, k, bm25_only=True)

        # --- normalise each set to [0,1] then blend -------------------------
        bm25_norm = _min_max_normalise(bm25_raw)
        dense_norm = _min_max_normalise(dense_raw)

        # Union of doc_ids surfaced by either retriever. A doc only one retriever
        # found contributes 0 from the other side — that is the intended penalty.
        all_ids = set(bm25_norm) | set(dense_norm)
        combined = []
        for doc_id in all_ids:
            b = bm25_norm.get(doc_id, 0.0)
            d = dense_norm.get(doc_id, 0.0)
            score = self.alpha * d + (1 - self.alpha) * b
            combined.append({
                "doc_id": doc_id,
                "text": self._texts[doc_id],
                "score": score,
                "bm25_score": b,
                "dense_score": d,
            })

        combined.sort(key=lambda x: x["score"], reverse=True)
        return combined[:k]

    def _doc_id_for_text(self, text: str):
        """Map a stored text back to its doc_id. Returns None if not found.

        Linear scan — fine for a toy. PROD keys the dense store by doc_id directly
        so this lookup never exists (VectorStore would return ids, not just text).
        """
        for doc_id, stored in enumerate(self._texts):
            if stored == text:
                return doc_id
        return None

    def _format(self, primary_raw: dict, bm25_raw: dict, dense_raw: dict,
                k: int, dense_only: bool = False, bm25_only: bool = False) -> list:
        """Single-retriever fallback formatter (used when the other side is empty).

        Normalises the surviving retriever's scores to [0,1] and emits the same
        result shape as the blended path, with the missing component fixed at 0.0.
        """
        norm = _min_max_normalise(primary_raw)
        results = []
        for doc_id, score in norm.items():
            results.append({
                "doc_id": doc_id,
                "text": self._texts[doc_id],
                "score": score,
                "bm25_score": norm[doc_id] if bm25_only else 0.0,
                "dense_score": norm[doc_id] if dense_only else 0.0,
            })
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:k]

    def __len__(self):
        return len(self._texts)


# ---------------------------------------------------------------------------
# Reranker — LLM precision pass over a retrieval shortlist
# ---------------------------------------------------------------------------

# The ranking prompt sent to the reranker LLM. We ask for a strict JSON list of
# 0-based indices, most-relevant first, so the deterministic runtime can parse it.
_RERANK_SYSTEM = (
    "You are a relevance reranker. Given a query and a numbered list of passages, "
    "rank the passages from MOST to LEAST relevant to the query. "
    'Respond with ONLY valid JSON: {"ranking": [<index>, <index>, ...]} '
    "where each index is the 0-based number of a passage and the first element is "
    "the most relevant. Include every index exactly once. No prose, no code fences."
)


class Reranker:
    """LLM-based reranker: re-order retrieval candidates by judged relevance.

    Retrieval (BM25 / vector) is a bi-encoder world — query and document are
    embedded SEPARATELY then compared, which is fast but coarse. A reranker reads
    the query and each passage TOGETHER (cross-encoder behaviour), so it judges
    relevance far more accurately, at the cost of one model pass over the
    shortlist. You retrieve wide and cheap, then rerank narrow and accurate.

    FAILS OPEN: any parse failure or model hiccup returns the candidates in their
    original order, truncated to top_k. A broken precision pass must degrade
    quality, never break the agent — same fail-soft philosophy as memory.embed
    falling back to a local vector.

    PROD EQUIVALENT: a dedicated cross-encoder served on its own GPU tier —
    bge-reranker, Cohere Rerank, or Vertex AI Ranking API — batched and behind a
    timeout. You would never put a frontier model in this hot path.
    """

    def __init__(self, llm):
        # llm: any adapter exposing .decide(system, messages) -> decision dict.
        # Ideally a small fast model — reranking is a judgement task, not a
        # reasoning marathon, so cheap-and-quick beats slow-and-clever here.
        self.llm = llm

    def rerank(self, query: str, candidates: list, top_k: int = 3) -> list:
        """Re-order `candidates` by relevance to `query`; return the top_k.

        Returns a list of dicts:
          {"text": str, "original_rank": int, "rerank_score": float}
        where original_rank is the candidate's position in the input list and
        rerank_score descends 1.0, 0.9, 0.8, ... by final position (a simple,
        monotonic confidence proxy — NOT a calibrated probability).

        Never raises. On any failure the input order is preserved.
        """
        if not candidates:
            return []

        # Cheap path: nothing to rank if the shortlist already fits in top_k.
        if len(candidates) <= top_k:
            return self._passthrough(candidates, len(candidates))

        # Build the numbered passage block for the prompt.
        passage_lines = [f"[{i}] {text}" for i, text in enumerate(candidates)]
        user_msg = (
            f"Rank these {len(candidates)} passages by relevance to the query.\n\n"
            f"Query: {query}\n\n"
            f"Passages:\n" + "\n".join(passage_lines)
        )

        try:
            decision = self.llm.decide(_RERANK_SYSTEM,
                                       [{"role": "user", "content": user_msg}])
            ranking = self._parse_ranking(decision, len(candidates))
        except Exception:
            # Any adapter-level surprise -> fail open with the original order.
            ranking = None

        if not ranking:
            # Parse failure / empty ranking: keep retrieval order, take top_k.
            return self._passthrough(candidates, top_k)

        # Materialise the reranked list. ranking holds original indices in the
        # model's preferred order; map each back to its text and assign a score.
        reranked = []
        for final_pos, original_idx in enumerate(ranking[:top_k]):
            reranked.append({
                "text": candidates[original_idx],
                "original_rank": original_idx,
                "rerank_score": round(max(0.0, 1.0 - 0.1 * final_pos), 4),
            })
        return reranked

    def _parse_ranking(self, decision: dict, n: int):
        """Extract a clean list of in-range, de-duplicated indices from the model.

        The LLM adapter returns a decision dict; the model's JSON arrives in the
        "answer" field (final_answer) or, if the model emitted raw JSON, possibly
        the decision itself. We defensively handle both and validate every index.

        Returns a list[int] of valid indices, or None if nothing usable was found.
        """
        import json

        # The reranker prompt isn't the agent contract, so the model's JSON may
        # surface as the decision's "answer" string, or the adapter may have
        # parsed our {"ranking": [...]} straight into the decision dict.
        ranking = None
        if isinstance(decision, dict):
            if isinstance(decision.get("ranking"), list):
                ranking = decision["ranking"]
            else:
                answer = decision.get("answer", "")
                if isinstance(answer, str) and answer.strip():
                    text = answer.strip()
                    if text.startswith("```"):
                        text = text.strip("`").lstrip("json").strip()
                    try:
                        parsed = json.loads(text)
                        if isinstance(parsed, dict):
                            ranking = parsed.get("ranking")
                        elif isinstance(parsed, list):
                            ranking = parsed
                    except ValueError:
                        ranking = None

        if not isinstance(ranking, list):
            return None

        # Keep only valid, unseen, in-range integer indices.
        seen = set()
        cleaned = []
        for item in ranking:
            if isinstance(item, bool):  # bool is an int subclass — exclude it.
                continue
            if isinstance(item, int) and 0 <= item < n and item not in seen:
                cleaned.append(item)
                seen.add(item)

        return cleaned or None

    @staticmethod
    def _passthrough(candidates: list, count: int) -> list:
        """Return the first `count` candidates in input order with descending scores."""
        out = []
        for i in range(min(count, len(candidates))):
            out.append({
                "text": candidates[i],
                "original_rank": i,
                "rerank_score": round(max(0.0, 1.0 - 0.1 * i), 4),
            })
        return out


# ---------------------------------------------------------------------------
# make_hybrid_rag_provider — drop-in replacement for memory.make_rag_provider
# ---------------------------------------------------------------------------

def make_hybrid_rag_provider(store: HybridStore, reranker: Reranker = None,
                             k: int = 5):
    """Return a context_provider callable for Agent(context_providers=[...]).

    Same seam and signature as memory.make_rag_provider — a drop-in replacement:
        fn(user_input: str, messages: list) -> str | None

    On each turn it:
      1. Takes the LATEST user message as the retrieval query (preferring the most
         recent user turn in `messages` over the original `user_input` opener).
      2. Runs the HybridStore (BM25 + dense, blended by alpha).
      3. If a reranker was supplied, reranks the retrieved texts and keeps its
         order; otherwise keeps the hybrid order.
      4. Formats the survivors as a "RELEVANT CONTEXT:" block the model treats as
         ground-truth, or returns None if the store is empty / nothing surfaced
         (so we never add noise to the prompt).

    PROD NOTES (same as memory.make_rag_provider, plus):
      - At scale this is a call to a retrieval microservice that does fusion and
        reranking server-side, with a timeout and graceful fallback.
      - The reranker runs on the retrieval shortlist only (k candidates), never
        the whole corpus — that is what keeps the cross-encoder cost bounded.

    Args:
        store:    the HybridStore to search.
        reranker: optional Reranker; if given, applied as a precision pass.
        k:        how many candidates to retrieve (and, after rerank, to surface).

    Returns:
        A callable: (user_input, messages) -> str | None
    """
    def _provider(user_input: str, messages: list):
        if len(store) == 0:
            return None  # empty store — nothing to retrieve, add no noise.

        # Prefer the most recent user message as the query (mirrors memory.py).
        query = user_input
        for msg in reversed(messages or []):
            if msg.get("role") == "user":
                query = msg["content"]
                break

        results = store.search(query, k=k)
        if not results:
            return None

        texts = [r["text"] for r in results]

        # Optional precision pass. The reranker fails open, so even a dead model
        # leaves us with the hybrid order — we never lose the context entirely.
        if reranker is not None:
            reranked = reranker.rerank(query, texts, top_k=k)
            texts = [r["text"] for r in reranked]

        if not texts:
            return None

        lines = ["RELEVANT CONTEXT (retrieved from hybrid semantic + keyword memory):"]
        for text in texts:
            lines.append(f"  - {text}")
        return "\n".join(lines)

    return _provider
