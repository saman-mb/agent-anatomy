#!/usr/bin/env python3
"""
demo_reasoning.py — Advanced reasoning demos

Covers: tree_search, agent_graph, hybrid_search

Each demo is self-contained, runs offline (ScriptedLLM — no real model, no Docker),
and prints clearly-labelled output so a reader can follow what each step proves.

Restaurant analogy: these three are the "kitchen technique" demos — trying three
variations of a dish and advancing the best (tree search), posting the explicit
flow chart on the wall instead of improvising (agent graph), and putting two cooks
on every ticket — one tasting for meaning, one reading the words (hybrid search).

Run:
  python3 demo_reasoning.py
"""

import os
import sys
import json
import tempfile

# Make sibling modules importable when run directly (educational mono-dir).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.main import ScriptedLLM


# ---------------------------------------------------------------------------
# Shared banner helper — same house style as demo_safety.py.
# ---------------------------------------------------------------------------
def _banner(title):
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def _section(title):
    print()
    print(f"--- {title} ---")


# ---------------------------------------------------------------------------
# DEMO 1 — Tree search (beam search + best-first)
# ---------------------------------------------------------------------------
def demo_tree_search():
    _banner("DEMO 1: TREE SEARCH — BEAM SEARCH + BEST-FIRST")

    from orchestration.tree_search import beam_search, best_first_search, make_llm_thought_scorer

    task = "What is the answer to life, the universe, and everything?"
    system = "You are a careful reasoner."

    # How the ScriptedLLM drives the search:
    #   _expand() makes ONE decide() call per beam node and reads the candidate
    #   list out of the decision's "answer" field (a JSON list of strings).
    #   beam_search returns the moment a kept candidate contains "FINAL ANSWER:".
    #
    # depth 1: expand the root (1 call)   -> three intermediate steps
    # depth 2: expand each kept node      -> a list that INCLUDES a terminal step
    # The terminal candidate carries the "FINAL ANSWER:" marker, so the search
    # stops there and returns the text after the marker.
    STEPS = ('["Step A: analyse the problem", "Step B: consider edge cases", '
             '"Step C: simplify"]')
    TERMINAL = '["Step D: combine the partials", "FINAL ANSWER: The answer is 42"]'

    # beam_width=2, max_depth=2: depth-1 expands the root (1 call), depth-2 expands
    # the 2 kept nodes (2 calls). Give the first call the STEPS list and the rest
    # the TERMINAL list so a terminal candidate appears at depth 2. Extra scripted
    # decisions are harmless (ScriptedLLM returns "Done." once exhausted).
    _section("beam_search — keep the top-k partial thoughts at each depth")
    beam_llm = ScriptedLLM([
        {"action": "final_answer", "answer": STEPS},      # depth 1: expand root
        {"action": "final_answer", "answer": TERMINAL},   # depth 2: node 1
        {"action": "final_answer", "answer": TERMINAL},   # depth 2: node 2
    ])
    answer = beam_search(beam_llm, task, system, beam_width=2, max_depth=2)
    print(f"\n  beam_search final answer -> {answer!r}")
    assert "42" in answer, "the terminal branch should win and yield 42"
    print("  [ASSERT PASS] beam search found the terminal branch and returned it.")

    # The scorer is the reward signal. make_llm_thought_scorer wraps a verifier LLM
    # as a Process Reward Model — score ONE reasoning step, not a whole answer.
    _section("make_llm_thought_scorer — a Process Reward Model (per-step scoring)")
    # The verifier returns a neutral 0.5 for every step here (a deliberately flat
    # signal so the demo is deterministic). In prod this is a trained reward model.
    verifier_llm = ScriptedLLM([
        {"action": "final_answer", "answer": '{"score": 0.5}'},
    ] * 12)
    scorer = make_llm_thought_scorer(verifier_llm, task)
    sample_score = scorer("Step A: analyse the problem")
    print(f"  scorer('Step A: analyse the problem') -> {sample_score}")
    assert sample_score == 0.5, "the scripted verifier returns a neutral 0.5"
    print("  [ASSERT PASS] the PRM scores a single step (neutral 0.5 here).")

    # best_first_search: the alternative strategy — one priority queue, always
    # expand the single globally-best node. Same expansion contract as beam_search.
    _section("best_first_search — expand the globally-best node (priority queue)")
    bf_llm = ScriptedLLM([
        {"action": "final_answer", "answer": STEPS},      # expand root
        {"action": "final_answer", "answer": TERMINAL},   # expand best child
        {"action": "final_answer", "answer": TERMINAL},
        {"action": "final_answer", "answer": TERMINAL},
    ])
    bf_answer = best_first_search(bf_llm, task, system, max_nodes=5)
    print(f"\n  best_first_search final answer -> {bf_answer!r}")
    assert "42" in bf_answer, "best-first should also reach the terminal branch"
    print("  [ASSERT PASS] best-first reached the same terminal answer.")

    print("\n  KEY POINT: best-of-N scores COMPLETE answers (you pay for every wrong")
    print("  branch in full); beam search scores PARTIAL steps and prunes early — it's")
    print("  MCTS without the backprop. The search is only as good as the SCORER.")


# ---------------------------------------------------------------------------
# DEMO 2 — Agent graph (explicit state machine)
# ---------------------------------------------------------------------------
def demo_agent_graph():
    _banner("DEMO 2: AGENT GRAPH (EXPLICIT STATE MACHINE)")

    from orchestration.agent_graph import AgentGraph, GraphState
    from core.state import State
    from core.tools import ToolRegistry

    # A tiny add tool so the EXECUTING node has a real tool to call.
    def _add(a, b):
        return a + b

    tools = ToolRegistry()
    tools.register("add", "Add two numbers.",
                   {"a": "first addend", "b": "second addend"}, _add)

    # The default graph walks IDLE -> PLANNING -> EXECUTING -> REFLECTING -> DONE.
    # Each named state makes ONE decide() call. We script, in order:
    #   PLANNING   -> a short plan
    #   EXECUTING  -> a tool_call(add)
    #   EXECUTING  -> a final_answer (after observing the tool result)
    #   REFLECTING -> adequate=true (so we go straight to DONE, no loop-back)
    llm = ScriptedLLM([
        {"action": "final_answer",
         "answer": "1. Call add(2,3)\n2. Report the sum"},                 # PLANNING
        {"action": "tool_call", "tool": "add", "args": {"a": 2, "b": 3}},  # EXECUTING
        {"action": "final_answer", "answer": "2 + 3 = 5."},                # EXECUTING
        {"action": "final_answer",
         "answer": '{"adequate": true, "reason": "correct and complete"}'},  # REFLECTING
    ])

    # Throwaway temp DB so we never clobber agent.db.
    db_path = tempfile.mktemp(suffix=".db")
    try:
        state = State(db_path)
        graph = AgentGraph.default(llm, tools, state)
        sid = state.new_session()

        _section("Run the graph — each state transition prints as it happens")
        # run() prints "[graph] state=... step=..." for every transition, so the
        # execution path is visible and auditable (that's the whole point).
        answer = graph.run(sid, "What is 2 + 3?")
        print(f"\n  graph output -> {answer!r}")
        assert "5" in answer, "the graph should compute 2 + 3 = 5"
        print("  [ASSERT PASS] graph produced the correct answer.")

        _section("Read back the persisted turn (control flow ran through state.py)")
        snap = state.get_session(sid)
        for t in snap["turns"]:
            calls = t.get("tool_calls") or []
            print(f"  turn {t['turn_number']}: {len(calls)} tool call(s) "
                  f"-> output={t['output']!r}")

        print("\n  KEY POINT: same RESULT as agent.py's while-loop, but the execution")
        print("  PATH is explicit and auditable — you saw it pass through IDLE,")
        print("  PLANNING, EXECUTING, REFLECTING, DONE. A graph gives you control-flow")
        print("  checkpoints (resume at the exact NODE), not just data checkpoints.")
    finally:
        if os.path.exists(db_path):
            os.unlink(db_path)


# ---------------------------------------------------------------------------
# DEMO 3 — Hybrid search (BM25 + dense + rerank)
# ---------------------------------------------------------------------------
def demo_hybrid_search():
    _banner("DEMO 3: HYBRID SEARCH (BM25 + DENSE + RERANK)")

    from memory.hybrid_search import HybridStore, BM25Index, Reranker, make_hybrid_rag_provider
    from memory.memory import VectorStore

    # Five documents: a mix of technical and non-technical text. One carries a
    # rare exact keyword ("BX-4471") that pure semantic search tends to miss.
    docs = [
        "The cat sat lazily on the warm windowsill in the afternoon sun.",
        "Distributed systems trade consistency for availability under partition.",
        "Our new espresso machine pulls a rich, balanced shot every morning.",
        "The replacement part has serial number BX-4471 and ships next week.",
        "Database indexing speeds up queries by avoiding full table scans.",
    ]

    store = HybridStore(alpha=0.5)
    for d in docs:
        store.add(d)
    print(f"  indexed {len(store)} documents into the hybrid store.")

    # --- Query 1: SEMANTIC — find by meaning, not exact words. ---
    _section("Query 1 (semantic): 'how do databases make lookups faster?'")
    semantic_query = "how do databases make lookups faster?"
    results = store.search(semantic_query, k=3)
    for r in results:
        print(f"    score={r['score']:.3f}  bm25={r['bm25_score']:.2f} "
              f"dense={r['dense_score']:.2f}  {r['text'][:55]!r}")

    # --- Query 2: KEYWORD — a rare exact term embeddings won't place well. ---
    _section("Query 2 (keyword): 'BX-4471' — pure BM25 vs pure dense vs hybrid")
    keyword_query = "BX-4471"

    # Pure BM25 (sparse): the inverted index finds the exact token immediately.
    bm25 = BM25Index()
    for i, d in enumerate(docs):
        bm25.add(i, d)
    bm25_hits = bm25.search(keyword_query, k=3)
    print("  pure BM25 (sparse, keyword):")
    for doc_id, score in bm25_hits:
        print(f"    bm25={score:.3f}  {docs[doc_id][:55]!r}")
    assert bm25_hits and "BX-4471" in docs[bm25_hits[0][0]], \
        "BM25 should rank the exact-keyword document first"
    print("  [ASSERT PASS] BM25 puts the BX-4471 document first (exact match).")

    # Pure dense (semantic): alpha=1.0 ignores the keyword index entirely.
    dense_store = HybridStore(alpha=1.0)
    for d in docs:
        dense_store.add(d)
    dense_hits = dense_store.search(keyword_query, k=3)
    print("\n  pure dense (alpha=1.0, semantic only):")
    for r in dense_hits:
        print(f"    dense={r['dense_score']:.3f}  {r['text'][:55]!r}")

    # alpha=0.5 hybrid: blends both so the keyword hit still surfaces.
    hybrid_hits = store.search(keyword_query, k=3)
    print("\n  hybrid (alpha=0.5, BM25 + dense blended):")
    for r in hybrid_hits:
        print(f"    score={r['score']:.3f}  bm25={r['bm25_score']:.2f} "
              f"dense={r['dense_score']:.2f}  {r['text'][:55]!r}")
    assert "BX-4471" in hybrid_hits[0]["text"], \
        "the hybrid blend should still surface the exact keyword doc on top"
    print("  [ASSERT PASS] hybrid keeps the keyword hit on top — best of both.")

    # --- Reranker: an LLM precision pass over the retrieval shortlist. ---
    _section("Reranker — LLM re-orders the shortlist by judged relevance")
    # The reranker asks for a JSON ranking of 0-based indices, most relevant first.
    # We script a ranking that PROMOTES the database-indexing passage to the top.
    candidates = [
        "The cat sat lazily on the warm windowsill.",        # 0 (irrelevant)
        "Database indexing speeds up queries.",              # 1 (most relevant)
        "Our espresso machine pulls a rich shot.",           # 2 (irrelevant)
    ]
    rerank_llm = ScriptedLLM([
        {"action": "final_answer", "answer": '{"ranking": [1, 0, 2]}'},
    ])
    reranker = Reranker(rerank_llm)
    reranked = reranker.rerank("how do databases make lookups faster?",
                               candidates, top_k=2)
    for r in reranked:
        print(f"    rerank_score={r['rerank_score']}  "
              f"(was #{r['original_rank']})  {r['text']!r}")
    assert reranked[0]["original_rank"] == 1, \
        "the reranker should promote the database passage to the top"
    print("  [ASSERT PASS] reranker promoted the relevant passage to #1.")

    # --- make_hybrid_rag_provider: the drop-in context provider for the Agent. ---
    _section("make_hybrid_rag_provider — the context string the Agent would inject")
    # A fresh scripted reranker for the provider's own rerank pass.
    provider_reranker = Reranker(ScriptedLLM([
        {"action": "final_answer", "answer": '{"ranking": [0, 1, 2]}'},
    ]))
    provider = make_hybrid_rag_provider(store, reranker=provider_reranker, k=3)
    context = provider("how do databases make lookups faster?", messages=[])
    print(context)
    assert context and "RELEVANT CONTEXT" in context, \
        "the provider should return a non-empty context block"
    print("\n  [ASSERT PASS] provider returned a RELEVANT CONTEXT block for the prompt.")

    print("\n  KEY POINT: dense retrieval has high recall on MEANING; sparse (BM25) has")
    print("  high precision on KEYWORDS. Hybrid gets both; the reranker buys precision")
    print("  on top. Standard prod pipeline: retrieve wide -> fuse -> rerank to top-k.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_tree_search()
    demo_agent_graph()
    demo_hybrid_search()
    print("\n✓ All advanced reasoning demos complete.")
