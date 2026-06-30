"""Tests for memory/ — VectorStore, BM25, hybrid search, context window."""
import pytest
from memory.memory import (
    embed, _local_embed, _tokenise, _cosine, _l2_normalise, _project,
    VectorStore, make_rag_provider, make_remember_handler, make_recall_handler,
)
from memory.hybrid_search import BM25Index, HybridStore, Reranker, _min_max_normalise
from memory.context_window import make_compaction_hook


class FakeLLM:
    def __init__(self, decisions=None):
        self._decisions = list(decisions or [])
        self._call_count = 0

    def decide(self, system_prompt, messages):
        if self._call_count < len(self._decisions):
            d = self._decisions[self._call_count]
            self._call_count += 1
            return d
        return {"action": "final_answer", "answer": "(stub)"}


class TestEmbed:
    def test_returns_list(self):
        v = embed("hello world")
        assert isinstance(v, list)
        assert len(v) == 256

    def test_deterministic(self):
        assert embed("foo bar") == embed("foo bar")

    def test_different_texts_differ(self):
        assert embed("cats") != embed("dogs")

    def test_l2_normalized(self):
        v = embed("test")
        mag = sum(x * x for x in v) ** 0.5
        assert abs(mag - 1.0) < 1e-6


class TestLocalEmbed:
    def test_tokenise(self):
        tokens = _tokenise("Hello, World!  foo-bar")
        assert "hello" in tokens
        assert "world" in tokens

    def test_cosine_identical(self):
        v = [1.0, 0.0, 0.0]
        assert _cosine(v, v) == pytest.approx(1.0)

    def test_cosine_orthogonal(self):
        assert _cosine([1, 0], [0, 1]) == pytest.approx(0.0)

    def test_l2_normalise(self):
        v = _l2_normalise([3.0, 4.0])
        mag = sum(x * x for x in v) ** 0.5
        assert abs(mag - 1.0) < 1e-6

    def test_project_shortens(self):
        v = list(range(100))
        p = _project(v, 10)
        assert len(p) == 10


class TestVectorStore:
    def test_add_and_len(self):
        store = VectorStore()
        store.add("hello")
        assert len(store) == 1

    def test_search_returns_ranked(self):
        store = VectorStore()
        store.add("the cat sat on the mat")
        store.add("dogs are great pets")
        store.add("the quick brown fox")
        results = store.search("cat", k=2)
        assert len(results) <= 2
        assert results[0]["score"] >= results[-1]["score"]

    def test_search_empty_store(self):
        store = VectorStore()
        results = store.search("anything")
        assert results == []

    def test_metadata_stored(self):
        store = VectorStore()
        store.add("fact", metadata={"source": "test"})
        results = store.search("fact", k=1)
        assert results[0]["metadata"]["source"] == "test"


class TestBM25:
    def test_add_and_search(self):
        idx = BM25Index()
        idx.add(0, "the cat sat on the mat")
        idx.add(1, "the dog played in the park")
        results = idx.search("cat", k=2)
        assert len(results) == 1
        assert results[0][0] == 0

    def test_score_nonexistent_doc(self):
        idx = BM25Index()
        idx.add(0, "hello world")
        assert idx.score("hello", 999) == 0.0

    def test_len(self):
        idx = BM25Index()
        idx.add(0, "a")
        idx.add(1, "b")
        assert len(idx) == 2


class TestHybridStore:
    def test_add_and_search(self):
        store = HybridStore()
        store.add("cats are fluffy")
        store.add("dogs are loyal")
        store.add("birds can fly")
        results = store.search("fluffy cat", k=2)
        assert len(results) > 0
        assert results[0]["text"] == "cats are fluffy"

    def test_len(self):
        store = HybridStore()
        store.add("a")
        store.add("b")
        assert len(store) == 2


class TestReranker:
    def test_passthrough(self):
        results = Reranker._passthrough(["a", "b", "c"], 2)
        assert len(results) == 2
        assert results[0]["text"] == "a"

    def test_parse_ranking_valid(self):
        llm = FakeLLM()
        reranker = Reranker(llm)
        indices = reranker._parse_ranking({"answer": "[2, 0, 1]"}, 3)
        assert indices == [2, 0, 1]

    def test_parse_ranking_invalid(self):
        llm = FakeLLM()
        reranker = Reranker(llm)
        indices = reranker._parse_ranking({"answer": "no numbers here"}, 3)
        assert indices is None


class TestContextWindow:
    def test_compaction_hook_returns_dict(self):
        llm = FakeLLM([{"action": "final_answer", "answer": "summary of the conversation"}])
        hook = make_compaction_hook(llm, max_messages=4, keep_recent=1)
        messages = [{"role": "user", "content": f"msg {i}"} for i in range(6)]
        result = hook("system", messages)
        assert isinstance(result, dict)

    def test_compaction_noop_when_short(self):
        llm = FakeLLM()
        hook = make_compaction_hook(llm, max_messages=10, keep_recent=2)
        messages = [{"role": "user", "content": "hi"}]
        result = hook("system", messages)
        assert isinstance(result, dict)


class TestRagProvider:
    def test_returns_none_on_empty_store(self):
        store = VectorStore()
        provider = make_rag_provider(store, k=1)
        result = provider("hello", [])
        assert result is None

    def test_returns_context_when_hits(self):
        store = VectorStore()
        store.add("the answer is 42")
        provider = make_rag_provider(store, k=1, score_floor=0.0)
        result = provider("what is the answer", [])
        assert result is not None
        assert "42" in result


class TestMemoryHandlers:
    def test_remember_and_recall(self):
        store = VectorStore()
        remember = make_remember_handler(store)
        recall = make_recall_handler(store)
        remember(fact="the sky is blue", source="observation")
        results = recall(query="sky color", k=1)
        assert len(results) > 0
