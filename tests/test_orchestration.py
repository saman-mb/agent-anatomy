"""Tests for orchestration/ — router, gateway, a2a."""
import pytest
from orchestration.router import ModelRouter
from orchestration.gateway import ResilientLLM
from orchestration.a2a import AgentCard, TaskRequest, TaskResponse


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


class TestModelRouter:
    def test_classifies_short_as_simple(self):
        fast = FakeLLM([{"action": "final_answer", "answer": "fast"}])
        powerful = FakeLLM([{"action": "final_answer", "answer": "powerful"}])
        router = ModelRouter(fast, powerful, token_threshold=100)
        kind = router.classify([{"role": "user", "content": "hi"}])
        assert kind == "simple"

    def test_classifies_code_keyword_as_complex(self):
        fast = FakeLLM()
        powerful = FakeLLM()
        router = ModelRouter(fast, powerful)
        kind = router.classify([{"role": "user", "content": "write a python function to sort and also implement a decorator"}])
        assert kind == "complex"

    def test_routes_to_fast(self):
        fast = FakeLLM([{"action": "final_answer", "answer": "fast"}])
        powerful = FakeLLM()
        router = ModelRouter(fast, powerful, token_threshold=100)
        d = router.decide("sys", [{"role": "user", "content": "hi"}])
        assert d.get("_routed_to") == "fast"

    def test_routes_to_powerful(self):
        fast = FakeLLM()
        powerful = FakeLLM([{"action": "final_answer", "answer": "deep"}])
        router = ModelRouter(fast, powerful, token_threshold=5)
        d = router.decide("sys", [{"role": "user", "content": "write a python function to sort a list"}])
        assert d.get("_routed_to") == "powerful"

    def test_stats(self):
        fast = FakeLLM([{"action": "final_answer", "answer": "f"}])
        powerful = FakeLLM([{"action": "final_answer", "answer": "p"}])
        router = ModelRouter(fast, powerful, token_threshold=100)
        router.decide("s", [{"role": "user", "content": "hi"}])
        stats = router.stats()
        assert stats["total_calls"] == 1


class TestResilientLLM:
    def test_primary_success(self):
        primary = FakeLLM([{"action": "final_answer", "answer": "ok"}])
        gw = ResilientLLM(primary)
        d = gw.decide("s", [])
        assert d["answer"] == "ok"

    def test_spent_tracking(self):
        primary = FakeLLM([{"action": "final_answer", "answer": "ok"}])
        gw = ResilientLLM(primary)
        gw.decide("s", [{"role": "user", "content": "hi"}])
        spent = gw.spent()
        assert spent["tokens"] > 0

    def test_cache_hit(self):
        primary = FakeLLM([{"action": "final_answer", "answer": "cached"}])
        gw = ResilientLLM(primary)
        gw.decide("s", [{"role": "user", "content": "same"}])
        gw.decide("s", [{"role": "user", "content": "same"}])
        spent = gw.spent()
        assert spent["cache_hits"] >= 1


class TestA2A:
    def test_agent_card_to_dict(self):
        card = AgentCard(name="test", description="a test agent", skills=["search"])
        d = card.to_dict()
        assert d["name"] == "test"
        assert "search" in d["skills"]

    def test_task_request_new(self):
        req = TaskRequest.new("agent_a", "agent_b", "do something")
        assert req.from_agent == "agent_a"
        assert req.to_agent == "agent_b"
        assert len(req.task_id) > 0

    def test_task_response_defaults(self):
        resp = TaskResponse(task_id="t1", status="ok", output="done")
        assert resp.status == "ok"
        assert resp.error is not None or resp.error == ""
