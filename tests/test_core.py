"""Tests for core/ — the six foundational modules."""
import json
import pytest
from core.llm import LLM, SYSTEM_CONTRACT
from core.tools import ToolRegistry
from core.state import State
from core.agent import Agent
from core.main import ScriptedLLM, build_registry, _calc


class FakeLLM:
    def __init__(self, decisions=None):
        self._decisions = list(decisions or [])
        self._call_count = 0

    def decide(self, system_prompt, messages):
        if self._call_count < len(self._decisions):
            d = self._decisions[self._call_count]
            self._call_count += 1
            return d
        return {"action": "final_answer", "answer": "(no more scripted decisions)"}


class TestLLMParse:
    def test_valid_json(self):
        d = LLM._parse('{"action": "final_answer", "answer": "hi"}')
        assert d["action"] == "final_answer"
        assert d["answer"] == "hi"

    def test_strips_code_fences(self):
        raw = '```json\n{"action": "final_answer", "answer": "ok"}\n```'
        d = LLM._parse(raw)
        assert d["answer"] == "ok"

    def test_bad_json_falls_back(self):
        d = LLM._parse("not json at all")
        assert d["action"] == "final_answer"
        assert "not json" in d["answer"]

    def test_missing_action_falls_back(self):
        d = LLM._parse('{"foo": "bar"}')
        assert d["action"] == "final_answer"

    def test_tool_call_parsed(self):
        raw = '{"action": "tool_call", "tool": "calc", "args": {"expr": "1+1"}}'
        d = LLM._parse(raw)
        assert d["action"] == "tool_call"
        assert d["tool"] == "calc"


class TestLLMDecide:
    def test_returns_decision_on_success(self, monkeypatch):
        import requests
        class FakeResp:
            status_code = 200
            def raise_for_status(self_inner):
                pass
            def json(self_inner):
                return {"choices": [{"message": {"content": '{"action":"final_answer","answer":"42"}'}}]}
        def fake_post(*a, **kw):
            return FakeResp()
        monkeypatch.setattr(requests, "post", fake_post)
        llm = LLM()
        d = llm.decide("sys", [{"role": "user", "content": "hi"}])
        assert d["action"] == "final_answer"
        assert d["answer"] == "42"

    def test_degrades_on_network_error(self, monkeypatch):
        import requests
        def boom(*a, **kw):
            raise requests.ConnectionError("down")
        monkeypatch.setattr(requests, "post", boom)
        llm = LLM()
        d = llm.decide("sys", [])
        assert "action" in d


class TestToolRegistry:
    def test_register_and_list(self):
        reg = ToolRegistry()
        reg.register("ping", "echo", {}, lambda **kw: {"echo": "pong"})
        tools = reg.list_tools()
        assert len(tools) == 1
        assert tools[0]["name"] == "ping"

    def test_duplicate_raises(self):
        reg = ToolRegistry()
        reg.register("ping", "echo", {}, lambda **kw: {})
        with pytest.raises(ValueError):
            reg.register("ping", "echo again", {}, lambda **kw: {})

    def test_call_unknown_tool(self):
        reg = ToolRegistry()
        result = reg.call("nope", {})
        assert result["ok"] is False
        assert "unknown" in result["error"].lower()

    def test_call_auth_gated(self):
        reg = ToolRegistry()
        reg.register("secret", "s", {}, lambda **kw: {}, auth_enabled=True)
        result = reg.call("secret", {}, authorized=False)
        assert result["ok"] is False

    def test_call_authorized(self):
        reg = ToolRegistry()
        reg.register("open", "o", {}, lambda **kw: {"val": 1})
        result = reg.call("open", {}, authorized=True)
        assert result["ok"] is True
        assert result["result"]["val"] == 1

    def test_call_handler_exception(self):
        reg = ToolRegistry()
        def bad(**kw):
            raise RuntimeError("boom")
        reg.register("bad", "b", {}, bad)
        result = reg.call("bad", {})
        assert result["ok"] is False
        assert "boom" in result["error"]

    def test_unregister(self):
        reg = ToolRegistry()
        reg.register("tmp", "t", {}, lambda **kw: {})
        reg.unregister("tmp")
        assert reg.call("tmp", {})["ok"] is False


class TestState:
    def test_new_session(self, state):
        sid = state.new_session()
        assert len(sid) > 0

    def test_save_and_get_turn(self, state):
        sid = state.new_session()
        state.save_turn(sid, 1, input="hello", output="world")
        latest = state.get_latest_turn(sid)
        assert latest is not None
        assert latest["turn_number"] == 1

    def test_list_sessions(self, state):
        state.new_session()
        state.new_session()
        sessions = state.list_sessions()
        assert len(sessions) == 2

    def test_get_session_returns_turns(self, state):
        sid = state.new_session()
        state.save_turn(sid, 1, input="q", output="a")
        data = state.get_session(sid)
        assert len(data["turns"]) == 1

    def test_latest_turn_none_for_empty_session(self, state):
        sid = state.new_session()
        assert state.get_latest_turn(sid) is None


class TestAgent:
    def test_final_answer(self, state):
        llm = FakeLLM([{"action": "final_answer", "answer": "42"}])
        reg = ToolRegistry()
        agent = Agent(llm, reg, state)
        sid = state.new_session()
        result = agent.run(sid, user_input="what is 6*7")
        assert result == "42"

    def test_tool_call_then_answer(self, state):
        reg = ToolRegistry()
        reg.register("echo", "echo", {"text": {"type": "string"}},
                     lambda text="": {"echo": text})
        llm = FakeLLM([
            {"action": "tool_call", "tool": "echo", "args": {"text": "hi"}},
            {"action": "final_answer", "answer": "said hi"},
        ])
        agent = Agent(llm, reg, state)
        sid = state.new_session()
        result = agent.run(sid, user_input="echo hi")
        assert result == "said hi"

    def test_max_steps_stops_loop(self, state):
        reg = ToolRegistry()
        reg.register("noop", "n", {}, lambda **kw: {"ok": True})
        llm = FakeLLM([{"action": "tool_call", "tool": "noop", "args": {}}] * 5)
        agent = Agent(llm, reg, state, max_steps=3)
        sid = state.new_session()
        result = agent.run(sid, user_input="loop forever")
        assert isinstance(result, str)
        assert len(result) > 0


class TestCalc:
    def test_basic_add(self):
        r = _calc("2+3")
        assert r["value"] == 5

    def test_division(self):
        r = _calc("10/4")
        assert r["value"] == 2.5

    def test_invalid_expression_raises(self):
        with pytest.raises(SyntaxError):
            _calc("import os")


class TestScriptedLLM:
    def test_returns_decisions_in_order(self):
        decisions = [
            {"action": "tool_call", "tool": "calc", "args": {"expression": "1+1"}},
            {"action": "final_answer", "answer": "done"},
        ]
        llm = ScriptedLLM(decisions)
        d1 = llm.decide("s", [])
        d2 = llm.decide("s", [])
        assert d1["tool"] == "calc"
        assert d2["answer"] == "done"

    def test_exhausted_returns_stub(self):
        llm = ScriptedLLM([{"action": "final_answer", "answer": "x"}])
        llm.decide("s", [])
        d = llm.decide("s", [])
        assert "answer" in d


class TestBuildRegistry:
    def test_has_calculator(self):
        reg = build_registry()
        tools = [t["name"] for t in reg.list_tools()]
        assert "calculator" in tools

    def test_has_run_code(self):
        reg = build_registry()
        tools = [t["name"] for t in reg.list_tools()]
        assert "run_code" in tools

    def test_calculator_works(self):
        reg = build_registry()
        result = reg.call("calculator", {"expression": "2+3"}, authorized=True)
        assert result["ok"] is True
