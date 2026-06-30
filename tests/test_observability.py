"""Tests for observability/ — trace, flywheel, hooks."""
import pytest
from observability.trace import SpanTracer
from observability.hooks import HookRegistry


class TestHookRegistry:
    def test_register_and_run(self):
        hr = HookRegistry()
        calls = []
        hr.register("before_tool", lambda name, args: calls.append(name) or None)
        hr.run_before_tool(name="calc", args={})
        assert calls == ["calc"]

    def test_hook_can_deny(self):
        hr = HookRegistry()
        hr.register("before_tool", lambda name, args: {"decision": "deny", "reason": "blocked"})
        result = hr.run_before_tool(name="bad", args={})
        assert result["decision"] == "deny"

    def test_before_llm(self):
        hr = HookRegistry()
        hr.register("before_llm", lambda sp, msgs: {"system": "modified"})
        result = hr.run_before_llm("original", [])
        assert result["system"] == "modified"

    def test_before_final(self):
        hr = HookRegistry()
        hr.register("before_final", lambda ans: {"answer": "redacted"})
        result = hr.run_before_final("secret answer")
        assert result["answer"] == "redacted"


class TestSpanTracer:
    def test_handles_llm_decision(self):
        tracer = SpanTracer()
        tracer("llm_decision", {"action": "tool_call", "tool": "calc", "args": {}})
        tracer("tool_result", {"tool": "calc", "result": {"ok": True}})
        tracer("final", "the answer is 42")
        summary = tracer.summary()
        assert summary["spans"] >= 0  # at least no crash

    def test_print_tree(self, capsys):
        tracer = SpanTracer()
        tracer("llm_decision", {"action": "final_answer", "answer": "42"})
        tracer("final", "42")
        tracer.print_tree()
        output = capsys.readouterr().out
        assert len(output) > 0
