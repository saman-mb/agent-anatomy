import sys, pathlib, os

# Ensure the repo root is on sys.path so `from core.agent import Agent` etc. work.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pytest


class FakeLLM:
    """Deterministic LLM that returns pre-loaded decisions."""

    def __init__(self, decisions=None):
        self._decisions = list(decisions or [])
        self._call_count = 0

    def decide(self, system_prompt, messages):
        if self._call_count < len(self._decisions):
            d = self._decisions[self._call_count]
            self._call_count += 1
            return d
        return {"action": "final_answer", "answer": "(no more scripted decisions)"}


class ScriptedLLM(FakeLLM):
    """Alias matching the demo's ScriptedLLM interface."""
    pass


@pytest.fixture
def tmp_db(tmp_path):
    """Yield a temporary SQLite DB path."""
    return str(tmp_path / "test.db")


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def state(tmp_db):
    from core.state import State
    return State(tmp_db)


@pytest.fixture
def tool_registry():
    from core.tools import ToolRegistry
    return ToolRegistry()
