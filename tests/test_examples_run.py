"""Runs both examples against a stand-in for the AI service, to show the problems and the fixes are real."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as Thing
from typing import Any

import pytest

EXAMPLES = Path(__file__).parent.parent / "examples"


def ask_for(path: str, number: int) -> Thing:
    return Thing(type="tool_use", id=f"call_{number}", name="read_file", input={"path": path})


class StandIn:
    """Asks for two files at once, then answers. Checks each request the way the real API does."""

    def __init__(self) -> None:
        self.messages = self
        self.requests: list[list[dict[str, Any]]] = []

    def create(self, *, messages: list[dict[str, Any]], **_: Any) -> Thing:
        self.requests.append(list(messages))
        if len(messages) == 1:
            return Thing(stop_reason="tool_use", content=[ask_for("notes.txt", 1), ask_for("missing.txt", 2)])
        asked = {b.id for b in messages[-2]["content"]} if messages[-2]["role"] == "assistant" else set()
        answered = {r["tool_use_id"] for r in messages[-1]["content"]}
        assert asked == answered, "400: every tool call needs an answer"
        thinking, text = Thing(type="thinking", thinking=""), Thing(type="text", text="All done.")
        return Thing(stop_reason="end_turn", content=[thinking, text])


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> StandIn:
    stand_in = StandIn()
    module = ModuleType("anthropic")
    module.Anthropic = lambda: stand_in  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "anthropic", module)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("Buy milk.")
    return stand_in


def test_the_sick_agent_breaks(service: StandIn) -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'path'"):
        runpy.run_path(str(EXAMPLES / "sick_agent.py"), run_name="__main__")


def test_fixing_only_the_name_uncovers_the_next_problem(service: StandIn, tmp_path: Path) -> None:
    source = (EXAMPLES / "sick_agent.py").read_text().replace("filename", "path")
    (tmp_path / "agent.py").write_text(source)
    with pytest.raises(AssertionError, match="every tool call needs an answer"):
        runpy.run_path("agent.py", run_name="__main__")


def test_the_healthy_agent_works(service: StandIn, capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_path(str(EXAMPLES / "healthy_agent.py"), run_name="__main__")
    assert capsys.readouterr().out.strip() == "All done."
    results = service.requests[-1][-1]["content"]
    assert results[0]["content"] == "Buy milk." and results[1]["is_error"]
