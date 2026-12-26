"""Runs the mistakes in kit_cases.py with the real frameworks and a pretend AI service.

uv run --no-project --with . --with pytest --with langchain --with langchain-openai --with "pydantic-ai-slim[openai]"
--with openai-agents --with crewai --with smolagents --with google-adk --with mcp --with chromadb
--with langchain-text-splitters pytest tests/test_kits_run.py
"""

from __future__ import annotations

import builtins
import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from kit_cases import CASES, CHATS, Case
from pretend_service import Service


def installed(package: str) -> bool:
    try:
        return importlib.util.find_spec(package) is not None
    except ModuleNotFoundError:  # google.adk without google
        return False


if not any(installed(package) for package in ("langchain", "pydantic_ai", "agents", "crewai", "smolagents", "google.adk", "mcp")):
    pytest.skip("needs the frameworks, see the top of this file", allow_module_level=True)


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> Iterator[Service]:
    here = Service()
    for name, value in {
        "OPENAI_API_KEY": "none", "OPENAI_BASE_URL": here.address, "GOOGLE_API_KEY": "none", "GOOGLE_GEMINI_BASE_URL": here.address,
        "OPENAI_AGENTS_DISABLE_TRACING": "1", "PYDANTIC_AI_NO_BANNER": "1", "CREWAI_DISABLE_TELEMETRY": "true",
        "CREWAI_TELEMETRY_OPT_OUT": "true", "OTEL_SDK_DISABLED": "true", "LANGSMITH_TRACING": "false", "ANONYMIZED_TELEMETRY": "False",
    }.items():
        monkeypatch.setenv(name, value)
    if installed("agents"):
        import agents
        agents.set_default_openai_api("chat_completions")
        agents.set_default_openai_client(__import__("openai").AsyncOpenAI(api_key="none", base_url=here.address, max_retries=0))
    yield here
    here.shutdown()
    here.server_close()


def run(source: str, service: Service, folder: Path) -> dict[str, Any]:
    file = folder / f"agent_{service.requests}_{len(source)}.py"  # smolagents reads the code of its tools
    file.write_text(source, encoding="utf-8")
    space: dict[str, Any] = {"__name__": "agent"}
    exec(compile(source, str(file), "exec", dont_inherit=True), space)
    return {**space, "last": {"tools": None, **service.last}}


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
@pytest.mark.filterwarnings("ignore")
def test_the_framework_refuses_it_and_takes_the_fix(
    case: Case, service: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    if not installed(case.kit):
        pytest.skip(f"needs {case.kit}")
    if case.error:
        with pytest.raises(BaseException) as stopped:  # noqa: PT011
            run(case.before, service, tmp_path)
        assert case.error in f"{type(stopped.value).__name__}: {stopped.value}"
        run(case.after, service, tmp_path)
    else:
        assert not eval(case.proof, run(case.before, service, tmp_path))
        assert eval(case.proof, run(case.after, service, tmp_path))


@pytest.mark.parametrize("kit, before, after", CHATS, ids=[chat[0] for chat in CHATS])
def test_the_chat_forgets_and_then_remembers(
    kit: str, before: str, after: str, service: Service, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if not installed(kit):
        pytest.skip(f"needs {kit}")
    for source, remembers in ((before, False), (after, True)):
        questions = iter(["My name is Kim", "What is my name?"])
        monkeypatch.setattr(builtins, "input", lambda _="", questions=questions: next(questions))
        with pytest.raises((StopIteration, RuntimeError)):
            run(source, service, tmp_path)
        sent = json.dumps(service.last["messages"])
        assert "What is my name?" in sent
        assert ("My name is Kim" in sent) is remembers
