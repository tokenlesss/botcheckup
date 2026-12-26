"""How the client of an AI package is set up: settings and names that the newest package no longer has."""

from __future__ import annotations

from pathlib import Path

import pytest
from client_cases import CASES, CLAUDE, OPENAI

from botcheckup import check, check_source


def titles(source: str) -> list[str]:
    return [f.title for f in check_source(source).findings if f.rule == "old-code"]


@pytest.mark.parametrize("before, after, _, title", CASES)
def test_before_and_after(before: str, after: str, _: str, title: str) -> None:
    assert titles(before) == [title]
    assert titles(after) == []


@pytest.mark.parametrize("source", [
    "import httpx\nfrom openai import OpenAI\nclient = OpenAI(http_client=httpx.Client(proxy='http://localhost:1'))",
    "import httpx\nfrom openai import OpenAI\nclient = OpenAI()\n" + OPENAI[:-1] + ", timeout=httpx.Timeout(60.0))",
    "import anthropic, httpx\nclient = anthropic.Anthropic()\nweb = httpx.Client(timeout=httpx.Timeout(5.0))",
    "import anthropic\nfrom my_code import httpx\nclient = anthropic.Anthropic(timeout=httpx.Timeout(5.0))",
    "import anthropic\nimport httpx2 as httpx\nclient = anthropic.Anthropic(timeout=httpx.Timeout(5.0))\n" + CLAUDE,
    "try:\n    from anthropic import HUMAN_PROMPT\nexcept ImportError:\n    HUMAN_PROMPT = 'Human:'",
    "from my_code import HUMAN_PROMPT",
    "import openai\nclient = openai.OpenAI()\ntry:\n    s = client.vector_stores\nexcept AttributeError:\n"
    "    s = client.beta.vector_stores.list()",
])
def test_code_that_works(source: str) -> None:
    assert titles(source) == []


@pytest.mark.parametrize("pin", ["anthropic<1", "anthropic==0.60.0"])
def test_a_project_that_keeps_an_older_version(tmp_path: Path, pin: str) -> None:
    (tmp_path / "agent.py").write_text(CASES[0][0] + "\n" + CASES[4][0].splitlines()[0])
    (tmp_path / "requirements.txt").write_text("anthropic\nhttpx\n")
    assert len(check(tmp_path).findings) == 2
    (tmp_path / "requirements.txt").write_text(pin + "\nhttpx\n")
    assert check(tmp_path).findings == []
