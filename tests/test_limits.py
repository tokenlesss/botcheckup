"""Answers that may get too long, and settings for thinking that don't go together."""

from __future__ import annotations

import re

import pytest

from botcheckup import check_source
from botcheckup._models import longest_answer
from botcheckup._project import Project
from botcheckup._repair import mend

CLAUDE = "import anthropic\nclient = anthropic.Anthropic()\nmessages = [{'role': 'user', 'content': 'Hi'}]\n"
ASK = CLAUDE + "reply = client.messages.create(model='claude-opus-5-6', max_tokens=64000, messages=messages)\n"
OPENAI = "from openai import OpenAI\nclient = OpenAI()\nmessages = [{'role': 'user', 'content': 'Hi'}]\n"
CHAT = OPENAI + "reply = client.chat.completions.create(model='gpt-4o', max_tokens=100000, messages=messages)\n"


def titles(source: str, rule: str) -> list[str]:
    return [f.title for f in check_source(source).findings if f.rule == rule]


@pytest.mark.parametrize("source", [
    ASK,
    ASK.replace("max_tokens=64000", "max_tokens=21334"),
    ASK.replace("messages.create", "beta.messages.create"),
    ASK.replace("reply =", "LONG = 64000\nreply =").replace("max_tokens=64000", "max_tokens=LONG"),
    ASK.replace("client.messages", "client.with_options(max_retries=5).messages"),
])
def test_a_long_answer_at_once(source: str) -> None:
    assert titles(source, "long-answer") == ["An answer this long has to come in pieces"]


@pytest.mark.parametrize("source", [
    ASK.replace("max_tokens=64000", "max_tokens=21333"),
    ASK.replace("max_tokens=64000", "max_tokens=64000, stream=True"),
    ASK.replace("max_tokens=64000", "max_tokens=64000, timeout=1800"),
    ASK.replace("Anthropic()", "Anthropic(timeout=1800)"),
    ASK.replace("client.messages", "client.with_options(timeout=1800).messages"),
    CLAUDE + "with client.messages.stream(model='claude-opus-5-6', max_tokens=64000, messages=messages) as stream:\n"
    "    print(stream.get_final_message())\n",
    CLAUDE + "def ask(LONG):\n    return client.messages.create(model='claude-opus-5-6', max_tokens=LONG, "
    "messages=messages)\nLONG = 64000\n",
    CHAT.replace("max_tokens=100000", "max_tokens=16384"),
    CHAT.replace("gpt-4o", "my-model"),
    CHAT.replace("OpenAI()", "OpenAI(base_url='http://localhost:8000/v1')"),
])
def test_long_answers_that_work(source: str) -> None:
    assert not titles(source, "long-answer")


@pytest.mark.parametrize("source, title", [
    (CHAT, "`gpt-4o` can't write 100,000 tokens in one answer"),
    (CHAT.replace("gpt-4o", "gpt-6-luna").replace("max_tokens=100000", "max_completion_tokens=200000"),
     "`gpt-6-luna` can't write 200,000 tokens in one answer"),
    (ASK.replace("64000", "1000000"), "`claude-opus-5-6` can't write 1,000,000 tokens in one answer"),
])
def test_more_than_the_model_can_write(source: str, title: str) -> None:
    assert titles(source, "long-answer") == [title]
    assert not titles(fixed(source), "long-answer")


def test_the_longest_answers() -> None:
    assert longest_answer("gpt-4o-mini-2024-07-18") == 16_384
    assert longest_answer("anthropic/claude-haiku-4-5") == 64_000
    assert longest_answer("gpt-4o-audio-preview") is longest_answer("claude-opus-9") is None


def fixed(source: str) -> str:
    project = Project()
    project.add_source("agent.py", source)
    return mend(project, {"agent.py": source}).after.get("agent.py", source)


@pytest.mark.parametrize("before, after", [
    (ASK, "with client.messages.stream(model='claude-opus-5-6', max_tokens=64000, messages=messages) as stream:\n"
          "    reply = stream.get_final_message()\n"),
    (CLAUDE + "async def ask():\n    return await client.messages.create(\n        model='claude-opus-5-6',\n"
     "        max_tokens=64000,\n        messages=messages,\n    )  # long\n",
     "async def ask():\n    async with client.messages.stream(\n        model='claude-opus-5-6',\n"
     "        max_tokens=64000,\n        messages=messages,\n    ) as stream:\n"
     "        return await stream.get_final_message()  # long\n"),
])
def test_the_fix_waits_for_the_last_piece(before: str, after: str) -> None:
    before = before.replace("Anthropic()", "AsyncAnthropic()") if "async" in before else before
    assert fixed(before).endswith(after)


@pytest.mark.parametrize("line", [
    "print(client.messages.create(model='claude-opus-5-6', max_tokens=64000, messages=messages).content)",
    "stream = client.messages.create(model='claude-opus-5-6', max_tokens=64000, messages=messages)",
    "a = b = client.messages.create(model='claude-opus-5-6', max_tokens=64000, messages=messages)",
    "if messages: a = client.messages.create(model='claude-opus-5-6', max_tokens=64000, messages=messages)",
])
def test_a_step_that_is_more_than_that_is_left_alone(line: str) -> None:
    assert titles(CLAUDE + line, "long-answer")
    assert fixed(CLAUDE + line) == CLAUDE + line


def thinking(settings: str, model: str, most: int = 8000) -> str:
    return CLAUDE + f"r = client.messages.create(model='{model}', max_tokens={most}, messages=messages, {settings})\n"


BUDGET = "thinking={'type': 'enabled', 'budget_tokens': %s}"


@pytest.mark.parametrize("settings, model, title", [
    (BUDGET % 10000, "claude-haiku-4-5", "`max_tokens` leaves no room"),
    (BUDGET % 8000, "claude-sonnet-4-6", "`max_tokens` leaves no room"),
    (BUDGET % 500, "claude-haiku-4-5", "A thinking budget of 500 is too small"),
    ("thinking={'type': 'adaptive'}", "claude-haiku-4-5-20251001", "can't decide for itself"),
    ("output_config={'effort': 'high'}", "claude-haiku-4-5", "doesn't take an `effort`"),
    ("thinking={'type': 'disabled'}, output_config={'effort': 'max'}", "claude-opus-5", "can't be off with"),
    ("thinking={'type': 'disabled'}", "claude-sonnet-5-5", "can't be turned off for `claude-sonnet-5-5` this way"),
])
def test_settings_for_thinking(settings: str, model: str, title: str) -> None:
    [found] = titles(thinking(settings, model), "old-setting")
    assert re.search(re.escape(title), found)


@pytest.mark.parametrize("settings, model", [
    (BUDGET % 4000, "claude-haiku-4-5"),
    ("thinking={'type': 'adaptive'}, output_config={'effort': 'max'}", "claude-opus-5-6"),
    ("output_config={'effort': 'high'}", "claude-opus-4-5"),
    ("thinking={'type': 'disabled'}, output_config={'effort': 'high'}", "claude-haiku-5-5"),
    ("thinking={'type': 'between_tools'}", "claude-sonnet-5-5"),
    (BUDGET % 10000 + ", extra_headers={'anthropic-beta': 'interleaved-thinking-2025-05-14'}", "claude-sonnet-4-6"),
])
def test_settings_that_go_together(settings: str, model: str) -> None:
    assert not titles(thinking(settings, model), "old-setting")


@pytest.mark.parametrize("before, after", [
    (thinking(BUDGET % 10000, "claude-haiku-4-5"), "max_tokens=14000"),
    (thinking("thinking={'type': 'disabled'}", "claude-sonnet-5-5"), 'thinking={"type": "between_tools"}'),
])
def test_fixes_for_thinking(before: str, after: str) -> None:
    assert after in fixed(before)
    assert not titles(fixed(before), "old-setting")


FORM = "FORM = {'type': 'json_schema', 'schema': {'type': 'object', 'properties': {}, 'additionalProperties': False}}\n"


def test_the_old_name_for_a_form() -> None:
    before = FORM + thinking("output_format=FORM", "claude-opus-5-6")
    assert titles(before, "wrong-argument") == ["`create` doesn't take `output_format`"]
    assert 'output_config={"format": FORM}' in fixed(before)
    both = FORM + thinking("output_format=FORM, output_config={'effort': 'low'}", "claude-opus-5-6")
    assert titles(both, "wrong-argument") and fixed(both) == both
    stream = CLAUDE + FORM + "with client.messages.stream(model='claude-opus-5-6', max_tokens=9000, messages=messages, "
    assert not titles(stream + "output_format=FORM) as s:\n    print(s.get_final_message())\n", "wrong-argument")
