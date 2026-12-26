"""Small things that Claude and OpenAI refuse with a 400 error."""

from __future__ import annotations

import pytest

from botcheckup import check_source
from botcheckup._project import Project
from botcheckup._repair import mend

CLAUDE = "import anthropic\nclient = anthropic.Anthropic()\n"
OPENAI = "from openai import OpenAI\nclient = OpenAI()\n"
HI = "messages = [{'role': 'user', 'content': 'Hi'}]\n"
ASK = CLAUDE + HI + "client.messages.create(model='claude-opus-5-6', max_tokens=9000, messages=messages, %s)\n"
CHAT = OPENAI + HI + "client.chat.completions.create(model='gpt-4o', messages=messages, tools=TOOLS)\n"
TOOL = "{'name': '%s', 'description': 'Finds %s in the notes of today.', 'input_schema': {'type': 'object', 'properties': {}}}"


def titles(source: str, rule: str) -> list[str]:
    return [f.title for f in check_source(source).findings if f.rule == rule]


def fixed(source: str) -> str:
    project = Project()
    project.add_source("agent.py", source)
    return mend(project, {"agent.py": source}).after.get("agent.py", source)


@pytest.mark.parametrize("setting, title, after", [
    ("stop_sequences='END'", "`stop_sequences` has to be a list", "stop_sequences=['END']"),
    ("system={'role': 'system', 'content': 'Be kind.'}", "`system` takes the text itself, and not a message", "system='Be kind.'"),
    ("tool_choice={'type': 'required'}", "Claude doesn't take this `tool_choice`", None),
])
def test_settings_of_claude(setting: str, title: str, after: str | None) -> None:
    assert titles(ASK % setting, "wrong-argument") == [title]
    if after:
        assert after in fixed(ASK % setting)


@pytest.mark.parametrize("setting", [
    "stop_sequences=['END']", "system='Be kind.'", "system=[{'type': 'text', 'text': 'Be kind.'}]", "tool_choice={'type': 'auto'}",
])
def test_settings_that_are_fine(setting: str) -> None:
    assert not titles(ASK % setting, "wrong-argument")


def test_two_tools_with_one_name() -> None:
    first, second = TOOL % ("find", "a word"), TOOL % ("find", "a date")
    [found] = [f for f in check_source(ASK % f"tools=[{first}, {second}]").findings if f.rule == "wrong-tool-shape"]
    assert found.title == "Two tools have the name `find`" and "of its own" in found.fix
    [found] = [f for f in check_source(ASK % f"tools=[{first}, {first}]").findings if f.rule == "wrong-tool-shape"]
    assert found.fix == "Take one of them out."
    assert not titles(ASK % f"tools=[{first}, {TOOL % ('find_date', 'a date')}]", "wrong-tool-shape")


def test_two_tools_with_one_name_for_openai() -> None:
    one = "{'type': 'function', 'function': {'name': 'find', 'description': 'Finds %s.', 'parameters': {'type': 'object', 'properties': {}}}}"
    source = f"TOOLS = [{one % 'a word'}, {one % 'a date'}]\n" + CHAT
    assert titles(source, "wrong-tool-shape") == ["Two tools have the name `find`"]


MARKED = CLAUDE + '''history = []
def chat(text):
    history.append({"role": "user", "content": [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]})
    reply = client.messages.create(model="claude-opus-5-6", max_tokens=4000, messages=history)
    history.append({"role": "assistant", "content": reply.content})
    return reply
'''


def test_a_mark_on_every_message() -> None:
    assert titles(MARKED, "wrong-message") == ["More and more messages get a `cache_control`"]
    loop = MARKED.replace("history = []\ndef chat(text):\n", "history = []\nwhile True:\n    text = input()\n").replace("    return reply\n", "")
    assert titles(loop, "wrong-message") == ["More and more messages get a `cache_control`"]


@pytest.mark.parametrize("old, new", [
    ("history = []\ndef chat(text):\n", "def chat(text):\n    history = []\n"),  # a new conversation every time
    ("    reply =", "    for message in history[:-1]:\n        message['content'][0].pop('cache_control', None)\n    reply ="),
    (', "cache_control": {"type": "ephemeral"}}', "}"),
    ("max_tokens=4000,", 'max_tokens=4000, cache_control={"type": "ephemeral"},'),
])
def test_marks_that_stay_few(old: str, new: str) -> None:
    source = MARKED.replace(old, new)
    if "max_tokens" in old:
        source = source.replace(', "cache_control": {"type": "ephemeral"}}', "}")
    assert source != MARKED and not titles(source, "wrong-message")
