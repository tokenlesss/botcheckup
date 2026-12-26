"""Agents that are written as a class. Python itself confirms the ones that stop."""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator

import pytest

from botcheckup import check_source
from botcheckup._project import Project
from botcheckup._repair import mend

ANSWER = "self.client.responses.create(model='gpt-6-luna', input=self.messages).output_text"
BOT = f'''from openai import OpenAI

class Bot:
    def __init__(self, persona="kind"):
        self.client = OpenAI()
        self.messages = []

    def ask(self, text):
        self.messages.append({{"role": "user", "content": text}})
        answer = {ANSWER}
        self.messages.append({{"role": "assistant", "content": answer}})
        return answer

bot = Bot()
print(bot.ask("Hi"))
'''


class _Pretend:
    def __getattr__(self, name: str) -> _Pretend:
        return self

    def __call__(self, *_: object, **__: object) -> _Pretend:
        return self

    output_text = "Hello"


@pytest.fixture(autouse=True)
def pretend(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    package = types.ModuleType("openai")
    package.OpenAI = _Pretend  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", package)
    yield


def run(source: str) -> None:
    exec(compile(source, "agent.py", "exec"), {"__name__": __name__})  # dataclasses look this module up


def titles(source: str, rule: str) -> list[str]:
    return [f.title for f in check_source(source).findings if f.rule == rule]


def fixed(source: str) -> str:
    project = Project()
    project.add_source("agent.py", source)
    return mend(project, {"agent.py": source}).after.get("agent.py", source)


def test_a_bot_that_works() -> None:
    run(BOT)
    assert not check_source(BOT).findings


DATA = '''from dataclasses import dataclass
from openai import OpenAI
client = OpenAI()

@dataclass
class Chat:
    name: str
    messages: list = []

    def ask(self, text):
        self.messages.append({"role": "user", "content": text})
        return client.responses.create(model="gpt-6-luna", input=self.messages).output_text

print(Chat("Bo").ask("Hi"))
'''
DECORATOR = '''from openai import OpenAI
client = OpenAI()
TOOLS = {}

def tool(function):
    TOOLS[function.__name__] = function

@tool
def ask(text):
    return client.responses.create(model="gpt-6-luna", input=text).output_text

print(ask("Hi"))
'''


@pytest.mark.parametrize("source, title, error, can_fix", [
    (BOT.replace("self.client = ", "client = "), "`client` is gone after `__init__`", AttributeError, True),
    (BOT.replace("input=self.messages", "input=self.mesages"), "There is no `self.mesages`", AttributeError, True),
    (BOT.replace("bot = Bot()", "    def messages(self):\n        return 1\n\nbot = Bot()\nprint(bot.messages())"),
     "`messages` is two things at once", TypeError, False),
    (DATA, "A dataclass doesn't take a list like this", ValueError, True),
    (DATA.replace("import dataclass", "import dataclass, field").replace("[]", "['a']"), "A dataclass doesn't take a list like this",
     ValueError, True),
    (DECORATOR, "`tool` doesn't give the function back", TypeError, True),
])
def test_python_stops(source: str, title: str, error: type[Exception], can_fix: bool) -> None:
    with pytest.raises(error):
        run(source)
    assert titles(source, "python-slip") == [title]
    if can_fix:
        run(fixed(source))
        assert not titles(fixed(source), "python-slip")


@pytest.mark.parametrize("source", [
    BOT.replace("class Bot:", "class Base:\n    pass\n\nclass Bot(Base):").replace("self.client = ", "client = "),
    BOT.replace("self.client = ", "client = ").replace("bot = Bot()", "class Other(Bot):\n    client = OpenAI()\n\nbot = Other()"),
    BOT.replace("self.client = OpenAI()", "setattr(self, 'client', OpenAI())"),
    BOT.replace("self.client = OpenAI()", "pass").replace("print(", "bot.client = OpenAI()\nprint("),
    BOT.replace("    def __init__", "    client = OpenAI()\n\n    def __init__").replace("self.client = OpenAI()", "client = 1"),
    DATA.replace("= []", "= None"),
    DATA.replace("from dataclasses import dataclass", "from pydantic.dataclasses import dataclass"),
    DECORATOR.replace("] = function", "] = function\n    return function"),
    DECORATOR.replace('print(ask("Hi"))', 'print(TOOLS["ask"]("Hi"))'),
])
def test_code_that_is_fine(source: str) -> None:
    assert not titles(source, "python-slip")


TOOLS = '''import json
from openai import OpenAI
TOOLS = [{"type": "function", "function": {"name": "get_time", "description": "Get the time in a city, as text.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]

class Agent:
    def __init__(self, persona):
        self.client = OpenAI()
        self.messages = []
        self.tools = {"get_time": self.get_time}

    def get_time(self, city):
        return "12:00 in " + city

    def run(self, text):
        self.messages.append({"role": "user", "content": text})
        for _ in range(5):
            reply = self.client.chat.completions.create(
                model="gpt-4o", messages=self.messages, tools=TOOLS).choices[0].message
            self.messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                try:
                    result = self.tools[call.function.name](**json.loads(call.function.arguments))
                except Exception as error:
                    result = str(error)
                self.messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
'''


def test_a_tool_without_self() -> None:
    source = TOOLS.replace("def get_time(self, city)", "def get_time(city)")
    assert titles(source, "python-slip") == ["`get_time` lacks `self`"]
    assert "def get_time(self, city):" in fixed(source)
    assert not titles(TOOLS, "python-slip")


BY_NAME = TOOLS.replace("self.tools[call.function.name]", "getattr(self, call.function.name)").replace(
    '        self.tools = {"get_time": self.get_time}\n', "").replace("                try:\n", "").replace(
    "                except Exception as error:\n                    result = str(error)\n", "").replace("    result = getattr", "result = getattr")


def test_a_tool_with_another_name() -> None:
    source = BY_NAME.replace("def get_time", "def getTime")
    assert titles(source, "tool-without-code") == ["Nothing runs the tool `get_time`"]
    assert "`getTime`" in next(f.fix for f in check_source(source).findings if f.rule == "tool-without-code")
    assert not titles(BY_NAME, "tool-without-code")


def test_an_answer_that_is_never_sent() -> None:
    source = TOOLS.replace('self.messages.append({"role": "tool", "tool_call_id": call.id, "content": result})', "print(result)")
    title = "The model never gets the answer of its tool"
    assert titles(source, "lost-answer") == [title]
    assert not titles(TOOLS, "lost-answer")
    for other in ("return result", "self.messages.append({'role': 'user', 'content': result})", "self.save(result)\n            break"):
        assert not titles(source.replace("print(result)", other), "lost-answer")


def test_a_character_that_is_never_sent() -> None:
    source = BOT.replace("self.messages = []", "self.messages = []\n        self.persona = persona")
    assert titles(source, "unused-prompt") == ["`self.persona` never reaches the model"]
    assert not titles(source.replace("input=self.messages", "instructions=self.persona, input=self.messages"), "unused-prompt")
    assert not titles(source + "print(bot.persona)\n", "unused-prompt")


def test_a_conversation_that_starts_over() -> None:
    fresh = BOT.replace("        self.messages.append({\"role\": \"user\", \"content\": text})",
                        "        self.messages = [{\"role\": \"user\", \"content\": text}]")
    assert titles(fresh, "memory-wiped") == ["`self.messages` starts over with every question"]
    assert not titles(BOT, "memory-wiped")
    assert not titles(fresh + "print(bot.messages)\n", "memory-wiped")
    assert not titles(fresh.replace("        return answer", "        return self.messages"), "memory-wiped")
    assert not titles(fresh.replace('"content": text', '"content": "Hi"'), "memory-wiped")


def test_two_methods_without_await() -> None:
    source = '''import asyncio
from openai import AsyncOpenAI

class Bot:
    def __init__(self):
        self.client = AsyncOpenAI()

    async def ask(self, text):
        return (await self.client.responses.create(model="gpt-6-luna", input=text)).output_text

    async def both(self):
        one = self.ask("one")
        return one + "!"

print(asyncio.run(Bot().both()))
'''
    assert titles(source, "missing-await") == ["`ask()` is never awaited"]
    assert not titles(source.replace("one = self", "one = await self"), "missing-await")


SOON = '''import anthropic
client = anthropic.Anthropic()
TOOLS = [{"name": "add", "description": "Adds two numbers and returns the sum.", "input_schema": {"type": "object", "properties": {}}}]
def ask(messages):
    for step in range(5):
        reply = client.messages.create(model="claude-haiku-5-5", max_tokens=4000, tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": reply.content})
        results = []
        for block in reply.content:
            if block.type == "text":
                return block.text
            if block.type == "tool_use":
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": "4"})
        messages.append({"role": "user", "content": results})
'''


def test_the_agent_stops_too_soon() -> None:
    assert titles(SOON, "stops-too-soon") == ["The agent stops while the model still wants a tool"]
    for old, new in (
        ("claude-haiku-5-5", "claude-opus-5-6"), ("return block.text", "print(block.text)"),
        ("        results = []\n", "        results = []\n        if reply.stop_reason != 'tool_use':\n            return reply.content\n"),
    ):
        assert "stops-too-soon" not in {f.rule for f in check_source(SOON.replace(old, new)).findings}
