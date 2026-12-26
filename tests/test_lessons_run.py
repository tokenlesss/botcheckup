"""Runs the lessons as whole agents, with the real packages and a pretend AI service.

The code before must stop the agent the way the lesson says, and the code after must get it to the end. Needs the
packages: uv run --group packages pytest tests/test_lessons_run.py
"""

from __future__ import annotations

import asyncio
import os
import re
import sqlite3
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from app_cases import CASES as APP_CASES
from client_cases import CASES as CLIENT_CASES
from message_cases import CASES, START
from more_cases import CASES as MORE_CASES
from pretend_service import Service
from step_cases import CASES as STEP_CASES
from test_around_the_agent import CHATS, SAVED
from typo_cases import CASES as TYPO_CASES

from botcheckup import _typos, check
from botcheckup._lessons import LESSONS
from botcheckup._project import Project
from botcheckup._repair import mend

for package in ("anthropic", "openai", "google.genai"):
    pytest.importorskip(package, reason="uv run --group packages pytest", exc_type=ImportError)

CLAUDE = """
import anthropic
client = anthropic.Anthropic()
messages = [{"role": "user", "content": "How is the weather?"}]
TOOLS = [{"name": "read_file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}]
NOTE = NOTHING = {"type": "object", "properties": {}}
def read_file(path):
    return open(path).read()
def add_note():
    return "Saved."
def list_notes():
    return "Buy milk."
HANDLERS = {"read_file": read_file}
"""
CLAUDE_LOOP = """
for step in range(5):
    reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
    messages.append({"role": "assistant", "content": reply.content})
    if reply.stop_reason != "tool_use":
        break
    results = []
    for block in reply.content:
        if block.type == "tool_use":
            HERE
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": text})
    messages.append({"role": "user", "content": results})
"""
CALL = "text = HANDLERS[block.name](**block.input)"
OPENAI = """
import json
from openai import OpenAI
client = OpenAI()
messages = [{"role": "user", "content": "How is the weather?"}]
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": SCHEMA}}]
text = "Sunny"
for step in range(5):
    reply = client.chat.completions.create(model="gpt-6-luna", tools=TOOLS, messages=messages, reasoning_effort="none")
    message = reply.choices[0].message
    messages.append(message)
    if not message.tool_calls:
        break
    for call in message.tool_calls:
        HERE
"""
GEMINI = """
from google import genai
from google.genai import types
client = genai.Client()
SCHEMA = {"type": "OBJECT", "properties": {"city": {"type": "STRING"}}}
TOOL = types.Tool(function_declarations=[{"name": "get_weather", "parameters": SCHEMA}])
contents = [types.Content(role="user", parts=[types.Part(text="How is the weather?")])]
for step in range(5):
    reply = client.models.generate_content(
        model="gemini-3.6-flash", contents=contents, config=types.GenerateContentConfig(tools=[TOOL])
    )
    if not reply.function_calls:
        break
    HERE
    answers = [types.Part.from_function_response(name=c.name, response={"result": "Sunny"}) for c in ANSWERED]
    contents.append(types.Content(role="user", parts=answers))
"""


def put(code: str, setup: str) -> str:
    return re.sub(r"^( *)HERE$", lambda place: textwrap.indent(textwrap.dedent(code).strip(), place[1]), setup, flags=re.M)


def whole(name: str, code: str) -> str:
    """The lesson's code inside an agent that can run."""
    code = textwrap.dedent(code)
    if name == "tool-mismatch":
        return CLAUDE + code.replace(CALL, "") + put(CALL, CLAUDE_LOOP)
    if name == "tool-without-code":
        return CLAUDE + code + "TOOLS.reverse()\n" + put(CALL, CLAUDE_LOOP)  # so it's the first tool the service sees
    if name == "tool-crash":
        return CLAUDE + put(code, CLAUDE_LOOP)
    if name in ("missing-tool-id", "result-not-text"):
        return put(code, OPENAI)
    if name == "text-arguments":
        weather = "def get_weather(city):\n    return 'Sunny in ' + city\n"
        answer = '\nmessages.append({"role": "tool", "tool_call_id": call.id, "content": text})'
        return weather + put(code.strip() + answer, OPENAI)
    if name == "reply-saved-twice":
        loop = OPENAI.replace("    messages.append(message)\n", "").replace("    for call in message.tool_calls:\n    ", "")
        return "def use(call):\n    return 'Sunny'\n" + put(code, loop)
    if name == "rebuilt-call":
        one = "call = " in code  # the code before copies one of the two requests
        return put(code, GEMINI).replace("ANSWERED", "[call]" if one else "reply.function_calls")
    start = 'question = "How is the weather?"\nmessages = [{"role": "user", "content": question}]\n'
    return start + "def use(block):\n    return 'Sunny'\n" + LESSONS[name].whole(code)


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Service]:
    monkeypatch.chdir(tmp_path)
    with Service() as service:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", service.address)
        monkeypatch.setenv("OPENAI_BASE_URL", f"{service.address}/v1")
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", service.address)
        for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.setenv(name, "pretend")
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setattr("builtins.input", lambda *_: "Hi")
        yield service
        service.shutdown()


def run(name: str, code: str) -> dict[str, Any]:
    names: dict[str, Any] = {"__name__": "agent"}
    address = os.environ["ANTHROPIC_BASE_URL"]
    exec(compile(whole(name, code).replace("https://api.openai.com", address), name, "exec"), names)
    return names


BREAKS = {
    "tool-mismatch": "unexpected keyword argument 'city'",
    "tool-without-code": "list_notes",
    "wrong-tool-shape": "missing tools",
    "wrong-message": "expected one of",
    "wrong-argument": "max_tokens",
    "wrong-reply": "no attribute 'choices'",
    "text-arguments": "string indices must be integers",
    "reply-saved-twice": "tool call without an answer right after it",
    "only-first-tool": "tool_use without a tool_result",
    "reply-not-saved": "tool_result without the tool_use",
    "rebuilt-call": "without its thought signature",
    "missing-tool-id": "missing tool_call_id",
    "result-not-text": "must be text or a list",
    "tool-crash": "No such file",
    "first-block-text": "no attribute 'text'",
    "loose-json": "Expecting value",
    "empty-text": "can only concatenate str",
    "gone-model": "does not exist",
    "old-setting": "Function tools with reasoning_effort are not supported",
    "long-answer": "Streaming is required",
    "typo": "no attribute 'completion'",
    "old-code": "no longer supported",
    "old-package": "google.generativeai",
    "bare-request": "401",
    "no-return": "expected a string|content",
    "python-slip": "local variable 'count'",
    "text-as-number": "'>' not supported",
}


@pytest.mark.parametrize("name", BREAKS)
def test_the_code_before_stops_the_agent(name: str, service: Service) -> None:
    with pytest.raises(Exception, match=BREAKS[name]):
        run(name, LESSONS[name].before)


@pytest.mark.parametrize("name", [*BREAKS, "unused-prompt", "memory-wiped", "endless-loop", "cut-off-reply", "old-reply", "used-up-stream"])
def test_the_code_after_gets_to_the_end(name: str, service: Service) -> None:
    run(name, LESSONS[name].after)
    assert service.requests <= 2


@pytest.mark.parametrize("api, before, after, error", CASES)
def test_messages_that_are_refused(api: str, before: str, after: str, error: str, service: Service) -> None:
    with pytest.raises(Exception, match=error):
        exec(START[api] + before, {})
    exec(START[api] + after, {})
    assert service.requests


@pytest.mark.parametrize("before, after, error, _", CLIENT_CASES)
def test_old_ways_to_set_up_a_client(before: str, after: str, error: str, _: str, service: Service) -> None:
    with pytest.raises(Exception, match=error):
        exec(before, {})
    assert not service.requests
    exec(after, {})
    assert service.requests


@pytest.mark.parametrize("_, before, after, error", MORE_CASES + APP_CASES + STEP_CASES + TYPO_CASES)
def test_more_mistakes(_: str, before: str, after: str, error: str, service: Service) -> None:
    def run(code: str) -> None:
        exec(re.sub(r"https://api\.(openai|anthropic)\.com", service.address, code), {})

    with pytest.raises(Exception, match=error):
        run(before)
    service.requests = 0
    run(after)
    assert service.requests


def fixed_by_itself(cases: list[tuple[str, str, str, str]]) -> list[str]:
    """What `botcheckup --fix` makes of the code before, when it takes that mistake away."""
    found = []
    for rule, before, _, _ in cases:
        project = Project()
        project.add_source("agent.py", before)
        result = mend(project, {"agent.py": before})
        if any(f.rule == rule for f in result.done):
            found.append(result.after["agent.py"])
    return found


FIXED = fixed_by_itself(MORE_CASES + APP_CASES + STEP_CASES + TYPO_CASES)


@pytest.mark.parametrize("code", FIXED)
def test_what_it_fixes_by_itself(code: str, service: Service) -> None:
    exec(re.sub(r"https://api\.(openai|anthropic)\.com", service.address, code), {})


def test_it_fixes_enough_of_them() -> None:
    assert len(FIXED) >= 55


def test_a_wiped_memory_asks_for_the_same_thing_again_and_again(service: Service) -> None:
    run("memory-wiped", LESSONS["memory-wiped"].before)
    assert service.requests == 20


def test_an_old_reply_runs_the_same_tool_again(service: Service) -> None:
    run("old-reply", LESSONS["old-reply"].before)
    assert service.requests == 21


def test_a_prompt_without_its_f(service: Service) -> None:
    for code, sent in ((LESSONS["broken-prompt"].before, "{text}"), (LESSONS["broken-prompt"].after, "Snow in Oslo")):
        assert run("broken-prompt", code)["summarise"]("Snow in Oslo") == "All done."
        assert service.last["input"].endswith(sent)


@pytest.mark.parametrize("load, save, stops", CHATS)
def test_a_chat_in_a_file(load: str, save: str, stops: type[Exception] | None, service: Service, tmp_path: Path,
                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    if "print" in save:
        return  # nothing makes the file there
    code = SAVED % (load, save)
    if stops is None:
        for _ in range(3):
            exec(code, {})
        assert service.requests == 3
    else:
        with pytest.raises(stops):
            for _ in range(3):
                exec(code, {})


def test_one_list_for_every_chat(service: Service) -> None:
    for code, messages in ((LESSONS["shared-memory"].before, 3), (LESSONS["shared-memory"].after, 1)):
        ask = run("shared-memory", code)["ask"]
        ask("My name is Sam.")
        ask("What is my name?")
        assert len(service.last["messages"]) == messages


def test_the_second_run(service: Service) -> None:
    """The database stays, so the same program finds its table there the next time."""
    lesson = LESSONS["second-run"]
    assert run("second-run", lesson.after)["ask"]("Hi") == run("second-run", lesson.after)["ask"]("Hi")
    with pytest.raises(sqlite3.OperationalError, match="already exists"):
        run("second-run", lesson.before)


@pytest.mark.filterwarnings("ignore")
def test_the_second_event_loop(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service.RequestHandlerClass, "protocol_version", "HTTP/1.1")  # keeps the line open, as OpenAI does

    async def ask(client: Any) -> str:
        reply = await client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": "Hi"}])
        return str(reply.choices[0].message.content)

    from openai import AsyncOpenAI

    async def both(client: Any) -> list[str]:
        return [await ask(client), await ask(client)]

    one = AsyncOpenAI(max_retries=0)
    asyncio.run(ask(one))
    with pytest.raises(Exception, match="loop is closed|Connection error"):
        asyncio.run(ask(one))
    assert len(asyncio.run(both(AsyncOpenAI(max_retries=0)))) == 2


@pytest.mark.filterwarnings("ignore:coroutine")
def test_a_reply_needs_await(service: Service) -> None:
    question = [{"role": "user", "content": "How is the weather?"}]
    with pytest.raises(AttributeError, match="'coroutine' object"):
        asyncio.run(run("missing-await", LESSONS["missing-await"].before)["ask"](question))
    assert asyncio.run(run("missing-await", LESSONS["missing-await"].after)["ask"](question)) == "All done."


@pytest.mark.parametrize("name", ["openai", "calendar", "random", "email"])
def test_a_file_that_hides_a_package(name: str, tmp_path: Path) -> None:
    """The same agent, first with a file of that name next to it, and then with another name for that file."""
    agent = tmp_path / ("openai.py" if name == "openai" else "agent.py")
    agent.write_text("from openai import OpenAI\nclient = OpenAI(api_key='pretend')\n")
    other = tmp_path / f"{name}.py"
    if other != agent:
        other.write_text("notes = []\n")
    assert [f.rule for f in check(tmp_path).findings] == ["same-name"]
    stopped = subprocess.run([sys.executable, str(agent)], capture_output=True, text=True, check=False)
    assert stopped.returncode and re.search("ImportError|ModuleNotFoundError|AttributeError", stopped.stderr)
    other.rename(tmp_path / f"my_{name}.py")
    subprocess.run([sys.executable, str(tmp_path / "my_openai.py" if other == agent else agent)], check=True)
    assert not check(tmp_path).findings


def test_the_names_that_typos_are_compared_with(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every name of the real packages is known, so a right one is never called a typo."""
    import inspect

    import anthropic
    import openai
    from google import genai

    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(name, "pretend")
    clients: dict[str, Any] = {"OpenAI": openai.OpenAI(), "Anthropic": anthropic.Anthropic(), "Google": genai.Client()}
    for place, client in clients.items():
        for path, known in _typos._COMMANDS[place].items():
            part = client
            for step in filter(None, path.split(".")):
                part = getattr(part, step)
            there = {name for name in dir(part) if not name.startswith("_")} - {"T"}
            assert there - set(known.split()) - set(_typos._ALWAYS.split()) == set(), (place, path)
        given = set(inspect.signature(type(client).__init__).parameters) - {"self"}
        assert given - set(_typos._CLIENTS[place].split()) == set(), place
    calls = {
        "chat": clients["OpenAI"].chat.completions.create, "responses": clients["OpenAI"].responses.create,
        "anthropic": clients["Anthropic"].messages.create, "gemini": clients["Google"].models.generate_content,
    }
    for api, call in calls.items():
        assert set(inspect.signature(call).parameters) - set(_typos._SETTINGS[api].split()) == set(), api
