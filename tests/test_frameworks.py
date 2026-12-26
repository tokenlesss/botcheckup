"""Agents made with a framework: code each check must catch, and code it must leave alone."""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

import pytest

from botcheckup import check, check_source


def rules(source: str) -> set[str]:
    return {f.rule for f in check_source(dedent(source)).findings} - {"vague-tool"}


def claude_tool(body: str, schema: str = '{"a": float, "b": float}', start: str = "async def") -> str:
    lines = "\n".join("    " + line for line in body.splitlines())
    return (
        "import json\nfrom claude_agent_sdk import tool\n"
        f'@tool("add", "Add two numbers and return the sum.", {schema})\n{start} add(args):\n{lines}\n'
    )


OK = 'return {"content": [{"type": "text", "text": "3"}]}'


@pytest.mark.parametrize("body", [
    'return args["a"] + args["b"]', 'return "3"', 'return f"{args}"', 'return {"result": 3}', "return [1]", "print(3)",
    'return str(args["a"])', 'total = args["a"]\nanswer = {"total": total}\nreturn answer', "return json.dumps(args)",
    f'if args["a"]:\n    {OK}\nreturn "no"',
])
def test_an_answer_claude_never_sees(body: str) -> None:
    assert rules(claude_tool(body)) == {"lost-answer"}


@pytest.mark.parametrize("body", [
    OK, 'answer = {}\nanswer["content"] = []\nreturn answer', "return helper(args)", "return {**args}",
    'raise ValueError("no")', 'return {"content": [], "is_error": True}', "return answer if args else other",
    'answer = {"is_error": False}\nanswer.update(content=[])\nreturn answer',
])
def test_an_answer_claude_can_see(body: str) -> None:
    assert rules(claude_tool(body)) == set()


def test_the_claude_agent_sdk_only_takes_async_functions() -> None:
    assert rules(claude_tool(OK, start="def")) == {"lost-answer"}


def test_an_answer_made_by_another_function() -> None:
    helper = "\ndef reply(text):\n    return {'content': [{'type': 'text', 'text': text}]}\n"
    assert rules(claude_tool('return reply("3")') + helper) == set()
    assert rules(claude_tool('return reply("3")') + "\ndef reply(text):\n    return text.strip() + '.'\n") == {"lost-answer"}


@pytest.mark.parametrize(("schema", "found"), [
    ('{"a": float}', {"tool-mismatch"}),
    ('{"type": "object", "properties": {"a": {"type": "number"}}}', {"tool-mismatch"}),
    ("{}", {"tool-mismatch"}),
    ('{"a": float, "total": float}', set()),
    ('{"type": "object", "properties": PROPERTIES}', set()),
    ("AddInput", set()),
    ('{"a": float, **MORE}', set()),
])
def test_names_the_model_was_not_told(schema: str, found: set[str]) -> None:
    assert rules(claude_tool(f'print(args["total"])\n{OK}', schema)) == found


def test_a_name_that_is_handled_when_it_is_missing() -> None:
    guarded = f'try:\n    print(args["total"])\nexcept KeyError:\n    pass\n{OK}'
    assert rules(claude_tool(guarded)) == set()
    assert rules(claude_tool(f'print(args.get("total"))\n{OK}')) == set()


OPENAI_AGENTS = "import asyncio\nfrom agents import Agent, Runner\nagent = Agent(name='Helper')\n"
PYDANTIC = "import asyncio\nfrom pydantic_ai import Agent\nagent = Agent('openai:gpt-6-luna')\n"
LANGCHAIN = "import asyncio\nfrom langchain_openai import ChatOpenAI\nllm = ChatOpenAI(model='gpt-6-luna')\n"


@pytest.mark.parametrize("source", [
    OPENAI_AGENTS + "result = Runner.run(agent, 'hi')\nprint(result.final_output)",
    OPENAI_AGENTS + "print(Runner.run(agent, 'hi'))",
    PYDANTIC + "print(agent.run('hi').output)",
    PYDANTIC + "async def ask():\n    result = agent.run('hi')\n    return result.output",
    LANGCHAIN + "print(llm.ainvoke('hi').content)",
])
def test_a_forgotten_await(source: str) -> None:
    assert rules(source) == {"missing-await"}


@pytest.mark.parametrize("source", [
    OPENAI_AGENTS + "async def ask():\n    result = await Runner.run(agent, 'hi')\n    print(result.final_output)",
    OPENAI_AGENTS + "result = asyncio.run(Runner.run(agent, 'hi'))\nprint(result.final_output)",
    OPENAI_AGENTS + "async def ask():\n    job = Runner.run(agent, 'hi')\n    result = await job\n    print(result.x)",
    OPENAI_AGENTS + "result = Runner.run_sync(agent, 'hi')\nprint(result.final_output)",
    PYDANTIC + "async def ask():\n    return agent.run('hi')",
    PYDANTIC + "jobs = [agent.run(q) for q in 'ab']",
    LANGCHAIN + "print(llm.invoke('hi').content)",
    "from pydantic_ai import Agent\nimport server\nresult = server.run('hi')\nprint(result.code)",
])
def test_nothing_forgotten(source: str) -> None:
    assert rules(source) == set()


@pytest.mark.parametrize("call", ["Runner.run_sync(agent, 'hi')", "asyncio.run(Runner.run(agent, 'hi'))"])
def test_a_second_event_loop(call: str, tmp_path: Path) -> None:
    assert rules(OPENAI_AGENTS + f"async def ask():\n    return {call}") == {"run-inside-async"}
    assert rules(OPENAI_AGENTS + f"def ask():\n    return {call}\nresult = {call}") == set()
    assert rules(OPENAI_AGENTS + f"async def ask():\n    return await asyncio.to_thread(lambda: {call})") == set()
    assert rules("import nest_asyncio\n" + OPENAI_AGENTS + f"async def ask():\n    return {call}") == set()
    cell = {"cell_type": "code", "source": OPENAI_AGENTS + f"result = {call}"}
    (tmp_path / "agent.ipynb").write_text(json.dumps({"cells": [cell], "nbformat": 4}))
    found = check(tmp_path).findings
    assert [f.rule for f in found] == ["run-inside-async"]
    assert "notebook" in found[0].why and "await Runner.run(" in found[0].fix


def test_run_sync_in_pydantic_ai() -> None:
    found = check_source(PYDANTIC + "async def ask():\n    return agent.run_sync('hi').output").findings
    assert [f.rule for f in found] == ["run-inside-async"] and "await agent.run(...)" in found[0].fix


STEP = """
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
@tool
def fetch(url: str) -> dict:
    \"\"\"Fetch a web page and return its text and its title.\"\"\"
    return {"text": open(url).read()}
llm = ChatOpenAI(model="gpt-6-luna").bind_tools([fetch])
messages = [("user", "hi")]
for step in range(20):
    reply = llm.invoke(messages)
    messages.append(reply)
    if not reply.tool_calls:
        break
    for call in reply.tool_calls:
        try:
            answer = fetch.invoke(call["args"])
        except Exception as error:
            answer = str(error)
        messages.append(ToolMessage(content=answer, tool_call_id=call["id"]))
"""


@pytest.mark.parametrize(("old", "new", "found"), [
    ("", "", set()),
    ("for step in range(20):", "while True:", {"endless-loop"}),
    ("    messages.append(reply)\n", "", {"reply-not-saved"}),
    ("for call in reply.tool_calls:", "if call := reply.tool_calls[0]:", {"only-first-tool"}),
    ("ToolMessage(content=answer, tool_call_id=call['id'])".replace("'", '"'),
     '{"role": "tool", "content": answer}', {"missing-tool-id"}),
    ("ToolMessage(content=answer, tool_call_id=call['id'])".replace("'", '"'),
     '{"role": "tool", "tool_call_id": call["id"], "content": answer}', set()),
    ('        try:\n            answer = fetch.invoke(call["args"])\n        except Exception as error:\n'
     "            answer = str(error)\n", '        answer = fetch.invoke(call["args"])\n', {"tool-crash"}),
])
def test_a_langchain_loop(old: str, new: str, found: set[str]) -> None:
    assert old in STEP
    source = STEP.replace(old, new) if old else STEP
    report = check_source(source)
    assert report.loops == 1 and rules(source) == found


@pytest.mark.parametrize(("settings", "found"), [
    ("model='claude-sonnet-5-6', temperature=0", {"old-setting"}),
    ("model='claude-opus-4-8', top_p=0.9", {"old-setting"}),
    ("model='claude-sonnet-5-6', temperature=1", set()),
    ("model='claude-sonnet-5-6', temperature=heat", set()),
    ("model='claude-haiku-4-5', temperature=0", set()),
    ("model='claude-sonnet-5-6'", set()),
])
def test_settings_that_claude_chooses_itself(settings: str, found: set[str]) -> None:
    assert rules(f"from langchain_anthropic import ChatAnthropic\nllm = ChatAnthropic({settings})") == found


@pytest.mark.parametrize(("source", "agents"), [
    (OPENAI_AGENTS, 1),
    (PYDANTIC, 1),
    ("from langchain.agents import create_agent\nagent = create_agent('openai:gpt-6-luna', tools=[])", 1),
    ("from claude_agent_sdk import query\nasync def ask():\n    async for m in query(prompt='hi'):\n        print(m)", 1),
    ("class Agent: ...\nagent = Agent()", 0),
    ("from database import query\nquery(prompt='hi')", 0),
])
def test_agents_are_counted(source: str, agents: int) -> None:
    report = check_source(source)
    assert report.agents == report.to_dict()["agents"] == agents and report.found_agent == bool(agents)
    assert ("found 1 agent." in str(report)) == bool(agents)


@pytest.mark.usefixtures("today")
def test_models_in_a_framework() -> None:
    source = "from claude_agent_sdk import ClaudeAgentOptions\noptions = ClaudeAgentOptions(model='claude-3-opus-20240229')"
    assert rules(source) == {"gone-model"}


def test_a_tool_without_a_description() -> None:
    source = PYDANTIC + "@agent.tool_plain\ndef find(name: str) -> str:\n    return name"
    assert [f.rule for f in check_source(source).findings] == ["vague-tool"]
