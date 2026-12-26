"""Prompts that aren't filled in, instructions that fall out of the chat, and settings that hold the wrong words."""

from __future__ import annotations

import pytest
from more_cases import CHAT_TOOL, CLAUDE, OPENAI, WITH_TOOL

from botcheckup import check_source


def rules(source: str) -> list[str]:
    return [f.rule for f in check_source(source).findings]


ASK = OPENAI + "def ask(text):\n    %s\n    return client.responses.create(model='gpt-6-luna', input=%s).output_text"
CHAT = OPENAI + "def ask(text):\n    messages = %s\n    return client.chat.completions.create(model='gpt-6-luna', messages=messages)"


@pytest.mark.parametrize("source", [
    ASK % ("pass", "'Summarise {text}'"),
    ASK % ("pass", "'Summarise ' + '{text}'"),
    ASK % ("prompt = 'Summarise {text}'", "prompt"),
    ASK % ("words = text.split()", "'The first word is {words[0]}'"),
    ASK % ("pass", "'''\n    Summarise {text}\n    '''.strip()"),
    CHAT % "[{'role': 'user', 'content': 'Summarise {text}'}]",
    CHAT % "[]\n    messages.append({'role': 'user', 'content': 'Summarise {text}'})",
    CLAUDE + "def ask(name):\n    client.messages.create(model='claude-sonnet-5-6', max_tokens=9, messages=HI, system='You are {name}.')",
])
def test_the_f_is_missing(source: str) -> None:
    (found,) = [f for f in check_source(source).findings if f.rule == "broken-prompt"]
    assert found.title.startswith("The model sees `{") and 'f"..."' in found.fix


@pytest.mark.parametrize("source", [
    ASK % ("pass", "f'Summarise {text}'"),
    ASK % ("pass", "'Summarise {text}'.format(text=text)"),
    ASK % ("pass", "'Summarise {text}'.replace('{text}', text)"),
    ASK % ("prompt = 'Summarise {text}'", "prompt.replace('{text}', text)"),
    ASK % ("prompt = 'Summarise {text}'\n    prompt = fill(prompt, text=text)", "prompt"),
    ASK % ("pass", "fill('Summarise {text}', text)"),
    ASK % ("pass", "'Fill in the template Hello {name}'"),  # there's no such name here
    ASK % ("pass", "'Keep {{text}} as it is'"),
    CHAT % "[{'role': 'user', 'content': 'Summarise {text}'.format(**locals())}]",
])
def test_prompts_that_work(source: str) -> None:
    assert "broken-prompt" not in rules(source)


LANGCHAIN = "from langchain_core.prompts import ChatPromptTemplate\nfrom langchain_openai import ChatOpenAI\nllm = ChatOpenAI(model='gpt-6-luna')\nllm.invoke('Hi')\n"


@pytest.mark.parametrize("line, title", [
    ("PROMPT = 'Answer like {\"a\": 1}: {text}'\nPROMPT.format(text='Hi')", "The braces in this prompt confuse `.format`"),
    ("'One { brace'.format(text='Hi')", "The braces in this prompt confuse `.format`"),
    ("'{text} {name}'.format(text='Hi')", "Nothing fills in `{name}`"),
    ("'{text} {name}'.format(text='Hi', **more)", None),
    ("'{text.name} {0} {}'.format(1, text=text)", None),
    ("'{text!r:>10}'.format(text='Hi')", None),
    ("ChatPromptTemplate.from_template('Answer like {\"a\": 1}: {text}')", "The braces in this prompt confuse LangChain"),
    ("ChatPromptTemplate.from_messages([('system', 'Answer like {\"a\": 1}'), ('human', '{text}')])",
     "The braces in this prompt confuse LangChain"),
    ("ChatPromptTemplate.from_template('Answer like {{\"a\": 1}}: {text}')", None),
    ("ChatPromptTemplate.from_template('Answer like {\"a\": 1}: {{text}}', template_format='mustache')", None),
])
def test_braces(line: str, title: str | None) -> None:
    found = [f.title for f in check_source(LANGCHAIN + line).findings if f.rule == "broken-prompt"]
    assert found == ([title] if title else [])


def test_braces_in_code_without_an_agent() -> None:
    assert check_source("'{\"a\": 1}'.format()").findings == []


# ---- instructions that fall out of the chat

TRIMMED = OPENAI + (
    "messages = [{'role': '%s', 'content': 'Be kind.'}]\nfor question in open('questions.txt'):\n"
    "    messages.append({'role': 'user', 'content': question})\n    messages = %s\n"
    "    client.chat.completions.create(model='gpt-6-luna', messages=%s)"
)


@pytest.mark.parametrize("source, lost", [
    (TRIMMED % ("system", "messages[-10:]", "messages"), True),
    (TRIMMED % ("user", "messages[-10:]", "messages"), False),
    (TRIMMED % ("system", "messages[:1] + messages[1:][-10:]", "messages"), False),
    (TRIMMED % ("system", "messages[-10:]", "[SYSTEM, *messages]"), False),
    (TRIMMED % ("system", "messages[-10:]\n    messages.insert(0, SYSTEM)", "messages"), False),
])
def test_a_trimmed_chat(source: str, lost: bool) -> None:
    found = [f for f in check_source(source).findings if f.rule == "memory-wiped"]
    assert bool(found) is lost
    assert not lost or "`messages = messages[:1] + messages[1:][-10:]`" in found[0].fix


@pytest.mark.parametrize("line, forgets", [("pass", True), ("last = reply.id", False), ("last = None", True)])
def test_the_id_of_the_last_reply(line: str, forgets: bool) -> None:
    source = OPENAI + (
        "last = None\nfor question in open('questions.txt'):\n"
        f"    reply = client.responses.create(model='gpt-6-luna', input=question, previous_response_id=last)\n    {line}"
    )
    assert ("no-memory" in rules(source)) is forgets


# ---- a tool on every step

LOOP = CHAT_TOOL + "for step in range(20):\n    message = " + WITH_TOOL.format("tool_choice=CHOICE") + ".choices[0].message\n    HI.append(message)\n    %s"


@pytest.mark.parametrize("choice, way_out, stuck", [
    ("'required'", "if not message.tool_calls:\n        break", True),
    ("{'type': 'function', 'function': {'name': 'get_weather'}}", "if not message.tool_calls: break", True),
    ("'auto'", "if not message.tool_calls: break", False),
    ("'required'", "if message.tool_calls[0].function.name == 'finish': break", False),
    ("'required' if step == 0 else 'auto'", "if not message.tool_calls: break", False),
])
def test_a_model_that_has_to_use_a_tool(choice: str, way_out: str, stuck: bool) -> None:
    source = LOOP.replace("CHOICE", choice) % way_out
    assert ("endless-loop" in rules(source)) is stuck


# ---- the name of a key, and the tools of an MCP server

@pytest.mark.parametrize("line, wrong", [
    ("OpenAI(api_key='OPENAI_API_KEY')", True), ("OpenAI(api_key='EMPTY')", False),
    ("OpenAI(api_key=os.environ['OPENAI_API_KEY'])", False), ("Other(api_key='OPENAI_API_KEY')", False),
])
def test_the_name_of_a_key(line: str, wrong: bool) -> None:
    assert ("wrong-argument" in rules("import os\nfrom openai import OpenAI\nclient = " + line)) is wrong


@pytest.mark.parametrize("tools, wrong", [("found.tools", True), ("[shape(t) for t in found.tools]", False)])
def test_the_tools_of_an_mcp_server(tools: str, wrong: bool) -> None:
    source = OPENAI + (
        "async def main(session):\n    found = await session.list_tools()\n"
        f"    client.responses.create(model='gpt-6-luna', input='Hi', tools={tools})"
    )
    assert ("wrong-tool-shape" in rules(source)) is wrong
