"""Pictures, token counts, streams, tool choices and keys: mistakes that beginners make, and code that works."""

from __future__ import annotations

from pathlib import Path

import pytest
from more_cases import CASES, CHAT, CHAT_TOOL, CLAUDE, GEMINI, OPENAI, PERSON, PICTURE, STREAM, WITH_TOOL

from botcheckup import check, check_source


def rules(source: str) -> list[str]:
    return [f.rule for f in check_source(source).findings if f.level == "breaks"]


@pytest.mark.parametrize("rule, before, after, _", CASES)
def test_before_and_after(rule: str, before: str, after: str, _: str) -> None:
    assert rules(before) == [rule]
    assert rules(after) == []


@pytest.mark.parametrize("source", [
    OPENAI + "stream = " + CHAT[8:-2] + ", stream=True)\nfor chunk in stream:\n    print(chunk)",  # to see what it looks like
    CLAUDE + f"for event in {STREAM}:\n    if event.type == 'content_block_delta':\n"
    "        if hasattr(event.delta, 'text'):\n            print(event.delta.text)",
    CLAUDE + f"for event in {STREAM.replace('claude-sonnet-5-6', 'claude-3-haiku-20240307')}:\n"
    "    if event.type == 'content_block_delta':\n        answer = event.delta.text",
    "import base64\nheader = f'Basic {base64.b64encode(b\"x\")}'",
    OPENAI + PICTURE + "\nurl = f\"data:image/png;base64,{data.decode()}\"",
    OPENAI + PICTURE + "\nurl = f\"data:image/png;base64,{str(data, 'utf-8')}\"",
    GEMINI + "chat = client.chats.create(model='gemini-3.6-flash', history=[])",
    "from openai import OpenAI\nclient = OpenAI(base_url='https://api.mistral.ai/v1')\n"
    "client.chat.completions.create(model='mistral-large-latest', messages=[], tools=TOOLS, tool_choice='any')",
    CHAT_TOOL + "message = " + WITH_TOOL.format("n=1") + ".choices[0].message\ncalls = message.tool_calls\nif calls:\n"
    "    for call in calls:\n        print(call)",
    CHAT_TOOL + "reply = " + WITH_TOOL.format("n=1") + "\nif reply.choices[0].finish_reason == 'tool_calls':\n"
    "    print(reply.choices[0].message.tool_calls[0])",
    CHAT_TOOL + "reply = " + WITH_TOOL.format("tool_choice='required'") + "\nprint(reply.choices[0].message.tool_calls[0])",
    CHAT_TOOL + "reply = " + WITH_TOOL.format("n=1") + "\ntry:\n    print(reply.choices[0].message.tool_calls[0])\n"
    "except TypeError:\n    print('No tool')",
    CHAT_TOOL.replace("{'type': 'string'}", "{'type': ['string', 'null'], 'enum': [{'type': 'str'}]}") + WITH_TOOL.format("n=1"),
    CHAT_TOOL.replace("{'type': 'string'}", "{'anyOf': [{'type': 'string'}, {'type': 'null'}]}") + WITH_TOOL.format("n=1"),
    CHAT_TOOL.replace("'city': {'type': 'string'}", "'type': {'type': 'string', 'description': 'str'}") + WITH_TOOL.format("n=1"),
    PERSON + OPENAI + "client.chat.completions.parse(model='gpt-6-luna', messages=HI, response_format=Person)",
    "import asyncio\nasync def main():\n    task = asyncio.gather(a(), b())\n    await task",
])
def test_code_that_works(source: str) -> None:
    assert not {"wrong-reply", "wrong-message", "wrong-argument", "wrong-tool-shape", "first-block-text", "missing-await", "no-tool-calls"} & set(rules(source))


def test_ollama_has_its_own_place_for_pictures() -> None:
    source = (
        "import ollama\nollama.chat(model='qwen3.5', messages=[{'role': 'user', 'content': ["
        "{'type': 'text', 'text': 'Hi'}, {'type': 'image_url', 'image_url': {'url': 'cat.png'}}]}])"
    )
    (found,) = check_source(source).findings
    assert "Ollama wants only text" in found.title and '"images"' in found.fix


# ---- late-key

LOAD = "from dotenv import load_dotenv\n"
MAKE = "from openai import OpenAI\nclient = OpenAI()\n"


@pytest.mark.parametrize("source, line", [
    (LOAD + MAKE + "load_dotenv()", 3),
    (LOAD + "import os\nkey = os.getenv('OPENAI_API_KEY')\nload_dotenv()", 3),
    ("import dotenv, os\nkey = os.environ.get('GEMINI_API_KEY')\ndotenv.load_dotenv()", 2),
    (LOAD + MAKE + "def main():\n    load_dotenv()\n    print(client)\nif __name__ == '__main__':\n    main()", 3),
    (LOAD + "from langchain_openai import ChatOpenAI\nllm = ChatOpenAI(model='gpt-6-luna')\nload_dotenv()", 3),
    (LOAD + "from pydantic_ai import Agent\nagent = Agent('openai:gpt-6-luna')\nload_dotenv()", 3),
])
def test_a_key_that_is_loaded_too_late(source: str, line: int) -> None:
    assert [f.line for f in check_source(source).findings if f.rule == "late-key"] == [line]


@pytest.mark.parametrize("source", [
    LOAD + "load_dotenv()\n" + MAKE,
    LOAD + "from openai import OpenAI\ndef main():\n    client = OpenAI()\nload_dotenv()\nmain()",
    LOAD + "from openai import OpenAI\nclient = OpenAI(api_key='local', base_url='http://localhost:11434/v1')\nload_dotenv()",
    LOAD + "import os\nif not os.getenv('OPENAI_API_KEY', ''):\n    load_dotenv()",
    LOAD + "import litellm, os\nkey = os.getenv('OPENAI_API_KEY')\nload_dotenv()",  # it loads the file itself
    LOAD + MAKE + "def main():\n    load_dotenv()",  # called from somewhere else
    MAKE,
])
def test_a_key_that_is_there_in_time(source: str) -> None:
    assert "late-key" not in rules(source)


def test_a_try_out_at_the_end_of_a_file(tmp_path: Path) -> None:
    (tmp_path / "agent.py").write_text(MAKE.replace("client =", "if __name__ == '__main__':\n    client ="))
    (tmp_path / "main.py").write_text(LOAD + "import agent\nload_dotenv()\n")
    assert check(tmp_path).findings == []


def test_a_file_that_is_imported_before_the_key_is_loaded(tmp_path: Path) -> None:
    (tmp_path / "agent.py").write_text(MAKE)
    (tmp_path / "main.py").write_text(LOAD + "from agent import client\nload_dotenv()\n")
    (found,) = check(tmp_path).findings
    assert (found.rule, Path(found.file).name, found.line) == ("late-key", "agent.py", 2)
    assert "`main.py` imports this file" in found.why
    (tmp_path / "main.py").write_text(LOAD + "load_dotenv()\nfrom agent import client\n")
    assert check(tmp_path).findings == []
    (tmp_path / "main.py").write_text(LOAD + "import settings\nfrom agent import client\nload_dotenv()\n")
    (tmp_path / "settings.py").write_text(LOAD + "load_dotenv()\n")
    assert check(tmp_path).findings == []


def test_a_graph_that_keeps_its_own_messages() -> None:
    start = (
        "from typing import TypedDict\nfrom langgraph.graph import StateGraph\nclass State(TypedDict):\n    messages: list\n"
        "graph = StateGraph(State)\ndef bot(state):\n"
    )
    assert rules(start + "    return {'messages': [llm.invoke(state['messages'])]}") == ["memory-wiped"]
    assert rules(start + "    return {'messages': state['messages'] + [llm.invoke(state['messages'])]}") == []
    assert rules(start + "    return {'messages': [*state['messages'], llm.invoke(state['messages'])]}") == []
    assert rules(start + "    state['messages'].append('Hi')\n    return {'messages': ['Hi']}") == []
