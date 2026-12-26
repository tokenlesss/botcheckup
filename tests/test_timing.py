"""Things that are read at the wrong moment, and other steps that don't fit what came before."""

from __future__ import annotations

import pytest

from botcheckup import check_source
from botcheckup._project import Project
from botcheckup._repair import mend

OPENAI = "from openai import OpenAI\nclient = OpenAI()\nmessages = [{'role': 'user', 'content': 'Hi'}]\n"
CLAUDE = "import anthropic\nclient = anthropic.Anthropic()\nmessages = [{'role': 'user', 'content': 'Hi'}]\n"
STREAM = "stream = client.chat.completions.create(model='gpt-6-luna', messages=messages, stream=True)\n"
PRINT = "for chunk in stream:\n    print(chunk.choices[0].delta.content or '')\n"
JOIN = "text = ''.join(chunk.choices[0].delta.content or '' for chunk in stream)\n"
WITH = "with client.messages.stream(model='claude-opus-5-6', max_tokens=2000, messages=messages) as stream:\n"


def titles(source: str, rule: str) -> list[str]:
    return [f.title for f in check_source(source).findings if f.rule == rule]


@pytest.mark.parametrize("source", [
    OPENAI + STREAM + PRINT + JOIN,
    OPENAI + STREAM + JOIN + PRINT,
    OPENAI + STREAM + "pieces = list(stream)\n" + PRINT,
    OPENAI + "def show():\n" + "".join(f"    {line}\n" for line in (STREAM + PRINT + PRINT).splitlines()),
    CLAUDE + WITH + "    for text in stream.text_stream:\n        print(text)\n    print(''.join(stream.text_stream))\n",
])
def test_a_stream_is_read_twice(source: str) -> None:
    assert titles(source, "used-up-stream") == ["Nothing is left in `stream` here"]


@pytest.mark.parametrize("source", [
    OPENAI + STREAM + PRINT,
    OPENAI + STREAM + PRINT + STREAM + PRINT,
    OPENAI + STREAM + PRINT + "    break\n" + PRINT,
    OPENAI + STREAM + "if messages:\n    text = [c for c in stream]\nelse:\n    text = [c.id for c in stream]\n",
    OPENAI + STREAM + "try:\n    text = [c for c in stream]\nexcept ValueError:\n    text = [c.id for c in stream]\n",
    OPENAI + STREAM.replace("stream =", "whole = list(").replace("stream=True)", "stream=True))") + "a = [c for c in whole]\nb = [c for c in whole]\n",
    CLAUDE + WITH + "    for text in stream.text_stream:\n        print(text)\n    print(stream.get_final_message().content)\n",
])
def test_streams_that_are_read_once(source: str) -> None:
    assert not titles(source, "used-up-stream")


CHAT = CLAUDE + '''TOOLS = [{"name": "add", "description": "Adds two numbers and returns the sum.", "input_schema": {"type": "object", "properties": {}}}]
while True:
    messages = messages[-6:]
    reply = client.messages.create(model="claude-opus-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
    messages.append({"role": "assistant", "content": reply.content})
    messages.append({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": b.id, "content": "4"} for b in reply.content if b.type == "tool_use"]})
'''
CUT = "This can cut a tool's answer from its request"


def test_a_conversation_is_cut_in_two() -> None:
    assert CUT in titles(CHAT, "reply-not-saved")
    assert CUT in titles(CHAT.replace("messages = messages[-6:]", "del messages[:2]"), "reply-not-saved")


@pytest.mark.parametrize("old, new", [
    (", tools=TOOLS", ""),
    ("messages = messages[-6:]", "last = messages[-6:]"),
    ("messages = messages[-6:]", "messages = messages[-6:]\n    while messages[0]['role'] != 'user':\n        messages.pop(0)"),
])
def test_conversations_that_stay_whole(old: str, new: str) -> None:
    assert CUT not in titles(CHAT.replace(old, new), "reply-not-saved")


KEPT = OPENAI + (
    "first = client.responses.create(model='gpt-6-luna', input='I am Bo', store=False)\n"
    "second = client.responses.create(model='gpt-6-luna', input='Who am I?', previous_response_id=first.id)\n"
)


def test_a_reply_that_is_not_kept() -> None:
    title = "OpenAI doesn't keep this reply, and the next request needs it"
    assert titles(KEPT, "wrong-argument") == [title]
    assert titles(KEPT.replace("second =", "last = first.id\nsecond =").replace("=first.id)", "=last)"), "wrong-argument") == [title]
    assert not titles(KEPT.replace(", store=False", ""), "wrong-argument")


BATCH = CLAUDE + "batch = client.messages.batches.create(requests=[])\nfor r in client.messages.batches.results(batch.id):\n    print(r)\n"
JOB = OPENAI + (
    "job = client.batches.create(input_file_id='f', endpoint='/v1/responses', completion_window='24h')\n"
    "print(client.files.content(job.output_file_id).text)\n"
)


@pytest.mark.parametrize("source, name", [(BATCH, "client.messages.batches.retrieve(batch.id)"), (JOB, "client.batches.retrieve(job.id)")])
def test_a_batch_that_is_not_done(source: str, name: str) -> None:
    [found] = [f for f in check_source(source).findings if f.rule == "too-early"]
    assert found.title == "The batch isn't done yet" and name in found.fix
    waits = source.replace("for r", f"while {name}.processing_status != 'ended':\n    pass\nfor r").replace("print(client", f"job = {name}\nprint(client")
    assert not titles(waits, "too-early")


@pytest.mark.parametrize("model, title", [
    ("claude-opus-5-6", "`tiktoken` can't count for `claude-opus-5-6`"), ("gemini-3.6-flash", "`tiktoken` can't count for `gemini-3.6-flash`"),
    ("llama3.2", "`tiktoken` can't count for `llama3.2`"), ("gpt-6-luna", "`tiktoken` doesn't know `gpt-6-luna` yet"),
])
def test_counting_for_another_model(model: str, title: str) -> None:
    assert titles(f"import tiktoken\ncount = tiktoken.encoding_for_model('{model}')\n", "other-model") == [title]
    assert titles(f"import tiktoken\nMODEL = '{model}'\ncount = tiktoken.encoding_for_model(MODEL)\n", "other-model") == [title]
    safe = f"import tiktoken\ntry:\n    count = tiktoken.encoding_for_model('{model}')\nexcept KeyError:\n    count = None\n"
    assert not titles(safe + "tiktoken.encoding_for_model('gpt-5.6-luna')\n", "other-model")


FORM = OPENAI + "from pydantic import BaseModel\nclass Event(BaseModel):\n    name: str\n"


@pytest.mark.parametrize("ask, read, after", [
    ("client.responses.parse(model='gpt-6-luna', input='Party', text_format=Event)", "r.output_parsed['name']", "r.output_parsed.name"),
    ("client.chat.completions.parse(model='gpt-6-luna', messages=messages, response_format=Event)",
     "r.choices[0].message.parsed['name']", "r.choices[0].message.parsed.name"),
])
def test_a_form_is_no_dict(ask: str, read: str, after: str) -> None:
    source = FORM + f"r = {ask}\nprint({read})\n"
    [title] = titles(source, "wrong-reply")
    assert title.endswith("isn't a dict")
    project = Project()
    project.add_source("agent.py", source)
    assert after in mend(project, {"agent.py": source}).after["agent.py"]
    assert not titles(source.replace(read, after), "wrong-reply")


PICTURE = "ask({'role': 'user', 'content': [PART]})"


@pytest.mark.parametrize("start, call, part", [
    (CLAUDE, "client.messages.create(model='claude-opus-5-6', max_tokens=2000, messages=messages)",
     "{'type': 'image', 'source': {'type': 'url', 'url': '%s'}}"),
    (OPENAI, "client.chat.completions.create(model='gpt-6-luna', messages=messages)", "{'type': 'image_url', 'image_url': {'url': '%s'}}"),
    (OPENAI, "client.responses.create(model='gpt-6-luna', input=messages)", "{'type': 'input_image', 'image_url': '%s'}"),
])
def test_a_picture_on_this_computer(start: str, call: str, part: str) -> None:
    source = start.replace("'Hi'", f"[{part}]") + call + "\n"
    assert titles(source % "cat.png", "wrong-message") == ["The AI service can't open `cat.png`"]
    for fine in ("https://example.com/cat.png", "data:image/png;base64,AAAA"):
        assert not titles(source % fine, "wrong-message")


TRIES = OPENAI + (
    "import time\ndef ask(text):\n    for turn in range(3):\n        try:\n"
    "            return client.responses.create(model='gpt-6-luna', input=text).output_text\n"
    "        except Exception as error:\n            print(error)\n            time.sleep(1)\n"
)


def test_a_function_that_stops_trying() -> None:
    assert titles(TRIES + "print(ask('Hi').upper())\n", "empty-text") == ["`ask(...)` is `None` when the AI call failed"]
    assert titles(TRIES + "answer = ask('Hi')\nprint('A: ' + answer)\n", "empty-text") == ["`answer` is `None` when the AI call failed"]
    assert not titles(TRIES + "    raise RuntimeError('three times')\nprint(ask('Hi').upper())\n", "empty-text")
    assert not titles(TRIES + "answer = ask('Hi')\nif answer:\n    print('A: ' + answer)\n", "empty-text")
