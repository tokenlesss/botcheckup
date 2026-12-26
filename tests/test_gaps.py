"""Code that takes something for granted: text that isn't there, a reply that is old, a chat that is shared."""

from __future__ import annotations

from textwrap import dedent, indent

import pytest

from botcheckup import check_source

OPENAI = "import json\nfrom openai import OpenAI\nclient = OpenAI()\nmessages = []\n"
STREAM = OPENAI + "stream = client.chat.completions.create(model='gpt-6-luna', messages=messages, stream=True)\nanswer = ''\n"
CHUNKS = STREAM + "for chunk in stream:\n"
TEXT = "chunk.choices[0].delta.content"
ASKED = OPENAI + "reply = client.chat.completions.create(model='gpt-6-luna', messages=messages, tools=tools)\n"
MESSAGE = ASKED + "message = reply.choices[0].message\n"
CLAUDE = "import anthropic\nclient = anthropic.Anthropic()\nmessages = []\n"
EVENTS = CLAUDE + (
    "stream = client.messages.create(model='claude-sonnet-5-6', max_tokens=9, messages=messages, stream=True)\n"
    "for event in stream:\n"
)
GEMINI = "from google import genai\nclient = genai.Client()\nanswer = ''\n"


def titles(source: str, name: str) -> list[str]:
    return [f.title for f in check_source(dedent(source)).findings if f.rule == name]


def rules(source: str) -> set[str]:
    return {f.rule for f in check_source(dedent(source)).findings}


# ---- empty-text

@pytest.mark.parametrize("source, title", [
    (CHUNKS + f"    answer += {TEXT}", f"`{TEXT}` can be `None`"),
    (CHUNKS + f"    piece = {TEXT}\n    print(piece, end='')\n    answer += piece", "`piece` can be `None`"),
    (CHUNKS + "    delta = chunk.choices[0].delta\n    answer = answer + delta.content", "`delta.content` can be `None`"),
    (CHUNKS + f"    print({TEXT}, end='', flush=True)", "This can print `None` at the end of the reply"),
    (STREAM + f"answer = ''.join({TEXT} for chunk in stream)", f"`{TEXT}` can be `None`"),
    (CHUNKS + f"    sys.stdout.write({TEXT})", f"`{TEXT}` can be `None`"),
    (OPENAI + "async def ask():\n    answer = ''\n    stream = await client.chat.completions.create(model='gpt-6-luna', "
     f"messages=messages, stream=True)\n    async for chunk in stream:\n        answer += {TEXT}", f"`{TEXT}` can be `None`"),
    (GEMINI + "for chunk in client.models.generate_content_stream(model='gemini-3.6-flash', contents='hi'):\n"
     "    answer += chunk.text", "`chunk.text` can be `None`"),
    (EVENTS + "    print(event.delta.text, end='')", "Not every event has a `delta`"),
    (CLAUDE + "with client.messages.stream(model='claude-sonnet-5-6', max_tokens=9, messages=messages) as stream:\n"
     "    for event in stream:\n        print(event.delta.text)", "Not every event has a `delta`"),
    (OPENAI + "for event in client.responses.create(model='gpt-6-luna', input='hi', stream=True):\n"
     "    print(event.delta, end='')", "Not every event has a `delta`"),
    (MESSAGE + "if 'DONE' in message.content:\n    done = True", "`message.content` can be `None`"),
    (MESSAGE + "text = message.content.strip()", "`message.content` can be `None`"),
    (ASKED + "text = 'Agent: ' + reply.choices[0].message.content", "`reply.choices[0].message.content` can be `None`"),
])
def test_text_that_can_be_empty(source: str, title: str) -> None:
    assert titles(source, "empty-text") == [title]


@pytest.mark.parametrize("source", [
    CHUNKS + f"    answer += {TEXT} or ''",
    CHUNKS + f"    if {TEXT}:\n        answer += {TEXT}",
    CHUNKS + f"    if {TEXT} is not None:\n        piece = {TEXT}\n        answer += piece",
    CHUNKS + f"    piece = {TEXT}\n    if piece is None:\n        continue\n    answer += piece",
    CHUNKS + f"    if chunk.choices[0].finish_reason:\n        break\n    answer += {TEXT}",
    CHUNKS + f"    if (piece := {TEXT}):\n        answer += piece",
    CHUNKS + f"    try:\n        answer += {TEXT}\n    except TypeError:\n        pass",
    CHUNKS + f"    print({TEXT})",
    STREAM + f"answer = ''.join({TEXT} for chunk in stream if {TEXT})",
    EVENTS + "    if event.type == 'content_block_delta' and event.delta.type == 'text_delta':\n        print(event.delta.text)",
    EVENTS + "    match event.type:\n        case 'content_block_delta':\n            print(event.delta.text)",
    CLAUDE + "with client.messages.stream(model='claude-sonnet-5-6', max_tokens=9, messages=messages) as stream:\n"
    "    for text in stream.text_stream:\n        answer += text",
    MESSAGE + "if message.tool_calls:\n    use(message)\nelse:\n    print(message.content.strip())",
    MESSAGE + "if message.content and 'DONE' in message.content:\n    done = True",
    MESSAGE.replace(", tools=tools", "") + "print(message.content.strip())",
    MESSAGE + "print(message.content)",
])
def test_text_that_is_checked(source: str) -> None:
    assert "empty-text" not in rules(source)


# ---- a stream read like a whole reply

@pytest.mark.parametrize("source, title", [
    (STREAM + "print(stream.choices[0].message.content)", "This reply comes in pieces"),
    (CHUNKS + "    print(chunk.choices[0].message.content)", "OpenAI's piece of a reply has no `message`"),
    (EVENTS.replace("for event in stream:\n", "") + "print(stream.content[0].text)", "This reply comes in pieces"),
])
def test_a_stream_read_like_a_whole_reply(source: str, title: str) -> None:
    assert titles(source, "wrong-reply") == [title]


# ---- old-reply

AGAIN = CLAUDE + """
def ask():
    return client.messages.create(model="claude-sonnet-5-6", max_tokens=9000, messages=messages)
reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=9000, messages=messages)
while reply.stop_reason == "tool_use":
    messages.append({"role": "assistant", "content": reply.content})
    messages.append({"role": "user", "content": answers(reply)})
    %s = client.messages.create(model="claude-sonnet-5-6", max_tokens=9000, messages=messages)
"""


def test_a_loop_that_looks_at_the_first_reply() -> None:
    assert "old-reply" in rules(AGAIN % "answer")
    assert "old-reply" not in rules(AGAIN % "reply")
    assert "old-reply" not in rules(AGAIN % "answer" + "    if answer.stop_reason == 'end_turn':\n        break\n")
    assert "old-reply" not in rules(AGAIN % "answer" + "    reply = answer\n")


# ---- shared-memory

ASK = """
def ask(question, history=%s):
%s
    history.append({"role": "user", "content": question})
    reply = client.chat.completions.create(model="gpt-6-luna", messages=history)
    return reply.choices[0].message.content
"""


@pytest.mark.parametrize("default, first, shared", [
    ("[]", "pass", True),
    ("[{'role': 'system', 'content': 'Hi'}]", "pass", True),
    ("None", "if history is None:\n    history = []", False),
    ("[]", "history = list(history)", False),
])
def test_one_list_for_every_chat(default: str, first: str, shared: bool) -> None:
    assert ("shared-memory" in rules(OPENAI + ASK % (default, indent(first, "    ")))) is shared


BOT = """
%s
%s
def talk(message):
    %s
    messages.append({"role": "user", "content": message.text})
    reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)
    messages.append({"role": "assistant", "content": reply.choices[0].message.content})
"""


@pytest.mark.parametrize("decorator, first, shared", [
    ("@app.route('/chat', methods=['POST'])", "pass", True),
    ("@app.post('/chat')", "pass", True),
    ("@bot.message_handler(func=lambda m: True)", "pass", True),
    ("@app.post('/chat')", "messages = chats.setdefault(message.user, [])", False),
    ("@timed", "pass", False),
    ("", "pass", False),
])
def test_one_chat_for_every_visitor(decorator: str, first: str, shared: bool) -> None:
    assert ("shared-memory" in rules(OPENAI + BOT % ("", decorator, first))) is shared


# ---- tool results

RESPONSES = OPENAI + """
for step in range(20):
    reply = client.responses.create(model="gpt-6-luna", input=messages, tools=tools)
    messages += reply.output
    calls = [item for item in reply.output if item.type == "function_call"]
    if not calls:
        break
    for call in calls:
        messages.append({"type": "function_call_output", "call_id": call.%s, "output": use(call)})
"""


def test_the_wrong_one_of_two_ids() -> None:
    assert titles(RESPONSES % "id", "wrong-tool-shape") == ["This tool result has the wrong id"]
    assert "wrong-tool-shape" not in rules(RESPONSES % "call_id")


def test_text_before_a_tool_result() -> None:
    text, result = '{"type": "text", "text": "Here it is:"}', '{"type": "tool_result", "tool_use_id": i, "content": out}'
    start = CLAUDE + "reply = client.messages.create(model='claude-sonnet-5-6', max_tokens=9, messages=messages)\n"
    add = "messages.append({'role': 'user', 'content': [%s, %s]})"
    assert titles(start + add % (text, result), "wrong-tool-shape") == ["Text comes before the tool result"]
    assert "wrong-tool-shape" not in rules(start + add % (result, text))


# ---- loose-json

JSON = "import json\nquestion = 'Give me a person as JSON.'\nmessages = [{'role': 'user', 'content': question}]\n"
CLAUDE_JSON = "import anthropic\nclient = anthropic.Anthropic()\n" + JSON
GPT = "from openai import OpenAI\nclient = OpenAI()\n" + JSON
GOOGLE = "from google import genai\nclient = genai.Client()\n" + JSON
LOCAL = "import ollama\n" + JSON


def loose(source: str) -> list[str]:
    return [f.fix for f in check_source(source).findings if f.rule == "loose-json"]


@pytest.mark.parametrize("source, setting, fix", [
    (GPT + "reply = client.chat.completions.create(model='gpt-6-luna', messages=messages)\n"
     "person = json.loads(reply.choices[0].message.content)", ", response_format={'type': 'json_object'})\nperson", "response_format"),
    (GPT + "reply = client.responses.create(model='gpt-6-luna', input=messages)\ntext = reply.output_text.strip()\n"
     "person = json.loads(text)", ", text={'format': {'type': 'json_object'}})\ntext", "`text="),
    (CLAUDE_JSON + "reply = client.messages.create(model='claude-sonnet-5-6', max_tokens=4000, messages=messages)\n"
     "person = json.loads(reply.content[-1].text)", ", output_config={'format': FORMAT})\nperson", "output_config"),
    (GOOGLE + "reply = client.models.generate_content(model='gemini-3.6-flash', contents=question)\n"
     "person = json.loads(reply.text)", ", config={'response_mime_type': 'application/json'})\nperson", "response_mime_type"),
    (LOCAL + "reply = ollama.chat(model='qwen3.5', messages=messages)\nperson = json.loads(reply['message']['content'])",
     ", format='json')\nperson", "`format="),
])
def test_a_reply_taken_for_json(source: str, setting: str, fix: str) -> None:
    (found,) = loose(source)
    assert fix in found
    assert not loose(source.replace(")\n" + setting.partition("\n")[2], setting, 1))


ASK_GPT = "def ask(question):\n    reply = client.chat.completions.create(model='gpt-6-luna', messages=[{'role': 'user', 'content': question}])\n"


@pytest.mark.parametrize("source, risky", [
    (ASK_GPT + "    return reply.choices[0].message.content\nperson = json.loads(ask(question))", True),
    (ASK_GPT + "    return clean(reply.choices[0].message.content)\nperson = json.loads(ask(question))", False),
    (ASK_GPT + "    text = reply.choices[0].message.content\n    text = text.removeprefix('```json')\n    return json.loads(text)", False),
    (ASK_GPT + "    try:\n        return json.loads(reply.choices[0].message.content)\n    except ValueError:\n        return None", False),
    (ASK_GPT + "    return [json.loads(call.function.arguments) for call in reply.choices[0].message.tool_calls]", False),
    (ASK_GPT.replace("messages=[", "**SETTINGS, messages=[") + "    return json.loads(reply.choices[0].message.content)", False),
    ("import requests\nperson = json.loads(requests.get(URL, timeout=9).text)", False),
])
def test_what_is_and_is_not_loose_json(source: str, risky: bool) -> None:
    assert bool(loose(GPT + source)) is risky
