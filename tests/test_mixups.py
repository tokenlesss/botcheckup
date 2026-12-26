"""Code that uses one AI service the way another one works, and code that looks like it but is fine."""

from __future__ import annotations

from textwrap import dedent

import pytest

from botcheckup import _mixups, check_source

OPENAI = "import json\nfrom openai import OpenAI\nclient = OpenAI()\nmessages = []\n"
CHAT = OPENAI + "reply = client.chat.completions.create(model='gpt-6-luna', messages=messages)\n"
MESSAGE = CHAT + "message = reply.choices[0].message\n"
CALLS = MESSAGE + "for call in message.tool_calls:\n    "
RESPONSES = OPENAI + "reply = client.responses.create(model='gpt-6-luna', input=messages)\n"
START = "import json, anthropic\nclient = anthropic.Anthropic()\nmessages = []\n"
CLAUDE = START + "reply = client.messages.create(model='claude-sonnet-5-6', max_tokens=9, messages=messages)\n"
PARTS = CLAUDE + "for part in reply.content:\n    "
GEMINI = (
    "import json\nfrom google import genai\nclient = genai.Client()\n"
    "reply = client.models.generate_content(model='gemini-3.6-flash', contents='hi')\n"
)
OLLAMA = "import json, ollama\nreply = ollama.chat(model='qwen3.5:4b', messages=[])\n"


def found(source: str, name: str) -> list[str]:
    return [f.fix for f in check_source(dedent(source)).findings if f.rule == name]


@pytest.mark.parametrize(("source", "fix"), [
    (CLAUDE + "print(reply.choices[0].message.content)", 'part.type == "text"'),
    (CLAUDE + "print(reply.content.text)", 'part.type == "text"'),
    (CLAUDE + "print(reply['content'])", "`reply.content`"),
    (CLAUDE + "for call in reply.tool_calls:\n    pass", 'part.type == "tool_use"'),
    (PARTS + "print(part.arguments)", "`part.input`"),
    (PARTS + "print(part['text'])", "`part.text`"),
    (CHAT + "print(reply.content[0].text)", "`reply.choices[0].message.content`"),
    (CHAT + "print(reply.choices.message)", "`reply.choices[0].message`"),
    (CHAT + "print(reply['choices'][0]['message']['content'])", "`reply.choices`"),
    (MESSAGE + "print(message['content'])", "`message.content`"),
    (MESSAGE + "if message.function_call:\n    pass", "message.tool_calls"),
    (CALLS + "print(call.name)", "`call.function.name`"),
    (CALLS + "print(call['id'])", "`call.id`"),
    (RESPONSES + "print(reply.choices[0].message.content)", "`reply.output_text`"),
    (RESPONSES + "for item in reply.output:\n    print(item.function.name)", "item.name"),
    (GEMINI + "print(reply.choices[0])", "`reply.text`"),
    (GEMINI + "for call in reply.function_calls:\n    print(call.arguments)", "`call.args`"),
    (OLLAMA + "print(reply.choices[0])", "`reply.message.content`"),
    (OLLAMA + "for call in reply['message']['tool_calls']:\n    print(call.name)", "`call.function.name`"),
    (START + "def ask():\n    return client.messages.create(model='claude-sonnet-5-6', max_tokens=9, messages=messages)\n"
     "print(ask().choices)", 'part.type == "text"'),
    (CLAUDE + "tools = [p for p in reply.content if p.type == 'tool_use']\nprint(tools[0].arguments)", "`part.input`"),
    (CLAUDE + "tool = next(p for p in reply.content if p.type == 'tool_use')\nprint(tool.args)", "`part.input`"),
])
def test_a_reply_read_the_wrong_way(source: str, fix: str) -> None:
    fixes = found(source, "wrong-reply")
    assert len(fixes) == 1 and fix in fixes[0]


@pytest.mark.parametrize("source", [
    CLAUDE + "print(reply.stop_reason, reply.content[0].type, reply.usage)",
    CHAT + "print(reply.choices[0].message.content, reply.choices[0].finish_reason)",
    CALLS + "print(call.function.name, call.id)",
    RESPONSES + "print(reply.output_text)\nfor item in reply.output:\n    print(item.name, item.arguments)",
    GEMINI + "print(reply.text, reply.candidates[0].content.parts[0].text)",
    OLLAMA + "print(reply['message']['content'], reply.message.content)",
    # It isn't sure what this is.
    CLAUDE + "reply = other(reply)\nprint(reply.choices)",
    CLAUDE + "def show(reply):\n    print(reply.choices)",
    CLAUDE + "for reply in others:\n    print(reply.choices)",
    CLAUDE + "with other() as reply:\n    print(reply.choices)",
    CLAUDE + "if hasattr(reply, 'choices'):\n    print(reply.choices)",
    CLAUDE.replace("import json, anthropic", "import json, anthropic, instructor") + "print(reply.choices)",
    CLAUDE.replace("import json, anthropic", "import json") + "print(reply.choices)",
    CHAT.replace("messages=messages)", "messages=messages, response_model=User)") + "print(reply.content)",
    CHAT.replace("messages=messages)", "messages=messages, stream=True)") + "for part in reply:\n    print(part['x'])",
    CHAT.replace("messages=messages)", "**settings)") + "print(reply['choices'])",
    MESSAGE.replace("messages=messages)", "messages=messages, functions=[])") + "print(message.function_call)",
    "import litellm\nreply = litellm.completion(model='x', messages=[])\nprint(reply['choices'])",
    "import google.generativeai as genai\nreply = genai.GenerativeModel('x').generate_content('hi')\nprint(reply.content)",
    CLAUDE + "node = node.next\nprint(node.choices)",
])
def test_a_reply_read_the_right_way(source: str) -> None:
    assert found(source, "wrong-reply") == []


@pytest.mark.parametrize("source", [
    CALLS + "args = call.function.arguments\n    print(args['city'])",
    CALLS + "print(call.function.arguments.get('city'))",
    CALLS + "get_weather(**call.function.arguments)",
    CALLS + "try:\n        get_weather(**call.function.arguments)\n    except Exception as error:\n        text = str(error)",
    RESPONSES + "for item in reply.output:\n    get_weather(**item.arguments)",
    PARTS + "args = json.loads(part.input)",
    GEMINI + "for call in reply.function_calls:\n    args = json.loads(call.args)",
    OLLAMA + "for call in reply.message.tool_calls:\n    args = json.loads(call.function.arguments)",
])
def test_arguments_that_are_text_or_not(source: str) -> None:
    fixes = found(source, "text-arguments")
    assert len(fixes) == 1 and fixes[0].startswith("Use" if "json.loads" in source else "Read it first")


@pytest.mark.parametrize("source", [
    CALLS + "args = json.loads(call.function.arguments)\n    print(args['city'])\n    get_weather(**args)",
    CALLS + "args = call.function.arguments\n    if isinstance(args, str):\n        args = json.loads(args)\n    print(args['x'])",
    PARTS + "args = part.input if isinstance(part.input, dict) else json.loads(part.input)",
    PARTS + "try:\n        args = json.loads(part.input)\n    except TypeError:\n        args = part.input",
    PARTS + "get_weather(**part.input)\n    print(part.input['city'], part.input.get('day'))",
    OLLAMA + "for call in reply.message.tool_calls:\n    get_weather(**call.function.arguments)",
])
def test_arguments_read_the_right_way(source: str) -> None:
    assert found(source, "text-arguments") == []


@pytest.mark.parametrize(("source", "fix"), [
    (CLAUDE.replace("max_tokens=9, ", ""), "max_tokens=4000"),
    (CLAUDE.replace("max_tokens=9", "max_completion_tokens=9"), "`max_tokens`"),
    (CLAUDE.replace("max_tokens=9", "max_tokens=9, stop=['x']"), "`stop_sequences`"),
    (CHAT.replace("messages=messages)", "messages=messages, system='Be kind.')"), '"role": "system"'),
    (RESPONSES.replace("input=", "messages="), "`input`"),
    (RESPONSES.replace("input=", "max_tokens=9, input="), "`max_output_tokens`"),
    (GEMINI.replace("contents='hi'", "contents='hi', temperature=0"), "GenerateContentConfig(temperature=...)"),
    (OLLAMA.replace("messages=[]", "messages=[], temperature=0"), "options="),
])
def test_an_argument_of_another_service(source: str, fix: str) -> None:
    fixes = found(source, "wrong-argument")
    assert len(fixes) == 1 and fix in fixes[0]


@pytest.mark.parametrize("source", [
    CLAUDE, CHAT, RESPONSES, GEMINI, OLLAMA,
    CLAUDE.replace("max_tokens=9", "**settings"),
    "from litellm import completion\ncompletion(model='x', messages=[], system='Be kind.')",
    CHAT + "try:\n    pass\nexcept TypeError:\n"
    "    client.chat.completions.create(model='x', messages=[], max_output_tokens=9)",
    "import ollama\nclass Bot:\n    def ask(self):\n        return self.chat(messages=[], temperature=0)",
])
def test_arguments_that_are_fine(source: str) -> None:
    assert found(source, "wrong-argument") == []


SCHEMA = '{"type": "object", "properties": {}}'
FLAT = f'{{"type": "function", "name": "now", "description": "Get the time right now.", "parameters": {SCHEMA}}}'
NESTED = f'{{"type": "function", "function": {{"name": "now", "description": "Get the time.", "parameters": {SCHEMA}}}}}'
CLAUDES = f'{{"name": "now", "description": "Get the time right now.", "input_schema": {SCHEMA}}}'


@pytest.mark.parametrize(("start", "right"), [(CHAT, NESTED), (RESPONSES, FLAT), (CLAUDE, CLAUDES)])
@pytest.mark.parametrize("tool", [NESTED, FLAT, CLAUDES])
def test_the_shape_of_a_tool(start: str, right: str, tool: str) -> None:
    in_place = start.replace("=messages)", f"=messages, tools=[{tool}])")
    by_name = "TOOLS = [NOW]\n".join(["", start.replace("=messages)", "=messages, tools=TOOLS)")])
    fixes = found(in_place, "wrong-tool-shape")
    assert len(fixes) == (tool != right) and found(f"NOW = {tool}\n{by_name}", "wrong-tool-shape") == fixes


def test_tools_of_the_service_itself_are_fine() -> None:
    search = '[{"type": "web_search_20260318", "name": "web_search"}]'
    assert found(CLAUDE.replace("=messages)", f"=messages, tools={search})"), "wrong-tool-shape") == []
    assert found(RESPONSES.replace("=messages)", '=messages, tools=[{"type": "web_search"}])'), "wrong-tool-shape") == []


def test_a_name_with_a_space() -> None:
    source = CLAUDE.replace("=messages)", f"=messages, tools=[{CLAUDES}])").replace('"now"', '"get time!"')
    assert "`get_time`" in found(source, "wrong-tool-shape")[0]


@pytest.mark.parametrize(("source", "twice"), [
    (CALLS + "messages.append(message)\n    messages.append(answer(call))", True),
    (PARTS + 'if part.type == "tool_use":\n        messages.append({"role": "assistant", "content": reply.content})', True),
    (MESSAGE + "messages.append(message)\nfor call in message.tool_calls:\n    messages.append(answer(call))", False),
    (CALLS + "messages.append(message)\n    messages.append(answer(call))\n    break", False),
    (CALLS + "if not messages:\n        messages.append(message)", False),
    (CALLS + "messages.append(answer(message))", False),
])
def test_a_message_saved_for_each_tool_call(source: str, twice: bool) -> None:
    assert len(found(source, "reply-saved-twice")) == twice


@pytest.mark.parametrize(("source", "fix"), [
    (CLAUDE + "if reply.stop_reason == 'tool_calls':\n    pass", '`"tool_use"`'),
    (CLAUDE + "if reply.stop_reason != 'stop':\n    pass", '`"end_turn"`'),
    (CHAT + "if reply.choices[0].finish_reason == 'tool_use':\n    pass", '`"tool_calls"`'),
    (CHAT + "if reply.choices[0].finish_reason == 'max_tokens':\n    pass", '`"length"`'),
])
def test_a_word_of_another_service(source: str, fix: str) -> None:
    fixes = found(source, "wrong-word")
    assert len(fixes) == 1 and fix in fixes[0]


@pytest.mark.parametrize("source", [
    CLAUDE + "if reply.stop_reason == 'tool_use':\n    pass",
    CLAUDE + "if reply.stop_reason == 'tool_calls' or reply.stop_reason == 'tool_use':\n    pass",
    CLAUDE + "if other.status == 'stop':\n    pass",
    CHAT + "if reply.choices[0].finish_reason == 'stop':\n    pass",
    CLAUDE + CHAT + "if reply.stop_reason == 'tool_calls':\n    pass",
    CLAUDE.replace("import json, anthropic", "import json") + "if reply.stop_reason == 'tool_calls':\n    pass",
])
def test_a_word_that_is_fine(source: str) -> None:
    assert found(source, "wrong-word") == []


TOOL = '{"role": "tool", "tool_call_id": "1", "content": "Sunny"}'
RESULT = '{"type": "tool_result", "tool_use_id": "1", "content": "Sunny"}'
OUTPUT = '{"type": "function_call_output", "call_id": "1", "output": "Sunny"}'


@pytest.mark.parametrize(("start", "right"), [(CHAT, TOOL), (RESPONSES, OUTPUT), (CLAUDE, RESULT)])
@pytest.mark.parametrize("result", [TOOL, RESULT, OUTPUT])
def test_the_shape_of_a_tool_result(start: str, right: str, result: str) -> None:
    added = result if result is not RESULT else f'{{"role": "user", "content": [{RESULT}]}}'
    assert len(found(start + f"messages.append({added})", "wrong-tool-shape")) == (result != right)
    assert found(start + f"others.append({added})", "wrong-tool-shape") == []


# ---- every part of every reply, read in every way

_CHAT = "from openai import OpenAI\nreply = OpenAI().chat.completions.create(model='gpt-6-luna', messages=[]"
_RESPONSES = "from openai import OpenAI\nreply = OpenAI().responses.create(model='gpt-6-luna', input='Hi'"
_CLAUDE = "import anthropic\nreply = anthropic.Anthropic().messages.create(model='claude-opus-5-6', max_tokens=9, messages=[]"
_GEMINI = "from google import genai\nreply = genai.Client().models.generate_content{}(model='gemini-3.6-flash', contents='Hi')\n"
REPLIES = {
    "chat reply": _CHAT + ")\n",
    "chat stream": _CHAT + ", stream=True)\n",
    "responses reply": _RESPONSES + ")\n",
    "responses stream": _RESPONSES + ", stream=True)\n",
    "anthropic reply": _CLAUDE + ")\n",
    "anthropic stream": _CLAUDE + ", stream=True)\n",
    "embeddings reply": "from openai import OpenAI\nreply = OpenAI().embeddings.create(model='text-embedding-3-small', input='Hi')\n"
                        + "OpenAI().responses.create(model='gpt-6-luna', input='Hi')\n",
    "gemini reply": _GEMINI.format(""),
    "gemini stream": _GEMINI.format("_stream"),
    "ollama reply": "import ollama\nreply = ollama.chat(model='qwen3.5', messages=[])\n",
}


def _ways(kind: str, way: str = "reply") -> dict[str, str]:
    """Each kind of thing in a reply, and how to get there."""
    ways = {kind: way}
    for (owner, how), part in _mixups._PARTS.items():
        if owner == kind:
            ways |= _ways(part, way + ("[0]" if how == "[]" else f".{how}"))
    return ways


@pytest.mark.parametrize("reply", REPLIES)
def test_no_way_to_read_a_reply_stops_the_checkup(reply: str) -> None:
    for way in _ways(reply).values():
        for key in _mixups._KEYS - {"[]"}:
            check_source(REPLIES[reply] + f"print({way}.{key})\nprint({way}['{key}'])\nprint({way}.{key}())")


def test_every_part_is_in_some_reply() -> None:
    assert {part for reply in REPLIES for part in _ways(reply)} == {*REPLIES, *_mixups._PARTS.values()}
