"""Mistakes seen in first agents: memory, async tools, tools as methods, and Gemini's results."""

from __future__ import annotations

from textwrap import dedent, indent

import pytest

from botcheckup import check_source

OPENAI = "import json\nfrom openai import OpenAI\nclient = OpenAI()\n"
ASK = "reply = client.chat.completions.create(model='gpt-6-luna', messages=messages)\n"
SHOW = "print(reply.choices[0].message.content)\n"


def rules(source: str) -> set[str]:
    return {f.rule for f in check_source(dedent(source)).findings} - {"cut-off-reply"}


def forever(body: str) -> str:
    return "while True:\n" + indent(body, "    ")


FRESH = "messages = [{'role': 'user', 'content': input('You: ')}]\n"


@pytest.mark.parametrize("source", [
    forever(FRESH + ASK + SHOW),
    forever("question = input()\n" + ASK.replace("=messages)", "=[{'role': 'user', 'content': question}])") + SHOW),
    "def chat(q):\n    messages = [{'role': 'system', 'content': 'Hi'}, {'role': 'user', 'content': q}]\n    " + ASK
    + "    return reply\n" + forever("print(chat(input()))"),
])
def test_a_chat_that_forgets(source: str) -> None:
    assert rules(OPENAI + source) == {"no-memory"}


@pytest.mark.parametrize("source", [
    "messages = []\n" + forever("messages.append({'role': 'user', 'content': input()})\n" + ASK + SHOW),
    "messages = [{'role': 'system', 'content': 'Hi'}]\n" + forever("question = input()\n" + ASK + SHOW),
    forever("messages = [{'role': 'system', 'content': 'Hi'}, *history, question(input())]\n" + ASK + SHOW),
    forever(FRESH + "messages.extend(history)\n" + ASK + SHOW),
    FRESH + ASK + SHOW,
    "for name in names:\n    messages = [{'role': 'user', 'content': name}]\n    " + ASK,
    forever("input()\nreply = client.responses.create(model='gpt-6-luna', previous_response_id=last, "
            "input=[{'role': 'user', 'content': 'hi'}])"),
])
def test_a_chat_that_remembers_or_is_no_chat(source: str) -> None:
    assert rules(OPENAI + source) == set()


TOOLS = """
tools = [{"type": "function", "function": {"name": "find", "description": "Search the shop for a product by name.",
          "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}}]
"""
ASYNC = "import asyncio, json\nfrom openai import AsyncOpenAI\nclient = AsyncOpenAI()\n" + TOOLS + """
async def find(name):
    return "One left"
HANDLERS = {"find": find}
async def main():
    messages = [{"role": "user", "content": "hi"}]
    for step in range(20):
        reply = await client.chat.completions.create(model="gpt-6-luna", messages=messages, tools=tools, reasoning_effort="none")
        message = reply.choices[0].message
        messages.append(message)
        if not message.tool_calls:
            break
        for call in message.tool_calls:
            try:
                result = await find(**json.loads(call.function.arguments))
            except Exception as error:
                result = str(error)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
asyncio.run(main())
"""


@pytest.mark.parametrize(("old", "new", "found"), [
    ("", "", set()),
    ("await find(", "find(", {"missing-await"}),
    ("await find(", "HANDLERS[call.function.name](", {"missing-await"}),
    ("await find(", "await HANDLERS[call.function.name](", set()),
    ("asyncio.run(main())", "main()", {"missing-await"}),
    ("asyncio.run(main())", "job = main()\nasyncio.run(job)", set()),
    ("result = await find(**json.loads(call.function.arguments))",
     "result = find(**json.loads(call.function.arguments))\n                result = await result", set()),
    ("result = await find(**json.loads(call.function.arguments))",
     "result = (await asyncio.gather(find(**json.loads(call.function.arguments))))[0]", set()),
])
def test_async_tools(old: str, new: str, found: set[str]) -> None:
    assert old in ASYNC
    assert rules(ASYNC.replace(old, new) if old else ASYNC) == found


def test_what_to_write_for_a_forgotten_await() -> None:
    inside = check_source(ASYNC.replace("await find(", "find(")).findings[0]
    outside = check_source(ASYNC.replace("asyncio.run(main())", "main()")).findings[0]
    assert "`await find(...)`" in inside.fix and "text like" in inside.why
    assert "`asyncio.run(main())`" in outside.fix and "does nothing" in outside.why


METHODS = OPENAI + TOOLS + """
class Agent:
    def find(self, name):
        return "One left"
    def run(self, messages):
        for step in range(20):
            reply = client.chat.completions.create(model="gpt-6-luna", messages=messages, tools=tools, reasoning_effort="none")
            message = reply.choices[0].message
            messages.append(message)
            if not message.tool_calls:
                return message.content
            for call in message.tool_calls:
                try:
                    work = getattr(self, call.function.name)
                    result = work(**json.loads(call.function.arguments))
                except Exception as error:
                    result = str(error)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
"""


@pytest.mark.parametrize(("old", "new", "found"), [
    ("", "", set()),
    ("def find(self, name)", "def find(self, product)", {"tool-mismatch"}),
    ('return "One left"', 'return {"left": 1}', {"result-not-text"}),
    ("call.function.name)", "'other')", set()),
])
def test_tools_that_are_methods(old: str, new: str, found: set[str]) -> None:
    assert old in METHODS
    assert rules(METHODS.replace(old, new) if old else METHODS) == found


@pytest.mark.parametrize(("answer", "found"), [
    ("'Sunny'", {"result-not-text"}),
    ("weather(**call.args)", {"result-not-text"}),
    ("[1, 2]", {"result-not-text"}),
    ("{'result': 'Sunny'}", set()),
    ("other(call)", set()),
])
@pytest.mark.parametrize("maker", ["types.Part.from_function_response", "types.FunctionResponse"])
def test_gemini_wants_a_dict(answer: str, found: set[str], maker: str) -> None:
    source = f"""
    from google import genai
    from google.genai import types
    client = genai.Client()
    def weather(city):
        return "Sunny in " + city
    reply = client.models.generate_content(model="gemini-3.6-flash", contents="hi")
    parts = [{maker}(name=call.name, response={answer}) for call in reply.function_calls or []]
    """
    assert rules(source) == found


def test_a_streaming_loop_without_a_limit() -> None:
    source = """
    import anthropic
    client = anthropic.Anthropic()
    messages = []
    while True:
        with client.messages.stream(model="claude-sonnet-5-6", max_tokens=9, messages=messages) as stream:
            final = stream.get_final_message()
        if final.stop_reason != "tool_use":
            break
    """
    assert rules(source) == {"endless-loop"}


@pytest.mark.parametrize("before, content", [
    ("", "str(everything_so_far())"),
    ("context = store.search(question)\n", "context + question"),
    ("", "f'{chat_history} {question}'"),
    ("text += question\n", "text"),
])
def test_a_chat_that_gets_its_memory_from_elsewhere(before: str, content: str) -> None:
    sent = f"=[{{'role': 'user', 'content': {content}}}])"
    source = forever("question = input()\n" + before + ASK.replace("=messages)", sent) + SHOW)
    assert rules(OPENAI + source) == set()


def test_a_chat_with_instructions_still_forgets() -> None:
    sent = "=[{'role': 'system', 'content': RULES.format(day='Friday')}, {'role': 'user', 'content': question.strip()}])"
    assert rules(OPENAI + forever("question = input()\n" + ASK.replace("=messages)", sent) + SHOW)) == {"no-memory"}
