"""Everyday habits that go wrong in an agent: waiting, hiding errors, and counting on exact words."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from botcheckup import check_source

START = "from openai import AsyncOpenAI, OpenAI\nclient = OpenAI()\n"
ASK = "client.responses.create(model='gpt-6-luna', input=%s)"


def of(name: str, source: str) -> list[Any]:
    return [f for f in check_source(source).findings if f.rule == name]


# ---- everyone waits for one answer

FASTAPI = "import asyncio, time, requests\nfrom fastapi import FastAPI\n" + START + """app = FastAPI()
def think(question):
    return %s.output_text

@app.get('/ask')
async def ask(question: str):
    text = HERE
    return {'answer': text}
""" % (ASK % "question")
DISCORD = "import discord, time\n" + START + """bot = discord.Client(intents=discord.Intents.default())
@bot.event
async def on_message(message):
    if message.author == bot.user:
        return
    reply = %s
    await message.channel.send(reply.output_text[:2000])
""" % (ASK % "message.content")
GATHER = """import asyncio, time
async def ask(question):
    HERE
    return question
async def main():
    print(await asyncio.gather(*[ask(n) for n in range(5)]))
asyncio.run(main())
"""


@pytest.mark.parametrize("source, fix", [
    (FASTAPI.replace("HERE", ASK % "question"), "Use `AsyncOpenAI()` for `client`, and write `await client.responses.create(...)`."),
    (FASTAPI.replace("HERE", "think(question)"), "Write `await asyncio.to_thread(think, question)`, which waits in another thread."),
    (FASTAPI.replace("HERE", "requests.get(question, timeout=20).text"),
     "Write `await asyncio.to_thread(requests.get, question, timeout=20)`, which waits in another thread."),
    (FASTAPI.replace("HERE", "time.sleep(2)"), "Write `await asyncio.sleep(2)`."),
    (FASTAPI.replace("HERE", "await asyncio.to_thread(think, question)"), None),
    (FASTAPI.replace("HERE", "await asyncio.sleep(2)"), None),
    (FASTAPI.replace("HERE", "question.upper()"), None),
    (FASTAPI.replace("async def", "def").replace("HERE", ASK % "question"), None),  # FastAPI gives it a thread
    (FASTAPI.replace("client = OpenAI", "client = AsyncOpenAI").replace("HERE", "await " + ASK % "question"), None),
    (DISCORD, "Use `AsyncOpenAI()` for `client`, and write `await client.responses.create(...)`."),
    (DISCORD.replace("client = OpenAI()", "from helpers import client"), None),
    (DISCORD.replace("client = OpenAI()", "import litellm").replace(ASK % "message.content",
     "litellm.completion(model='gpt-6-luna', messages=[{'role': 'user', 'content': message.content}]).choices[0].message")
     .replace("reply.output_text", "(reply.content or '')"), "Write `await litellm.acompletion(...)`."),
    (GATHER.replace("HERE", "time.sleep(1)"), "Write `await asyncio.sleep(1)`."),
    (GATHER.replace("HERE", "await asyncio.sleep(1)"), None),
    (GATHER.replace("HERE", "time.sleep(1)").replace("asyncio.gather(*[ask(n) for n in range(5)])", "ask(1)"), None),
])
def test_everyone_waits(source: str, fix: str | None) -> None:
    assert [f.fix for f in of("everyone-waits", source)] == ([fix] if fix else [])


def test_gemini_has_a_second_client() -> None:
    source = DISCORD.replace(START, "from google import genai\nclient = genai.Client()\n").replace(
        ASK % "message.content", "client.models.generate_content(model='gemini-3.6-flash', contents=message.content)")
    (found,) = of("everyone-waits", source)
    assert found.fix == "Write `await client.aio.models.generate_content(...)`."


def test_who_waits_for_whom() -> None:
    async def sleeps() -> None:
        time.sleep(0.05)

    def run(wait: Callable[[], Awaitable[None]]) -> list[str]:
        order: list[str] = []

        async def ask(name: str) -> None:
            order.append(name)
            await wait()
            order.append(name)

        async def both() -> None:
            await asyncio.gather(ask("a"), ask("b"))

        asyncio.run(both())
        return order

    assert run(sleeps) == ["a", "a", "b", "b"]
    assert run(lambda: asyncio.sleep(0.05))[:2] == ["a", "b"]
    assert run(lambda: asyncio.to_thread(time.sleep, 0.05))[:2] == ["a", "b"]


# ---- Ctrl+C

CHAT = START + """messages = []
while True:
    try:
        messages.append({'role': 'user', 'content': input('> ')})
        reply = client.responses.create(model='gpt-6-luna', input=messages)
        messages += reply.output
        print(reply.output_text)
    except:
        print('Something went wrong')
"""


@pytest.mark.parametrize("source, stuck", [
    (CHAT, True),
    (CHAT.replace("except:", "except BaseException as error:"), True),
    (CHAT.replace("except:", "except Exception:"), False),
    (CHAT.replace("    except:", "    except KeyboardInterrupt:\n        break\n    except:"), False),
    (CHAT.replace("print('Something went wrong')", "break"), False),
    (CHAT.replace("print('Something went wrong')", "sys.exit(1)"), False),
    (CHAT.replace("    try:\n        messages", "    question = input('> ')\n    try:\n        messages").replace(
        "input('> ')})", "question})"), False),  # Ctrl+C works while it waits for you
    (CHAT.replace("while True:", "for turn in range(9):"), False),
])
def test_ctrl_c(source: str, stuck: bool) -> None:
    found = [f for f in of("endless-loop", source) if "Ctrl+C" in f.title]
    assert bool(found) is stuck


# ---- an error that nobody hears about

HIDDEN = START + "def ask(question):\n    try:\n        return %s.output_text\n    except Exception:\n        pass\n" % (ASK % "question")


@pytest.mark.parametrize("source, hidden", [
    (HIDDEN, True),
    (HIDDEN.replace("Exception:", "Exception as error:"), True),
    (HIDDEN.replace("pass", "return None"), True),
    (HIDDEN.replace("pass", "return ''"), True),
    (HIDDEN.replace("except Exception:", "except:"), True),
    (HIDDEN.replace("pass", "return False"), False),  # is the service there?
    (HIDDEN.replace("pass", "return 'No answer'"), False),
    (HIDDEN.replace("pass", "pass  # the summary is only a bonus"), False),
    (HIDDEN.replace("Exception:", "ValueError:"), False),
    (HIDDEN.replace("Exception:\n", "Exception as error:\n        print(error)\n"), False),
    (HIDDEN.replace(ASK % "question", "open(question)"), False),
])
def test_a_hidden_error(source: str, hidden: bool) -> None:
    assert bool(of("hidden-error", source)) is hidden


# ---- exact words

SPAM = START + "reply = " + ASK % "'Is this spam? Answer yes or no. ' + mail" + "\nanswer = reply.output_text\n"


@pytest.mark.parametrize("source, fix", [
    (SPAM + "if answer == 'yes':\n    pass", '"yes" in answer.lower()'),
    (SPAM + "if answer.strip().lower() != 'yes':\n    pass", '"yes" not in answer.lower()'),
    (SPAM + "if reply.output_text in ('yes', 'Yes'):\n    pass", '"yes" in reply.output_text.lower()'),
    (SPAM + "if answer in ('yes', 'sure'):\n    pass", "any(word in answer.lower() for word in ('yes', 'sure'))"),
    (SPAM + "score = int(answer)", 'int(re.search(r"\\d+", answer)[0])'),
    (SPAM + "score = float(answer.strip())", 'float(re.search(r"[\\d.]+", answer)[0])'),
    (SPAM + "if 'yes' in answer.lower():\n    pass", None),
    (SPAM + "if answer == '':\n    pass", None),
    (SPAM + "if answer.startswith('yes'):\n    pass", None),
    (SPAM + "assert answer == 'yes'", None),
    (SPAM + "try:\n    score = int(answer)\nexcept ValueError:\n    score = 0", None),
    (SPAM.replace("Answer yes", "Answer only yes") + "if answer == 'yes':\n    pass", None),
    (SPAM.replace("Answer yes", "Answer only YES") + "if answer == 'Yes':\n    pass", '"yes" in answer.lower()'),
    (SPAM.replace("input=", "text={'format': FORM}, input=") + "if answer == 'yes':\n    pass", None),
    (SPAM + "if question == 'yes':\n    pass", None),
])
def test_exact_words(source: str, fix: str | None) -> None:
    found = of("exact-answer", source)
    assert bool(found) is bool(fix)
    assert not fix or fix in found[0].fix


# ---- today's date

EVENT = """TOOLS = [{'type': 'function', 'name': 'add_event', 'description': 'Add one event to the calendar.',
          'parameters': {'type': 'object', 'properties': {'title': {'type': 'string'}, 'date': {'type': 'string'}}}}]
"""
CALENDAR = START + EVENT + (ASK % "question").replace("input", "tools=TOOLS, input")


@pytest.mark.parametrize("source, guess", [
    (CALENDAR, True),
    (CALENDAR.replace("'date'", "'due_date'"), True),
    (CALENDAR.replace("'date'", "'color'"), False),
    (CALENDAR.replace("input=question", "input=f'Today is {date.today()}. {question}'"), False),
    (CALENDAR + "\nprint(datetime.now())", False),
    (CALENDAR.replace("TOOLS = [", "TOOLS = [{'type': 'function', 'name': 'get_current_time', 'description': 'Say what time it is.', "
                      "'parameters': {'type': 'object', 'properties': {}}}, "), False),
    ("from fastmcp import FastMCP\nmcp = FastMCP('calendar')\n@mcp.tool()\ndef add_event(title: str, date: str) -> str:\n"
     "    \"\"\"Add one event to the calendar of the user.\"\"\"\n    return 'Added'\n", False),
])
def test_todays_date(source: str, guess: bool) -> None:
    assert bool(of("no-date", source)) is guess


# ---- if answer == "exit" or "quit"

@pytest.mark.parametrize("test, right", [
    ("word == 'exit' or 'quit'", 'word in ("exit", "quit")'),
    ("word == 'exit' or word == 'stop' or 'quit'", 'word in ("exit", "stop", "quit")'),
    ("word != 'yes' or word != 'no'", 'word not in ("yes", "no")'),
    ("word == 'exit' or word == 'quit'", None),
    ("word != 'yes' and word != 'no'", None),
    ("word != 'yes' or other != 'no'", None),
    ("word in ('exit', 'quit')", None),
    ("word == 'exit' or not word", None),
])
def test_always_true(test: str, right: str | None) -> None:
    for start in ("if", "while"):
        found = of("always-true", f"{start} {test}:\n    print('Bye')")
        assert bool(found) is bool(right)
        assert not right or f"`{right}`" in found[0].fix
    if right:
        words = ["exit", "quit", "stop", "yes", "no", "hello"]
        assert all(eval(test, {"word": word}) for word in words)
        assert not all(eval(right, {"word": word}) for word in words)


# ---- await, on a client that isn't async

@pytest.mark.parametrize("source, fix", [
    (START + "async def ask(question):\n    return await " + ASK % "question", "Use `AsyncOpenAI()` for `client`"),
    ("from openai import AsyncOpenAI\nclient = AsyncOpenAI()\nasync def ask(question):\n    return await " + ASK % "question", None),
    ("from helpers import client\nasync def ask(question):\n    return await " + ASK % "question", None),
    ("import ollama\nasync def ask(messages):\n    return await ollama.chat(model='qwen3.5:4b', messages=messages)",
     "Write `await ollama.AsyncClient().chat(...)`."),
])
def test_nothing_to_wait_for(source: str, fix: str | None) -> None:
    found = [f for f in of("wrong-reply", source) if "`await`" in f.title]
    assert bool(found) is bool(fix)
    assert not fix or fix in found[0].fix
