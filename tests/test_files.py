"""File names that hide a package, files that go to a model or come from it, and values of the wrong kind."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from botcheckup import check, check_source

OPENAI = "from openai import OpenAI\nclient = OpenAI()\n"
ASK = "client.chat.completions.create(model='gpt-6-luna', messages=[{'role': 'user', 'content': %s}])"
CLAUDE = "import anthropic\nclient = anthropic.Anthropic()\n"


def of(name: str, source: str) -> list[Any]:
    return [f for f in check_source(source).findings if f.rule == name]


# ---- a file with the name of a package

@pytest.mark.parametrize("files, hidden", [
    ({"openai.py": OPENAI + ASK % "'Hi'"}, "openai.py"),
    ({"openai.py": "KEY = 'x'\n", "main.py": OPENAI}, "openai.py"),
    ({"openai.py": "class OpenAI:\n    pass\n", "main.py": OPENAI}, None),  # made on purpose
    ({"openai.py": "from fake_ai import *\n", "main.py": OPENAI}, None),
    ({"calendar.py": "x = 1\n", "main.py": OPENAI}, "calendar.py"),
    ({"calendar.py": "x = 1\n", "main.py": "print('hi')\n"}, None),
    ({"notes.py": "x = 1\n", "main.py": OPENAI}, None),
    ({"agents/__init__.py": "", "agents/writer.py": "x = 1\n", "main.py": "from agents import Agent, Runner\n"}, "agents/"),
    ({"agents/__init__.py": "from .writer import Agent\n", "main.py": "from agents import Agent\n"}, None),
    ({"agents/writer.py": "x = 1\n", "main.py": "from agents import Agent\n"}, None),  # no __init__.py: the package wins
    ({"app/__init__.py": "", "app/openai.py": OPENAI}, None),  # that's app.openai
    ({"main.py": "from providers.openai import ask\n", "providers/openai.py": OPENAI}, None),
    ({"main.py": "x = 1\n", "tools/openai.py": OPENAI}, None),  # not started, as far as this shows
    ({"main.py": "x = 1\n", "tools/openai.py": OPENAI + "if __name__ == '__main__':\n    print(1)\n"}, "openai.py"),
    ({"src/crewai/__init__.py": "from crewai import Agent\n"}, None),  # a part of something bigger
    ({"openai.py": OPENAI, "main.py": "from .openai import client\n"}, None),
])
def test_a_file_that_hides_a_package(
    files: dict[str, str], hidden: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, source in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(source)
    for start, path in ((tmp_path, "."), (tmp_path.parent, tmp_path.name), (tmp_path.parent, str(tmp_path))):
        monkeypatch.chdir(start)
        found = [f for f in check(path).findings if f.rule == "same-name"]
        assert len(found) == bool(hidden) and (not hidden or f"`{hidden}`" in found[0].title), found


# ---- files for a model

HEAR = "client.audio.transcriptions.create(model='gpt-transcribe', file=%s)"


@pytest.mark.parametrize("source, title, fix", [
    (OPENAI + HEAR % "'a.mp3'", "This is the name of a file, and not the file", "`file=open('a.mp3', \"rb\")`"),
    (OPENAI + "path = input('File: ')\n" + HEAR % "path", "This is the name of a file, and not the file", "open(path, \"rb\")"),
    (OPENAI + "client.images.edit(image='a.png', prompt='x')", "This is the name of a file, and not the file", "`image=open("),
    (CLAUDE + "client.files.upload(file=f'{name}.pdf')", "This is the name of a file, and not the file", "rb"),
    (OPENAI + HEAR % "open('a.mp3')", "This file is opened as text", "`open('a.mp3', \"rb\")`"),
    (OPENAI + "with open('a.mp3', 'r') as f:\n    " + HEAR % "f", "This file is opened as text", "rb"),
    (OPENAI + HEAR % "open('a.mp3', 'rb')", None, ""),
    (OPENAI + "with open('a.mp3', mode='rb') as f:\n    " + HEAR % "f", None, ""),
    (OPENAI + "from pathlib import Path\n" + HEAR % "Path('a.mp3')", None, ""),
    (OPENAI + "def hear(file):\n    return " + HEAR % "file", None, ""),
    ("from google import genai\nclient = genai.Client()\nclient.files.upload(file='a.pdf')", None, ""),  # it opens the file
])
def test_the_name_of_a_file(source: str, title: str | None, fix: str) -> None:
    found = of("wrong-argument", source)
    assert [f.title for f in found] == ([title] if title else [])
    assert not found or fix in found[0].fix


# ---- files from a model

DRAW = "client.images.generate(model='gpt-image-2.6-flare', prompt='A fox'%s)"
SAY = "client.audio.speech.create(model='gpt-4o-mini-tts', voice='alloy', input='Hi')"


@pytest.mark.parametrize("source, title", [
    (OPENAI + "picture = " + DRAW % "" + "\nprint(picture.data[0].url)", "The picture isn't at an address"),
    (OPENAI + "print(" + DRAW % "" + ".data[0].url)", "The picture isn't at an address"),
    (OPENAI.replace("OpenAI", "AsyncOpenAI") + "async def draw():\n    r = await " + DRAW % "" + "\n    return r.data[0].url",
     "The picture isn't at an address"),
    (OPENAI + "picture = " + DRAW % "" + "\nprint(picture.data[0].b64_json)", None),
    (OPENAI.replace("OpenAI()", "OpenAI(base_url='https://api.together.xyz/v1')") + "print(" + DRAW % "" + ".data[0].url)", None),
    (OPENAI + DRAW % ", response_format='b64_json'", "Today's picture models don't take `response_format`"),
    (OPENAI + "speech = " + SAY + "\nopen('a.mp3', 'wb').write(speech)", "This isn't the sound itself"),
    (OPENAI + "with open('a.mp3', 'wb') as f:\n    f.write(" + SAY + ")", "This isn't the sound itself"),
    (OPENAI + "speech = " + SAY + "\nopen('a.mp3', 'wb').write(speech.content)", None),
    (OPENAI + SAY + ".write_to_file('a.mp3')", None),
])
def test_what_comes_back(source: str, title: str | None) -> None:
    assert [f.title for f in of("wrong-reply", source)] == ([title] if title else [])


@pytest.mark.usefixtures("today")
@pytest.mark.parametrize("call, rule, words", [
    (DRAW % "", None, ""),
    ("client.images.generate(model='dall-e-3', prompt='A fox')", "gone-model", "`data[0].b64_json`"),
    ("client.images.generate(model='gpt-image-1', prompt='A fox')", "gone-model", "`gpt-image-2.6-flare`"),
    (HEAR.replace("gpt-transcribe", "whisper-1") % "sound", "leaving-model", "`gpt-transcribe`"),
    (SAY, "leaving-model", "Realtime API"),
])
def test_picture_and_sound_models(call: str, rule: str | None, words: str) -> None:
    found = [f for f in check_source(OPENAI + call).findings if f.rule in ("gone-model", "leaving-model")]
    assert [f.rule for f in found] == ([rule] if rule else [])
    assert not found or words in found[0].fix


# ---- the file with the key

@pytest.mark.parametrize("line, never", [("load_dotenv", True), ("load_dotenv()", False), ("print(load_dotenv)", False)])
def test_load_dotenv_without_its_brackets(line: str, never: bool) -> None:
    found = of("late-key", f"from dotenv import load_dotenv\n{line}\n" + OPENAI)
    assert bool(found) is never and (not never or found[0].title == "`load_dotenv` never runs")


def test_the_key_in_the_place_of_its_name() -> None:
    key = "sk-proj-" + "Qm8vT2kLw9ZrN4xYb7HcJ5pD"
    found = of("key-in-code", f"import os\nkey = os.getenv('{key}')")
    assert "the name of that variable" in found[0].fix and key not in str(found)
    assert "os.environ" in of("key-in-code", f"key = '{key}'")[0].fix


# ---- values of the wrong kind

@pytest.mark.parametrize("value, fix", [
    ("'1000'", "`max_tokens=1000`"),
    ("os.getenv('LIMIT')", "`max_tokens=int(os.getenv('LIMIT'))`"),
    ("os.environ['LIMIT']", "int("),
    ("input('How long? ')", "int("),
    ("LIMIT", "int(LIMIT)"),
    ("int(os.getenv('LIMIT', 1000))", None),
    ("1000", None),
    ("limit", None),
])
def test_a_number_that_is_text(value: str, fix: str | None) -> None:
    source = "import os\nLIMIT = os.getenv('LIMIT', 4000)\n" + CLAUDE + (
        f"client.messages.create(model='claude-sonnet-5-6', max_tokens={value}, messages=messages)"
    )
    found = of("wrong-argument", source)
    assert bool(found) is bool(fix) and (not fix or fix in found[0].fix)


CHAT = OPENAI + "messages = [{'role': 'system', 'content': 'Be kind.'}]\n"
SEND = "client.chat.completions.create(model='gpt-6-luna', messages=%s)"


@pytest.mark.parametrize("sent, single", [
    ("messages[-1]", True), ("messages[0]", True), ("messages[-1:]", False), ("messages", False), ("chats[0]", False),
    ("messages[user]", False),
])
def test_one_message_for_the_list(sent: str, single: bool) -> None:
    assert ("This sends one message, and not the list" in [f.title for f in of("wrong-message", CHAT + SEND % sent)]) is single


TOOL = """
import json, os, uuid
from datetime import date, datetime
import anthropic
client = anthropic.Anthropic()
def look(city):
    BODY
TOOLS = [{"name": "look", "description": "Look up what there is to know about a city.",
          "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
HANDLERS = {"look": look}
def run(block):
    try:
        text = DUMP
    except KeyError as error:
        text = str(error)
    return {"type": "tool_result", "tool_use_id": block.id, "content": text}
client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
"""
DUMP = "json.dumps(look(**block.input))"


@pytest.mark.parametrize("body, dump, title", [
    ("return {'time': datetime.now()}", DUMP, "JSON has no way to write a date"),
    ("return {'day': [date.today()]}", DUMP, "JSON has no way to write a date"),
    ("found = {'names': {city, 'Oslo'}}\n    return found", DUMP, "JSON has no way to write a set"),
    ("return {'id': uuid.uuid4()}", "json.dumps(HANDLERS[block.name](**block.input))", "JSON has no way to write a UUID"),
    ("return {'id': 1}", "json.dumps({'day': date.today()})", "JSON has no way to write a date"),
    ("return {'time': datetime.now()}", "json.dumps(look(**block.input), default=str)", None),
    ("return {'time': datetime.now()}", "str(look(**block.input))", None),
    ("return {'time': datetime.now().isoformat()}", DUMP, None),
    ("found = {'names': set()}\n    found['names'] = list(found['names'])\n    return found", DUMP, None),
])
def test_what_json_cannot_hold(body: str, dump: str, title: str | None) -> None:
    source = TOOL.replace("BODY", body).replace("DUMP", dump)
    assert [f.title for f in of("result-not-text", source)] == ([title] if title else [])


# ---- values that live too long

ALIAS = OPENAI + """
START = [{"role": "system", "content": "You are a teacher."}]
def ask(question):
    messages = START
    messages.append({"role": "user", "content": question})
    return client.chat.completions.create(model="gpt-6-luna", messages=messages)
"""


@pytest.mark.parametrize("source, shared", [
    (ALIAS, True),
    (ALIAS.replace("= START\n", "= START.copy()\n"), False),
    (ALIAS.replace("= START\n", "= [*START]\n"), False),
    (ALIAS.replace("    messages.append(", "    messages = messages + [").replace("question})", "question}]"), False),
    (ALIAS.replace("def ask(question)", "def ask(question, START)"), False),
])
def test_a_second_name_for_the_same_list(source: str, shared: bool) -> None:
    assert bool(of("shared-memory", source)) is shared


BOT = """
from datetime import date
import discord
from openai import AsyncOpenAI
ai = AsyncOpenAI()
SYSTEM = f"Today is {date.today()}."
bot = discord.Client(intents=discord.Intents.default())
@bot.event
async def on_message(message):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": message.content}]
    reply = await ai.chat.completions.create(model="gpt-6-luna", messages=messages)
"""


@pytest.mark.parametrize("source, old", [
    (BOT, True),
    (BOT.replace("{date.today()}", "{date.today():%d %B %Y}"), True),
    (BOT.replace("{date.today()}", "a good day"), False),
    (BOT.replace("messages = [", f"{'SYSTEM = f'}'Today is {{date.today()}}.'\n    messages = [").replace(
        'SYSTEM = f"Today is {date.today()}."\n', ""), False),
    ("from datetime import date\n" + OPENAI + "SYSTEM = f'Today is {date.today()}'\n" + ASK % "SYSTEM", False),
])
def test_the_date_of_a_bot(source: str, old: bool) -> None:
    assert bool(of("no-date", source)) is old


# ---- running an answer

ANSWER = OPENAI + "import json, subprocess\nanswer = " + ASK % "input('Task: ')" + ".choices[0].message.content or ''\n"


@pytest.mark.parametrize("code, risky", [
    ("eval(answer)", True),
    ("exec(answer.split('```')[1].removeprefix('python'))", True),
    ("command = answer.strip()\nsubprocess.run(command, shell=True)", True),
    ("json.loads(answer)", False),
    ("subprocess.run(['say', answer])", False),
    ("print(answer)\nif input('Run it? ') == 'y':\n    exec(answer)", False),
    ("print(answer)\nsure = input('Run it? ')\nif sure != 'y':\n    raise SystemExit\nexec(answer)", False),
    ("eval('1 + 1')", False),
])
def test_an_answer_that_is_run(code: str, risky: bool) -> None:
    assert bool(of("runs-anything", ANSWER + code)) is risky
