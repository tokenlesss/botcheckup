"""botcheckup --fix: the changes that are certain."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from app_cases import CASES as APP_CASES
from more_cases import CASES as MORE_CASES
from step_cases import CASES as STEP_CASES

from botcheckup import check_source
from botcheckup._cli import main
from botcheckup._lessons import LESSONS
from botcheckup._project import Project
from botcheckup._repair import Repairs, mend, repair

OPENAI = "from openai import OpenAI\nclient = OpenAI()\n"
ASK = OPENAI + (
    "def ask(text):\n    messages = [{'role': 'user', 'content': text}]\n"
    "    return client.chat.completions.create(model='gpt-6-luna', messages=messages).choices[0].message.content or ''\n"
)
CLAUDE = "import anthropic\nclient = anthropic.Anthropic()\nHI = [{'role': 'user', 'content': 'Hi'}]\n"


def mended(source: str) -> Repairs:
    project = Project()
    project.add_source("agent.py", source)
    return mend(project, {"agent.py": source})


def after(source: str) -> str:
    return mended(source).after["agent.py"]


@pytest.mark.parametrize("before, line", [
    # settings
    (CLAUDE + "client.messages.create(model='claude-sonnet-5-6', messages=HI)",
     "client.messages.create(model='claude-sonnet-5-6', messages=HI, max_tokens=4000)"),
    (CLAUDE + "client.messages.create(\n    model='claude-sonnet-5-6',\n    messages=HI,\n)", "    max_tokens=4000,\n)"),
    (CLAUDE + "client.messages.create(\n    model='claude-sonnet-5-6',\n    messages=HI\n)", "    messages=HI,\n    max_tokens=4000\n)"),
    (CLAUDE + "client.messages.create(model='claude-sonnet-5-6', temperature=0, top_p=1, max_tokens=9000, messages=HI)",
     "client.messages.create(model='claude-sonnet-5-6', max_tokens=9000, messages=HI)"),
    (CLAUDE + "client.messages.create(\n    model='claude-sonnet-5-6',\n    temperature=0,  # exact\n    max_tokens=9000,\n    messages=HI,\n)",
     "    model='claude-sonnet-5-6',\n    max_tokens=9000,"),
    (CLAUDE + "client.messages.create(max_tokens=9000, messages=HI, model='claude-sonnet-5-6', thinking={'type': 'enabled', 'budget_tokens': 2000})",
     "model='claude-sonnet-5-6', thinking={\"type\": \"adaptive\"})"),
    # the key
    ("from dotenv import load_dotenv\n" + OPENAI + "load_dotenv()\nprint(client)\n",
     "from openai import OpenAI\nload_dotenv()\nclient = OpenAI()\nprint(client)\n"),
    ("from openai import OpenAI\nclient = OpenAI(api_key='OPENAI_API_KEY')",
     "import os\nfrom openai import OpenAI\nclient = OpenAI(api_key=os.environ[\"OPENAI_API_KEY\"])"),
    ("import os\nfrom openai import OpenAI\nclient = OpenAI(api_key='OPENAI_API_KEY')", "import os\nfrom openai import OpenAI\nclient"),
    ('"""My agent."""\nfrom __future__ import annotations\nfrom openai import OpenAI\nclient = OpenAI(api_key="OPENAI_API_KEY")',
     "annotations\nimport os\nfrom openai"),
    # functions
    (ASK + "def write(topic):\n    print(ask(topic))  # the story\nstory = write('bees')\nprint(ask(story))",
     "    return ask(topic)  # the story\n"),
    (ASK + "from threading import Thread\nThread(target=ask(\"bees\")).start()", "Thread(target=ask, args=(\"bees\",)).start()"),
    (ASK + "count = 0\ndef answer(text):\n    \"\"\"Counts them.\"\"\"\n    count += 1\n    return ask(text)",
     "    \"\"\"Counts them.\"\"\"\n    global count\n    count += 1"),
    (ASK + "class Bot:\n    def talk( text):\n        return ask(text)\nbob = Bot()\nbob.talk('Hi')", "    def talk( self, text):"),
    (ASK + "class Bot:\n    def talk():\n        return ask('Hi')\nbob = Bot()\nbob.talk()", "    def talk(self):"),
    # words
    (ASK + "word = input('> ')\nif word == 'stop' or 'don\\'t':\n    print(ask(word))", "if word in (\"stop\", \"don't\"):"),
    (ASK + "topic = input('> ')\nprint(client.responses.create(model='gpt-6-luna', input='Tell me about {topic}').output_text)",
     "input=f'Tell me about {topic}'"),
    # replies
    (OPENAI + "r = client.chat.completions.create(model='gpt-6-luna', messages=[])\nprint(r['choices'][0]['message']['content'])",
     "print(r.choices[0].message.content)"),
])
def test_a_certain_fix(before: str, line: str) -> None:
    fixed = after(before)
    assert line in fixed and not [f for f in check_source(fixed).findings if f.level == "breaks"]


@pytest.mark.parametrize("source", [
    ASK + "topic = 'bees'\nprint(client.responses.create(model='gpt-6-luna', input='Is {topic} ' 'spelled {topic}?').output_text)",  # two texts
    ASK + "topic = 'bees'\nprint(client.responses.create(model='gpt-6-luna', input='{\"a\": 1} {topic}').output_text)",  # loose braces
    ASK + "word = input('> ')\nif word == 'stop' or 'quit' or len(word) > 9:\n    print(ask(word))",
    "client = 1\nprint(client)\n",
])
def test_what_it_leaves_alone(source: str) -> None:
    assert after(source) == source


def test_arguments_are_read_once_when_nothing_needs_the_text() -> None:
    lesson = LESSONS["text-arguments"]
    fixed = after(lesson.whole("args = call.function.arguments\ntext = args['city'] + args['city']\n"))
    assert "args = json.loads(call.function.arguments)" in fixed and "text = args['city'] + args['city']" in fixed
    fixed = after(lesson.whole("args = call.function.arguments\ntext = args['city']\nprint(json.loads(args))\n"))
    assert "args = call.function.arguments" in fixed and "text = json.loads(args)['city']" in fixed


def test_a_fix_that_would_make_it_worse() -> None:
    source = OPENAI + "r = client.chat.completions.create(model='gpt-6-luna', messages=[])\nprint(r.usage['total_tokens'], r.usage.input_tokens)\n"
    result = mended(source)  # with the first one gone, the second would show up
    assert result.after["agent.py"] == source and any(f.fixable for f in result.left.findings)


def lessons_and_cases() -> list[str]:
    found = [lesson.whole(code) for lesson in LESSONS.values() if not lesson.beside for code in (lesson.before, lesson.after)]
    return found + [code for case in MORE_CASES + APP_CASES + STEP_CASES for code in case[1:3]]


@pytest.mark.usefixtures("today")
@pytest.mark.parametrize("source", lessons_and_cases())
def test_nothing_gets_worse(source: str) -> None:
    result = mended(source)
    fixed = result.after["agent.py"]
    compile(fixed, "agent.py", "exec", dont_inherit=True)
    assert (fixed == source) is not result.done
    assert len(result.left.findings) <= len(check_source(source).findings)
    assert after(fixed) == fixed  # once is enough


@pytest.mark.usefixtures("today")
def test_a_gone_model_in_every_place() -> None:
    project = Project()
    texts = {
        "app.py": ASK.replace("gpt-6-luna", "gpt-4") + "MODEL = 'gpt-4'\nprint(ask('Hi'), MODEL)\n",
        "other.py": OPENAI + "MODEL = 'gpt-4'\nOLD_MODEL = 'gpt-4'  # botcheckup: ignore\n",
    }
    for name, text in texts.items():
        project.add_source(name, text)
    result = mend(project, texts)
    assert [f.rule for f in result.done] == ["gone-model"] and result.files == ["app.py", "other.py"]
    assert "'gpt-4'" not in result.after["app.py"] and result.after["other.py"].count("'gpt-4'") == 1


# ---- files

BEFORE = "# é\nimport anthropic\nclient = anthropic.Anthropic()\nHI = []\nclient.messages.create(model='claude-sonnet-5-6', messages=HI)\n"


@pytest.mark.parametrize("coding, newline", [("utf-8", "\n"), ("utf-8", "\r\n"), ("utf-8-sig", "\r\n"), ("latin-1", "\n")])
def test_a_file_keeps_its_ways(coding: str, newline: str, tmp_path: Path) -> None:
    head = "# coding: latin-1\n" if coding == "latin-1" else ""
    path = tmp_path / "agent.py"
    path.write_bytes((head + BEFORE).replace("\n", newline).encode(coding))
    assert len(repair([path], write=True).done) == 1
    right = (head + BEFORE).replace("messages=HI)", "messages=HI, max_tokens=4000)").replace("\n", newline)
    assert path.read_bytes() == right.encode(coding)


def test_letters_that_take_more_room(tmp_path: Path) -> None:
    source = CLAUDE + "print('日本 ü', client.messages.create(model='claude-sonnet-5-6', messages=HI))\n"
    assert "print('日本 ü', client.messages.create(model='claude-sonnet-5-6', messages=HI, max_tokens=4000))" in after(source)


def test_command(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    file, other = tmp_path / "agent.py", tmp_path / "other.py"
    file.write_text(BEFORE, encoding="utf-8")
    other.write_text("print('hello')\n", encoding="utf-8")
    assert main([]) == 1 and "botcheckup --diff" in capsys.readouterr().out
    assert main(["--diff"]) == 0
    out = capsys.readouterr().out
    assert "agent.py: this can be fixed" in out and "Claude needs `max_tokens`" in out and "other.py" not in out
    assert "+client.messages.create(model='claude-sonnet-5-6', messages=HI, max_tokens=4000)" in out
    assert file.read_text(encoding="utf-8") == BEFORE and "Nothing is changed yet" in out
    assert main(["--fix"]) == 0
    out = capsys.readouterr().out
    assert "agent.py: fixed" in out and "Now run your agent once" in out and "more" not in out
    assert "max_tokens=4000" in file.read_text(encoding="utf-8")
    assert main(["--fix"]) == 0 and "Nothing wrong that I can see" in capsys.readouterr().out
    file.write_text(LESSONS["tool-crash"].whole(LESSONS["tool-crash"].before), encoding="utf-8")
    assert main(["--fix"]) == 1
    assert re.search(r"nothing here that I can fix by myself. 1 thing needs you", capsys.readouterr().out)


def test_a_notebook_stays_as_it_is(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file = tmp_path / "agent.ipynb"
    file.write_text(json.dumps({"cells": [{"cell_type": "code", "source": BEFORE}]}), encoding="utf-8")
    text = file.read_text(encoding="utf-8")
    assert not repair([file], write=True).done and file.read_text(encoding="utf-8") == text
