"""Mistakes that take two files. Python itself says whether the broken ones really stop, with a pretend openai package."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from botcheckup import Finding, check
from botcheckup._cli import main

LLM = '''from openai import OpenAI

client = OpenAI()


def ask(prompt, system="Be kind", *, short=False):
    return client.responses.create(model="gpt-6-luna", instructions=system, input=prompt).output_text


def strict(prompt, system):
    return client.responses.create(model="gpt-6-luna", instructions=system, input=prompt).output_text
'''
PRETEND = '''class OpenAI:
    def __init__(self, api_key=None):
        self.responses = self
        self.output_text = "Hello"
    def create(self, **given):
        return self
'''


def write(folder: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")


def of(rule: str, folder: Path) -> list[Finding]:
    report = check(folder)
    assert not report.unfinished and not report.unreadable
    return [f for f in report.findings if f.rule == rule]


def runs(folder: Path, away: Path) -> str:
    """Start main.py with a pretend openai package. Gives "" when it gets to the end, or the name of the error."""
    write(away, {"openai/__init__.py": PRETEND})
    done = subprocess.run(
        [sys.executable, "-c", f"import runpy, sys; sys.path[:0] = [{str(folder)!r}, {str(away)!r}]; "
         f"runpy.run_path({str(folder / 'main.py')!r}, run_name='__main__')"],
        capture_output=True, text=True, timeout=60,
    )
    return "" if done.returncode == 0 else done.stderr.strip().splitlines()[-1].split(":")[0]


# ---- names that aren't there, files that wait for each other, and calls that don't fit

@pytest.mark.parametrize("files, error, title", [
    ({"main.py": "from llm import ask_ai\nprint(ask_ai('Hi'))\n"}, "ImportError", "`llm.py` has no `ask_ai`"),
    ({"main.py": "import llm\nprint(llm.ask_ai('Hi'))\n"}, "AttributeError", "`llm.py` has no `ask_ai`"),
    ({"main.py": "import llm as ai\nprint(ai.asks('Hi'))\n"}, "AttributeError", "`llm.py` has no `asks`"),
    ({"main.py": "from bot.tools import seek\n", "bot/__init__.py": "", "bot/tools.py": "def search(q): return q\n"},
     "ImportError", "`tools.py` has no `seek`"),
    ({"main.py": "import bot\n", "bot/__init__.py": "from .tools import seek\n",
      "bot/tools.py": "def search(q): return q\n"}, "ImportError", "`tools.py` has no `seek`"),
    ({"main.py": "from bot import nothing\n", "bot/__init__.py": ""}, "ImportError", "`__init__.py` has no `nothing`"),
    ({"main.py": "from agent import run\nrun()\n",
      "agent.py": "from tools import use\ndef ask(q):\n    return q\ndef run():\n    return use('x')\n",
      "tools.py": "from agent import ask\ndef use(q):\n    return ask(q)\n"},
     "ImportError", "`agent.py` and `tools.py` each need the other one first"),
    ({"main.py": "from llm import strict\nprint(strict('Hi'))\n"}, "TypeError", "`strict` needs `system` too"),
    ({"main.py": "import llm\nprint(llm.strict('Hi'))\n"}, "TypeError", "`strict` needs `system` too"),
    ({"main.py": "from llm import ask\nprint(ask('Hi', temperature=1))\n"}, "TypeError",
     "`ask` doesn't take `temperature`"),
    ({"main.py": "from llm import ask\nprint(ask('Hi', 'Be brief', True))\n"}, "TypeError",
     "`ask` gets 3 values, and takes 2"),
    ({"main.py": LLM + "print(strict(prompt='Hi'))\n"}, "TypeError", "`strict` needs `system` too"),
])
def test_python_stops_here(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, files: dict[str, str], error: str, title: str
) -> None:
    write(tmp_path, {"llm.py": LLM, **files})
    assert runs(tmp_path, tmp_path_factory.mktemp("away")) == error
    found = of("python-slip" if error == "TypeError" else "broken-import", tmp_path)
    assert [f.title for f in found] == [title] and (error in found[0].why)


@pytest.mark.parametrize("files", [
    {"main.py": "from llm import ask\nprint(ask('Hi'), ask('Hi', 'Be brief', short=True), ask(system='x', prompt='y'))\n"},
    {"main.py": "from llm import client, OpenAI\n"},
    {"main.py": "import llm\nllm.extra = 1\nprint(llm.extra, llm.__name__)\n"},
    {"main.py": "try:\n    from llm import ask_ai\nexcept ImportError:\n    from llm import ask as ask_ai\nask_ai('Hi')\n"},
    {"main.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from llm import Nothing\n"},
    {"main.py": "from bot import tools\ntools.search('x')\n", "bot/__init__.py": "", "bot/tools.py": "def search(q): return q\n"},
    {"main.py": "from bot import tools\ntools.search('x')\n", "bot/tools.py": "def search(q): return q\n"},
    {"main.py": "from bot import tests\n", "bot/__init__.py": "", "bot/tests/__init__.py": ""},  # it doesn't read tests
    {"main.py": "from more import ask\n", "more.py": "from llm import *\n"},
    {"main.py": "from more import a, b, c, d, e\n", "more.py": "if 1:\n    a = 1\nelse:\n    a = 2\nfor b in [1]:\n    pass\n"
     "with open(__file__) as c:\n    pass\n(d, e) = 1, 2\n"},
    {"main.py": "from more import anything\n", "more.py": "def __getattr__(name):\n    return 1\n"},
    {"main.py": "from more import x\n", "more.py": "globals()['x'] = 1\n"},
    # The import comes after what the other one wants, or in a function.
    {"main.py": "from agent import run\nrun()\n", "agent.py": "def ask(q):\n    return q\nfrom tools import use\n"
     "def run():\n    return use('x')\n", "tools.py": "from agent import ask\ndef use(q):\n    return ask(q)\n"},
    {"main.py": "from agent import run\nrun()\n", "agent.py": "from tools import use\ndef ask(q):\n    return q\n"
     "def run():\n    return use('x')\n", "tools.py": "def use(q):\n    from agent import ask\n    return ask(q)\n"},
    {"main.py": "from agent import run\nrun()\n", "agent.py": "from tools import use\ndef ask(q):\n    return q\n"
     "def run():\n    return use('x')\n", "tools.py": "import agent\ndef use(q):\n    return agent.ask(q)\n"},
    # Another function with that name, or one that takes anything
    {"main.py": "from llm import ask\ndef go(strict):\n    return strict('Hi')\ngo(ask)\n"},
    {"main.py": "import functools\nfrom llm import strict\nstrict = functools.partial(strict, system='x')\nstrict('Hi')\n"},
    {"main.py": "from llm import ask\ndef loose(q, **more):\n    return ask(q)\nloose('Hi', temperature=1)\n"},
    {"main.py": "from llm import ask\ndef many(*q):\n    return ask(q[0])\nmany('Hi', 1, 2)\n"},
    {"main.py": "from llm import strict\nboth = {'prompt': 'x', 'system': 'y'}\nstrict(**both)\nstrict(*both)\n"},
])
def test_python_gets_to_the_end(tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, files: dict[str, str]) -> None:
    write(tmp_path, {"llm.py": LLM, **files})
    assert runs(tmp_path, tmp_path_factory.mktemp("away")) == ""
    assert of("broken-import", tmp_path) == of("python-slip", tmp_path) == []


def test_a_folder_named_like_a_package(tmp_path: Path) -> None:
    """In a package, `from mcp.server import x` means the installed one, also next to a folder called mcp."""
    write(tmp_path, {
        "bot/__init__.py": "", "bot/client.py": "from mcp.server import Server\nfrom openai import OpenAI\nOpenAI()\n",
        "bot/mcp/__init__.py": "", "bot/mcp/server.py": "x = 1\n",
    })
    assert of("broken-import", tmp_path) == []


def test_it_names_the_one_that_is_there(tmp_path: Path) -> None:
    write(tmp_path, {"llm.py": LLM, "main.py": "from llm import stricter\nstricter('a', 'b')\n"})
    [found] = of("broken-import", tmp_path)
    assert "`strict`" in found.fix


def test_it_names_the_file_that_has_it(tmp_path: Path) -> None:
    write(tmp_path, {"llm.py": LLM, "tools.py": "def search(q):\n    return q\n", "main.py": "from llm import search\n"})
    [found] = of("broken-import", tmp_path)
    assert "`tools.py`" in found.fix


def test_a_part_of_a_package_isnt_missing(tmp_path: Path) -> None:
    """`from . import api` in client.py, and __init__.py starts with `from .client import run`"""
    write(tmp_path, {
        "bot/__init__.py": "from .client import run\n", "bot/api.py": LLM,
        "bot/client.py": "from . import api\n\ndef run():\n    return api.ask('Hi')\n", "main.py": "import bot\nbot.run()\n",
    })
    assert of("broken-import", tmp_path) == []


@pytest.mark.parametrize("name", ["groq", "livekit/plugins"])
def test_an_installed_package_with_the_name_of_a_folder(tmp_path: Path, name: str) -> None:
    """A plugin of `groq` in plugins/groq still means the installed one."""
    write(tmp_path, {
        "pyproject.toml": "", f"kit/plugins/{name}/__init__.py": "from .llm import ask\n", f"kit/plugins/{name}/llm.py":
        f"from {name.replace('/', '.')} import Something\n" + LLM,
    })
    assert of("broken-import", tmp_path) == []


# ---- prompts, chats, tools, searches and keys

ASKS = "from openai import OpenAI\n{more}\nclient = OpenAI()\n\ndef greet(name, day):\n" \
       "    return client.responses.create(model='gpt-6-luna', instructions={what}, input='Hi').output_text\n"
PROMPTS = 'SYSTEM = "You help {name}."\nBOTH = "You help {name} on {day}."\nOTHER = "Write to {somebody}."\n' \
          'LOOSE = "You help {name}. Answer as {\\"a\\": 1}."\nPLAIN = "Be kind."\n'


@pytest.mark.parametrize("more, what, fix", [
    ("import prompts", "prompts.SYSTEM", "prompts.SYSTEM.format(name=name)"),
    ("from prompts import SYSTEM", "SYSTEM", "SYSTEM.format(name=name)"),
    ("from prompts import BOTH as TEXT", "TEXT", "TEXT.format(day=day, name=name)"),
    ("import prompts", "prompts.LOOSE", None),
    ("import prompts", "prompts.SYSTEM.format(name=name)", ""),
    ("import prompts", "prompts.OTHER", ""),
    ("import prompts", "prompts.PLAIN", ""),
    ("import prompts", "prompts.SYSTEM.replace('{name}', name)", ""),
])
def test_a_prompt_from_another_file(tmp_path: Path, more: str, what: str, fix: str | None) -> None:
    write(tmp_path, {"prompts.py": PROMPTS, "main.py": ASKS.format(more=more, what=what)})
    found = of("broken-prompt", tmp_path)
    assert len(found) == (fix != "")
    if fix:
        assert f"`{fix}`" in found[0].fix
        main(["--fix", str(tmp_path)])
        assert (tmp_path / "main.py").read_text(encoding="utf-8") == ASKS.format(more=more, what=fix)
    elif found:
        assert not found[0].fixable


CHAT = """from openai import OpenAI
client = OpenAI()
history = []

def answer(text):
    history.append({"role": "user", "content": text})
    r = client.responses.create(model="gpt-6-luna", input=history)
    history.append({"role": "assistant", "content": r.output_text})
    return r.output_text
"""


@pytest.mark.parametrize("user, count", [
    ("from flask import Flask, request\nfrom chat import answer\napp = Flask(__name__)\n\n@app.post('/chat')\n"
     "def page():\n    return answer(request.json['text'])\n", 1),
    ("from chat import answer\nwhile True:\n    print(answer(input('? ')))\n", 0),
])
def test_a_chat_that_all_visitors_share(tmp_path: Path, user: str, count: int) -> None:
    write(tmp_path, {"chat.py": CHAT, "main.py": user})
    found = of("shared-memory", tmp_path)
    assert len(found) == count and all("`page` has to tell it who is asking" in f.fix for f in found)


REGISTRY = "TOOLS = {}\n\ndef tool(fn):\n    TOOLS[fn.__name__] = fn\n    return fn\n"
MINE = "from registry import tool\n\n@tool\ndef add(a: int, b: int):\n    '''Add two numbers that the user gives you.'''\n    return a + b\n"
AGENT = "from openai import OpenAI\nfrom registry import TOOLS\n{more}client = OpenAI()\nprint(TOOLS)\n"


@pytest.mark.parametrize("more, count", [
    ("", 1), ("import mine\n", 0), ("from mine import add\n", 0), ("import importlib\nimportlib.import_module('mine')\n", 0),
])
def test_tools_that_nobody_imports(tmp_path: Path, more: str, count: int) -> None:
    write(tmp_path, {"registry.py": REGISTRY, "mine.py": MINE, "agent.py": AGENT.format(more=more)})
    found = of("tool-without-code", tmp_path)
    assert len(found) == count and all("`import mine` at the top of `agent.py`" in f.fix for f in found)


EMBED = "from openai import OpenAI\nclient = OpenAI()\nFILE = 'index.json'\n" \
        "print(client.embeddings.create(model='text-embedding-3-{size}', input='x'))\n"


def test_two_embedding_models_in_two_files(tmp_path: Path) -> None:
    write(tmp_path, {"ingest.py": EMBED.format(size="large"), "search.py": EMBED.format(size="small")})
    assert [Path(f.file).name for f in of("wrong-search", tmp_path)] == ["search.py"]
    write(tmp_path, {"search.py": EMBED.format(size="large")})
    assert of("wrong-search", tmp_path) == []
    write(tmp_path, {"search.py": EMBED.format(size="small").replace("index", "other")})  # two things of their own
    assert of("wrong-search", tmp_path) == []


SETTINGS = """from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")
    openai_api_key: {kind}

settings = Settings()
"""
USES = "from openai import OpenAI\nfrom settings import settings\n{more}\nclient = OpenAI({key})\n"


@pytest.mark.parametrize("kind, more, key, fix", [
    ("str", "", "", "settings.openai_api_key"),
    ("SecretStr", "", "", "settings.openai_api_key.get_secret_value()"),
    ("str", "", "api_key=settings.openai_api_key", None),
    ("str", "from dotenv import load_dotenv\nload_dotenv()", "", None),
    ("str", "import os\nos.environ['OPENAI_API_KEY'] = settings.openai_api_key", "", None),
])
def test_a_key_that_stays_in_the_settings(tmp_path: Path, kind: str, more: str, key: str, fix: str | None) -> None:
    write(tmp_path, {"settings.py": SETTINGS.format(kind=kind), "main.py": USES.format(more=more, key=key)})
    assert len(of("late-key", tmp_path)) == (fix is not None)
    if fix:
        main(["--fix", str(tmp_path)])
        assert f"client = OpenAI(api_key={fix})" in (tmp_path / "main.py").read_text(encoding="utf-8")


# ---- a model that's only named in a file with settings

READS = "import json, os\nfrom openai import OpenAI\nclient = OpenAI()\nconfig = json.load(open('config.json'))\n" \
        "print(client.responses.create(model=os.environ.get('MY_MODEL') or config['model'], input='Hi'))\n"


@pytest.mark.parametrize("name, text, found", [
    (".env", "MY_MODEL=gpt-4-32k\n", True), (".env", "export MY_MODEL='gpt-4-32k'\n", True),
    (".env.example", "MY_MODEL=gpt-4-32k\n", True), (".env", "OTHER_MODEL=gpt-4-32k\n", False),
    (".env", "MY_MODEL=gpt-6-luna\n", False), (".env", "# MY_MODEL=\nNOTE=gpt-4-32k\n", False),
    ("config.json", '{"model": "gpt-4-32k"}\n', True), ("config.json", '{"a": {"b": 1, "chat_model": "openai/gpt-4-32k"}}', True),
    ("config.json", '{"models": ["gpt-4-32k"], "prices": {"gpt-4-32k": 1}}', False),
    ("settings.json", '{"model": "gpt-4-32k"}\n', False),  # nothing reads that file
    ("config.json", '{"model": "gpt-4-32k", "azure_endpoint": "x"}\n', False),
])
def test_a_gone_model_in_the_settings(tmp_path: Path, name: str, text: str, found: bool) -> None:
    write(tmp_path, {"main.py": READS, name: text})
    assert [Path(f.file).name for f in of("gone-model", tmp_path)] == [name] * found


def test_a_key_next_to_the_model_is_never_shown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write(tmp_path, {
        "main.py": READS, ".env": "MY_KEY=not-a-real-one\nMY_MODEL=gpt-4-32k\nMY_TOKEN=not-a-real-one\n",
        "config.json": '{"api_key": "not-a-real-one", "model": "claude-3-opus-latest"}\n',
    })
    for more in ([], ["--for-agent"], ["--json"], ["--diff"], ["--github"], ["--fix"]):
        main([str(tmp_path), *more])
    out = capsys.readouterr().out
    assert out.count("gpt-4-32k") >= 4 and "claude-3-opus-latest" in out and "not-a-real-one" not in out
    assert "gpt-4-32k" in (tmp_path / ".env").read_text(encoding="utf-8")


def test_the_model_in_a_file_without_secrets_can_be_fixed(tmp_path: Path) -> None:
    write(tmp_path, {"main.py": READS, "config.json": '{\n  "model": "claude-3-opus-latest",\n  "max_tokens": 900\n}\n'})
    main(["--fix", str(tmp_path)])
    text = (tmp_path / "config.json").read_text(encoding="utf-8")
    assert text == '{\n  "model": "claude-opus-5-6",\n  "max_tokens": 900\n}\n'
