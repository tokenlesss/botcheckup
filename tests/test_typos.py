"""Slips of the keyboard, and code that looks like one and is right."""

from __future__ import annotations

from pathlib import Path

import pytest
from typo_cases import ASK, ASK_CLAUDE, ASK_GEMINI, CASES, CHAT, OPENAI, SAY_HI

from botcheckup import check, check_source
from botcheckup._project import Project
from botcheckup._repair import mend


def of(rule: str, code: str) -> list[str]:
    return [f.title for f in check_source(code).findings if f.rule == rule]


def fixed(code: str) -> str:
    project = Project()
    project.add_source("agent.py", code)
    return mend(project, {"agent.py": code}).after["agent.py"]


@pytest.mark.parametrize("rule, before, after, _", CASES)
def test_before_and_after(rule: str, before: str, after: str, _: str) -> None:
    assert len(of(rule, before)) == 1
    assert [f.title for f in check_source(after).findings if f.level == "breaks"] == []


@pytest.mark.parametrize("code, title", [
    (ASK.replace("completions", "completion"), "`completion` should be `completions`"),
    (ASK.replace("OpenAI()", "AsyncOpenAI()").replace("import OpenAI", "import AsyncOpenAI").replace(
        "client.chat", "await client.chats"), "`chats` should be `chat`"),
    (ASK_GEMINI.replace("client.models", "client.aio.model"), "`model` should be `models`"),
    (ASK_GEMINI.replace("client.models.generate_content", "client.chat.completions.create"),
     "Gemini's client has no `chat`"),
    (ASK_CLAUDE.replace("client.messages", "client.completions"), "Claude's client has no `completions`"),
    ("class Bot:\n    def __init__(self):\n        self.ai = OpenAI()\n    def ask(self):\n"
     f"        return self.ai.chat.completion.create(model='gpt-6-luna', {SAY_HI})\nfrom openai import OpenAI",
     "`completion` should be `completions`"),
    ("from groq import Groq\nclient = Groq()\n" + CHAT.replace("gpt-6-luna", "llama-3.3-70b-versatile").replace(
        "completions", "completion"), "`completion` should be `completions`"),
    (OPENAI + 'reply = client.embedding.create(model="text-embedding-3-small", input="Hi")\n',
     "`embedding` should be `embeddings`"),
    (ASK.replace("gpt-6-luna", "gpt6-luna"), "There's no model called `gpt6-luna`"),
    (ASK_CLAUDE.replace("sonnet-5-6", "sonnet-5.6"), "There's no model called `claude-sonnet-5.6`"),
    (ASK_CLAUDE.replace("sonnet-5-6", "5.6-sonnet"), "There's no model called `claude-5.6-sonnet`"),
    (ASK_CLAUDE.replace("claude-sonnet-5-6", "Claude Sonnet 5.6"), "There's no model called `Claude Sonnet 5.6`"),
    (ASK_CLAUDE.replace("claude-sonnet-5-6", "claude-4-sonnet"), "There's no model called `claude-4-sonnet`"),
    (ASK_GEMINI.replace("gemini-3.6-flash", "gemini-3-6-flash"), "There's no model called `gemini-3-6-flash`"),
])
def test_a_typo(code: str, title: str) -> None:
    assert of("typo", code) == [title]


@pytest.mark.parametrize("code", [
    ASK, ASK_CLAUDE, ASK_GEMINI,
    ASK_CLAUDE.replace("client.messages", "client.beta.messages"),
    ASK.replace("completions.create", "completions.with_raw_response.create"),
    ASK.replace("import OpenAI", "import OpenAI as AI").replace("OpenAI()", "AI()"),
    ASK.replace("client = ", "from my_code import Fake\nclient = Fake() if input() else "),
    ASK.replace("client = OpenAI()", "client = OpenAI()\nclient.completion = 1") + "print(client.completion)",
    # another service answers, with parts of its own
    OPENAI.replace("()", '(base_url="https://openrouter.ai/api/v1")') + CHAT.replace("gpt-6-luna", "gpt6-luna")
    + "print(reply.choices[0].message.reasoning_content)",
    "from openai import OpenAI\nmake = OpenAI\nclient = make()\n" + CHAT,
    "from openai import OpenAI\nfactory = {'openai': OpenAI}\nclient = factory['openai']()\n" + CHAT,
    "from my_code import openai\nprint(openai('Hi'))",
    "from litellm import completion\nreply = completion(model='x', message=[])",
    "try:\n    from openai import OpenAi\nexcept ImportError:\n    OpenAi = None",
    "import openai\nclient = openai.OpenAI(...)\nreply = client.chat.completions.create(...)",
    OPENAI + 'if hasattr(client, "response"):\n    try:\n        client.response.create()\n    except AttributeError:\n'
    "        pass\n",
    "def ask(openai):\n    return openai('Hi')\nimport openai\n",
    # a file of your own
])
def test_no_typo(code: str) -> None:
    assert of("typo", code) == []


def test_a_folder_of_your_own_with_that_name(tmp_path: Path) -> None:
    (tmp_path / "Discord.py").write_text("def start():\n    pass\n")
    (tmp_path / "main.py").write_text("import Discord\nDiscord.start()\n")
    assert [f.title for f in check(tmp_path).findings if f.rule == "typo"] == []


def test_the_right_name_of_a_model() -> None:
    def fix(model: str) -> str:
        [finding] = [f for f in check_source(ASK_CLAUDE.replace("claude-sonnet-5-6", model)).findings if f.rule == "typo"]
        return finding.fix

    assert fix("claude-sonnet-5.6") == fix("claude-5-6-sonnet") == 'Write `model="claude-sonnet-5-6"`.'
    assert "claude-sonnet-4" not in fix("claude-4-sonnet")  # that one is gone


def test_what_it_fixes_by_itself() -> None:
    wrong = (
        "from openai import OpenAi\n\nclient = OpenAi()\n"
        'reply = client.chat.completion.create(model="gpt-6-luna", message=[{"role": "user", "content": "Hi"}])\n'
        "print(reply.choice[0].message.content)\n"
    )
    assert check_source(fixed(fixed(wrong))).healthy
    assert fixed(ASK.replace("chat.completions", "chat")) == ASK
    assert fixed(ASK.replace("OpenAI()", "OpenAI")) == ASK
