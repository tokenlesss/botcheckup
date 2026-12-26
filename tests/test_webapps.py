"""Streamlit, Gradio and Discord, saved chats, plain web requests, and instructions that nobody sends."""

from __future__ import annotations

from pathlib import Path

import pytest
from app_cases import ASK_CLAUDE, ASK_OPENAI, CASES, SAVE, WEB
from more_cases import CHAT, CLAUDE, MESSAGE, OPENAI

from botcheckup import check, check_source


def rules(source: str) -> list[str]:
    return [f.rule for f in check_source(source).findings]


@pytest.mark.parametrize("rule, before, after, _", CASES)
def test_before_and_after(rule: str, before: str, after: str, _: str) -> None:
    assert [r for r in rules(before) if r != "cut-off-reply"] == [rule]
    assert rule not in rules(after)


@pytest.mark.parametrize("source", [
    OPENAI + CHAT + "for m in HI:\n    print(m['role'])\n" + SAVE,  # read before it's added
    OPENAI + CHAT + SAVE + "for m in HI:\n    print(m['role'] if isinstance(m, dict) else m.role)",
    OPENAI + CHAT + SAVE + "print(HI[0]['content'])",
    OPENAI + CHAT + SAVE + "HI.append({'role': 'user', 'content': 'Bye'})\nprint(HI[-1]['content'])",
    "import json\n" + OPENAI + CHAT + SAVE + "json.dumps(HI, default=str)",
    "import json\n" + OPENAI + CHAT + "HI.append({'role': 'assistant', 'content': reply.choices[0].message.content})\njson.dumps(HI)",
    "import ollama\ndef add(a, b):\n    return a + b\nollama.chat(model='qwen3.5', messages=[], tools=[add])",
    CLAUDE + "HI.append({'role': 'user', 'content': 'Bye'})\n" + MESSAGE,
])
def test_messages_and_tools_that_work(source: str) -> None:
    assert not {"wrong-reply", "wrong-tool-shape", "old-setting"} & set(rules(source))


LANGCHAIN = "from langchain_openai import ChatOpenAI\nllm = ChatOpenAI(model='gpt-6-luna')\nreply = llm.invoke('Hi')\n"
OLLAMA = "import ollama\nreply = ollama.chat(model='qwen3.5', messages=[{'role': 'user', 'content': 'Hi'}]%s)\n"
FLASK = (
    "from flask import Flask\nfrom openai import OpenAI\napp = Flask(__name__)\nclient = OpenAI()\n@app.route('/chat')\n"
    "def chat():\n    reply = client.chat.completions.create(model='gpt-6-luna', messages=[])\n    return %s"
)


@pytest.mark.parametrize("source, wrong", [
    (LANGCHAIN + "print('Answer: ' + reply)", True),
    (LANGCHAIN + "print('Answer: ' + reply.text)", False),
    (LANGCHAIN + "reply = reply.text\nprint('Answer: ' + reply)", False),
    (LANGCHAIN.replace("(model='gpt-6-luna')", "().with_structured_output(X)") + "print('Answer: ' + reply)", False),
    (OLLAMA % "" + "open('a.txt', 'w').write(reply.message)", True),
    (OLLAMA % ", stream=True" + "print(reply['message']['content'])", True),
    (OLLAMA % ", stream=True" + "for chunk in reply:\n    print(chunk['message']['content'], end='')", False),
    (FLASK % "reply.choices[0].message", True),
    (FLASK % "reply.choices[0].message.content", False),
    (FLASK.replace("flask", "fastapi").replace("Flask", "FastAPI") % "reply.choices[0].message", False),
    (OPENAI + CHAT + "print(reply + 'x' if isinstance(reply, str) else '')", False),
    ("import streamlit as st\n" + OPENAI + CHAT + "st.write(reply)", False),
])
def test_a_whole_reply_as_text(source: str, wrong: bool) -> None:
    assert ("wrong-reply" in rules(source)) is wrong


# ---- memory-wiped, in Streamlit

STREAMLIT = (
    "import streamlit as st\nfrom openai import OpenAI\nclient = OpenAI()\n%s\nif question := st.chat_input('Ask me'):\n"
    "    messages.append({'role': 'user', 'content': question})\n"
    "    reply = client.chat.completions.create(model='gpt-6-luna', messages=messages)\n"
    "    messages.append({'role': 'assistant', 'content': reply.choices[0].message.content})\n"
)
KEPT = "if 'messages' not in st.session_state:\n    st.session_state.messages = []\nmessages = st.session_state.messages"


@pytest.mark.parametrize("source, starts_over", [
    (STREAMLIT % "messages = []", True),
    (STREAMLIT % "messages = [{'role': 'system', 'content': 'You are a pirate.'}]", True),
    (STREAMLIT % KEPT, False),
    (STREAMLIT % "messages = []\nst.session_state.setdefault('chat', messages)", False),
    (STREAMLIT.rsplit("    messages", 1)[0] % "messages = []", False),  # one question at a time
    ((STREAMLIT % "messages = []").replace("import streamlit as st", "import screen as st"), False),
])
def test_a_streamlit_chat_starts_over(source: str, starts_over: bool) -> None:
    assert ("memory-wiped" in rules(source)) is starts_over


# ---- no-memory, in Gradio

GRADIO = (
    "import gradio as gr\nfrom openai import OpenAI\nclient = OpenAI()\ndef chat(message, history):\n    messages = [%s]\n"
    "    reply = client.chat.completions.create(model='gpt-6-luna', messages=messages)\n"
    "    return reply.choices[0].message.content\ngr.ChatInterface(%s).launch()"
)
NOW = "{'role': 'user', 'content': message}"


@pytest.mark.parametrize("source, forgets", [
    (GRADIO % (NOW, "chat"), True),
    (GRADIO % (NOW, "fn=chat"), True),
    (GRADIO % ("*history, " + NOW, "chat"), False),
    ((GRADIO % (NOW, "chat")).replace("history", "_history"), False),
    ((GRADIO % (NOW, "chat")).replace("gr.ChatInterface(chat)", "print(chat('Hi', []))"), False),
])
def test_a_gradio_chat_that_ignores_the_history(source: str, forgets: bool) -> None:
    assert ("no-memory" in rules(source)) is forgets


# ---- endless-loop, in Discord

DISCORD = (
    "import discord\nfrom openai import OpenAI\nai = OpenAI()\nbot = discord.Client(intents=discord.Intents.all())\n"
    "@bot.event\nasync def on_message(message):\n    %s\n"
    "    reply = ai.chat.completions.create(model='gpt-6-luna', messages=[{'role': 'user', 'content': message.content}])\n"
    "    await message.channel.send(reply.choices[0].message.content)"
)


@pytest.mark.parametrize("first, answers_itself", [
    ("print(message)", True),
    ("if message.author == bot.user:\n        return", False),
    ("if message.author.bot: return", False),
    ("if not message.content.startswith('!ask'): return", False),
    ("if bot.user not in message.mentions: return", False),
])
def test_a_discord_bot_answers_itself(first: str, answers_itself: bool) -> None:
    found = [f for f in check_source(DISCORD % first).findings if f.rule == "endless-loop"]
    assert bool(found) is answers_itself
    assert not found or "message.author == bot.user" in found[0].fix


AGAIN = "from openai import OpenAI\nclient = OpenAI()\ndef ask(question, tries=0):\n    try:\n        return client.responses.create(model='gpt-6-luna', input=question).output_text\n    except Exception:\n        %s"


@pytest.mark.parametrize("handler, forever", [
    ("return ask(question)", True),
    ("print('Again')\n        return ask(question)", True),
    ("time.sleep(5)\n        return ask(question)", True),
    ("history.pop()\n        return ask(question)", False),
    ("return ask(question, tries + 1)", False),
    ("if tries < 3: return ask(question)", False),
    ("return ask(question[:100])", False),
    ("raise", False),
])
def test_a_function_that_tries_itself_again(handler: str, forever: bool) -> None:
    assert ("endless-loop" in rules(AGAIN % handler)) is forever
    assert "endless-loop" not in rules((AGAIN % handler).replace("Exception", "openai.RateLimitError"))


# ---- shared-memory, in Telegram

TELEGRAM = (
    "from telegram.ext import MessageHandler\nfrom openai import AsyncOpenAI\nclient = AsyncOpenAI()\nmessages = []\n"
    "async def reply(update, context):\n%s    messages.append({'role': 'user', 'content': update.message.text})\n"
    "    answer = %sclient.chat.completions.create(model='gpt-6-luna', messages=messages)\n"
    "    await update.message.reply_text(answer.choices[0].message.content[:4096])"
)


def test_a_telegram_bot_for_everyone() -> None:
    assert rules(TELEGRAM % ("", "await ")) == ["shared-memory"]
    assert rules(TELEGRAM % ("    messages = context.chat_data.setdefault('messages', [])\n", "await ")) == []
    assert "missing-await" in rules(TELEGRAM % ("", ""))


# ---- shared-memory, in a class

AGENT = (
    "from openai import OpenAI\nclass Agent%s:\n    messages = []\n    def __init__(self):\n        self.client = OpenAI()\n"
    "        %s\n    def ask(self, question):\n        self.messages.append({'role': 'user', 'content': question})\n"
    "        return self.client.chat.completions.create(model='gpt-6-luna', messages=self.messages)"
)


@pytest.mark.parametrize("bases, first, shared", [
    ("", "pass", True), ("", "self.messages = []", False), ("(BaseModel)", "pass", False),
])
def test_one_list_for_every_agent(bases: str, first: str, shared: bool) -> None:
    assert ("shared-memory" in rules(AGENT % (bases, first))) is shared


# ---- unused-prompt

PROMPT = "%s = 'You are a pirate. Always say arr.'\n"


@pytest.mark.parametrize("source, unused", [
    (CLAUDE + PROMPT % "SYSTEM" + MESSAGE, True),
    (OPENAI + PROMPT % "system_prompt" + CHAT, True),
    (OPENAI + "def ask():\n    " + PROMPT % "instructions" + "    " + CHAT, True),
    (CLAUDE + PROMPT % "SYSTEM" + MESSAGE.replace("messages=HI", "messages=HI, system=SYSTEM"), False),
    (OPENAI + PROMPT % "SYSTEM_PROMPT" + "HI.insert(0, {'role': 'system', 'content': f'{SYSTEM_PROMPT} Be kind.'})\n" + CHAT, False),
    (OPENAI + PROMPT % "message" + CHAT, False),
    (OPENAI + PROMPT % "SYSTEM" + "__all__ = ['SYSTEM']\n" + CHAT, False),
    (OPENAI + "SYSTEM = 'Linux'\n" + CHAT, False),
    (PROMPT % "SYSTEM", False),
])
def test_instructions_that_are_never_sent(source: str, unused: bool) -> None:
    assert ("unused-prompt" in rules(source)) is unused


def test_instructions_for_another_file(tmp_path: Path) -> None:
    (tmp_path / "chat.py").write_text(OPENAI + PROMPT % "SYSTEM" + CHAT)
    assert "unused-prompt" in [f.rule for f in check(tmp_path).findings]
    (tmp_path / "app.py").write_text("from chat import SYSTEM\nprint(SYSTEM)")
    assert "unused-prompt" not in [f.rule for f in check(tmp_path).findings]


# ---- bare-request

@pytest.mark.parametrize("source", [
    WEB + ASK_CLAUDE.replace("'x-api-key': key", "'Authorization': f'Bearer {key}'"),
    WEB + ASK_OPENAI.replace("headers={'Authorization': f'Bearer {key}'}", "headers=HEADERS"),
    WEB + "headers = {}\nheaders['Authorization'] = f'Bearer {key}'\n" + ASK_OPENAI.replace("{'Authorization': f'Bearer {key}'}", "headers"),
    WEB + "session = requests.Session()\n" + ASK_OPENAI.replace("requests.post", "session.post").replace("headers={'Authorization': f'Bearer {key}'}, ", ""),
    WEB + ASK_OPENAI.replace("json={'model': 'gpt-6-luna', 'messages': HI}", "data=json.dumps(body)"),
    WEB + ASK_OPENAI.replace("json={'model': 'gpt-6-luna', 'messages': HI}", "**request"),
    WEB + ASK_CLAUDE.replace("json={", "json={**settings, ").replace("'max_tokens': 4000, ", ""),
    WEB + "requests.post('https://example.com/chat', data={'messages': HI})",
])
def test_web_requests_that_work(source: str) -> None:
    assert "bare-request" not in rules(source)


def test_a_request_with_two_mistakes() -> None:
    source = WEB + ASK_CLAUDE.replace("'max_tokens': 4000, ", "").replace(", 'anthropic-version': '2026-10-21'", "").replace(", ", ",\n")
    assert rules(source) == ["bare-request", "bare-request"]


def test_a_web_request_is_an_ai_call() -> None:
    report = check_source(WEB + ASK_CLAUDE)
    assert report.found_agent and report.model_calls == 1 and report.healthy
