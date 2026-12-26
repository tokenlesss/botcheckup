"""The key, the list of messages, pages, bots and braces: the first things that go wrong in a new project."""

from __future__ import annotations

from pathlib import Path

import pytest

from botcheckup import check, check_source

ASK = '''from openai import OpenAI

client = OpenAI()

def ask(prompt):
    r = client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": prompt}])
    return r.choices[0].message.content or ""

'''
CHAT = '''from openai import OpenAI
client = OpenAI()
history = []
while True:
    q = input("> ")
    ADD
    r = client.chat.completions.create(model="gpt-6-luna", messages=history)
    print(r.choices[0].message.content)
    history.append(r.choices[0].message)
'''
PAGE = '''import streamlit as st
from openai import OpenAI

client = OpenAI()
START
for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["content"])
if q := st.chat_input("Ask"):
    st.session_state.messages.append({"role": "user", "content": q})
    r = client.chat.completions.create(model="gpt-6-luna", messages=st.session_state.messages)
    st.session_state.messages.append({"role": "assistant", "content": r.choices[0].message.content})
'''
BOT = '''import discord
from openai import AsyncOpenAI

ai = AsyncOpenAI()
INTENTS
bot = discord.Client(intents=intents)

@bot.event
async def on_message(message):
    if message.author == bot.user:
        return
    r = await ai.responses.create(model="gpt-6-luna", input=message.content)
    await message.channel.send(r.output_text[:2000])
'''


def of(rule: str, code: str) -> list[str]:
    return [f.title for f in check_source(code).findings if f.rule == rule]


@pytest.mark.parametrize("line, rule, title", [
    ('history + [{"role": "user", "content": q}]', "memory-wiped", "This line doesn't change `history`"),
    ('history.extend({"role": "user", "content": q})', "wrong-message",
     "This adds the words `role` and `content` to `history`, and not the message"),
    ('history += {"role": "user", "content": q}', "wrong-message",
     "This adds the words `role` and `content` to `history`, and not the message"),
    ('history.append([{"role": "user", "content": q}])', "wrong-message", "This puts a list inside `history`"),
    ('history.append({"role": "user", "content": ["Look:", q]})', "wrong-message",
     "`content` takes one text, or a list of parts"),
])
def test_a_message_that_goes_wrong(line: str, rule: str, title: str) -> None:
    assert title in of(rule, CHAT.replace("ADD", line))


@pytest.mark.parametrize("line", [
    'history.append({"role": "user", "content": q})',
    'history += [{"role": "user", "content": q}]',
    'history.extend([{"role": "user", "content": q}])',
    'history = history + [{"role": "user", "content": q}]',
    'history.append({"role": "user", "content": q}); chats = []; chats.append([{"role": "user", "content": q}])',
    'history.append({"role": "user", "content": [{"type": "text", "text": q}]})',
])
def test_a_message_that_is_right(line: str) -> None:
    assert [f.title for f in check_source(CHAT.replace("ADD", line)).findings if f.level == "breaks"] == []


def test_the_reply_and_the_results_in_one_step() -> None:
    code = '''import anthropic
client = anthropic.Anthropic()
messages = [{"role": "user", "content": "Hi"}]
for step in range(9):
    reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=900, tools=TOOLS, messages=messages)
    if reply.stop_reason != "tool_use":
        break
    results = [{"type": "tool_result", "tool_use_id": b.id, "content": run(b)} for b in reply.content
               if b.type == "tool_use"]
    messages = messages + [FIRST{"role": "user", "content": results}]
'''
    both = code.replace("FIRST", '{"role": "assistant", "content": reply.content}, ')
    assert of("reply-not-saved", both) == []
    assert of("reply-not-saved", both.replace("messages + [", "[*messages, ")) == []
    assert of("reply-not-saved", code.replace("FIRST", "")) == ["The model's own message is never saved"]
    assert of("reply-not-saved", code.replace("FIRST", "").replace("messages + [", "[*messages, ")) != []


# ---- the key

KEY = "from openai import OpenAI\nfrom pathlib import Path\nclient = OpenAI(api_key=KEY)\n"


@pytest.mark.parametrize("key, found", [
    ('open("key.txt").read()', True),
    ('Path("key.txt").read_text()', True),
    ('open("key.txt").read().strip()', False),
    ('Path("key.txt").read_text().splitlines()[0]', False),
    ('input("Key: ")', False),
    ("vault.read()", False),
])
def test_a_line_end_behind_the_key(key: str, found: bool) -> None:
    assert (of("wrong-argument", KEY.replace("KEY", key)) != []) is found


def test_a_key_that_is_put_back_under_its_own_name() -> None:
    code = 'import os\nos.environ["OPENAI_API_KEY"] = os.getenv("NAME")\n'
    assert len(of("hidden-error", code.replace("NAME", "OPENAI_API_KEY"))) == 1
    assert of("hidden-error", code.replace("NAME", "MY_KEY")) == []
    assert of("hidden-error", code.replace('"NAME"', '"OPENAI_API_KEY", ""')) == []


CLIENT = "import os\nfrom dotenv import load_dotenv\nfrom openai import OpenAI\nload_dotenv()\nclient = OpenAI(KEY)\n"


@pytest.mark.parametrize("key, env, title", [
    ("", "OPENAI_KEY=x", "Your `.env` file calls the key `OPENAI_KEY`"),
    ("", "export CHATGPT_API_KEY=x", "Your `.env` file calls the key `CHATGPT_API_KEY`"),
    ("", "OPENAI_API_KEY=x", None),
    ("", "OPENAI_KEY=x\nOPENAI_API_KEY=x", None),
    ("", "OPENAI_ORG=x", None),
    ('api_key=os.getenv("OPENAI_KEY")', "OPENAI_API_KEY=x", "Your `.env` file calls this key `OPENAI_API_KEY`"),
    ('api_key=os.environ["OPENAI_API_KEY"]', "OPEN_AI_KEY=x", "Your `.env` file calls this key `OPEN_AI_KEY`"),
    ('api_key=os.getenv("OPENAI_KEY")', "OPENAI_KEY=x", None),
    ('api_key=os.getenv("OPENAI_KEY")', "ANTHROPIC_API_KEY=x", None),
])
def test_the_name_of_the_key(tmp_path: Path, key: str, env: str, title: str | None) -> None:
    (tmp_path / "agent.py").write_text(CLIENT.replace("KEY)", f"{key})"))
    (tmp_path / ".env").write_text(env.replace("=x", "=sk-proj-very-secret-9") + "\n")
    report = check(tmp_path)
    assert [f.title for f in report.findings if f.rule == "late-key"] == ([title] if title else [])
    assert "very-secret" not in str(report)


def test_a_key_that_the_code_sets_under_another_name() -> None:
    code = 'import os\nfrom openai import OpenAI\nos.environ["NAME"] = input()\nclient = OpenAI()\n'
    assert of("late-key", code.replace("NAME", "OPENAI_KEY")) == ["The key is called `OPENAI_API_KEY`"]
    assert of("late-key", code.replace("NAME", "OPENAI_API_KEY")) == []
    assert of("late-key", code.replace("NAME", "GROQ_API_KEY")) == []


# ---- print, pages and bots

@pytest.mark.parametrize("code, found", [
    ('answer = print(ask("Hi"))\nif "yes" in answer:\n    print("ok")\n', True),
    ('answer = ask("Hi")\nprint(answer)\nif "yes" in answer:\n    print("ok")\n', False),
    ('nothing = print(ask("Hi"))\n', False),
    ('def tell(q):\n    print(ask(q))\n\nprint(tell("Hi"))\n', True),
    ('def tell(q):\n    print(ask(q))\n\ntell("Hi")\n', False),
])
def test_print_gives_nothing_back(code: str, found: bool) -> None:
    assert (of("no-return", ASK + code) != []) is found


@pytest.mark.parametrize("start, found", [
    ("", True),
    ('if "messages" not in st.session_state:\n    st.session_state.messages = []', False),
    ('st.session_state.setdefault("messages", [])', False),
    ('for name in ("messages", "x"):\n    st.session_state[name] = []', False),
    ("prepare(st.session_state)", False),
    ('st.text_input("Name", key="messages")', False),
])
def test_a_page_that_starts_with_nothing(start: str, found: bool) -> None:
    assert (of("too-early", PAGE.replace("START", start)) != []) is found


def test_a_page_that_another_page_prepares(tmp_path: Path) -> None:
    (tmp_path / "chat.py").write_text(PAGE.replace("START", ""))
    assert len([f for f in check(tmp_path).findings if f.rule == "too-early"]) == 1
    (tmp_path / "home.py").write_text("import streamlit as st\nst.session_state['messages'] = []\n")
    assert [f for f in check(tmp_path).findings if f.rule == "too-early"] == []
    assert [f for f in check(tmp_path / "chat.py").findings if f.rule == "too-early"] == []


@pytest.mark.parametrize("function, found", [
    ("def reply(message):\n    return ask(message)", True),
    ("reply = lambda message: ask(message)", False),
    ("def reply(message, history):\n    return ask(str([*history, message]))", False),
    ("def reply(*given):\n    return ask(given[0])", False),
])
def test_a_chat_gives_two_things(function: str, found: bool) -> None:
    code = f"{ASK}import gradio as gr\n{function}\ngr.ChatInterface(reply).launch()\n"
    assert (of("wrong-argument", code) != []) is found
    assert of("wrong-argument", f"{ASK}import gradio as gr\ngr.ChatInterface(lambda m: ask(m)).launch()") != []


@pytest.mark.parametrize("intents, found", [
    ("intents = discord.Intents.default()", True),
    ("intents = discord.Intents.default()\nintents.message_content = True", False),
    ("intents = discord.Intents.all()", False),
])
def test_discord_hides_the_text(intents: str, found: bool) -> None:
    code = BOT.replace("INTENTS", intents)
    assert (of("chat-app-limit", code) != []) is found
    mentioned = code.replace("    r = await", "    if bot.user not in message.mentions:\n        return\n    r = await")
    assert of("chat-app-limit", mentioned) == []


# ---- braces and pictures

@pytest.mark.parametrize("prompt, found", [
    ("""f'Answer like {"name": "Ann"}: {q}'""", True),
    ("""f'Answer like {{"name": "Ann"}}: {q}'""", False),
    ("""f'{"Name":<10}{q}'""", False),
    ("""f'{"yes" if q else "no"} {q:>20}'""", False),
])
def test_braces_in_an_f_string(prompt: str, found: bool) -> None:
    assert (of("broken-prompt", f"{ASK}q = input()\nprint(ask({prompt}))\n") != []) is found


def test_braces_in_a_langchain_template() -> None:
    code = (
        "from langchain_core.prompts import ChatPromptTemplate\n"
        """prompt = ChatPromptTemplate.from_messages([("system", 'Like {"name": "Ann"}'), ("human", "{text}")])\n"""
    )
    assert of("broken-prompt", code) == ["The braces in this prompt confuse LangChain"]
    assert of("broken-prompt", code.replace('{"name": "Ann"}', '{{"name": "Ann"}}')) == []


@pytest.mark.parametrize("address, found", [
    ("picture", True),
    ('f"data:image/png;base64,{picture}"', False),
    ('"https://example.com/cat.png"', False),
])
def test_a_picture_without_its_kind(address: str, found: bool) -> None:
    code = (
        "import base64\nfrom openai import OpenAI\nclient = OpenAI()\ndef load(name):\n"
        '    with open(name, "rb") as file:\n        return base64.b64encode(file.read()).decode("utf-8")\n'
        'picture = load("cat.jpg")\nr = client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", '
        f'"content": [{{"type": "image_url", "image_url": {{"url": {address}}}}}]}}])\n'
    )
    assert (of("wrong-message", code) != []) is found
