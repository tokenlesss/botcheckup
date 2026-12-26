"""Bots on Discord, Telegram and Slack, a search in your own texts, and chats that are saved in a file."""

from __future__ import annotations

from pathlib import Path

import pytest
from more_cases import CLAUDE, OPENAI

from botcheckup import Finding, check, check_source


def rules(source: str) -> list[str]:
    return [f.rule for f in check_source(source).findings]


def of(rule: str, source: str) -> list[Finding]:
    return [f for f in check_source(source).findings if f.rule == rule]


# ---- answers that are too long, too late, or have an unpaired `*`

ANSWER = OPENAI + "def ask(text):\n    return client.responses.create(model='gpt-6-luna', input=text%s).output_text\n"
DISCORD = "import discord\n" + ANSWER + "async def on_message(message):\n    answer = ask(message.content)\n    %s"
TELEGRAM = "from telegram.ext import MessageHandler\n" + ANSWER + "async def on_message(update, context):\n    answer = ask('Hi')\n    %s"


@pytest.mark.parametrize("source, limit", [
    (DISCORD % ("", "await message.channel.send(answer)"), "2,000"),
    (DISCORD % ("", "await message.reply(f'Here: {answer}')"), "2,000"),
    (DISCORD % ("", "await message.edit(content=answer)"), "2,000"),
    (DISCORD % ("", "await message.channel.send(answer[:2000])"), ""),
    (DISCORD % ("", "for i in range(0, len(answer), 1900): await message.channel.send(answer[i:i + 1900])"), ""),
    (DISCORD % (", max_output_tokens=300", "await message.channel.send(answer)"), ""),
    (DISCORD % (", instructions='Answer in two sentences.'", "await message.channel.send(answer)"), ""),
    (DISCORD % ("", "await message.channel.send('I am here')"), ""),
    (TELEGRAM % ("", "await update.message.reply_text(answer)"), "4,096"),
    (TELEGRAM % ("", "await context.bot.send_message(chat_id=1, text=answer)"), "4,096"),
    (TELEGRAM % ("", "for part in textwrap.wrap(answer, 4000): await update.message.reply_text(part)"), ""),
    (ANSWER % "" + "def on_message(sock, message):\n    sock.send(ask(message))", ""),  # no chat app
])
def test_an_answer_that_is_too_long(source: str, limit: str) -> None:
    found = of("chat-app-limit", source)
    assert [limit in f.title for f in found] == ([True] if limit else [])


def test_how_to_send_it_in_parts() -> None:
    (found,) = of("chat-app-limit", DISCORD % ("", "await message.channel.send(answer)"))
    assert "`for i in range(0, len(answer), 2000): await message.channel.send(answer[i:i + 2000])`" in found.fix


def test_the_ai_in_another_file(tmp_path: Path) -> None:
    (tmp_path / "ai.py").write_text(ANSWER % "")
    (tmp_path / "bot.py").write_text("import discord\nfrom ai import ask\nasync def on_message(m):\n    await m.channel.send(ask(m.content))")
    assert ("chat-app-limit", "bot.py") in {(f.rule, Path(f.file).name) for f in check(tmp_path).findings}


@pytest.mark.parametrize("send, stops", [
    ("await update.message.reply_text(answer[:4096], parse_mode='Markdown')", False),
    ("await update.message.reply_text(answer, parse_mode='Markdown')", True),
    ("await update.message.reply_text(answer, parse_mode=None)", False),
    ("await update.message.reply_text('*Hello*', parse_mode='Markdown')", False),
    ("await update.message.reply_text(escape_markdown(answer), parse_mode='MarkdownV2')", False),
    ("try:\n        await update.message.reply_text(answer, parse_mode='Markdown')\n    except BadRequest:\n        pass", False),
])
def test_half_a_pair_of_stars(send: str, stops: bool) -> None:
    found = of("chat-app-limit", TELEGRAM % ("", send))
    assert any("an unpaired `*`" in f.fix for f in found) is stops
    in_parts = of("chat-app-limit", TELEGRAM % (", max_output_tokens=500", send))
    assert [f.title for f in in_parts] == ["Telegram refuses an answer with an unpaired `*`"] * stops


SLASH = "import discord\n" + ANSWER % "" + "async def slash(interaction, question):\n    %s"
SLACK = "from slack_bolt import App\n" + ANSWER % "" + "def command(ack, respond):\n    %s"


@pytest.mark.parametrize("source, late", [
    (SLASH % "answer = ask(question)\n    await interaction.response.send_message(answer[:2000])", True),
    (SLASH % "await interaction.response.send_message(ask(question)[:2000])", False),  # not sure: it's on one line
    (SLASH % "await interaction.response.defer()\n    await interaction.followup.send(ask(question)[:2000])", False),
    (SLASH % "await interaction.response.send_message('Wait')\n    answer = ask(question)", False),
    (SLACK % "answer = ask('Hi')\n    ack()\n    respond(answer)", True),
    (SLACK % "ack()\n    respond(ask('Hi'))", False),
])
def test_an_answer_that_is_too_late(source: str, late: bool) -> None:
    assert ("chat-app-limit" in rules(source)) is late


# ---- a search in your own texts

CHROMA = "import chromadb\n" + OPENAI + (
    "docs = chromadb.PersistentClient('db').get_or_create_collection('docs')\nfound = docs.%s\ncontext = %s\n"
    "client.responses.create(model='gpt-6-luna', input=f'{context} What is it?')"
)


@pytest.mark.parametrize("asked, use, stops", [
    ("query(query_texts=['Hi'])", "' '.join(found['documents'])", True),
    ("query(query_texts=['Hi'])", "' '.join(text for text in found['documents'])", True),
    ("query(query_texts=['Hi'])", "' '.join(found['documents'][0])", False),
    ("query(query_texts=['Hi'])", "' '.join(' '.join(texts) for texts in found['documents'])", False),
    ("query(query_texts=['Hi'])", "found['documents']", False),
    ("get()", "' '.join(found['documents'])", False),
])
def test_chromas_list_of_lists(asked: str, use: str, stops: bool) -> None:
    assert bool(of("wrong-search", CHROMA % (asked, use))) is stops


SEARCH = "import numpy as np\n" + OPENAI + (
    "def embed(text, model='text-embedding-3-small'):\n"
    "    return client.embeddings.create(model=model, input=text).data[0].embedding\n"
    "scores = %s\nbest = %s\nclient.responses.create(model='gpt-6-luna', input=f'{best} What is it?')"
)


@pytest.mark.parametrize("scores, best, wrong", [
    ("[np.dot(q, v) for v in vectors]", "np.argsort(scores)[:3]", True),
    ("np.array([cosine_similarity(q, v) for v in vectors])", "np.argsort(scores)[:3]", True),
    ("vectors @ q", "np.argsort(scores)[:3]", True),
    ("cosine_similarity([q], vectors)[0]", "np.argsort(scores)[:3]", True),
    ("vectors @ q", "np.argsort(-scores)[:3]", False),
    ("-(vectors @ q)", "np.argsort(scores)[:3]", False),
    ("vectors @ q", "np.argsort(scores)[::-1][:3]", False),
    ("vectors @ q", "np.argsort(scores)[-3:]", False),
    ("1 - cosine_similarity([q], vectors)[0]", "np.argsort(scores)[:3]", False),
    ("np.linalg.norm(vectors - q, axis=1)", "np.argsort(scores)[:3]", False),
    ("load()", "np.argsort(scores)[:3]", False),
    ("0", "sorted(texts, key=lambda t: cosine(q, embed(t)))[:3]", True),
    ("0", "sorted(texts, key=lambda t: cosine(q, embed(t)), reverse=True)[:3]", False),
    ("0", "sorted(texts, key=lambda t: cosine_distance(q, embed(t)))[:3]", False),
    ("0", "sorted(texts, key=lambda t: len(t))[:3]", False),
])
def test_the_texts_that_fit_worst(scores: str, best: str, wrong: bool) -> None:
    assert bool(of("wrong-search", SEARCH % (scores, best))) is wrong


def test_a_distance_of_scipy() -> None:
    line = "sorted(texts, key=lambda t: cosine(q, embed(t)))[:3]"
    assert not of("wrong-search", "from scipy.spatial.distance import cosine\n" + SEARCH % ("0", line))


@pytest.mark.parametrize("one, other, wrong", [
    ("'text-embedding-3-small'", "'text-embedding-3-large'", True), ("'text-embedding-3-small'", "MODEL", False),
    ("'text-embedding-3-small'", "'text-embedding-3-small'", False), ("model", "'text-embedding-3-large'", False),
])
def test_two_embedding_models(one: str, other: str, wrong: bool) -> None:
    source = OPENAI + (
        "MODEL = 'text-embedding-3-small'\n"
        f"texts = client.embeddings.create(model={one}, input=['a', 'b'])\n"
        f"question = client.embeddings.create(model={other}, input='c')\nclient.responses.create(model='gpt-6-luna', input='Hi')"
    )
    assert bool(of("wrong-search", source)) is wrong


@pytest.mark.parametrize("prompt, lost", [("question", True), ("f'{context} {question}'", False)])
def test_what_you_find_is_never_sent(prompt: str, lost: bool) -> None:
    source = OPENAI + (
        "def answer(question):\n    context = store.similarity_search(question)\n"
        f"    return client.responses.create(model='gpt-6-luna', input={prompt}).output_text"
    )
    assert bool(of("wrong-search", source)) is lost


# ---- a chat that goes on

@pytest.mark.parametrize("model, more, refused", [
    ("claude-sonnet-5-6", "pass", True),
    ("claude-haiku-4-5", "pass", False),
    ("claude-sonnet-5-6", "HI.append({'role': 'user', 'content': input('> ')})", False),
    ("claude-sonnet-5-6", "HI.append(question())", False),
    ("claude-sonnet-5-6", "HI = HI + [NEXT]", False),
    ("claude-sonnet-5-6", "break", False),
])
def test_claude_after_claude(model: str, more: str, refused: bool) -> None:
    source = CLAUDE + (
        f"while len(HI) < 9:\n    reply = client.messages.create(model='{model}', max_tokens=4000, messages=HI)\n"
        f"    HI.append({{'role': 'assistant', 'content': reply.content}})\n    {more}"
    )
    assert ("wrong-message" in rules(source)) is refused


ECHO = OPENAI + (
    "def ask(text):\n    HI.append({'role': 'user', 'content': text})\n"
    "    %s = client.chat.completions.create(model='gpt-6-luna', messages=HI).choices[0].message.content\n"
    "    HI.append({'role': 'assistant', 'content': %s})\n    return answer"
)


@pytest.mark.parametrize("answer, saved, wrong", [
    ("answer", "text", True), ("answer", "answer", False), ("text", "text", False), ("answer", "answer or text", False),
])
def test_a_question_that_is_saved_as_the_answer(answer: str, saved: str, wrong: bool) -> None:
    assert ("memory-wiped" in rules(ECHO % (answer, saved))) is wrong


def test_a_question_and_an_answer_in_other_places() -> None:
    source = (
        "for m in given:\n    if m.type == 'human':\n        out.append({'role': 'user', 'content': text})\n        log(m)\n"
        "    else:\n        out.append({'role': 'assistant', 'content': text})"
    )
    assert rules(source) == []


SAVED = "import json, os\n" + OPENAI + (
    "HI = %s\nHI.append({'role': 'user', 'content': 'Hi'})\n"
    "reply = client.chat.completions.create(model='gpt-6-luna', messages=HI).choices[0].message.content\n"
    "HI.append({'role': 'assistant', 'content': reply})\n%s"
)
LOAD, SAVE = "json.load(open('chat.json'))", "with open('chat.json', 'w') as file:\n    json.dump(HI, file)"
CAREFUL = LOAD + " if os.path.exists('chat.json') else []"
CHATS = [  # how it's read, how it's saved, and what stops it
    (LOAD, SAVE, FileNotFoundError), (CAREFUL, SAVE, None), (CAREFUL, SAVE.replace("'w'", "'a'"), ValueError),
    (LOAD, "print(HI)", None),
]


@pytest.mark.parametrize("load, save, stops", CHATS)
def test_a_chat_in_a_file(load: str, save: str, stops: type[Exception] | None) -> None:
    assert bool(of("memory-wiped", SAVED % (load, save))) is (stops is not None)


def test_one_line_for_each_message() -> None:
    lines = "with open('chat.json', 'a') as file:\n    json.dump(HI, file)\n    file.write('\\n')"
    assert not of("memory-wiped", SAVED % (CAREFUL, lines))
