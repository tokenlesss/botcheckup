"""The place that answers, models on your own computer, and answers that you pay for."""

from __future__ import annotations

from typing import Any

import pytest

from botcheckup import check_source

OPENAI = "from openai import OpenAI\nclient = OpenAI()\n"
ASK = "client.responses.create(model='gpt-6-luna', input=%s)"
CHAT = "client.chat.completions.create(model='%s', messages=[{'role': 'user', 'content': 'Hi'}])"
CLAUDE = "import anthropic\nclient = anthropic.Anthropic()\nclient.messages.create(model='%s', max_tokens=4000, messages=messages)"
GEMINI = "from google import genai\nclient = genai.Client()\nclient.models.generate_content(model='%s', contents='Hi')"
LOCAL = "from openai import OpenAI\nclient = OpenAI(base_url='http://localhost:11434/v1', api_key='ollama')\n"


def of(name: str, source: str) -> list[Any]:
    return [f for f in check_source(source).findings if f.rule == name]


# ---- a model of somebody else

@pytest.mark.parametrize("source, title", [
    (OPENAI + CHAT % "claude-sonnet-5-6", "OpenAI doesn't have `claude-sonnet-5-6`"),
    (OPENAI + CHAT % "gemini-3.6-flash", "OpenAI doesn't have `gemini-3.6-flash`"),
    (OPENAI + "MODEL = 'llama3.2'\n" + CHAT.replace("'%s'", "MODEL"), "OpenAI doesn't have `llama3.2`"),
    (OPENAI + CHAT % "gpt-6-luna", None),
    (OPENAI + CHAT % "ft:gpt-6-luna:me", None),
    (OPENAI.replace("OpenAI()", "OpenAI(base_url='https://openrouter.ai/api/v1')") + CHAT % "claude-sonnet-5-6",
     "`claude-sonnet-5-6` lacks its maker's name"),
    (OPENAI.replace("OpenAI()", "OpenAI(**settings)") + CHAT % "claude-sonnet-5-6", None),
    (OPENAI.replace("client = OpenAI()", "from helpers import client") + CHAT % "claude-sonnet-5-6", None),
    (OPENAI + "import os\nprint(os.environ['OPENAI_BASE_URL'])\n" + CHAT % "claude-sonnet-5-6", None),
    (CLAUDE % "gpt-6-luna", "Anthropic doesn't have `gpt-6-luna`"),
    (CLAUDE % "claude-sonnet-5-6", None),
    (GEMINI % "gpt-6-luna", "Google doesn't have `gpt-6-luna`"),
    (GEMINI % "gemma-4-27b-it", None),
    (LOCAL + CHAT % "gpt-6-luna", "Ollama doesn't have `gpt-6-luna`"),
    (LOCAL + CHAT % "gpt-oss:20b", None),
    (LOCAL + CHAT % "qwen3.5:4b", None),
    ("import ollama\nollama.chat(model='claude-sonnet-5-6', messages=messages)", "Ollama doesn't have `claude-sonnet-5-6`"),
    ("from groq import Groq\nclient = Groq()\n" + CHAT % "gpt-6-luna", "Groq doesn't have `gpt-6-luna`"),
    ("from groq import Groq\nclient = Groq()\n" + CHAT % "openai/gpt-oss-120b", None),
])
def test_a_model_of_somebody_else(source: str, title: str | None) -> None:
    assert [f.title for f in of("other-model", source)] == ([title] if title else [])


# ---- Ollama

@pytest.mark.parametrize("made, title", [
    ("base_url='http://localhost:11434', api_key='ollama'", "The address of Ollama lacks `/v1`"),
    ("base_url='http://127.0.0.1:11434/', api_key='ollama'", "The address of Ollama lacks `/v1`"),
    ("base_url='http://localhost:11434/v1'", "This client still wants a key"),
    ("base_url='http://localhost:11434/v1/', api_key='ollama'", None),
    ("base_url='http://localhost:8080'", None),
])
def test_the_address_of_ollama(made: str, title: str | None) -> None:
    source = f"from openai import OpenAI\nclient = OpenAI({made})\n" + CHAT % "qwen3.5:4b"
    found = [f for f in of("wrong-argument", source) if f.line == 2]
    assert [f.title for f in found] == ([title] if title else [])


@pytest.mark.parametrize("way, use, fix", [
    ("generate", "reply['message']['content']", "Write `reply.response`."),
    ("generate", "reply.message.content", "Write `reply.response`."),
    ("generate", "reply['response']", None),
    ("chat", "reply['response']", "Write `reply.message.content`."),
    ("chat", "reply.message.content", None),
])
def test_chat_or_generate(way: str, use: str, fix: str | None) -> None:
    found = of("wrong-reply", f"import ollama\nreply = ollama.{way}(model='qwen3.5:4b', prompt='Hi')\nprint({use})")
    assert [f.fix for f in found] == ([fix] if fix else [])


BOOK = "import ollama\ntext = open('book.txt').read()\nollama.chat(model='qwen3.5:4b', messages=[{'role': 'user', 'content': text}])"


@pytest.mark.parametrize("source, long", [
    (BOOK, True),
    (BOOK.replace("ollama.chat", "ollama.Client().chat"), True),
    (BOOK.replace("content': text", "content': f'Summarise this: {text}'"), True),
    (BOOK.replace("}])", "}], options={'num_ctx': 32768})"), False),
    (BOOK.replace("read()", "read()[:8000]"), False),
    (BOOK.replace("open('book.txt').read()", "input('> ')"), False),
    (LOCAL + "text = open('book.txt').read()\n" + (CHAT % "qwen3.5:4b").replace("'Hi'", "text"), True),
    (OPENAI + "text = open('book.txt').read()\n" + (CHAT % "gpt-6-luna").replace("'Hi'", "text"), False),
])
def test_a_long_text_for_ollama(source: str, long: bool) -> None:
    assert bool(of("long-text", source)) is long


# ---- answers that get lost

LATE = OPENAI + f"""answers = []
for line in open('questions.txt'):
    reply = {ASK % 'line'}
    answers.append(reply.output_text)
with open('answers.txt', 'w') as file:
    file.write('\\n'.join(answers))
"""
OVER = OPENAI + f"""for line in open('questions.txt'):
    reply = {ASK % 'line'}
    with open('answers.txt', 'w') as file:
        file.write(reply.output_text)
"""


@pytest.mark.parametrize("source, title", [
    (LATE, "One error, and all the answers are gone"),
    (LATE.replace("open('questions.txt')", "range(100)"), "One error, and all the answers are gone"),
    (LATE.replace("open('questions.txt')", "range(3)"), None),
    (LATE.replace("open('questions.txt')", "['a', 'b']"), None),
    (LATE.replace("    reply = client", "    try:\n        reply = client").replace(
        "    answers.append", "    except Exception:\n        continue\n    answers.append"), None),
    (LATE.replace("with open('answers.txt', 'w') as file:\n    file.write('\\n'.join(answers))", "print(answers)"), None),
    (LATE.replace("with open('answers.txt', 'w') as file:\n    file.write('\\n'.join(answers))",
                  "pd.DataFrame(answers).to_csv('answers.csv')"), "One error, and all the answers are gone"),
    (LATE.replace("    answers.append(reply.output_text)", "    answers.append(reply.output_text)\n    json.dump(answers, log)"), None),
    (OVER, "Every answer replaces the one before"),
    (OVER.replace("'w'", "'a'"), None),
    (OVER.replace("'answers.txt'", "f'{line}.txt'"), None),
    (OVER.replace("reply.output_text", "line"), None),
    (OVER.replace("        file.write(reply.output_text)", "        file.write(reply.output_text)\n    break"), None),
])
def test_lost_answers(source: str, title: str | None) -> None:
    assert [f.title for f in of("lost-work", source)] == ([title] if title else [])


def test_what_is_left_in_the_file(tmp_path: Any) -> None:
    for mode, left in (("w", "c"), ("a", "abc")):
        for answer in "abc":
            with open(tmp_path / mode, mode) as file:
                file.write(answer)
        assert (tmp_path / mode).read_text() == left


# ---- the same question again

PAGE = "import streamlit as st\n" + OPENAI + "question = st.text_input('Ask')\nHERE\n"
TWICE = OPENAI + "def ask(text):\n    return " + ASK % "text" + ".output_text\n"


@pytest.mark.parametrize("source, again", [
    (PAGE.replace("HERE", "st.write(" + ASK % "question" + ".output_text)"), True),
    (PAGE.replace("HERE", "with st.spinner('Thinking'):\n    st.write(" + ASK % "question" + ".output_text)"), True),
    (PAGE.replace("HERE", "if question:\n    st.write(" + ASK % "question" + ".output_text)"), False),
    (PAGE.replace("HERE", "if not question:\n    st.stop()\nst.write(" + ASK % "question" + ".output_text)"), False),
    (PAGE.replace("HERE", "def ask(text):\n    return " + ASK % "text" + ".output_text\nst.write(ask(question))"), True),
    (PAGE.replace("HERE", "@st.cache_data\ndef ask(text):\n    return " + ASK % "text" + ".output_text\nst.write(ask(question))"), False),
    (PAGE.replace("HERE", "def show(text):\n    if st.button('Go'):\n        st.write(" + ASK % "text" + ")\nshow(question)"), False),
    (TWICE + "if ask('Is it spam?'):\n    print(ask('Is it spam?'))", True),
    (TWICE + "print(ask('Is it spam?') if ask('Is it spam?') else '')", True),
    (TWICE + "if ask('Is it spam?'):\n    print(ask('Why?'))", False),
])
def test_asks_again(source: str, again: bool) -> None:
    assert bool(of("asks-again", source)) is again


STATE = "import streamlit as st\n" + OPENAI + (
    "question = st.text_input('Ask')\nif st.button('Go'):\n    st.session_state.answer = " + ASK % "question"
    + ".output_text\nst.write(st.session_state.answer)\n"
)


@pytest.mark.parametrize("source, early", [
    (STATE, True),
    (STATE.replace("st.write(", "if 'answer' in st.session_state:\n    st.write("), False),
    (STATE.replace("question =", "if 'answer' not in st.session_state:\n    st.session_state.answer = ''\nquestion ="), False),
    (STATE.replace("question =", "st.session_state.answer = ''\nquestion ="), False),
    (STATE.replace("\nst.write", "\n    st.write"), False),
])
def test_an_answer_that_is_not_there_yet(source: str, early: bool) -> None:
    assert bool(of("empty-text", source)) is early
