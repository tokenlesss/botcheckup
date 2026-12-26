"""One text that is used as a list, a file that the model never reads, and pieces that nobody picks up."""

from __future__ import annotations

from textwrap import dedent, indent

import pytest

from botcheckup import check_source

ASK = '''import random
import pandas as pd
from pathlib import Path
from openai import OpenAI

client = OpenAI()

def ask(prompt):
    r = client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": prompt}])
    return r.choices[0].message.content or ""

'''


def of(rule: str, code: str) -> list[str]:
    return [f.title for f in check_source(ASK + code).findings if f.rule == rule]


@pytest.mark.parametrize("code, title", [
    ('names = ask("Five names")\nfor name in names:\n    print(name)\n', "`for name in names` goes through the letters"),
    ('names = ask("Five names").strip()\nfor i, name in enumerate(names):\n    print(i, name)\n',
     "`for name in names` goes through the letters"),
    ('for name in ask("Five names"):\n    print(name)\n', "`for name in ask('Five names')` goes through the letters"),
    ('text = open("book.txt").read()\nparts = [ask(f"Summarise: {part}") for part in text]\n',
     "`for part in text` goes through the letters"),
    ('with open("book.txt") as f:\n    text = f.read()\nfor line in text:\n    ask(line)\n',
     "`for line in text` goes through the letters"),
    ('text = Path("book.txt").read_text()\nfor line in text:\n    ask(line)\n', "`for line in text` goes through the letters"),
    ('for city in "Oslo, Rome":\n    ask(city)\n', "`for city in 'Oslo, Rome'` goes through the letters"),
    ('names = ask("Five names")\nprint("\\n".join(names))\n', "This puts every letter on its own"),
    ('names = ask("Five names")\nprint(random.choice(names))\n', "This picks one letter"),
])
def test_letter_by_letter(code: str, title: str) -> None:
    assert of("letter-by-letter", code) == [title]
    inside = "def main():\n" + indent(code, "    ")
    assert of("letter-by-letter", inside) == [title]


@pytest.mark.parametrize("code", [
    'names = ask("Five names")\nfor name in names.splitlines():\n    print(name)\n',
    'names = ask("Five names").split(",")\nfor name in names:\n    print(name)\n',
    'answer = ask("Hi")\nfor char in answer:\n    print(char)\n',
    'answer = ask("Hi")\nfor part in answer:\n    print(part, end="", flush=True)\n',
    'import sys\nanswer = ask("Hi")\nfor part in answer:\n    sys.stdout.write(part)\n',
    'import time\nanswer = ask("Hi")\nfor part in answer:\n    show(part)\n    time.sleep(0.02)\n',
    'answer = ask("Hi")\nmarks = sum(1 for mark in answer if mark == "!")\n',
    'names = ask("Five names")\nnames = names.split(",")\nfor name in names:\n    print(name)\n',
    'def show(names):\n    for name in names:\n        print(name)\n\nshow(ask("Five names").split(","))\n',
    'answer = ask("Hi")\nprint("".join(answer))\n',
    'data = open("a.bin", "rb").read()\nfor number in data:\n    print(number)\n',
    'with open("book.txt") as f:\n    for line in f:\n        ask(line)\n',
    'for word in "abc":\n    print(word)\n',
    'names, rest = ask("Five names"), 1\nfor name in names:\n    print(name)\n',
])
def test_no_letters_here(code: str) -> None:
    assert of("letter-by-letter", code) == []


def test_the_parts_of_a_reply_are_a_list() -> None:
    code = '''
    import anthropic
    client = anthropic.Anthropic()
    reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=1000, messages=[{"role": "user", "content": "Hi"}])
    for part in reply.content:
        print(part)
    '''
    assert "letter-by-letter" not in {f.rule for f in check_source(dedent(code)).findings}


@pytest.mark.parametrize("code, title", [
    ('text = open("invoice.pdf").read()\nask(text)\n', "A PDF can't be read as text"),
    ('with open("cv.docx", "r") as f:\n    text = f.read()\n', "A Word file can't be read as text"),
    ('path = "budget.XLSX"\ntext = Path(path).read_text()\n', "An Excel file can't be read as text"),
    ('talk = Path("talk.pptx")\ntext = talk.read_text(errors="ignore")\n', "A PowerPoint file can't be read as text"),
    ('data = open("budget.csv", "rb").read()\nask(f"What did I spend? {data}")\n', "The model gets the raw bytes of a file"),
    ('ask(f"What did I spend? {Path(name).read_bytes()}")\n', "The model gets the raw bytes of a file"),
    ('df = pd.read_csv("a.csv")\nask(f"Which month was best? {df}")\n', "The model sees only a part of this table"),
    ('df = pd.read_csv("a.csv")\nprompt = f"Which month was best? {df}"\nask(prompt)\n',
     "The model sees only a part of this table"),
    ('path = "report.txt"\nask(f"Summarise the file {path}")\n', "The model only gets the name of the file"),
    ('url = input("Address: ")\nask(f"Summarise this: {url}")\n', "The model only gets the address of the page"),
    ('page = "https://example.com/news"\nask(f"What is in {page}?")\n', "The model only gets the address of the page"),
])
def test_unread_file(code: str, title: str) -> None:
    assert of("unread-file", code) == [title]


@pytest.mark.parametrize("code", [
    'text = open("notes.txt").read()\nask(text)\n',
    'data = open("invoice.pdf", "rb").read()\nclient.files.create(file=data, purpose="user_data")\n',
    'df = pd.read_csv("a.csv")\nask(f"Which month was best? {df.to_csv(index=False)}")\nask(f"Rows: {len(df)}")\n',
    'df = pd.read_csv("a.csv")\nask(f"The first rows: {df.head()}")\n',
    'path = "report.txt"\ntext = open(path).read()\nask(f"Summarise {path}: {text}")\n',
    'path = "report.txt"\ntext = open(path).read()\nask(f"Summarise this. Its name is {path}. " + text)\n',
    'import requests\nurl = input("Address: ")\npage = requests.get(url).text\nask(f"Summarise this: {page}")\n',
    'url = input("Address: ")\nask(f"Write a friendly mail with this link in it: {url}")\n',
    'question = input("You: ")\nask(f"Explain this: {question}")\n',
    'url = input("Address: ")\nclient.responses.create(model="gpt-6-luna", tools=[{"type": "web_search"}], '
    'input=f"Summarise this: {url}")\n',
])
def test_the_model_can_read_this(code: str) -> None:
    assert of("unread-file", code) == []


def test_pieces_that_are_printed_as_one() -> None:
    pieces = '''
def stream(prompt):
    for chunk in client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": prompt}], stream=True):
        if chunk.choices:
            yield chunk.choices[0].delta.content or ""

'''
    title = "`stream` gives pieces, not a text"
    assert of("wrong-reply", pieces + 'print(stream("Hi"))\n') == [title]
    assert of("wrong-reply", pieces + 'answer = stream("Hi")\nprint("Bot:", answer)\n') == [title]
    assert of("wrong-reply", pieces + 'for piece in stream("Hi"):\n    print(piece, end="")\n') == []
    assert of("wrong-reply", pieces + 'print("".join(stream("Hi")))\nprint(*stream("Hi"))\n') == []


@pytest.mark.parametrize("test, title", [
    ("choice == 1", "This is never true"), ("choice != 1", "This is always true"),
])
def test_text_is_no_number(test: str, title: str) -> None:
    code = f'choice = input("1 or 2? ")\nif {test}:\n    ask("Hi")\n'
    assert of("always-true", code) == [title]
    assert of("always-true", code.replace("1:", '"1":')) == []
    assert of("always-true", code.replace("input(", "int(input(").replace('? ")', '? "))')) == []


def test_input_in_the_question_itself() -> None:
    assert of("always-true", 'while input("Again? 1 = yes ") == 1:\n    ask("Hi")\n') == ["This is never true"]
