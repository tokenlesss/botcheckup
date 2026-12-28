"""Things that aren't there any more, or not yet, and values that are nearly what's wanted. Each check has healthy code
that looks like the mistake."""

from __future__ import annotations

import pytest

from botcheckup import check_source
from botcheckup._project import Project
from botcheckup._repair import mend

CLAUDE = '''import anthropic
import csv, os, re, threading
from concurrent.futures import ThreadPoolExecutor

client = anthropic.Anthropic()

def ask(prompt):
    r = client.messages.create(model="claude-sonnet-5-6", max_tokens=500, messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in r.content if b.type == "text")

'''
OPENAI = '''import json
from openai import OpenAI

client = OpenAI()

'''


def of(rule: str, code: str) -> list[str]:
    return [f.title for f in check_source(code).findings if f.rule == rule]


def fixed(code: str) -> str:
    """What `botcheckup --fix` makes of it."""
    project = Project()
    project.add_source("agent.py", code)
    return mend(project, {"agent.py": code}).after.get("agent.py", code)


@pytest.mark.parametrize("code, found", [
    ('with open("a.csv") as f:\n    rows = csv.DictReader(f)\nfor row in rows:\n    print(ask(row["text"]))\n', True),
    ('with open("a.csv") as f:\n    rows = csv.reader(f)\nprint([ask(r[0]) for r in rows])\n', True),
    ('with open("a.csv") as f:\n    rows = csv.reader(f)\nall_rows = list(rows)\nask(str(all_rows))\n', True),
    ('with open("a.txt") as f:\n    print("opened")\nprint(ask(f.read()))\n', True),
    ('with open("a.txt") as f:\n    lines = (x.strip() for x in f)\nfor line in lines:\n    ask(line)\n', True),
    ('with open("a.csv") as f:\n    rows = list(csv.DictReader(f))\nfor row in rows:\n    print(ask(row["text"]))\n', False),
    ('with open("a.csv") as f:\n    rows = csv.DictReader(f)\n    for row in rows:\n        ask(row["text"])\n', False),
    ('with open("a.csv") as f:\n    rows = csv.DictReader(f)\n    rows = list(rows)\nfor row in rows:\n    ask(row["a"])\n',
     False),
    ('with open("a.txt") as f:\n    text = f.read()\nprint(ask(text), f.name)\n', False),
    ('with open("a.txt") as f:\n    text = f.read()\nwith open("b.txt") as f:\n    print(ask(f.read()))\n', False),
])
def test_a_file_that_is_closed(code: str, found: bool) -> None:
    assert of("unread-file", CLAUDE + code) == (["This file is closed already"] if found else [])


@pytest.mark.parametrize("code, found", [
    ('f = open("a.txt")\nprint(len(f.read()))\nprint(ask(f.read()))\n', True),
    ('with open("a.txt") as f:\n    print(f.read())\n    print(ask(f.read()))\n', True),
    ('def main():\n    f = open("a.txt")\n    lines = f.readlines()\n    if lines:\n        ask(f.read())\nmain()\n', True),
    ('f = open("a.txt")\nprint(len(f.read()))\nf.seek(0)\nprint(ask(f.read()))\n', False),
    ('f = open("a.txt")\nif len("a"):\n    text = f.read()\nelse:\n    text = f.read()\nask(text)\n', False),
    ('with open("a.txt") as f:\n    a = f.read()\nwith open("b.txt") as f:\n    b = f.read()\nask(a + b)\n', False),
    ('f = open("a.txt")\nfirst = f.read(10)\nrest = f.read()\nask(first + rest)\n', False),
])
def test_a_second_read(code: str, found: bool) -> None:
    assert of("unread-file", CLAUDE + code) == (["`f` has nothing left to read here"] if found else [])


PAGES = 'from pypdf import PdfReader\nreader = PdfReader("book.pdf")\ntext = ""\n'


@pytest.mark.parametrize("loop, found", [
    ("for page in reader.pages:\n    text = page.extract_text()\n", True),
    ("for page in reader.pages:\n    print(page)\n    text = page.extract_text()\n", True),
    ("for page in reader.pages:\n    text += page.extract_text()\n", False),
    ("for page in reader.pages:\n    text = text + page.extract_text()\n", False),
    ("for page in reader.pages:\n    if page.images:\n        text = page.extract_text()\n", False),
    ("for page in reader.pages:\n    text = page.extract_text()\n    if text:\n        break\n", False),
    ("for page in reader.pages:\n    text = page.extract_text()\n    print(ask(text))\n", False),
])
def test_only_the_last_page(loop: str, found: bool) -> None:
    code = CLAUDE + PAGES + loop + 'print(ask("Summarize: " + text))\n'
    assert of("unread-file", code) == (["`text` only keeps the last one"] if found else [])
    if found:
        assert "    text += page.extract_text()\n" in fixed(code)


@pytest.mark.parametrize("code, found", [
    ('prompt = "Hi NAME"\nprompt.replace("NAME", "Ada")\nask(prompt)\n', True),
    ('prompt = input("> ")\nprompt.strip()\nask(prompt)\n', True),
    ('prompt = "Hi NAME"\nprompt = prompt.replace("NAME", "Ada")\nask(prompt)\n', False),
    ('prompt = "Hi NAME"\nprint(prompt.replace("NAME", "Ada"))\nask(prompt)\n', False),
    ('from pathlib import Path\nprompt = Path("a.txt")\nprompt.replace("b.txt")\nask("Hi")\n', False),
    ('def tidy(prompt):\n    prompt.replace("a", "b", inplace=True)\n    return ask(prompt)\ntidy(1)\n', False),
])
def test_a_text_that_stays_the_same(code: str, found: bool) -> None:
    name = "prompt"
    assert of("broken-prompt", CLAUDE + code) == ([f"This line doesn't change `{name}`"] if found else [])
    if found:
        assert "\nprompt = prompt." in fixed(CLAUDE + code)


@pytest.mark.parametrize("code, found", [
    ('with ThreadPoolExecutor() as pool:\n    answers = pool.map(ask, ["a", "b"])\nprint(answers[0])\n', True),
    ('pool = ThreadPoolExecutor()\nanswers = pool.map(ask, ["a", "b"])\nprint(len(answers))\n', True),
    ('answers = map(ask, ["a", "b"])\nprint(answers[0])\n', True),
    ('answers = (ask(q) for q in "ab")\nprint(answers[0])\n', True),
    ('with ThreadPoolExecutor() as pool:\n    answers = list(pool.map(ask, ["a", "b"]))\nprint(answers[0])\n', False),
    ('with ThreadPoolExecutor() as pool:\n    answers = pool.map(ask, ["a", "b"])\nfor a in answers:\n    print(a)\n', False),
    ('from multiprocessing import Pool\nwith Pool() as pool:\n    answers = pool.map(ask, ["a"])\nprint(answers[0])\n',
     False),
    ('answers = map(ask, ["a", "b"])\nanswers = list(answers)\nprint(answers[0])\n', False),
])
def test_something_that_is_no_list(code: str, found: bool) -> None:
    assert of("python-slip", CLAUDE + code) == (["`answers` isn't a list"] if found else [])
    if found:
        assert "list(" in fixed(CLAUDE + code)


CHAT = '''def chat(question, history=None):
{first}    history.append({{"role": "user", "content": question}})
    r = client.messages.create(model="claude-sonnet-5-6", max_tokens=500, messages=history)
    return "".join(b.text for b in r.content if b.type == "text")
'''


@pytest.mark.parametrize("first, call, found", [
    ("", 'print(chat("Hi"))\n', True),
    ("", 'print(chat("Hi", []))\n', False),
    ("", 'print(chat("Hi", history=[]))\n', False),
    ("", "", False),
    ("    if history is None:\n        history = []\n", 'print(chat("Hi"))\n', False),
    ("    history = history or []\n", 'print(chat("Hi"))\n', False),
    ("    history = [] if history is None else history\n", 'print(chat("Hi"))\n', False),
])
def test_none_has_no_append(first: str, call: str, found: bool) -> None:
    code = CLAUDE + CHAT.format(first=first) + call
    assert of("python-slip", code) == (["`history` is `None` here"] if found else [])
    if found:
        assert "    if history is None:\n        history = []\n    history.append" in fixed(code)


SEND = 'client.messages.create(model="claude-sonnet-5-6", max_tokens=500, messages=[{"role": "user", "content": "Hi"}])'


@pytest.mark.parametrize("code, line", [
    (f"try:\n    r = {SEND}\nexcept Exception as e:\n    print(e)\nprint(r.content)\n", "raise"),
    (f"def go():\n    try:\n        r = {SEND}\n    except Exception as e:\n        print(e)\n    return r.content\ngo()\n",
     "return"),
    (f"for q in 'ab':\n    try:\n        r = {SEND}\n    except Exception as e:\n        print(e)\n    print(r.content)\n",
     "continue"),
    (f"try:\n    r = {SEND}\n    print(r.content)\nexcept Exception as e:\n    print(e)\n", None),
    (f"try:\n    r = {SEND}\nexcept Exception as e:\n    print(e)\n    raise\nprint(r.content)\n", None),
    (f"try:\n    r = {SEND}\nexcept Exception as e:\n    print(e)\n    r = None\nprint(r)\n", None),
    (f"r = None\ntry:\n    r = {SEND}\nexcept Exception as e:\n    print(e)\nprint(r)\n", None),
    (f"try:\n    r = {SEND}\nexcept Exception as e:\n    print(e)\nelse:\n    print(r.content)\n", None),
    (f"import sys\ntry:\n    r = {SEND}\nexcept Exception as e:\n    print(e)\n    sys.exit()\nprint(r.content)\n", None),
])
def test_what_an_error_skipped(code: str, line: str | None) -> None:
    assert of("python-slip", CLAUDE + code) == (["After an error, there's no `r`"] if line else [])
    if line:
        assert f"print(e)\n{' ' * (8 if 'def ' in code or 'for ' in code else 4)}{line}\n" in fixed(CLAUDE + code)


@pytest.mark.parametrize("code, found", [
    ('DEBUG = os.getenv("DEBUG", "False")\nif DEBUG:\n    print(ask("Hi"))\n', True),
    ('if os.environ.get("DEBUG", "0"):\n    print(ask("Hi"))\n', True),
    ('DEBUG = bool(os.getenv("DEBUG", "false"))\nprint(DEBUG, ask("Hi"))\n', True),
    ('DEBUG = os.getenv("DEBUG", "no")\nif not DEBUG:\n    print(ask("Hi"))\n', True),
    ('DEBUG = os.getenv("DEBUG")\nif DEBUG:\n    print(ask("Hi"))\n', False),
    ('DEBUG = os.getenv("DEBUG", "False") == "True"\nif DEBUG:\n    print(ask("Hi"))\n', False),
    ('DEBUG = os.getenv("DEBUG", "")\nif DEBUG:\n    print(ask("Hi"))\n', False),
    ('DEBUG = os.getenv("DEBUG", "False")\nif DEBUG == "True":\n    print(ask("Hi"))\n', False),
    ('DEBUG = bool(int(os.getenv("DEBUG", "0")))\nif DEBUG:\n    print(ask("Hi"))\n', False),
])
def test_a_no_that_counts_as_yes(code: str, found: bool) -> None:
    assert len(of("always-true", CLAUDE + code)) == found


@pytest.mark.parametrize("code, found", [
    ('text = ask("Hi")\nprint(re.search(r"Action: (.*)", text).group(1))\n', True),
    ('text = ask("Hi")\nm = re.match(r"(\\w+)", text)\nprint(m.group(1))\n', True),
    ('print(re.findall(r"\\d+", ask("A number"))[0])\n', True),
    ('text = ask("Hi")\nm = re.match(r"(\\w+)", text)\nif m:\n    print(m.group(1))\n', False),
    ('text = ask("Hi")\nif not (m := re.match(r"(\\w+)", text)):\n    raise ValueError(text)\nprint(m.group(1))\n', False),
    ('text = ask("Hi")\ntry:\n    print(re.search(r"a", text).group())\nexcept AttributeError:\n    print(text)\n', False),
    ('ask("Hi")\nprint(re.search(r"a", "banana").group())\n', False),
])
def test_a_pattern_that_may_not_be_there(code: str, found: bool) -> None:
    assert of("exact-answer", CLAUDE + code) == (["The reply may not have this pattern in it"] if found else [])


def test_a_plan_that_never_starts() -> None:
    start = CLAUDE + 'import schedule\nschedule.every().day.at("08:00").do(ask, "News?")\n'
    assert of("too-early", start + "schedule.run_pending()\n") == ["The program ends before it's time"]
    assert of("too-early", start + "import time\nwhile True:\n    schedule.run_pending()\n    time.sleep(1)\n") == []


@pytest.mark.parametrize("server, found", [
    ('server = smtplib.SMTP("smtp.gmail.com", 587)\n', "The mail server doesn't take a password yet"),
    ('server = smtplib.SMTP("smtp.gmail.com", 587)\nserver.starttls()\n', None),
    ('server = smtplib.SMTP("smtp.gmail.com", 465)\n', "This port wants another way to connect"),
    ('server = smtplib.SMTP_SSL("smtp.gmail.com", 465)\n', None),
    ('server = smtplib.SMTP("localhost", 1025)\n', None),
])
def test_mail(server: str, found: str | None) -> None:
    code = CLAUDE + "import smtplib\n" + server + 'server.login("a", "b")\nserver.sendmail("a", "b", ask("A poem"))\n'
    assert of("too-early", code) == ([found] if found else [])
    if found:
        assert ("server.starttls()\nserver.login" if "587" in server else "SMTP_SSL(") in fixed(code)


@pytest.mark.parametrize("args, found", [
    ('("bees")', True), ("(q)", True), ("(q,)", False), ("[q]", False), ("q", False), ('("a", "b")', False),
])
def test_one_value_in_brackets(args: str, found: bool) -> None:
    code = CLAUDE + f'for q in ["one", "two"]:\n    threading.Thread(target=ask, args={args}).start()\n'
    assert of("wrong-argument", code) == (["`args` needs a comma here"] if found else [])


# ---------------------------------------------------------------- nearly right

PICTURE = '''import anthropic, base64, mimetypes, os
from pathlib import Path

client = anthropic.Anthropic()

def look(path):
{read}
    r = client.messages.create(model="claude-sonnet-5-6", max_tokens=500, messages=[{{"role": "user", "content": [
        {{"type": "image", "source": {{"type": "base64", "media_type": {kind}, "data": data}}}},
        {{"type": "text", "text": "What is this?"}}]}}])
    return "".join(b.text for b in r.content if b.type == "text")
'''
READ = '    data = base64.b64encode(open({}, "rb").read()).decode()'


@pytest.mark.parametrize("read, kind, found", [
    (READ.format("path"), '"image/jpg"', "Claude doesn't know `image/jpg`"),
    (READ.format("path"), '"image/bmp"', "Claude doesn't know `image/bmp`"),
    (READ.format("path"), '"image/jpeg"', None),
    (READ.format('"holiday.jpg"'), '"image/png"', "`holiday.jpg` isn't `image/png`"),
    (READ.format('"holiday.jpg"'), '"image/jpeg"', None),
    (READ.format('"cat.PNG"'), '"image/png"', None),
    ('    data = base64.b64encode(Path("cat.png").read_bytes()).decode()', '"image/webp"', "`cat.png` isn't `image/webp`"),
    ('    with open("cat.png", "rb") as f:\n        data = base64.b64encode(f.read()).decode()', '"image/jpeg"',
     "`cat.png` isn't `image/jpeg`"),
    (READ.format("path"), "f\"image/{path.split('.')[-1]}\"", "This goes wrong for a file that ends in `.jpg`"),
    ('    end = Path(path).suffix[1:]\n' + READ.format("path"), 'f"image/{end}"',
     "This goes wrong for a file that ends in `.jpg`"),
    ('    end = Path(path).suffix[1:]\n    if end == "jpg":\n        end = "jpeg"\n' + READ.format("path"),
     'f"image/{end}"', None),
    ('    end = Path(path).suffix[1:].replace("jpg", "jpeg")\n' + READ.format("path"), 'f"image/{end}"', None),
    (READ.format("path"), "mimetypes.guess_type(path)[0]", None),
])
def test_the_kind_of_a_picture(read: str, kind: str, found: str | None) -> None:
    code = PICTURE.format(read=read, kind=kind)
    assert of("wrong-message", code) == ([found] if found else [])
    if found and "jpg" in found and "goes" not in found:
        assert '"media_type": "image/jpeg"' in fixed(code)


@pytest.mark.parametrize("code, name", [
    ('file = client.files.create(file=open("a.pdf", "rb"), purpose="user_data")\n'
     'r = client.responses.create(model="gpt-6-luna", input=[{"role": "user", "content": [\n'
     '    {"type": "input_file", "file_id": FILE}, {"type": "input_text", "text": "Hi"}]}])\nprint(r.output_text)\n', "file"),
    ('first = client.responses.create(model="gpt-6-luna", input="Hi")\n'
     'r = client.responses.create(model="gpt-6-luna", input="More", previous_response_id=FILE)\nprint(r.output_text)\n',
     "first"),
    ('file = client.files.create(file=open("a.jsonl", "rb"), purpose="batch")\n'
     'client.batches.create(input_file_id=FILE, endpoint="/v1/responses", completion_window="24h")\n', "file"),
])
def test_an_id(code: str, name: str) -> None:
    wrong, right = (OPENAI + code.replace("FILE", x) for x in (name, f"{name}.id"))
    assert of("wrong-argument", wrong) == [f"`{name}` isn't an id"]
    assert of("wrong-argument", right) == []
    assert fixed(wrong) == right


def test_the_check_of_a_text() -> None:
    code = OPENAI + 'check = client.moderations.create(input=input("> "))\nif check.flagged:\n    print("No")\n'
    assert of("wrong-reply", code) == ["There's no `flagged` here yet"]
    right = fixed(code)
    assert "check.results[0].flagged" in right and of("wrong-reply", right) == []


def test_two_embeddings() -> None:
    make = 'client.embeddings.create(model="text-embedding-3-small", input="{}").data[0].embedding'
    start = OPENAI + f'a = {make.format("cat")}\nb = {make.format("dog")}\n'
    assert of("wrong-search", start + "print(a * b)\n") == ["Python can't calculate with a list of numbers like this"]
    assert of("wrong-search", start + "import numpy as np\nprint(np.dot(a, b))\n") == []
    assert of("wrong-search", start + "import numpy as np\nprint(np.array(a) @ np.array(b))\n") == []


@pytest.mark.parametrize("setting, sent, use, found", [
    ("", '[{"role": "user", "content": "Hi"}]', '"It says " + answer', True),
    ("", '[{"role": "user", "content": "Hi"}]', 'f"It says {answer}"', True),
    ("", '[{"role": "user", "content": "Hi"}]', "answer.strip()", True),
    ("", '[{"role": "user", "content": "Hi"}]', 'answer[-1]["content"]', False),
    ("", '"Hi"', "answer.strip()", False),
    (", return_full_text=False", '[{"role": "user", "content": "Hi"}]', "answer.strip()", False),
])
def test_a_local_model(setting: str, sent: str, use: str, found: bool) -> None:
    code = 'from transformers import pipeline\npipe = pipeline("text-generation", model="Qwen/Qwen3-0.6B")\n' + (
        f'out = pipe({sent}, max_new_tokens=50{setting})\nanswer = out[0]["generated_text"]\nprint({use})\n')
    assert of("wrong-reply", code) == (["This is the whole conversation, and not the answer"] if found else [])


WEB = '''from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import OpenAI

app = FastAPI()
client = OpenAI()

@app.get("/chat")
def chat(q: str):
    stream = client.chat.completions.create(
        model="gpt-6-luna", messages=[{"role": "user", "content": q}], stream=True)
'''


@pytest.mark.parametrize("end, found", [
    ("    return stream\n", True),
    ("    return StreamingResponse(stream)\n", True),
    ('    def pieces():\n        for part in stream:\n            if part.choices:\n'
     '                yield part.choices[0].delta.content or ""\n    return StreamingResponse(pieces())\n', False),
])
def test_a_stream_in_a_web_app(end: str, found: bool) -> None:
    assert of("wrong-reply", WEB + end) == (["The browser can't read this stream"] if found else [])


def test_a_reply_for_json() -> None:
    ask = 'r = client.responses.create(model="gpt-6-luna", input="Hi")\nprint(r.output_text)\n'
    code = OPENAI + ask + 'print(json.dumps(r))\n'
    assert of("result-not-text", code) == ["JSON has no way to write a whole reply"]
    assert 'json.dumps(r.model_dump(mode="json"))' in fixed(code)
    assert of("result-not-text", OPENAI + ask + "print(json.dumps(r.model_dump()))\n") == []
    assert of("result-not-text", OPENAI + ask + "print(json.dumps(r, default=str))\n") == []


SCHEMA = '{{"type": "object", "properties": {{"a": {{"type": "string"}}, "b": {{"type": "string"}}}}{}}}'


@pytest.mark.parametrize("more, titles", [
    ("", ["`strict` needs one more line"]),
    (', "required": ["a"], "additionalProperties": False', ["`strict` wants every field in `required`"]),
    (', "required": ["a", "b"], "additionalProperties": False', []),
])
def test_the_form_of_an_answer(more: str, titles: list[str]) -> None:
    schema = SCHEMA.format(more)
    chat = f'{{"type": "json_schema", "json_schema": {{"name": "x", "strict": True, "schema": {schema}}}}}'
    form = f'{{"format": {{"type": "json_schema", "name": "x", "strict": True, "schema": {schema}}}}}'
    assert of("wrong-argument", OPENAI + (
        'client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": "Hi"}], '
        f"response_format={chat})\n")) == titles
    assert of("wrong-argument", OPENAI + f'client.responses.create(model="gpt-6-luna", input="Hi", text={form})\n') == titles
    assert of("wrong-argument", OPENAI + (
        'client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": "Hi"}], '
        f"response_format={chat.replace('True', 'False')})\n")) == []
    claude = f'{{"format": {{"type": "json_schema", "schema": {schema}}}}}'
    code = CLAUDE + SEND.replace("messages=", f"output_config={claude}, messages=")
    assert of("wrong-argument", code) == (["This schema needs one more line"] if not more else [])
