"""Small rules of Python that get in the way of a first AI project, each with healthy code that looks like it."""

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


def of(rule: str, code: str) -> list[str]:
    return [f.title for f in check_source(code).findings if f.rule == rule]


@pytest.mark.parametrize("code, name", [
    ('while True:\n    input = input("> ")\n    print(ask(input))\n', "input"),
    ('def main():\n    input = input("> ")\n    print(ask(input))\nmain()\n', "input"),
    ('print = "hello"\nprint(ask("Hi"))\n', "print"),
    ('list = ["a", "b"]\nprint(ask("Hi"), list("ab"))\n', "list"),
    ('def main():\n    for q in ["a", "b"]:\n        str = ask(q).strip()\n        print(str)\nmain()\n', None),
    ('input = input("> ")\nprint(ask(input))\n', None),  # once is all right
    ('class Tool:\n    type = "function"\n\nprint(type(ask("Hi")))\n', None),
    ('class Tool:\n    input = "x"\n\nprint(ask(input("> ")))\n', None),
    ('def show(id, type="a"):\n    print(ask(id), type)\nshow("x")\nprint(id(client))\n', None),
    ('def main():\n    global input\n    input = input("> ")\n', None),
    ('question = input("> ")\nprint(ask(question))\n', None),
    ('try:\n    input = raw_input\nexcept NameError:\n    pass\nprint(ask(input("> ")))\n', None),
    ('import builtins\nprint = builtins.print\nprint(ask("Hi"))\n', None),
    ('from rich.console import Console\nprint = Console().print\nprint(ask("Hi"))\n', None),
    ('def main(fancy):\n    if fancy:\n        print = lambda text: None\n    print(ask("Hi"))\nmain(True)\n', None),
])
def test_the_name_of_a_function_for_something_else(code: str, name: str | None) -> None:
    assert of("python-slip", ASK + code) == ([f"`{name}` isn't a function any more"] if name else [])


def test_what_python_says_about_such_a_name() -> None:
    def why(code: str) -> str:
        return next(f.why for f in check_source(ASK + code).findings if f.rule == "python-slip")

    assert "UnboundLocalError" in why('def main():\n    input = input("> ")\n    print(ask(input))\nmain()\n')
    assert "UnboundLocalError" not in why('def main():\n    str = "a"\n    print(ask(str(5)))\nmain()\n')


@pytest.mark.parametrize("send, found", [
    ('client.responses.create(model="gpt-6-luna", input=input)', True),
    ('client.responses.create(model="gpt-6-luna", input=[{"role": "user", "content": input}])', True),
    ('question = input\nclient.responses.create(model="gpt-6-luna", input=question)', True),
    ('client.responses.create(model="gpt-6-luna", input=input("> "))', False),
    ('input = "Hi"\nclient.responses.create(model="gpt-6-luna", input=input)', False),
    ('for input in ["a", "b"]:\n    client.responses.create(model="gpt-6-luna", input=input)', False),
    ('def f(input):\n    return client.responses.create(model="gpt-6-luna", input=input)\nf("Hi")', False),
    ('with open("a.txt") as input:\n    client.responses.create(model="gpt-6-luna", input=input.read())', False),
])
def test_the_function_input_is_sent(send: str, found: bool) -> None:
    titles = of("wrong-argument", f"from openai import OpenAI\nclient = OpenAI()\n{send}\n")
    assert titles == (["`input` is a function here, and not what someone types"] if found else [])


@pytest.mark.parametrize("read, title", [
    ('os.environ("OPENAI_API_KEY")', "`os.environ` wants square brackets"),
    ('os.environ.get["OPENAI_API_KEY"]', "`os.environ.get` wants round brackets"),
    ('os.getenv["OPENAI_API_KEY"]', "`os.getenv` wants round brackets"),
    ("os.getenv(OPENAI_API_KEY)", "`OPENAI_API_KEY` lacks its quotes"),
    ("os.environ[OPENAI_API_KEY]", "`OPENAI_API_KEY` lacks its quotes"),
    ('os.environ["OPENAI_API_KEY"]', None),
    ('os.environ.get("OPENAI_API_KEY", "")', None),
    ('os.getenv("OPENAI_API_KEY")', None),
])
def test_how_a_key_is_read(read: str, title: str | None) -> None:
    code = f"import os\nfrom openai import OpenAI\nclient = OpenAI(api_key={read})\n"
    assert of("typo", code) == ([title] if title else [])


@pytest.mark.parametrize("first", [
    'KEY_NAME = "OPENAI_API_KEY"\n', "from settings import KEY_NAME\n", "from settings import *\n",
    "import settings as KEY_NAME\n",
])
def test_a_name_that_holds_the_name_of_the_key(first: str) -> None:
    assert of("typo", f"import os\n{first}from openai import OpenAI\nclient = OpenAI(api_key=os.environ[KEY_NAME])\n") == []


@pytest.mark.parametrize("word, found", [("main", True), ("_main_", True), ("__main__", False), ("__mp_main__", False)])
def test_the_name_of_the_main_file(word: str, found: bool) -> None:
    titles = of("always-true", f'{ASK}if __name__ == "{word}":\n    print(ask("Hi"))\n')
    assert titles == (["This part never runs"] if found else [])


@pytest.mark.parametrize("end, found", [
    ('def main():\n    print(ask("Hi"))\n\nmain\n', True),
    ('def main():\n    print(ask("Hi"))\n\nif __name__ == "__main__":\n    main\n', True),
    ('async def main():\n    print(ask("Hi"))\n\nmain\n', True),
    ('def main():\n    print(ask("Hi"))\n\nmain()\n', False),
    ('def helper():\n    return 1\n\nhelper\nprint(ask("Hi"))\n', False),
    ('answer = ask("Hi")\nanswer\n', False),
])
def test_a_function_that_is_only_named(end: str, found: bool) -> None:
    titles = [t for t in of("python-slip", ASK + end) if t.endswith("never runs")]
    assert titles == (["`main` never runs"] if found else [])


@pytest.mark.parametrize("body, found", [
    ("    for q in questions:\n        return ask(q)\n", True),
    ("    for q in questions:\n        a = ask(q)\n        print(a)\n        return a\n", True),
    ("    for i in range(len(questions)):\n        return ask(questions[i])\n", True),
    ("    for q in questions:\n        answers.append(ask(q))\n    return answers\n", False),
    ("    for q in questions:\n        a = ask(q)\n        if a:\n            return a\n", False),
    ("    for q in questions:\n        if not q:\n            continue\n        return ask(q)\n", False),
    ("    for attempt in range(3):\n        try:\n            return ask(questions[0])\n        except OSError:\n"
     "            pass\n", False),
    ("    for attempt in range(3):\n        a = ask(questions[0])\n        return a\n", False),
    ("    for q in questions:\n        print(ask(q))\n", False),
])
def test_a_return_in_a_loop(body: str, found: bool) -> None:
    titles = of("python-slip", f"{ASK}def all_of(questions):\n    answers = []\n{body}\nall_of(['a', 'b'])\n")
    assert titles == (["This loop stops after the first turn"] if found else [])


@pytest.mark.parametrize("loop, found", [
    ("for i in range(len(questions)):\n    print(ask(i))", True),
    ("for i in range(len(questions)):\n    print(ask(questions[i]))", False),
    ("for i in range(len(questions)):\n    print(questions[i], ask(i))", False),
    ("for i, q in enumerate(questions):\n    print(i, ask(q))", False),
    ("for i in range(3):\n    print(ask(i))", False),
])
def test_the_number_of_a_question(loop: str, found: bool) -> None:
    titles = of("wrong-argument", f'{ASK}questions = ["a", "b"]\n{loop}\n')
    assert titles == (["`i` is a number, and not one of `questions`"] if found else [])


@pytest.mark.parametrize("line, rule, title", [
    ('df["summary"] = ask(df["text"])', "unread-file", "This sends the whole column at once"),
    ('df["summary"] = df["text"].apply(ask(df["text"]))', "too-early", "`ask` runs right here, and not for each row"),
    ('df["summary"] = df["text"].apply(ask)', "too-early", None),
    ('df["summary"] = df["text"].map(ask)', "too-early", None),
    ('df["summary"] = [ask(text) for text in df["text"]]', "unread-file", None),
    ('df["summary"] = ask(df["text"].iloc[0])', "unread-file", None),
    ('df["summary"] = df["text"].apply(asker("short"))', "too-early", None),
])
def test_a_table_and_a_function(line: str, rule: str, title: str | None) -> None:
    maker = 'def asker(style):\n    def one(text):\n        return ask(style + text)\n    return one\n\n'
    code = f'import pandas as pd\n{ASK}{maker}df = pd.read_csv("reviews.csv")\n{line}\nprint(df)\n'
    assert of(rule, code) == ([title] if title else [])


@pytest.mark.parametrize("numbers, found", [
    ("a, b", True), ("a.data[0], b.data[0]", True), ("a.data[0].embedding, b.data[0].embedding", False),
])
def test_the_numbers_of_a_text(numbers: str, found: bool) -> None:
    code = f'''import numpy as np
from openai import OpenAI
client = OpenAI()
a = client.embeddings.create(model="text-embedding-3-small", input="cat")
b = client.embeddings.create(model="text-embedding-3-small", input="dog")
print(np.dot({numbers}))
'''
    assert of("wrong-reply", code) == (["The numbers are deeper inside this reply"] if found else [])


@pytest.mark.parametrize("lines, found", [
    ('age = 5\nask("I am " + age)', True),
    ('age = int(input("Age: "))\nask("I am " + age + " years old")', True),
    ('words = ["a"]\nask("There are " + len(words) + " words")', True),
    ('age = 5\nask("I am " + str(age))', False),
    ('age = input("Age: ")\nask("I am " + age)', False),
    ('age = 5\nage = str(age)\nask("I am " + age)', False),
    ('def years(age):\n    return ask("I am " + age)\nage = 5\nyears("5")', False),
    ('total = 5 + 6\nask("Hi" + "!")', False),
    ('import numpy as np\nask("Hi " + "!" * 3)', False),
])
def test_a_number_and_a_text(lines: str, found: bool) -> None:
    titles = [t for t in of("broken-prompt", f"{ASK}{lines}\n") if "is a number" in t]
    assert bool(titles) is found


@pytest.mark.parametrize("line, found", [
    ('ask("Write about {}").format("cats")', True),
    ('print("The answer: {}").format(ask("Hi"))', True),
    ('ask("Write about {}".format("cats"))', False),
    ('print("The answer: {}".format(ask("Hi")))', False),
    ('ask("Write a template with {name} in it").format(name="Ada")', True),
    ('ask("Write a template").format(name="x")', False),
])
def test_format_behind_the_wrong_bracket(line: str, found: bool) -> None:
    titles = [t for t in of("broken-prompt", f"{ASK}{line}\n") if "`.format`" in t]
    assert bool(titles) is found


@pytest.mark.parametrize("loop, found", [
    ('r = SEND\n    print(r)\n    messages.append({"role": "user", "content": input()})', True),
    ('messages.append({"role": "user", "content": input()})\n    r = SEND\n    print(r)', False),
    ('messages += [{"role": "user", "content": input()}]\n    r = SEND\n    messages.append({"role": "user", '
     '"content": "Go on"})', False),
    ('fill(messages)\n    r = SEND\n    messages.append({"role": "user", "content": "Go on"})', False),
    ('if messages:\n        r = SEND\n    messages.append({"role": "user", "content": input()})', False),
])
def test_the_first_request_has_nothing_in_it(loop: str, found: bool) -> None:
    send = 'client.chat.completions.create(model="gpt-6-luna", messages=messages)'
    code = f"from openai import OpenAI\nclient = OpenAI()\nmessages = []\nfor turn in range(9):\n    {loop}\n"
    titles = [t for t in of("wrong-message", code.replace("SEND", send)) if t.startswith("The first request")]
    assert bool(titles) is found


@pytest.mark.parametrize("package, call, heat, most", [
    ("from openai import OpenAI", 'OpenAI().chat.completions.create(model="gpt-4.1", messages=m, temperature=T)', 5, 2),
    ("from openai import OpenAI", 'OpenAI().chat.completions.create(model="gpt-4.1", messages=m, temperature=T)', 1.5, None),
    ("from google import genai", 'genai.Client().models.generate_content(model="gemini-3-flash", contents="Hi", '
     'config=genai.types.GenerateContentConfig(temperature=T))', 3, 2),
    ("from anthropic import Anthropic",
     'Anthropic().messages.create(model="claude-haiku-4-5", max_tokens=99, messages=m, temperature=T)', 1, None),
])
def test_a_temperature_that_is_too_high(package: str, call: str, heat: float, most: int | None) -> None:
    code = f'{package}\nm = [{{"role": "user", "content": "Hi"}}]\nprint({call.replace("=T", f"={heat}")})\n'
    titles = [t for t in of("old-setting", code) if "more than" in t]
    assert titles == ([f"`temperature` can't be more than {most}"] if most else [])


@pytest.mark.parametrize("line, hint", [
    ("pip install openai", "belongs in the terminal"),
    ("print(“Hello”)", "curly quotes"),
    ("x\u00a0= 1", "type them again"),
    ("print('a'", ""),
])
def test_a_file_that_python_cant_read(tmp_path: Path, line: str, hint: str) -> None:
    (tmp_path / "agent.py").write_text(f"import openai\n{line}\n", encoding="utf-8")
    report = check(str(tmp_path))
    assert len(report.unreadable) == 1
    reason = report.unreadable[0][1]
    assert hint in reason if hint else "terminal" not in reason and "quotes" not in reason
