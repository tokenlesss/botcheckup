"""Functions around an AI call: no answer that comes back, a start at the wrong moment, the wrong things handed over."""

from __future__ import annotations

from typing import Any

import pytest

from botcheckup import check_source

ASK = """from openai import OpenAI
client = OpenAI()
def ask(text, system="Be kind."):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    return client.chat.completions.create(model="gpt-6-luna", messages=messages).choices[0].message.content or ""
"""
LATER = """import asyncio
from openai import AsyncOpenAI
client = AsyncOpenAI()
async def ask(text):
    messages = [{"role": "user", "content": text}]
    reply = await client.chat.completions.create(model="gpt-6-luna", messages=messages)
    return reply.choices[0].message.content or ""
"""


def of(name: str, source: str) -> list[Any]:
    return [f for f in check_source(source).findings if f.rule == name]


# ---- a function that gives nothing back

@pytest.mark.parametrize("function, use, caught", [
    ("story = ask(topic)", "story = write('bees')\nprint(ask(story))", True),
    ("print(ask(topic))", "print('Story: ' + write('bees'))", True),
    ("print(ask(topic))", "print(f'Story: {write(1)}')", True),
    ("print(ask(topic))", "open('story.txt', 'w').write(write('bees'))", True),
    ("print(ask(topic))", "write('bees')", False),  # it only shows the answer, and nobody asks for more
    ("print(ask(topic))", "done = write('bees')", False),
    ("print(ask(topic))", "done = write('bees')\nif done:\n    print('Yes')", False),
    ("return ask(topic)", "story = write('bees')\nprint(ask(story))", False),
    ("if topic:\n        return ask(topic)\n    print('No topic')", "story = write('bees')\nprint(ask(story))", False),
    ("yield ask(topic)", "for story in write('bees'):\n    print(story)", False),
])
def test_an_answer_that_stays_inside(function: str, use: str, caught: bool) -> None:
    assert bool(of("no-return", f"{ASK}def write(topic):\n    {function}\n{use}\n")) is caught


def test_the_fix_names_the_line_to_change() -> None:
    [found] = of("no-return", ASK + "def write(topic):\n    print(ask(topic))\nstory = write('bees')\nprint(ask(story))\n")
    assert "`return ask(topic)` (line 7)" in found.fix and "`story` is `None`" in found.why


@pytest.mark.parametrize("use, caught", [
    ("    story = await write('bees')\n    print(await ask(story))", True),
    ("    job = write('bees')\n    await job", False),
    ("    jobs = []\n    jobs.append(write('bees'))\n    await asyncio.gather(*jobs)", False),
])
def test_a_job_for_later_is_no_answer(use: str, caught: bool) -> None:
    source = f"{LATER}async def write(topic):\n    print(await ask(topic))\nasync def main():\n{use}\nasyncio.run(main())\n"
    assert bool(of("no-return", source)) is caught


@pytest.mark.parametrize("handler, use, caught", [
    ("print(error)", "answer = safe('Hi')\nprint(answer.upper())", True),
    ("print(error)", "answer = safe('Hi')\nprint('It says ' + answer)", True),
    ("print(error)", "answer = safe('Hi')\nif answer:\n    print(answer.upper())", False),
    ("print(error)", "answer = safe('Hi') or 'Sorry'\nprint(answer.upper())", False),
    ("print(error)", "answer = safe('Hi')\nprint(answer)", False),
    ("return 'Sorry'", "answer = safe('Hi')\nprint(answer.upper())", False),
    ("raise", "answer = safe('Hi')\nprint(answer.upper())", False),
    ("sys.exit(1)", "answer = safe('Hi')\nprint(answer.upper())", False),
])
def test_nothing_after_an_error(handler: str, use: str, caught: bool) -> None:
    source = f"import sys\n{ASK}def safe(text):\n    try:\n        return ask(text)\n    except Exception as error:\n"
    assert any("is `None` when" in f.title for f in of("empty-text", f"{source}        {handler}\n{use}\n")) is caught


@pytest.mark.parametrize("use, caught", [
    ("for text in TEXTS:\n        pool.submit(ask, text)", True),
    ("futures = [pool.submit(ask, text) for text in TEXTS]", True),
    ("futures = [pool.submit(ask, text) for text in TEXTS]\n    print([f.result() for f in futures])", False),
    ("futures = [pool.submit(ask, text) for text in TEXTS]\n    for f in as_completed(futures):\n        print(f)", False),
    ("pool.submit(show, 'Hi')", False),  # show() prints it by itself
])
def test_nobody_picks_up_the_answers(use: str, caught: bool) -> None:
    source = (
        f"{ASK}from concurrent.futures import ThreadPoolExecutor, as_completed\nTEXTS = ['a', 'b']\n"
        f"def show(text):\n    print(ask(text))\nwith ThreadPoolExecutor() as pool:\n    {use}\n"
    )
    assert bool(of("lost-work", source)) is caught


# ---- a function that runs too early

@pytest.mark.parametrize("line, fix", [
    ("Thread(target=ask('bees')).start()", "`target=ask, args=('bees',)`"),
    ("Thread(target=ask('bees', 'Be short.')).start()", "`target=ask, args=('bees', 'Be short.')`"),
    ("Thread(target=news()).start()", "`target=news`"),
    ("Thread(target=ask, args=('bees',)).start()", None),
    ("Timer(5, news()).start()", "`news`"),
    ("schedule.every().day.at('09:00').do(news())", "`news`"),
    ("schedule.every().day.at('09:00').do(ask('news'))", "`ask, 'news'`"),
    ("schedule.every().day.at('09:00').do(news)", None),
    ("Button(root, text='Ask', command=news())", "`command=news`"),
    ("Button(root, text='Ask', command=ask('bees'))", "`command=lambda: ask('bees')`"),
    ("Button(root, text='Ask', command=lambda: ask('bees'))", None),
    ("root.after(1000, news())", "`news`"),
    ("st.button('Ask', on_click=news())", "`on_click=news`"),
    ("Button(root, text='Ask', command=make('bees'))", None),  # make() gives back a function
    ("print(news())", None),
])
def test_a_function_that_runs_too_early(line: str, fix: str | None) -> None:
    found = of("too-early", (
        f"import schedule\nimport streamlit as st\nfrom threading import Thread, Timer\nfrom tkinter import Button, Tk\n"
        f"{ASK}root = Tk()\ndef news():\n    print(ask('news'))\ndef make(topic):\n    ask('Hi')\n    return lambda: ask(topic)\n"
        f"{line}\n"
    ))
    assert bool(found) is bool(fix) and (not found or str(fix) in found[0].fix)


# ---- the wrong things

@pytest.mark.parametrize("args, caught", [
    ("('bees')", True), ("('bees',)", False), ("['bees']", False), ("(f'bees {1}')", True), ("(topic)", True),
    ("(both)", False), ("(topic,)", False),
])
def test_args_without_a_comma(args: str, caught: bool) -> None:
    source = f"from threading import Thread\n{ASK}topic = 'bees'\nboth = ('bees', 'Be short.')\nThread(target=ask, args={args}).start()\n"
    assert bool(of("wrong-argument", source)) is caught


@pytest.mark.parametrize("call, caught", [
    ("ask(system, question)", True),
    ("ask(question, system)", False),
    ("ask(text=question, system=system)", False),
    ("ask(system)", True),
    ("ask(question)", False),
])
def test_two_texts_in_the_wrong_order(call: str, caught: bool) -> None:
    source = f"{ASK}question = input('> ')\nsystem = 'You are a pirate.'\nprint({call})\n"
    assert bool(of("wrong-argument", source)) is caught


@pytest.mark.parametrize("params, prompt, call, seen", [
    ("topic, facts", "f'Write about {topic}'", "write('bees', ask('Facts about bees'))", False),
    ("topic, facts", "f'Write about {topic} with {facts}'", "write('bees', ask('Facts about bees'))", True),
    ("topic, facts=''", "f'Write about {topic}'", "write('bees')", True),
    ("topic, window", "f'Write about {topic}'", "write('bees', make_window())", True),  # that's nothing to read
    ("topic, facts", "'Write about {topic} with {facts}'.format(**locals())", "write('bees', ask('Facts'))", True),
])
def test_something_the_model_never_gets(params: str, prompt: str, call: str, seen: bool) -> None:
    source = (
        f"{ASK}def write({params}):\n    return client.responses.create(model='gpt-6-luna', input={prompt}).output_text\n"
        f"print({call})\n"
    )
    assert bool(of("unused-prompt", source)) is not seen


@pytest.mark.parametrize("content, before, caught", [
    ("'question'", "question = input('> ')", True),
    ("question", "question = input('> ')", False),
    ("'Hello'", "question = input('> ')", False),
    ("'question'", "text = input('> ')", False),
])
def test_a_name_between_quotes(content: str, before: str, caught: bool) -> None:
    source = f"{ASK}{before}\nclient.chat.completions.create(model='gpt-6-luna', messages=[{{'role': 'user', 'content': {content}}}])\n"
    assert bool(of("broken-prompt", source)) is caught


# ---- slips of Python itself

@pytest.mark.parametrize("body, caught", [
    ("count += 1", True),
    ("count = count + 1", True),
    ("global count\n    count += 1", False),
    ("count = 0\n    count += 1", False),
    ("count = 5", False),
    ("total = count + 1", False),
    ("for count in range(3):\n        count += 1", False),
])
def test_a_name_from_above(body: str, caught: bool) -> None:
    source = f"{ASK}count = 0\ndef answer(text):\n    {body}\n    return ask(text)\nprint(answer('Hi'))\n"
    found = of("python-slip", source)
    assert bool(found) is caught and (not found or "`global count`" in found[0].fix)


def test_a_name_that_the_function_gets() -> None:
    source = ASK + "history = ''\ndef answer(text, history):\n    history += text\n    return ask(history)\nprint(answer('Hi', ''))\n"
    assert not of("python-slip", source)


@pytest.mark.parametrize("method, call, caught", [
    ("def talk(text):", "bob.talk('Hi')", True),
    ("def talk():", "bob.talk()", True),
    ("def talk(self, text):", "bob.talk('Hi')", False),
    ("def talk(me, text):", "bob.talk('Hi')", False),
    ("@staticmethod\n    def talk(text):", "bob.talk('Hi')", False),
])
def test_a_method_without_self(method: str, call: str, caught: bool) -> None:
    text = "text" if "text" in method else "'Hi'"
    source = f"{ASK}class Bot:\n    {method}\n        return ask({text})\nbob = Bot()\nprint({call})\n"
    found = of("python-slip", source)
    assert bool(found) is caught and (not found or "def talk(self" in found[0].fix)


# ---- answers as numbers, and lists for gather

@pytest.mark.parametrize("line, caught", [
    ("if ask('Rate it') > 5:\n    print('Good')", True),
    ("score = ask('Rate it')\nif 5 <= score:\n    print('Good')", True),
    ("score = ask('Rate it')\nprint(score / 10)", True),
    ("scores = [ask(t) for t in 'ab']\nprint(sum(scores))", True),
    ("scores = []\nfor t in 'ab':\n    scores.append(ask(t))\nprint(sum(scores) / len(scores))", True),
    ("scores = [int(ask(t)) for t in 'ab']\nprint(sum(scores))", False),
    ("if int(ask('Rate it')) > 5:\n    print('Good')", False),
    ("if len(ask('Rate it')) > 5:\n    print('Long')", False),
    ("if ask('Rate it') == '5':\n    print('Good')", False),
    ("print(ask('Rate it') * 2)", False),  # twice the same text is fine
])
def test_an_answer_that_should_be_a_number(line: str, caught: bool) -> None:
    assert bool(of("text-as-number", f"{ASK}{line}\n")) is caught


@pytest.mark.parametrize("given, caught", [
    ("[ask('a'), ask('b')]", True), ("jobs", True), ("(ask(t) for t in 'ab')", True),
    ("*jobs", False), ("ask('a'), ask('b')", False), ("ask('a')", False),
])
def test_a_list_for_gather(given: str, caught: bool) -> None:
    source = f"{LATER}async def main():\n    jobs = [ask(t) for t in 'ab']\n    print(await asyncio.gather({given}))\nasyncio.run(main())\n"
    assert bool(of("missing-await", source)) is caught


# ---- agents that keep each other busy

@pytest.mark.parametrize("loop, caught", [
    ("while 'APPROVED' not in ask(draft, 'Judge.'):\n    draft = ask(draft)", True),
    ("verdict = ''\nwhile verdict != 'APPROVED':\n    draft = ask(draft)\n    verdict = ask(draft, 'Judge.')", True),
    ("rounds = 0\nwhile 'APPROVED' not in ask(draft) and rounds < 5:\n    draft = ask(draft)\n    rounds += 1", False),
    ("for attempt in range(5):\n    draft = ask(draft)\n    if 'APPROVED' in ask(draft):\n        break", False),
    ("verdict = ''\nwhile verdict != 'yes':\n    draft = ask(draft)\n    verdict = input('Good? ')", False),
    ("answer = None\nwhile answer is None:\n    try:\n        answer = ask(draft)\n    except OSError:\n        pass", False),
])
def test_only_the_model_ends_it(loop: str, caught: bool) -> None:
    source = f"{ASK}draft = ask('Write a story')\n{loop}\nprint(draft)\n"
    assert any("Only the model" in f.title for f in of("endless-loop", source)) is caught
