"""The steps around a tool: what it's given, which id its answer gets, and what goes back to the model."""

from __future__ import annotations

import pytest
from more_cases import OPENAI
from step_cases import CASES, SEND, chat, claude

from botcheckup import check_source


def rules(source: str) -> list[str]:
    return [f.rule for f in check_source(source).findings]


@pytest.mark.parametrize("rule, before, after, _", CASES)
def test_before_and_after(rule: str, before: str, after: str, _: str) -> None:
    assert [r for r in rules(before) if r != "tool-crash"] == [rule]
    assert rule not in rules(after)


@pytest.mark.parametrize("source, wrong", [
    (claude("CODE[block.name](*block.input)"), True),
    (claude("CODE[block.name](*block.input.values())"), False),
    (claude("use(block.input)"), False),
    (claude("CODE[block.name](block.input)").replace("get_weather(city)", "get_weather(args)"), False),
    (claude("CODE[block.name](block.input)").replace("get_weather(city)", "get_weather(city: dict)"), False),
    (claude("CODE[block.name](block.input)").replace("'Sunny in ' + city", "'Sunny in ' + city['city']"), False),
    (claude("CODE[block.name](block.input)").replace("'Sunny in ' + city", "'Sunny in {city}'.format(**city)"), False),
    (chat("run(args)").replace("        try:", "        args = json.loads(call.function.arguments)\n        try:"), False),
    (chat("get_weather(args)").replace("        try:", "        args = json.loads(call.function.arguments)\n        try:"), True),
])
def test_one_dict_for_all_the_arguments(source: str, wrong: bool) -> None:
    assert ("tool-mismatch" in rules(source)) is wrong


@pytest.mark.parametrize("source", [
    claude(before="results = []\n", first="results.clear()"),
    claude(before="results = []\n", first="results: list = []"),
    claude(before="results = []\n", first="del results[:]"),
    claude(before="results = []\n", first="pass", send="HI.append({'role': 'user', 'content': results[-2:]})"),
    claude(send="    HI.append({'role': 'user', 'content': [results[-1]]})"),
    claude(send="    " + SEND + "\n        break"),
])
def test_results_that_are_sent_once(source: str) -> None:
    assert "wrong-message" not in rules(source)


@pytest.mark.parametrize("messages, wrong", [
    ("[{'role': 'user', 'content': f'Who is this? {text}'}]", True),
    ("[{'role': 'system', 'content': 'Find the name.'}, {'role': 'user', 'content': text}]", True),
    ("[{'role': 'user', 'content': text}]", False),  # the text may say it
    ("[{'role': 'system', 'content': rules}, {'role': 'user', 'content': 'Who is this?'}]", False),
    ("[{'role': 'system', 'content': 'Answer in json.'}, {'role': 'user', 'content': text}]", False),
    ("messages", False),
])
def test_json_without_the_word(messages: str, wrong: bool) -> None:
    source = OPENAI + (
        "def ask(text, rules, messages):\n    return client.chat.completions.create(model='gpt-6-luna', "
        f"messages={messages}, response_format={{'type': 'json_object'}})"
    )
    assert ("wrong-argument" in rules(source)) is wrong


CHATTING = OPENAI + (
    "text = input('> ')\nwhile %s:\n    HI.append({'role': 'user', 'content': text})\n"
    "    reply = client.chat.completions.create(model='gpt-6-luna', messages=HI).choices[0].message\n"
    "    HI.append(reply)\n    print(reply.content)\n    %s"
)


@pytest.mark.parametrize("test, last, endless", [
    ("text != 'exit'", "pass", True),
    ("text.strip().lower() not in ('exit', 'quit')", "pass", True),
    ("text != 'exit' and text != 'quit'", "pass", True),
    ("text != 'exit'", "text = input('> ')", False),
    ("text != 'exit'", "if len(HI) > 20: break", False),
    ("text != 'exit' and len(HI) < 20", "pass", False),
    ("text != reply", "pass", False),
])
def test_a_question_that_never_changes(test: str, last: str, endless: bool) -> None:
    assert ("endless-loop" in rules(CHATTING % (test, last))) is endless


READ = (
    "import httpx, requests, urllib.request\nfrom langchain_core.tools import tool\n@tool\n"
    "def read_page(url: str, words: int = 9) -> str:\n    'Downloads a web page and returns the text.'\n    %s"
)


@pytest.mark.parametrize("body, whole", [
    ("return requests.get(url, timeout=9).text", True),
    ("page = httpx.get(url, timeout=9)\n    page.raise_for_status()\n    return page.text", True),
    ("return urllib.request.urlopen(url, timeout=9).read().decode()", True),
    ("with urllib.request.urlopen(url, timeout=9) as page:\n        return page.read().decode('utf-8')", True),
    ("return requests.get(url, timeout=9).text[:9000]", False),
    ("return requests.get('https://wttr.in/' + url, timeout=9).text", False),
    ("return requests.get(url, timeout=9).json()", False),
    ("return clean(requests.get(url, timeout=9).text)", False),
    ("return requests.get(url, timeout=9)", False),
])
def test_a_whole_page(body: str, whole: bool) -> None:
    assert ("whole-page" in rules(READ % body)) is whole
