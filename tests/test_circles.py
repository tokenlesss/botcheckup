"""Code that goes round in circles, such as a function that calls itself. No check may get lost in it."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator

import pytest
from app_cases import CASES as APP_CASES
from kit_cases import CASES as KIT_CASES
from message_cases import CASES as MESSAGE_CASES
from message_cases import START
from more_cases import CASES as MORE_CASES
from step_cases import CASES as STEP_CASES

from botcheckup import check_source
from botcheckup._lessons import LESSONS

CODE = [
    *(lesson.whole(code) for lesson in LESSONS.values() if not lesson.beside for code in (lesson.before, lesson.after)),
    *(code for case in APP_CASES + MORE_CASES + STEP_CASES for code in case[1:3]),
    *(START[api] + code for api, *both, _ in MESSAGE_CASES for code in both),
    *(code for case in KIT_CASES for code in (case.before, case.after)),
]


def functions(tree: ast.AST) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef]:
    return (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))


def call(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.stmt]:
    return ast.parse(f"{function.name}({', '.join(a.arg for a in function.args.args)})").body


def each_calls_itself(source: str) -> str:
    tree = ast.parse(source)
    for function in functions(tree):
        function.body += call(function)
    return ast.unparse(tree)


def each_calls_the_next(source: str) -> str:
    tree = ast.parse(source)
    known = list(functions(tree))
    for function, after in zip(known, known[1:] + known[:1]):
        function.body += call(after)
    return ast.unparse(tree)


def it_starts_again(source: str) -> str:
    lines = "\n".join(f"    {line}" for line in ast.unparse(ast.parse(source)).splitlines())
    return f"def main(text):\n{lines}\n    main(text)\nmain('Hi')\n"


def names_from_each_other(source: str) -> str:
    tree = ast.parse(source)
    names = [t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)]
    return source + "\n" + "\n".join(f"{a} = {b}" for a, b in zip(names, names[1:] + names[:1]))


@pytest.mark.parametrize("change", [each_calls_itself, each_calls_the_next, it_starts_again, names_from_each_other])
def test_no_check_gets_lost(change: Callable[[str], str]) -> None:
    for code in CODE:
        source = change(code)
        compile(source, "agent.py", "exec")
        assert check_source(source).unfinished == [], source


def test_a_chat_that_calls_itself() -> None:
    (found,) = check_source(START["openai"].replace(
        "messages=messages)", "messages=messages)\n    ask(messages)", 1) + "\nask('Hi')").findings
    assert found.title == "`messages` is only text here"
