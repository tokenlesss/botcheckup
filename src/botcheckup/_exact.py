"""Checks for what the code takes for granted: the words of a reply, today's date, and an `if` that's always true."""

from __future__ import annotations

import ast
import json
import re

from ._bots import _is_an_answer
from ._changes import swap
from ._facts import Facts, assigned, const_str, dotted, keyword
from ._gaps import _asks_for_a_form, _whole_text
from ._mixups import _values
from ._project import Module
from ._rules import Found, _guarded, more, rule

_ONLY = re.compile(r"\b(only|just|exactly|nothing else|(one|a single|single) (word|number|letter)|strictly)\b", re.I)


@rule("exact-answer", "risky", "The code counts on the exact words of a reply.")
def exact_answer(facts: Facts) -> Found:
    for module in dict.fromkeys(module for module, _ in facts.model_calls.values()):
        for node in module.of(ast.Compare, ast.Call):
            if isinstance(module.parents.get(node), ast.Assert):  # a test, with a reply that was made up
                continue
            if isinstance(node, ast.Compare):
                yield from _one_word(facts, module, node)
            elif isinstance(node, ast.Call) and dotted(node.func) in ("int", "float") and len(node.args) == 1:
                text, _ = _peeled(node.args[0])
                if _guarded(module, node) or not _is_free(facts, module, text, []):
                    continue
                kind = dotted(node.func)
                digits = r"\d+" if kind == "int" else r"[\d.]+"
                yield (
                    module, node, "The reply may be more than a number",
                    f"A model may answer \"8/10\", or \"I'd say 8\". `{kind}` then stops with an error.",
                    "Ask for only the number, and take it out: "
                    f"`{kind}(re.search(r\"{digits}\", {ast.unparse(text)})[0])`.",
                )


def _one_word(facts: Facts, module: Module, node: ast.Compare) -> Found:
    if len(node.ops) != 1 or not isinstance(node.ops[0], (ast.Eq, ast.NotEq, ast.In, ast.NotIn)):
        return
    text, lower = _peeled(node.left)
    right = node.comparators[0]
    if isinstance(node.ops[0], (ast.In, ast.NotIn)):
        if not isinstance(right, (ast.Tuple, ast.List, ast.Set)):
            return
        words = [const_str(e) for e in right.elts]
    else:
        words = [const_str(right)]
    known = [w for w in words if w and len(w.split()) <= 3]
    if not known or len(known) != len(words) or not _is_free(facts, module, text, [] if lower else known):
        return
    word, no = known[0], "not " if isinstance(node.ops[0], (ast.NotEq, ast.NotIn)) else ""
    shown = ast.unparse(text)
    test = f'"{word.lower()}" {no}in {shown}.lower()'
    small = tuple(dict.fromkeys(w.lower() for w in known))
    if len(small) > 1:
        test = f"{no}any(word in {shown}.lower() for word in {small})"
    yield (
        module, node, f"The reply may not be exactly `{word}`",
        f"A model may also write \"{word.capitalize()}.\", or a whole sentence. Then this isn't "
        f"{'equal' if len(known) == 1 else 'one of these'}, and your program does the wrong thing without an error.",
        f"Write `{test}`, and ask for only that word.",
    )


def _peeled(node: ast.expr) -> tuple[ast.expr, bool]:
    """The text without .strip() and .lower() around it, and whether capitals still matter."""
    lower = False
    while isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and (
        node.func.attr in ("strip", "rstrip", "lower", "upper", "casefold")
    ):
        lower = lower or node.func.attr in ("lower", "upper", "casefold")
        node = node.func.value
    return node, lower


def _is_free(facts: Facts, module: Module, text: ast.expr, words: list[str]) -> bool:
    """Is this a reply that the model may write in any way it likes?"""
    if isinstance(text, ast.Name):
        values = _values(module, text)
        if len(values) != 1 or values[0][1] or not isinstance(values[0][0], ast.expr):
            return False
        inner, _ = _peeled(values[0][0])
        return _is_free(facts, module, inner, words) if not isinstance(inner, ast.Name) else False
    if not _is_an_answer(facts, module, text):
        return False
    source = _whole_text(facts, module, text)
    if source is not None:
        call = source[0]
        limit = keyword(call, "max_tokens", "max_completion_tokens", "max_output_tokens")
        short = isinstance(limit, ast.Constant) and isinstance(limit.value, int) and limit.value < 6
        if short or _asks_for_a_form(module, call):
            return False
    prompts = [n.value for m in facts.project.modules for n in m.of(ast.Constant) if isinstance(n.value, str)]
    strict = any(_ONLY.search(p) for p in prompts)
    return not strict or not all(any(word in p for p in prompts if p.strip() != word) for word in words)


# ---------------------------------------------------------------- today's date

_DATE = re.compile(r"(\w+_)?(date|day|datetime|deadline|due)|when|remind_at|(start|end|from|to|due)_time")
_CLOCK = {
    "today", "now", "utcnow", "strftime", "localtime", "gmtime", "ctime", "inject_date", "add_datetime_to_context",
}


@rule("no-date", "risky", "The model has to guess today's date.")
def no_date(facts: Facts) -> Found:
    if not facts.model_calls and not facts.agents:  # an MCP server: the app that uses it knows the date
        return
    modules = facts.project.modules
    if any("claude_agent_sdk" in m.imports for m in modules) or any(
        (n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute) else n.arg) in _CLOCK
        for m in modules for n in [*m.of(ast.Name, ast.Attribute), *(k for c in m.of(ast.Call) for k in c.keywords)]
    ):
        return
    if any(re.search(r"today|now|current|clock|time|date$", t.name, re.I) for t in facts.tools):
        return
    for tool in facts.tools:
        wanted = next((name for name in tool.properties or {} if _DATE.fullmatch(name)), None)
        if wanted:
            yield (
                tool.module, tool.where, "The model doesn't know today's date",
                "It learned from texts that are months old, and nothing here says what day it is. So with \"tomorrow\" "
                f"or \"next Friday\", `{tool.name}` gets a guess for `{wanted}`.",
                "Say it in the instructions: `f\"Today is {date.today():%A, %d %B %Y}.\"`, after "
                "`from datetime import date`.",
            )
            return


# ---------------------------------------------------------------- if answer == "exit" or "quit"

@rule("always-true", "breaks", "A question in the code always gets the same answer.")
def always_true(facts: Facts) -> Found:
    for module in facts.project.modules:
        for node in module.of(ast.If, ast.While, ast.IfExp, ast.Assert):
            test = node.test
            if not isinstance(test, ast.BoolOp) or not isinstance(test.op, ast.Or):
                continue
            compared = [v for v in test.values if isinstance(v, ast.Compare) and len(v.ops) == 1]
            if not compared or not all(ast.dump(c.left) == ast.dump(compared[0].left) for c in compared):
                continue
            loose = [w for v in test.values if (w := const_str(v))]
            first, what = compared[0], ast.unparse(compared[0].left)
            equal = [const_str(c.comparators[0]) for c in compared if isinstance(c.ops[0], ast.Eq)]
            other = [const_str(c.comparators[0]) for c in compared if isinstance(c.ops[0], ast.NotEq)]
            word = {ast.If: "if", ast.While: "while"}.get(type(node), "test")
            if loose and isinstance(first.ops[0], ast.Eq) and equal and None not in equal:
                better = f"{what} in ({', '.join(json.dumps(w, ensure_ascii=False) for w in [*equal, *loose])})"
                yield (
                    module, test, f"This `{word}` is always true",
                    f"Python reads `or \"{loose[0]}\"` on its own, without `{what} ==`. A text that isn't empty counts "
                    "as yes, so this happens every time.",
                    f"Write `{better}`.",
                    swap(module, test, better) if len(equal) + len(loose) == len(test.values) else (),
                )
            elif len(other) == len(test.values) > 1 and None not in other and len(set(other)) > 1:
                better = f"{what} not in ({', '.join(json.dumps(w, ensure_ascii=False) for w in other)})"
                yield (
                    module, test, f"This `{word}` is always true",
                    f"`{what}` can't be `{other[0]}` and `{other[1]}` at the same time, so it always differs from one "
                    "of them.",
                    f"Write `{better}`.",
                    swap(module, test, better),
                )


@more("always-true")
def text_is_no_number(facts: Facts) -> Found:
    """if input("1 or 2? ") == 1:"""
    for module in facts.project.modules if facts.model_calls else ():
        for test in module.of(ast.Compare):
            if len(test.ops) != 1 or not isinstance(test.ops[0], (ast.Eq, ast.NotEq)):
                continue
            number, typed = test.comparators[0], test.left
            if not isinstance(number, ast.Constant) or type(number.value) is not int:
                continue
            made = assigned(module.scope_of(test), typed.id) if isinstance(typed, ast.Name) else [typed]
            if not made or not all(isinstance(m, ast.Call) and dotted(m.func) == "input" for m in made):
                continue
            what, same = dotted(typed) if isinstance(typed, ast.Name) else "input()", isinstance(test.ops[0], ast.Eq)
            yield (
                module, test, f"This is {'never' if same else 'always'} true",
                f"`input` gives a text. So `{what}` can be `\"{number.value}\"`, but never the number {number.value}.",
                f"Put quotes around it: `\"{number.value}\"`.",
                swap(module, number, f'"{number.value}"'),
            )
