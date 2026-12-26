"""Checks for values that the next step doesn't take: text for a number, one message for a list, a date for JSON."""

from __future__ import annotations

import ast
import re

from ._bots import _is_an_answer
from ._changes import add_argument, source_of, swap, wrap
from ._facts import FUNCTIONS, Facts, assigned, const_str, dotted, keyword, names_in, unwrap, walk_here
from ._gaps import _grows
from ._mixups import _is_a_form
from ._project import FunctionNode, Module
from ._rules import _SHELL, _SUBPROCESS, Found, _sent, more
from ._waiting import _for_everyone

_NUMBERS = {
    "max_tokens": "int", "max_completion_tokens": "int", "max_output_tokens": "int", "temperature": "float",
    "top_p": "float", "seed": "int", "n": "int",
}


@more("wrong-argument")
def number_as_text(facts: Facts) -> Found:
    """max_tokens=os.getenv("MAX_TOKENS")"""
    for call, (module, api) in facts.model_calls.items():
        if api not in ("anthropic", "chat", "responses") or "litellm" in module.imports:
            continue
        for item in call.keywords:
            if item.arg not in _NUMBERS or not _is_text(module, item.value):
                continue
            shown = ast.unparse(item.value)
            make = _NUMBERS[item.arg]
            number = const_str(item.value) or f"{make}({shown})"
            yield (
                module, item.value, f"`{item.arg}` is text here, and not a number",
                "What comes from `input()`, a `.env` file or between quotes is always text, also when it looks like a "
                "number. The call stops with an error.", f"Write `{item.arg}={number}`.",
                swap(module, item.value, number) if number.isdigit() else wrap(module, item.value, f"{make}(", ")"),
            )


def _is_text(module: Module, node: ast.expr, depth: int = 3) -> bool:
    if isinstance(node, ast.Name) and depth:
        values = assigned(module.scope_of(node), node.id) or assigned(module.tree, node.id)
        return len(values) == 1 and _is_text(module, values[0], depth - 1)
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    if isinstance(node, ast.Subscript):
        return dotted(node.value) in ("os.environ", "environ")
    return isinstance(node, ast.Call) and dotted(node.func) in ("input", "os.getenv", "getenv", "os.environ.get")


@more("wrong-message")
def one_message(facts: Facts) -> Found:
    """messages=messages[-1]"""
    for call, (module, api) in facts.model_calls.items():
        sent = _sent(facts, call)
        if api not in ("anthropic", "chat") or not isinstance(sent, ast.Subscript) or isinstance(sent.slice, ast.Slice):
            continue
        place = sent.slice.operand if isinstance(sent.slice, ast.UnaryOp) else sent.slice
        name = dotted(sent.value)
        if not isinstance(place, ast.Constant) or not isinstance(place.value, int) or not name:
            continue
        lists = [*assigned(module.scope_of(call), name), *assigned(module.tree, name)]
        if lists and all(isinstance(v, ast.List) and all(isinstance(e, ast.Dict) for e in v.elts) for v in lists):
            yield (
                module, sent, "This sends one message, and not the list",
                "The service wants a list here, and refuses the request. With one message, the model wouldn't know "
                "what was said before either.", f"Send all of it: `messages={name}`.",
                swap(module, sent, name),
            )


# ---------------------------------------------------------------- values that JSON doesn't know

_NOT_JSON = {
    "datetime.now": "a date", "datetime.datetime.now": "a date", "date.today": "a date",
    "datetime.date.today": "a date", "datetime.today": "a date", "datetime.utcnow": "a date", "set": "a set",
    "Decimal": "a Decimal", "decimal.Decimal": "a Decimal", "uuid.uuid4": "a UUID", "uuid4": "a UUID",
    "Path": "a Path", "Path.cwd": "a Path",
}


@more("result-not-text")
def not_for_json(facts: Facts) -> Found:
    """json.dumps({"time": datetime.now()})"""
    if not facts.model_calls and not facts.tools:
        return
    odd = {f: found for _, m, f in facts.tool_functions() if (found := _given_back(m, f)) is not None}
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "json" in module.imports else ():
            if dotted(call.func) not in ("json.dumps", "json.dump", "dumps") or not call.args:
                continue
            if keyword(call, "default", "cls") is not None or any(k.arg is None for k in call.keywords):
                continue
            source, found = "", _odd_value(module, call.args[0])
            if found is None and (function := _source(facts, module, call.args[0], odd)) is not None:
                source, found = f" from `{function.name}`", odd[function]
            if found is not None:
                yield (
                    module, call, f"JSON has no way to write {found[1]}",
                    f"`{ast.unparse(found[0])[:50]}`{source} is {found[1]}, and `json.dumps` stops with a "
                    "TypeError when it finds one.",
                    f"Write `json.dumps({ast.unparse(call.args[0])[:40]}, default=str)`, which turns it into text.",
                    add_argument(module, call, "default=str"),
                )


def _odd_value(module: Module, node: ast.expr, depth: int = 3) -> tuple[ast.expr, str] | None:
    """The part of a value that JSON can't hold."""
    if isinstance(node, ast.Dict):
        parts = [v for k, v in zip(node.keys, node.values) if k is not None]
    elif isinstance(node, (ast.List, ast.Tuple)):
        parts = node.elts
    elif isinstance(node, (ast.Set, ast.SetComp)):
        return node, "a set"
    elif isinstance(node, ast.Name) and depth:
        scope = module.scope_of(node)
        values = assigned(scope, node.id)
        if any(isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and dotted(n.value) == node.id
               for n in walk_here(scope)):
            return None  # a part of it is changed later, maybe into something else
        return _odd_value(module, values[0], depth - 1) if len(values) == 1 else None
    elif isinstance(node, ast.Call):
        kind = _NOT_JSON.get(dotted(node.func))
        return (node, kind) if kind else None
    else:
        return None
    return next((found for part in parts if (found := _odd_value(module, part, depth))), None)


def _given_back(module: Module, function: FunctionNode) -> tuple[ast.expr, str] | None:
    given = [n.value for n in walk_here(function) if isinstance(n, ast.Return) and n.value is not None]
    return next((found for value in given if (found := _odd_value(module, value))), None)


def _source(
    facts: Facts, module: Module, node: ast.expr, odd: dict[FunctionNode, tuple[ast.expr, str]], depth: int = 3
) -> FunctionNode | None:
    """The tool whose result this is."""
    if not odd or not depth:
        return None
    if isinstance(node, ast.Name):
        values = assigned(module.scope_of(node), node.id)
        return _source(facts, module, values[0], odd, depth - 1) if len(values) == 1 else None
    if not isinstance(node, ast.Call):
        return None
    if target := facts.resolve(module, node.func):
        return target[1] if target[1] in odd else None
    if dispatch := facts.dispatch_called(module, node.func):
        for value in dispatch.handlers.values():
            if (target := facts.resolve(dispatch.module, value)) and target[1] in odd:
                return target[1]
    return None


# ---------------------------------------------------------------- values that live too long

@more("shared-memory")
def one_start_for_all(facts: Facts) -> Found:
    """messages = START, and then messages.append(...), which changes START too"""
    done = set()
    for call, (module, _) in facts.model_calls.items():
        sent, scope = _sent(facts, call), module.scope_of(call)
        if not isinstance(sent, ast.Name) or not isinstance(scope, FUNCTIONS) or (scope, sent.id) in done:
            continue
        done.add((scope, sent.id))
        values = assigned(scope, sent.id)
        if len(values) != 1 or not isinstance(values[0], ast.Name) or not _grows(scope, sent.id):
            continue
        start = values[0].id
        if assigned(scope, start) or start in {a.arg for a in ast.walk(scope.args) if isinstance(a, ast.arg)}:
            continue
        lists = assigned(module.tree, start)
        if len(lists) == 1 and isinstance(lists[0], ast.List) and lists[0].elts:
            yield (
                module, values[0], f"Every question stays in `{start}`",
                f"`{sent.id} = {start}` doesn't copy the list. It's a second name for the same one, so what you add "
                "stays there. The next chat starts with all the old questions, and you pay for them again.",
                f"Make a copy: `{sent.id} = {start}.copy()`.",
            )


@more("no-date")
def old_date(facts: Facts) -> Found:
    """SYSTEM = f"Today is {date.today()}", at the top of a bot that runs for weeks"""
    for module in facts.project.modules if facts.model_calls or facts.agents else ():
        for text in module.of(ast.JoinedStr):
            step = module.parents.get(text)
            if not isinstance(step, ast.Assign) or module.scope_of(text) is not module.tree or module.class_of(text):
                continue
            clocks = [
                n for n in ast.walk(text) if isinstance(n, ast.Call)
                and re.search(r"(^|\.)(today|now|utcnow|strftime)$", dotted(n.func) or ast.unparse(n.func))
            ]
            name = dotted(step.targets[0])
            users = [f for f in module.of(*FUNCTIONS) if name in names_in(f) and _for_everyone(module, f)]
            if clocks and users:
                yield (
                    module, step, "The date stays the same until you start the program again",
                    f"This line runs once, when the program starts. A bot runs for days, and `{name}` still says the "
                    "first one.", f"Move this line into `{users[0].name}`, so it runs for each message.",
                )
                break


# ---------------------------------------------------------------- running what the model wrote

@more("runs-anything")
def runs_the_answer(facts: Facts) -> Found:
    """eval(answer)"""
    for module in facts.project.modules if facts.model_calls else ():
        for call in module.of(ast.Call):
            way = dotted(call.func)
            shell = keyword(call, "shell")
            shell_on = isinstance(shell, ast.Constant) and shell.value is True
            if not (way in _SHELL or way in _SUBPROCESS and shell_on) or not call.args:
                continue
            if not _from_an_answer(facts, module, call.args[0]) or _asked_first(module, call):
                continue
            yield (
                module, call, "This runs whatever the model writes",
                "One odd answer can delete your files or send them away, and a web page or mail in the question can "
                "talk the model into it.",
                "Show the code and ask first: `if input(\"Run this? (y/n) \") == \"y\":`. Or run it in a container. "
                "For a list or a dict, use `json.loads(...)` instead of `eval(...)`.",
            )


def _from_an_answer(facts: Facts, module: Module, node: ast.AST, depth: int = 4) -> bool:
    """Is this an answer, or a part of one, as in answer.split("```")[1]?"""
    node = unwrap(node)
    if _is_an_answer(facts, module, node):
        return True
    if isinstance(node, ast.Name) and depth:
        values = assigned(module.scope_of(node), node.id)
        return bool(values) and any(_from_an_answer(facts, module, v, depth - 1) for v in values)
    if isinstance(node, ast.Subscript):
        return _from_an_answer(facts, module, node.value, depth)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in (
        "strip", "split", "replace", "removeprefix", "removesuffix", "group", "partition"
    ):
        return _from_an_answer(facts, module, node.func.value, depth)
    return False


def _asked_first(module: Module, call: ast.Call) -> bool:
    scope = module.scope_of(call)
    tests = [n for n in walk_here(scope) if isinstance(n, (ast.If, ast.While)) and n.lineno <= call.lineno]
    asks = {n for v in tests for n in names_in(v.test) if any(
        re.search(r"input|confirm|ask", ast.unparse(value)) for value in assigned(scope, n))}
    return bool(asks) or any(re.search(r"\b(input|confirm|ask\w*|approve\w*)\(", ast.unparse(t.test)) for t in tests)


@more("wrong-reply")
def form_is_no_dict(facts: Facts) -> Found:
    """reply.output_parsed["name"], where text_format is a class made with Pydantic"""
    for module in facts.project.modules:
        for node in module.of(ast.Subscript):
            key, form = const_str(node.slice), node.value
            shown = source_of(module, form)
            if isinstance(form, ast.Name):
                values = assigned(module.scope_of(node), form.id)
                form = values[0] if len(values) == 1 else form
            if key is None or not isinstance(form, ast.Attribute) or form.attr not in _FORM_OF:
                continue
            names = {
                dotted(k.value) for c, (m, _) in facts.model_calls.items() if m is module
                and dotted(c.func).endswith(".parse") for k in c.keywords if k.arg == _FORM_OF[form.attr]
            }
            if names and all(_is_a_form(facts, name) for name in names):
                yield (
                    module, node, f"`{shown}` isn't a dict",
                    f"It's a `{sorted(names)[0]}`, the class you made. Python stops here with a TypeError.",
                    f"Write `{shown}.{key}`.",
                    swap(module, node, f"{shown}.{key}") if key.isidentifier() else (),
                )
                break


_FORM_OF = {"output_parsed": "text_format", "parsed": "response_format", "parsed_output": "output_format"}
