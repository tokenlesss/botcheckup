"""Checks for agents that are written as a class: `self` that's missing, names that get in each other's way."""

from __future__ import annotations

import ast
import difflib
import re
from collections.abc import Iterator

from ._changes import first_parameter, line_below, swap
from ._facts import FUNCTIONS, Facts, assigned, const_str, dotted, keyword, origin, walk_here
from ._functions import _params
from ._mixups import _kind
from ._models import refuses
from ._project import FunctionNode, Module
from ._rules import Found, _sent, _the_model, more, rule
from ._webapps import _HOW_TO_SEND

_ANY_NAME = {"setattr", "vars", "__dict__", "__getattr__", "__getattribute__", "__slots__"}
_LITERALS = (ast.List, ast.Dict, ast.Set, ast.Tuple, ast.Constant, ast.JoinedStr)


def _agents(facts: Facts) -> Iterator[tuple[Module, ast.ClassDef, dict[str, FunctionNode]]]:
    """The classes that ask a model, without those that take something over from another class."""
    for module in facts.project.modules:
        for owner in module.of(ast.ClassDef):
            methods = {n.name: n for n in owner.body if isinstance(n, FUNCTIONS)}
            plain = all(dotted(base) in ("object", "ABC", "abc.ABC") for base in owner.bases) and not owner.keywords
            if plain and any(m in facts.callers for m in methods.values()):
                yield module, owner, methods


def _own(module: Module, owner: ast.ClassDef) -> list[ast.Attribute]:
    """Every self.something in it."""
    return [
        n for n in module.of(ast.Attribute)
        if isinstance(n.value, ast.Name) and n.value.id == "self" and module.class_of(n) is owner
    ]


@more("python-slip")
def never_on_self(facts: Facts) -> Found:
    """client = OpenAI() in __init__, and self.client everywhere else"""
    set_outside = {
        n.attr for m in facts.project.modules for n in m.of(ast.Attribute)
        if not isinstance(n.ctx, ast.Load) and dotted(n.value) != "self"
    }
    taken_over = {dotted(b).split(".")[-1] for m in facts.project.modules for c in m.of(ast.ClassDef) for b in c.bases}
    for module, owner, methods in _agents(facts):
        inside = {n.id for n in ast.walk(owner) if isinstance(n, ast.Name)} | {
            n.attr for n in ast.walk(owner) if isinstance(n, ast.Attribute)} | set(methods)
        if _ANY_NAME & inside or owner.decorator_list or "__init__" not in methods or owner.name in taken_over:
            continue
        own = _own(module, owner)
        there = {n.attr for n in own if not isinstance(n.ctx, ast.Load)} | set_outside | set(methods)
        there |= {
            t.id for n in owner.body for t in ast.walk(n) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)
        } if any(not isinstance(n, FUNCTIONS) for n in owner.body) else set()
        there |= {n.name for n in owner.body if isinstance(n, ast.ClassDef)}
        told = set()
        for read in sorted(own, key=lambda n: (n.lineno, n.col_offset)):
            name = read.attr
            if name in there or name.startswith("__") or name in told:
                continue
            told.add(name)
            steps = walk_here(methods["__init__"])
            lost = [n for n in steps if isinstance(n, ast.Assign) and dotted(n.targets[0]) == name]
            close = difflib.get_close_matches(name, there, 1, 0.8)
            if lost:
                again = any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load) for n in steps)
                yield (
                    module, lost[0], f"`{name}` is gone after `__init__`",
                    f"Without `self.` in front, it belongs to `__init__` alone. `self.{name}` in line {read.lineno} "
                    "doesn't exist, and stops with an AttributeError.",
                    f"Write `self.{name} = ...` here.",
                    () if again or len(lost) > 1 else swap(module, lost[0].targets[0], f"self.{name}"),
                )
            elif close:
                yield (
                    module, read, f"There is no `self.{name}`",
                    "Nothing in this class sets it, so this line stops with an AttributeError.",
                    f"You probably mean `self.{close[0]}`.", swap(module, read, f"self.{close[0]}"),
                )


@more("python-slip")
def list_and_function(facts: Facts) -> Found:
    """self.history = [], and def history(self)"""
    for module, owner, methods in _agents(facts):
        called = {
            n.func.attr for m in facts.project.modules for n in m.of(ast.Call) if isinstance(n.func, ast.Attribute)
        }
        told = set()
        for node in module.of(ast.Assign, ast.AnnAssign):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if not isinstance(target, ast.Attribute) or dotted(target.value) != "self" or (
                module.class_of(node) is not owner or not isinstance(node.value, _LITERALS)
            ):
                continue
            name, method = target.attr, methods.get(target.attr)
            if method is None or method.decorator_list or name not in called or name in told:
                continue
            told.add(name)
            yield (
                module, node, f"`{name}` is two things at once",
                f"`self.{name} = ...` takes the place of the function `{name}` in line {method.lineno}. Calling "
                f"`{name}()` then stops with a TypeError, because it isn't a function any more.",
                f"Give one of them another name, for example `def show_{name}(self)`.",
            )


@more("python-slip")
def shared_default(facts: Facts) -> Found:
    """messages: list = [] in a dataclass"""
    for module in dict.fromkeys(module for module, _ in facts.model_calls.values()):
        for owner in module.of(ast.ClassDef):
            marks = [d.func if isinstance(d, ast.Call) else d for d in owner.decorator_list]
            if "dataclasses.dataclass" not in [origin(module, mark) for mark in marks]:
                continue
            for node in owner.body:
                value = node.value if isinstance(node, ast.AnnAssign) else None
                if not isinstance(value, (ast.List, ast.Dict, ast.Set)) or "ClassVar" in ast.dump(node):
                    continue
                kind = {ast.List: "list", ast.Dict: "dict", ast.Set: "set"}[type(value)]
                empty = not (value.keys if isinstance(value, ast.Dict) else value.elts)
                made = kind if empty else f"lambda: {ast.unparse(value)}"
                known = any(a.name == "field" and not a.asname for n in module.of(ast.ImportFrom) for a in n.names)
                yield (
                    module, node, f"A dataclass doesn't take a {kind} like this",
                    f"All objects would share the same {kind}, so Python stops here with a ValueError.",
                    f"Write `field(default_factory={made if len(made) < 50 else 'lambda: ...'})`, with "
                    "`from dataclasses import field`.",
                    swap(module, value, f"field(default_factory={made})") if known else
                    swap(module, value, f"dataclasses.field(default_factory={made})", "dataclasses"),
                )


@more("python-slip")
def method_as_a_tool(facts: Facts) -> Found:
    """{"get_time": self.get_time}, for def get_time(city)"""
    tools = {tool.name: tool for tool in facts.tools}
    for module, owner, methods in _agents(facts):
        for name, method in methods.items():
            spec, tool = [a.arg for a in [*method.args.posonlyargs, *method.args.args]], tools.get(name)
            if method.decorator_list or method.args.vararg or tool is None or not spec or spec[0] == "self":
                continue
            if tool.properties and spec[0] in tool.properties and any(
                n.attr == name and isinstance(n.ctx, ast.Load) and not isinstance(module.parents.get(n), ast.Call)
                for n in _own(module, owner)
            ):
                yield (
                    module, method, f"`{name}` lacks `self`",
                    f"Python always gives a method its object first. So `{spec[0]}` gets the agent itself, and the "
                    "tool stops with a TypeError each time the model asks for it.",
                    f"Write `def {name}({', '.join(['self', *spec])}):`.", first_parameter(module, method, "self"),
                )


@more("python-slip")
def keeps_the_function(facts: Facts) -> Found:
    """def tool(fn): TOOLS[fn.__name__] = fn, without return fn"""
    for module in dict.fromkeys(module for module, _ in facts.model_calls.values()):
        for maker in module.of(ast.FunctionDef):
            given = _params(maker)
            if len(given) != 1 or module.scope_of(maker) is not module.tree or module.class_of(maker) or any(
                isinstance(n, (ast.Return, ast.Yield, ast.Raise)) for n in walk_here(maker)
            ):
                continue
            marked = [
                f for f in module.of(*FUNCTIONS) if any(dotted(d) == maker.name for d in f.decorator_list)
                and module.scope_of(f) is module.tree and not module.class_of(f)
            ]
            for function in marked:
                used = [
                    n for n in module.of(ast.Name) if n.id == function.name and isinstance(n.ctx, ast.Load)
                    and n.lineno > (function.end_lineno or 0)
                ]
                if used and len(assigned(module.tree, function.name)) == 0:
                    yield (
                        module, maker, f"`{maker.name}` doesn't give the function back",
                        f"What a decorator returns takes the place of the function. This one returns nothing, so "
                        f"`{function.name}` is `None` in line {used[0].lineno}.",
                        f"End it with `return {given[0]}`.", line_below(module, maker.body[-1], f"return {given[0]}"),
                    )
                    break


@more("tool-without-code")
def no_such_method(facts: Facts) -> Found:
    """getattr(self, block.name), for a tool that isn't a method of this class"""
    for module, owner, methods in _agents(facts):
        looks = [
            c for c in module.of(ast.Call) if dotted(c.func) == "getattr" and len(c.args) == 2
            and dotted(c.args[0]) == "self" and isinstance(c.args[1], ast.Attribute) and c.args[1].attr == "name"
            and module.class_of(c) is owner
        ]
        there = set(methods) | {n.attr for n in _own(module, owner) if not isinstance(n.ctx, ast.Load)}
        if not looks or _ANY_NAME & there or any(isinstance(n, ast.Try) for c in looks for n in module.ancestors(c)):
            continue
        for tool in facts.tools:
            if tool.module is not module or tool.function is not None or tool.name in there:
                continue
            if facts.strings.get(tool.name, 0) > sum(t.name == tool.name for t in facts.tools):
                continue  # it's handled by name somewhere
            plain = {re.sub("_", "", m).lower(): m for m in methods}
            close = [plain[key] for key in [re.sub("_", "", tool.name).lower()] if key in plain] or (
                difflib.get_close_matches(tool.name, methods, 1, 0.6)
            )
            yield (
                module, tool.where, f"Nothing runs the tool `{tool.name}`",
                f"`getattr(self, ...)` in line {looks[0].lineno} looks for a function with this name in "
                f"`{owner.name}`, and there is none."
                + (f" There is `{close[0]}`, which looks like the same tool." if close else ""),
                f"Use one name in both places: `{tool.name}` or `{close[0]}`." if close else
                f"Write `def {tool.name}(self, ...)` in `{owner.name}`, or stop offering the tool.",
            )


@more("unused-prompt")
def unused_character(facts: Facts) -> Found:
    """self.persona = persona, and nothing that reads it"""
    read = {
        n.attr for m in facts.project.modules for n in m.of(ast.Attribute) if isinstance(n.ctx, ast.Load)
    }
    for module, owner, methods in _agents(facts):
        inside = {n.id for n in ast.walk(owner) if isinstance(n, ast.Name)}
        if {"vars", "getattr", "asdict"} & inside or "__dict__" in read or "__init__" not in methods:
            continue
        for node in walk_here(methods["__init__"]):
            target = node.targets[0] if isinstance(node, ast.Assign) else None
            if not isinstance(target, ast.Attribute) or dotted(target.value) != "self" or target.attr in read:
                continue
            if not _CHARACTER.fullmatch(target.attr) or not isinstance(node, ast.Assign):
                continue
            api = next((api for c, (m, api) in facts.model_calls.items() if module.class_of(c) is owner), "")
            yield (
                module, node, f"`self.{target.attr}` never reaches the model",
                "It says how the model should behave, but nothing sends it. The model answers without knowing any of "
                "this.",
                _HOW_TO_SEND.get(api, "Send it along with each question.").replace("NAME", f"self.{target.attr}"),
            )


_CHARACTER = re.compile(
    r"_?(system(_?(prompt|message|msg|instructions?|text))?|persona(lity)?|instructions?|agent_?(prompt|instructions?))",
    re.I,
)


@more("memory-wiped")
def new_list_every_time(facts: Facts) -> Found:
    """self.messages = [...] at the start of ask(), and the answer added to it at the end"""
    for call, (module, api) in facts.model_calls.items():
        scope, sent = module.scope_of(call), _sent(facts, call)
        name = dotted(sent) if isinstance(sent, (ast.Name, ast.Attribute)) else ""
        if not isinstance(scope, FUNCTIONS) or not name or scope.name == "__init__" or any(
            isinstance(n, (ast.For, ast.While, ast.AsyncFor)) for n in walk_here(scope)
        ):
            continue
        starts = [n for n in scope.body if isinstance(n, ast.Assign) and dotted(n.targets[0]) == name
                  and isinstance(n.value, ast.List) and n.lineno < call.lineno]
        uses = [n for n in module.of(ast.Name, ast.Attribute) if dotted(n) == name and (
            module.class_of(n) is module.class_of(call) if name.startswith("self.") else module.scope_of(n) is scope)]
        last = max(uses, key=lambda n: (n.lineno, n.col_offset), default=None)
        if not starts or last is None or last.lineno <= (call.end_lineno or call.lineno):
            continue
        added = module.parents.get(module.parents.get(last, last))
        if not isinstance(added, ast.Call) or not dotted(added.func).endswith((".append", ".extend")):
            continue
        if any(module.scope_of(n) is not scope and getattr(module.scope_of(n), "name", "") != "__init__" for n in uses):
            continue
        if name.startswith("self.") and any(
            n.attr == name.split(".")[1] and dotted(n.value) != "self" for m in facts.project.modules
            for n in m.of(ast.Attribute)
        ):
            continue
        if "assistant" not in ast.dump(added) and "model" not in ast.dump(added) and api != "responses":
            continue
        asked = {n.id for start in starts for n in ast.walk(start.value) if isinstance(n, ast.Name)}
        if not asked & {a.arg for a in ast.walk(scope.args) if isinstance(a, ast.arg)}:
            continue  # the same question each time, such as a test of the key
        where = "in `__init__`" if name.startswith("self.") else "above the function"
        yield (
            module, starts[0], f"`{name}` starts over with every question",
            f"`{scope.name}` saves the answer in it, and the next call throws it away. So the model never knows what "
            "was said before.",
            f"Make the list once, {where}, and only add to it here.",
        )


@rule("stops-too-soon", "breaks", "The agent stops at the first text, while the model still wants to use a tool.")
def stops_too_soon(facts: Facts) -> Found:
    """for block in reply.content: if block.type == "text": return block.text, and only then the tools"""
    for module in dict.fromkeys(m for m, api in facts.model_calls.values() if api == "anthropic"):
        calls = [c for c, (m, _) in facts.model_calls.items() if m is module and keyword(c, "tools") is not None]
        models = [_the_model(module, c) for c in calls]
        if not calls or all(model and refuses(model, "forced") for model in models):
            continue  # these put what they say before a tool call somewhere else
        for loop in module.of(ast.For):
            around = [n for n in module.ancestors(loop) if isinstance(n, (ast.For, ast.While))]
            if not around or _kind(facts, module, loop.iter) != "anthropic parts" or "tool_use" not in {
                const_str(n) for n in ast.walk(loop) if isinstance(n, ast.Constant)
            }:
                continue
            if any(isinstance(n, ast.Attribute) and n.attr == "stop_reason" for n in walk_here(around[0])):
                continue
            for step in loop.body:
                if not isinstance(step, ast.If) or not isinstance(step.test, ast.Compare):
                    continue
                words = {const_str(n) for n in ast.walk(step.test) if isinstance(n, ast.Constant)}
                leaves = next((n for n in step.body if isinstance(n, ast.Return)), None)
                if words == {"text"} and isinstance(step.test.ops[0], ast.Eq) and leaves is not None:
                    yield (
                        module, leaves, "The agent stops while the model still wants a tool",
                        "Claude can say something first, such as \"Let me look that up\", and ask for a tool in the "
                        "same reply. This line then ends the work with only that sentence.",
                        'Look at the whole reply first: `if reply.stop_reason != "tool_use":`, and return the text '
                        "only then.",
                    )
                    break

