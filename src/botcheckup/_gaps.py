"""Checks for code that takes something for granted: that there's text, that it's JSON, that a reply is new, that a chat
is its own."""

from __future__ import annotations

import ast
import re
from dataclasses import replace

from ._changes import Changes, first_line, swap, wrap
from ._facts import FUNCTIONS, Facts, assigned, const_str, dotted, keyword, names_in, walk_here
from ._mixups import _kind, _reads, _values
from ._project import FunctionNode, Module
from ._rules import Found, _guarded, _sent, rule

_TEXT_METHODS = {
    "strip", "lstrip", "rstrip", "lower", "upper", "split", "splitlines", "startswith", "endswith", "replace", "find",
    "encode", "format", "title",
}
_TAKES_TEXT = {"len", "json.loads", "re.search", "re.match", "re.findall", "re.sub", "re.split"}


@rule("empty-text", "breaks", "The code takes for granted that there's text, and sometimes there's nothing.")
def empty_text(facts: Facts) -> Found:
    printed: list[tuple[Module, ast.AST, str, str, str, Changes]] = []
    for module, node in _reads(facts, ast.Attribute, ast.Name):
        assert isinstance(node, (ast.Attribute, ast.Name))
        if not isinstance(node.ctx, ast.Load) or isinstance(node, ast.Attribute) and node.attr not in (
            "content", "text", "delta"
        ):
            continue
        if isinstance(node, ast.Attribute) and node.attr == "delta":
            kind = _kind(facts, module, node.value)
            if kind in ("anthropic event", "responses event") and not _looks_at(module, node.value, "type"):
                claude = kind == "anthropic event"
                yield (
                    module, node, "Not every event has a `delta`",
                    f"{'Claude' if claude else 'OpenAI'} also sends events that say the reply starts or ends. They "
                    "have no `delta`, so Python stops at the first one with an AttributeError.",
                    "Use `with client.messages.stream(...) as stream:` and `for text in stream.text_stream:`. You get "
                    "only the text then." if claude else
                    'Check it first: `if event.type == "response.output_text.delta":`.',
                )
                return
            continue
        kind = _kind(facts, module, node)
        if kind == "chat text" and not _may_want_a_tool(facts, module) or kind not in ("chat text", "piece of text"):
            continue
        how = _needs_text(module, node)
        if not how or _is_checked(module, node):
            continue
        written = ast.unparse(node)
        if how == "prints" and kind == "piece of text":
            printed.append((
                module, node, "This can print `None` at the end of the reply",
                f"The last piece of a stream often has no text, and then `{written}` is `None`.",
                f'Write `{written} or ""`.', _or_nothing(module, node),
            ))
        if how != "prints":
            yield (
                module, node, f"`{written if len(written) < 40 else 'content'}` can be `None`",
                "The last piece of a stream has no text. Python stops there with a TypeError, just when the reply is "
                "complete."
                if kind == "piece of text" else
                "When the model asks for a tool, there's often no text next to it. Python stops here with an error.",
                f'Write `{written} or ""`.' if kind == "piece of text" else
                f'Look at `tool_calls` first, or write `({written} or "")`.',
                _or_nothing(module, node),
            )
            return
    yield from printed[:1]


def _or_nothing(module: Module, node: ast.AST) -> Changes:
    alone = isinstance(module.parents.get(node), (ast.Call, ast.keyword, ast.Assign, ast.AugAssign, ast.Return))
    return wrap(module, node, "", ' or ""') if alone else wrap(module, node, "(", ' or "")')


_CALLS = ("chat calls", "gemini calls", "ollama calls")  # None when there are none


@rule("no-tool-calls", "breaks", "The code takes for granted that the model asks for a tool.")
def no_tool_calls(facts: Facts) -> Found:
    """for call in message.tool_calls, where that is None when the model just answers."""
    for module, node in _reads(facts, ast.Attribute, ast.Name, ast.Subscript):
        assert isinstance(node, (ast.Attribute, ast.Name, ast.Subscript))
        if not isinstance(node.ctx, ast.Load) or _kind(facts, module, node) not in _CALLS:
            continue
        parent = module.parents.get(node)
        loops = isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)) and parent.iter is node
        picks = isinstance(parent, ast.Subscript) and parent.value is node
        counts = isinstance(parent, ast.Call) and node in parent.args and dotted(parent.func) in ("len", "enumerate")
        if not (loops or picks or counts) or _is_checked(module, node) or _must_use_a_tool(facts, module):
            continue
        written = ast.unparse(node)
        yield (
            module, node, "Sometimes the model doesn't ask for a tool",
            f"When it can answer by itself, `{written if len(written) < 40 else 'tool_calls'}` is `None`, and Python "
            "stops here with a TypeError.",
            f"Write `for call in {written if len(written) < 40 else '...'} or []:`." if loops else
            "Look first: `if message.tool_calls:`. If there are none, the text is the answer.",
            wrap(module, node, "", " or []") if loops else (),
        )
        return


def _must_use_a_tool(facts: Facts, module: Module) -> bool:
    calls = [c for c, (m, _) in facts.model_calls.items() if m is module]
    return any(
        (choice := keyword(c, "tool_choice")) is not None and getattr(choice, "value", "") not in ("auto", "none")
        for c in calls
    )


def _may_want_a_tool(facts: Facts, module: Module) -> bool:
    calls = [c for c, (m, api) in facts.model_calls.items() if m is module and api == "chat"]
    return bool(calls) and all(
        keyword(c, "tools") is not None and keyword(c, "response_format") is None
        and getattr(keyword(c, "tool_choice"), "value", "") != "none" for c in calls
    )


def _needs_text(module: Module, node: ast.AST) -> str:
    """How this value is used, when that goes wrong with None: "" when it's fine."""
    parent = module.parents.get(node)
    if isinstance(parent, ast.AugAssign) and parent.value is node and isinstance(parent.op, ast.Add):
        return "adds"
    if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Add):
        return "adds"
    if isinstance(parent, ast.Compare) and parent.left is not node and isinstance(parent.ops[0], (ast.In, ast.NotIn)):
        return "looks in"
    if isinstance(parent, ast.Attribute) and parent.attr in _TEXT_METHODS:
        return "calls" if isinstance(module.parents.get(parent), ast.Call) else ""
    if isinstance(parent, (ast.GeneratorExp, ast.ListComp)) and parent.elt is node:
        call = module.parents.get(parent)
        joins = isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "join"
        return "joins" if joins and not any(g.ifs for g in parent.generators) else ""
    if isinstance(parent, ast.Call) and node in parent.args:
        name = dotted(parent.func)
        if name in _TAKES_TEXT or name.endswith(".write"):
            return "gives"
        if name == "print" and any(k.arg == "end" for k in parent.keywords):
            return "prints"
    return ""


def _is_checked(module: Module, node: ast.AST) -> bool:
    """Is there a test in this function on the same text, or on why the reply ended?"""
    scope, same = module.scope_of(node), {ast.dump(node)}
    if isinstance(node, ast.Name):
        same |= {ast.dump(value) for value, _ in _values(module, node)}
    words = {"tool_calls", "function_calls", "finish_reason", "stop_reason", "done_reason", "hasattr", "getattr"}
    for item in walk_here(scope):
        tests: list[ast.expr] = []
        if isinstance(item, (ast.If, ast.IfExp, ast.While, ast.Assert)):
            tests = [item.test]
        elif isinstance(item, ast.BoolOp):
            tests = item.values
        elif isinstance(item, ast.comprehension):
            tests = item.ifs
        elif isinstance(item, ast.match_case):
            return True
        for test in tests:
            before = getattr(test, "lineno", 0) <= getattr(node, "lineno", 0)
            if before and names_in(test) & words:
                return True
            if any(n is not node and ast.dump(n) in same for n in ast.walk(test)):
                return True
    child = node
    for parent in module.ancestors(node):
        if isinstance(parent, ast.Try) and child in parent.body:
            return True
        if isinstance(parent, FUNCTIONS):
            break
        child = parent
    return False


def _looks_at(module: Module, owner: ast.AST, attribute: str) -> bool:
    """Does this function look at owner.attribute, or ask what the owner is?"""
    same = ast.dump(owner)
    for item in walk_here(module.scope_of(owner)):
        if isinstance(item, ast.Attribute) and item.attr == attribute and ast.dump(item.value) == same:
            return True
        if isinstance(item, ast.Call) and dotted(item.func) in ("hasattr", "getattr", "isinstance", "type"):
            return True
    return any(isinstance(a, ast.Try) for a in module.ancestors(owner))


# How to ask each service for JSON and nothing else.
_ONLY_JSON = {
    "chat": '`response_format={"type": "json_object"}`',
    "litellm": '`response_format={"type": "json_object"}`',
    "responses": '`text={"format": {"type": "json_object"}}`',
    "anthropic": '`output_config={"format": {"type": "json_schema", "schema": {...}}}`',
    "gemini": '`config={"response_mime_type": "application/json"}`',
    "ollama": '`format="json"`',
}
_SAYS_WHICH_FORM = {
    "response_format", "text", "output_config", "output_format", "format", "extra_body", "response_model",
}


@rule("loose-json", "risky", "The code takes for granted that a reply is clean JSON.")
def loose_json(facts: Facts) -> Found:
    for module in dict.fromkeys(module for module, _ in facts.model_calls.values()):
        for call in module.of(ast.Call):
            name = dotted(call.func)
            if not call.args or not name.endswith(("json.loads", ".model_validate_json")) or _guarded(module, call):
                continue
            source = _whole_text(facts, module, call.args[0])
            if source is None or source[1] not in _ONLY_JSON or _asks_for_a_form(module, source[0]):
                continue
            yield (
                module, call, "The reply may not be clean JSON",
                f"Models like to put ```json around it, or a sentence before it. `{name}` then stops with an error.",
                f"Add {_ONLY_JSON[source[1]]} to the AI call. Then you get JSON and nothing else."
                + (" Keep the word JSON in your message." if "json_object" in _ONLY_JSON[source[1]] else ""),
            )


def _whole_text(facts: Facts, module: Module, node: ast.AST, depth: int = 3) -> tuple[ast.Call, str] | None:
    """The AI call that this text comes from, if it's the text as the model wrote it."""
    if isinstance(node, ast.Call) and not node.args and isinstance(node.func, ast.Attribute):
        if node.func.attr == "strip":
            return _whole_text(facts, module, node.func.value, depth)
    if isinstance(node, ast.Name) and depth:
        values = _values(module, node)
        return _whole_text(facts, module, values[0][0], depth - 1) if len(values) == 1 and not values[0][1] else None
    if isinstance(node, ast.Call) and depth and (target := facts.resolve(module, node.func)):
        given = [n.value for n in walk_here(target[1]) if isinstance(n, ast.Return) and n.value is not None]
        return _whole_text(facts, target[0], given[0], depth - 1) if len(given) == 1 else None
    if isinstance(node, ast.Attribute) and node.attr in ("content", "text", "output_text") or (
        isinstance(node, ast.Subscript) and const_str(node.slice) == "content"
    ):
        owner: ast.AST = node
        while isinstance(owner, (ast.Attribute, ast.Subscript)):
            owner = owner.value
        return facts.reply_source(module, owner)
    return None


def _asks_for_a_form(module: Module, call: ast.Call) -> bool:
    """Does the AI call say what the reply must look like, or can't we see whether it does?"""
    if any(k.arg is None or k.arg in _SAYS_WHICH_FORM for k in call.keywords):
        return True
    config = keyword(call, "config", "generation_config")
    if isinstance(config, ast.Name):
        values = _values(module, config)
        config = values[0][0] if len(values) == 1 and isinstance(values[0][0], ast.expr) else config
    written = ast.unparse(config) if config is not None else ""
    return isinstance(config, ast.Name) or "response_" in written or "**" in written


@rule("old-reply", "breaks", "A loop keeps looking at the first reply.")
def old_reply(facts: Facts) -> Found:
    for module, loop in _reads(facts, ast.While):
        assert isinstance(loop, ast.While)
        nodes = walk_here(loop)
        for test in ast.walk(loop.test):
            if not isinstance(test, ast.Attribute) or test.attr not in ("stop_reason", "finish_reason", "tool_calls"):
                continue
            root: ast.AST = test
            while isinstance(root, (ast.Attribute, ast.Subscript)):
                root = root.value
            if not isinstance(root, ast.Name) or _kind(facts, module, root) not in (
                "anthropic reply", "chat reply", "chat message", "chat choice", "ollama reply"
            ):
                continue
            changed = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            leaves = any(isinstance(n, (ast.Break, ast.Return, ast.Raise)) for n in nodes)
            asks = [n for n in nodes if n in facts.model_calls]
            if root.id not in changed and asks and not leaves:
                yield (
                    module, loop, "This loop keeps looking at the first reply",
                    f"The new reply gets another name, so `{root.id}` never changes. The same tools run again and "
                    "again, until the AI service refuses or you stop it.",
                    f"Give the new reply the same name: `{root.id} = ...`.",
                )
                break


_WEB_HANDLER = re.compile(
    r"\.(route|get|post|websocket|message_handler|on_message|message|event|command|callback_query_handler)$"
)


@rule("shared-memory", "risky", "Different people end up in the same conversation.")
def shared_memory(facts: Facts) -> Found:
    done: set[ast.AST] = set()
    for call, (module, _) in facts.model_calls.items():
        sent, scope = _sent(facts, call), module.scope_of(call)
        if not isinstance(sent, ast.Name) or not isinstance(scope, FUNCTIONS) or scope in done:
            continue
        done.add(scope)
        name = sent.id
        if not _grows(scope, name):
            continue
        args = scope.args
        plain = [*args.posonlyargs, *args.args]
        defaults = {
            **{a.arg: d for a, d in zip(plain[len(plain) - len(args.defaults):], args.defaults)},
            **{a.arg: d for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None},
        }
        if isinstance(defaults.get(name), ast.List) and not assigned(scope, name):
            yield (
                module, defaults[name], "Every chat ends up in the same list",
                f"Python makes the list in `{name}=[]` only once. Each chat that doesn't bring its own list adds to "
                "that one, so the model mixes up different people and old questions.",
                f"Write `{name}=None`, and `if {name} is None: {name} = []` as the first lines of the function.",
                _own_list(module, scope, name, defaults[name]),
            )
        elif name not in defaults and not assigned(scope, name) and any(
            isinstance(value, ast.List) for value in assigned(module.tree, name)
        ) and (_for_visitors(module, scope) or (page := _page_that_calls(facts, scope))):
            yield (
                module, scope, "Everyone who uses this shares one chat",
                f"`{name}` is one list for the whole program. The model sees what every other person wrote, and can "
                "repeat it to the next one.",
                "Keep a list for each person: `chats = {}` above, and "
                "`messages = chats.setdefault(user_id, [])` in this function." + (
                    "" if _for_visitors(module, scope) else f" `{page}` has to tell it who is asking."
                ),
            )


def _own_list(module: Module, function: FunctionNode, name: str, default: ast.expr) -> Changes:
    """def chat(text, history=None): if history is None: history = []"""
    first = first_line(module, function, f"if {name} is None:")
    if not first or not isinstance(default, ast.List) or default.elts:
        return ()
    indent = first[0].text[: len(first[0].text) - len(first[0].text.lstrip())]
    return (
        *swap(module, default, "None"),
        replace(first[0], text=f"{first[0].text}{indent}    {name} = []\n"),
    )


def _for_visitors(module: Module, function: FunctionNode) -> bool:
    return _for_telegram(module, function) or any(
        _WEB_HANDLER.search(dotted(d.func if isinstance(d, ast.Call) else d)) for d in function.decorator_list
    )


def _page_that_calls(facts: Facts, function: FunctionNode) -> str:
    """The page of the website, or the command of the bot, that calls this function."""
    for module in facts.project.modules:
        for page in module.of(*FUNCTIONS):
            if _for_visitors(module, page) and any(
                (target := facts.resolve(module, call.func)) and target[1] is function
                for call in walk_here(page) if isinstance(call, ast.Call)
            ):
                return str(page.name)
    return ""


def _for_telegram(module: Module, function: FunctionNode) -> bool:
    """async def reply(update, context), which gets the messages of everyone."""
    return "telegram" in module.imports and [a.arg for a in function.args.args if a.arg != "self"][:1] == ["update"]


def _grows(scope: ast.AST, name: str) -> bool:
    for node in walk_here(scope):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("append", "extend") and dotted(node.func.value) == name:
                return True
        elif isinstance(node, ast.AugAssign) and dotted(node.target) == name:
            return True
    return False
