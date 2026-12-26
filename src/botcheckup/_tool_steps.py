"""Checks for the steps around a tool: what it's given, which id its answer gets, and what goes back to the model."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator

from ._facts import FUNCTIONS, Facts, assigned, const_str, dict_items, dotted, is_tool_input, keyword, walk_here
from ._mixups import _is_the_real_package, _kind
from ._project import FunctionNode, Module
from ._rules import Found, more, rule

_LOOPS = (ast.For, ast.AsyncFor, ast.While)


# ---------------------------------------------------------------- what a tool is given

def _is_the_dict(facts: Facts, module: Module, node: ast.AST) -> bool:
    """Is this the dict with everything the model sent to the tool?"""
    if isinstance(node, ast.Name):
        values = assigned(module.scope_of(node), node.id)
        return len(values) == 1 and not isinstance(values[0], ast.Name) and _is_the_dict(facts, module, values[0])
    if isinstance(node, ast.Call):
        return dotted(node.func) in ("json.loads", "loads") and len(node.args) == 1 and is_tool_input(node.args[0])
    return _kind(facts, module, node) == "dict arguments"


@more("tool-mismatch")
def one_dict_for_all(facts: Facts) -> Found:
    """get_weather(block.input) and get_weather(*block.input), where it should be get_weather(**block.input)."""
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            if len(call.args) != 1 or call.keywords or call in facts.model_calls:
                continue
            given = call.args[0]
            inside = given.value if isinstance(given, ast.Starred) else given
            if not _is_the_dict(facts, module, inside):
                continue
            for name, function in _tools_run_by(facts, module, call):
                first = next((a for a in [*function.args.posonlyargs, *function.args.args] if a.arg != "self"), None)
                properties = next((t.properties for t in facts.tools if t.name == name and t.properties), {})
                if first is None or first.arg not in properties or _reads_a_dict(function, first):
                    continue
                gets, words = (
                    ("the names of its arguments", f"With one star, `{first.arg}` becomes the word \"{first.arg}\"")
                    if isinstance(given, ast.Starred) else
                    ("one dict, and not its arguments", f"`{first.arg}` becomes the whole dict")
                )
                yield (
                    module, call, f"`{function.name}()` gets {gets}",
                    f"{words}, and not what the model filled in for it. The tool gives a wrong answer or an error.",
                    f"Write two stars in front of it: `{ast.unparse(call.func)}(**{ast.unparse(inside)})`.",
                )
                break


def _tools_run_by(facts: Facts, module: Module, call: ast.Call) -> Iterator[tuple[str, FunctionNode]]:
    if dispatch := facts.dispatch_called(module, call.func):
        for name, value in dispatch.handlers.items():
            if target := facts.resolve(dispatch.module, value):
                yield name, target[1]
    elif target := facts.resolve(module, call.func):
        for tool in facts.tools:
            if (found := facts.handler(tool)) and found[1] is target[1]:
                yield tool.name, target[1]


def _reads_a_dict(function: FunctionNode, first: ast.arg) -> bool:
    if first.annotation is not None and re.search(r"dict|Mapping|Any|Model|Input|Args", ast.unparse(first.annotation)):
        return True
    return any(
        isinstance(n, ast.Subscript) and dotted(n.value) == first.arg and const_str(n.slice) is not None
        or isinstance(n, ast.Call) and dotted(n.func) in (f"{first.arg}.get", f"{first.arg}.items")
        or isinstance(n, ast.keyword) and n.arg is None and dotted(n.value) == first.arg
        for n in walk_here(function)
    )


# ---------------------------------------------------------------- which id an answer gets

_ID = {"tool_use_id": ("anthropic part", "id"), "tool_call_id": ("chat call", "id"),
       "call_id": ("responses item", "call_id")}
_EXAMPLE = {"tool_use_id": "block.id", "tool_call_id": "tool_call.id", "call_id": "item.call_id"}


@more("wrong-tool-shape")
def id_of_something_else(facts: Facts) -> Found:
    """{"tool_use_id": block.name} and {"tool_call_id": response.id}"""
    for answer, module in facts.result_dicts.items():
        for field, value in dict_items(answer).items():
            if field not in _ID or not isinstance(value, ast.Attribute) or value.attr not in ("id", "name"):
                continue
            kind = _kind(facts, module, value.value) or ""
            if value.attr == "name" and kind in ("anthropic part", "chat function", "responses item"):
                what = "the name of the tool"
                owner = value.value.value if kind == "chat function" and isinstance(value.value, ast.Attribute) else (
                    value.value
                )
                right = f"{ast.unparse(owner)}.{_ID[field][1]}"
            elif value.attr == "id" and kind in ("anthropic reply", "chat reply", "responses reply"):
                what, right = "the id of the whole reply", _EXAMPLE[field]
            else:
                continue
            yield (
                module, answer, "This tool result has the wrong id",
                f"`{ast.unparse(value)}` is {what}. The AI service looks for the id of the tool call, so that it knows "
                "which question this answers, and refuses the request.",
                f'Use `"{field}": {right}`.',
            )


# ---------------------------------------------------------------- what goes back to the model

@more("wrong-message")
def results_sent_again(facts: Facts) -> Found:
    """A list of tool results that is never emptied, or that is sent once for each tool."""
    for module in dict.fromkeys(facts.result_dicts.values()):
        kept = {}
        for answer, owner in facts.result_dicts.items():
            call = module.parents.get(answer) if owner is module else None
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "append":
                if const_str(dict_items(answer).get("type")) != "function_call_output":
                    kept[module.scope_of(answer), dotted(call.func.value)] = call
        for step in module.of(ast.Call, ast.AugAssign):
            name = _list_sent(step)
            scope = module.scope_of(step)
            if not name or (scope, name) not in kept:
                continue
            loop = next((a for a in module.ancestors(step) if isinstance(a, (*_LOOPS, *FUNCTIONS))), None)
            if not isinstance(loop, _LOOPS) or kept[scope, name] not in walk_here(loop):
                continue
            if _is_emptied(loop, name) or not _is_emptied(scope, name):
                continue
            if not isinstance(loop, ast.While) and _kind(facts, module, loop.iter) in ("anthropic parts", "chat calls"):
                if any(isinstance(n, (ast.Break, ast.Return)) for n in walk_here(loop)):
                    continue
                yield (
                    module, step, "The results are sent once for every tool",
                    f"This line is inside the loop that fills `{name}`. When the model asks for two tools, the first "
                    "result is sent twice, and the AI service refuses the request.",
                    "Move this line out of that loop, so everything is sent once, after the last tool.",
                )
            elif facts.calls_model(module, loop):
                yield (
                    module, step, "Old tool results are sent again",
                    f"`{name}` is made once, before the loop, so in the second round it still holds the results of the "
                    "first. The AI service refuses results that nobody asked for.",
                    f"Put `{name} = []` inside the loop, just before you run the tools.",
                )


def _list_sent(step: ast.AST) -> str:
    """The list in messages.append({"role": "user", "content": results}), messages.extend(results) and the like."""
    value: ast.AST | None = None
    if isinstance(step, ast.AugAssign) and isinstance(step.op, ast.Add):
        value = step.value
    elif isinstance(step, ast.Call) and isinstance(step.func, ast.Attribute) and len(step.args) == 1:
        if step.func.attr == "extend":
            value = step.args[0]
        elif step.func.attr == "append" and isinstance(step.args[0], ast.Dict):
            value = dict_items(step.args[0]).get("content")
    return dotted(value) if value is not None else ""


def _is_emptied(place: ast.AST, name: str) -> bool:
    for node in walk_here(place):
        targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else (
            [node.target] if isinstance(node, (ast.AnnAssign, ast.NamedExpr)) else []
        )
        if any(dotted(t.value if isinstance(t, ast.Subscript) else t) == name for t in targets):
            return True
        if isinstance(node, ast.Call) and dotted(node.func) in (f"{name}.clear", f"{name}.pop"):
            return True
    return False


@more("memory-wiped")
def list_becomes_none(facts: Facts) -> Found:
    """messages = messages.append(...)"""
    for module in dict.fromkeys(m for m, _ in facts.model_calls.values()):
        sent = {dotted(value) for call, (m, _) in facts.model_calls.items() if m is module
                if (value := keyword(call, "messages", "input", "contents")) is not None} - {""}
        for node in module.of(ast.Assign):
            name, value = dotted(node.targets[0]), node.value
            if name in sent and isinstance(value, ast.Call) and dotted(value.func) in (
                f"{name}.append", f"{name}.extend", f"{name}.insert"
            ):
                yield (
                    module, node, f"`{name}` becomes `None` here",
                    f"`{dotted(value.func)}(...)` changes the list itself and gives back nothing, so this line throws "
                    "the conversation away.",
                    f"Delete `{name} =` and keep the rest: `{dotted(value.func)}(...)`.",
                )


# ---------------------------------------------------------------- the call and the loop around it

@more("wrong-argument")
def json_without_the_word(facts: Facts) -> Found:
    """response_format={"type": "json_object"}, when the word JSON is nowhere in the messages."""
    for call, (module, api) in facts.model_calls.items():
        form = keyword(call, "response_format")
        if api != "chat" or not isinstance(form, ast.Dict) or const_str(dict_items(form).get("type")) != "json_object":
            continue
        if not _is_the_real_package(module, call, api) or any(k.arg is None for k in call.keywords):
            continue
        texts = [n.value for m in facts.project.modules for n in m.of(ast.Constant) if isinstance(n.value, str)]
        if any("json" in t.lower().replace("json_object", "") for t in texts) or _reads_files(module):
            continue
        if not _instructions_are_here(module, call):
            continue
        yield (
            module, form, "The word JSON is missing from your messages",
            'With `"json_object"`, OpenAI wants to see that word in what you send, and refuses the request without it.',
            'Say it in the instructions, with an example: `Answer in JSON, like this: {"name": "Sam"}`.',
        )


def _instructions_are_here(module: Module, call: ast.Call) -> bool:
    """Is everything that's sent written in this file, apart from what a person asks?"""
    sent = _behind(module, call, keyword(call, "messages"))
    if not isinstance(sent, ast.List) or not all(isinstance(m, ast.Dict) for m in sent.elts):
        return False
    known = 0
    for message in sent.elts:
        items = dict_items(message) if isinstance(message, ast.Dict) else {}
        text = _behind(module, call, items.get("content"))
        if const_str(text) is not None or isinstance(text, ast.JoinedStr):
            known += 1
        elif const_str(items.get("role")) != "user":
            return False
    return known > 0


def _behind(module: Module, call: ast.Call, node: ast.expr | None) -> ast.expr | None:
    """What a name stands for, if it's set once."""
    if isinstance(node, ast.Name):
        values = assigned(module.scope_of(call), node.id) or assigned(module.tree, node.id)
        return values[0] if len(values) == 1 else None
    return node


def _reads_files(module: Module) -> bool:
    return any(
        dotted(n.func) == "open" or isinstance(n.func, ast.Attribute) and n.func.attr in ("read", "read_text", "render")
        for n in module.of(ast.Call)
    )


@more("endless-loop")
def nothing_changes(facts: Facts) -> Found:
    """while text != "exit": with nothing in the loop that sets text."""
    for module in dict.fromkeys(m for m, _ in facts.model_calls.values()):
        shared = {name for n in module.of(ast.Global, ast.Nonlocal) for name in n.names}
        for loop in module.of(ast.While):
            tests = loop.test.values if isinstance(loop.test, ast.BoolOp) else [loop.test]
            if not all(_is_a_word_compared(test) for test in tests) or not facts.calls_model(module, loop):
                continue
            names = {n.id for test in tests for n in ast.walk(test) if isinstance(n, ast.Name)}
            inside = walk_here(loop)
            if names & shared or any(
                isinstance(n, ast.Name) and n.id in names and isinstance(n.ctx, (ast.Store, ast.Del))
                or isinstance(n, (ast.Break, ast.Return, ast.Raise, ast.Yield, ast.YieldFrom))
                or isinstance(n, ast.Call) and dotted(n.func) in ("input", "sys.exit", "exit", "quit")
                for n in inside
            ):
                continue
            name = sorted(names)[0]
            yield (
                module, loop, "This loop never ends",
                f"Nothing inside it changes `{name}`, so it sends the same question again and again, and you pay for "
                "each one.",
                f'Ask for the next question at the end of the loop: `{name} = input("> ")`.',
            )


def _is_a_word_compared(test: ast.AST) -> bool:
    """text != "exit" and text.lower() not in ("exit", "quit")"""
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], (ast.NotEq, ast.NotIn)):
        return False
    left, right = test.left, test.comparators[0]
    while isinstance(left, ast.Call) and isinstance(left.func, ast.Attribute) and not left.args:
        left = left.func.value
    words = right.elts if isinstance(right, (ast.Tuple, ast.List, ast.Set)) else [right]
    return isinstance(left, ast.Name) and bool(words) and all(const_str(word) is not None for word in words)


# ---------------------------------------------------------------- whole web pages

_GETS = ("requests.get", "httpx.get", "urlopen", "urllib.request.urlopen", "request.urlopen")


@rule("whole-page", "costs", "A tool sends a whole web page to the model.")
def whole_page(facts: Facts) -> Found:
    """return requests.get(url).text, for any address that the model comes up with."""
    for name, module, function in facts.tool_functions():
        chosen = {a.arg for a in [*function.args.posonlyargs, *function.args.args]}
        inside = walk_here(function)
        if any(isinstance(n, (ast.Slice, ast.For, ast.AsyncFor)) for n in inside):
            continue  # it's cut or taken apart
        pages = {
            n for n in inside if isinstance(n, ast.Call) and dotted(n.func) in _GETS
            and n.args and isinstance(n.args[0], ast.Name) and n.args[0].id in chosen
        }
        names = {
            dotted(n.targets[0]) for n in inside if isinstance(n, ast.Assign) and n.value in pages
        } | {
            dotted(n.optional_vars) for w in inside if isinstance(w, ast.With) for n in w.items
            if n.context_expr in pages and n.optional_vars is not None
        }
        for step in inside:
            value = step.value if isinstance(step, ast.Return) else None
            while isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and (
                value.func.attr in ("read", "decode")
            ):
                value = value.func.value
            if isinstance(value, ast.Attribute) and value.attr in ("text", "content"):
                value = value.value
            elif not (isinstance(step, ast.Return) and value is not step.value):
                continue
            if value in pages or value is not None and dotted(value) in names:
                yield (
                    module, step, f"Tool `{name}` sends a whole web page to the model",
                    "The code behind a page can be as long as a book, and it's mostly menus and scripts. You pay for "
                    "all of it on every step from here on, and a very long page doesn't fit in the model at all.",
                    "Keep the text, and only the beginning of it: "
                    '`BeautifulSoup(page.text, "html.parser").get_text(" ", strip=True)[:20_000]`. '
                    "That needs `pip install beautifulsoup4`.",
                )
                break


# ---------------------------------------------------------------- an answer that isn't sent at all

_ANSWER_WORDS = {
    "tool", "tool_call_id", "tool_result", "tool_use_id", "function_call_output", "ToolMessage", "tool_results",
}


@more("lost-answer")
def never_sent(facts: Facts) -> Found:
    """result = run(call.function.name, ...); print(result), and then the next step of the loop"""
    if facts.answers or facts.callers and _ANSWER_WORDS & set(facts.strings):
        return
    for call, (module, api) in facts.model_calls.items():
        sent = keyword(call, "messages")
        if api not in ("chat", "anthropic") or keyword(call, "tools") is None or sent is None or not dotted(sent):
            continue
        loop = next((n for n in module.ancestors(call) if isinstance(n, _LOOPS)), None)
        if loop is None or module.scope_of(loop) is not module.scope_of(call):
            continue
        for step in loop.body:
            if not isinstance(step, ast.For) or step.lineno < call.lineno:
                continue
            kind = _kind(facts, module, step.iter)
            if kind not in ("chat calls", "anthropic parts") or not isinstance(step.target, ast.Name):
                continue
            inside, one = walk_here(step), step.target.id
            ran = next((n for n in inside if isinstance(n, ast.Call) and not dotted(n.func).endswith("loads") and any(
                isinstance(a, ast.Attribute) and a.attr in ("arguments", "input") and dotted(a).startswith(f"{one}.")
                for given in [*n.args, *[k.value for k in n.keywords]] for a in ast.walk(given)
            )), None)
            later = [n for n in walk_here(loop) if getattr(n, "lineno", 0) >= step.lineno]
            keeps = any(isinstance(n, ast.AugAssign) or isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and n.func.attr in ("append", "extend", "insert") for n in later)
            after = loop.body[loop.body.index(step) + 1:]
            ends = any(isinstance(n, (ast.Return, ast.Break, ast.Raise)) for n in later)
            if ran is None or keeps or ends or any(dotted(sent) in ast.unparse(s) for s in [ran, *after]):
                continue
            whole = (
                f'Add it in this loop: `{dotted(sent)}.append({{"role": "tool", "tool_call_id": {one}.id, "content": '
                "str(result)})`." if api == "chat" else
                f'Collect them in a list, as `{{"type": "tool_result", "tool_use_id": {one}.id, "content": '
                f'str(result)}}`, and send it after this loop: `{dotted(sent)}.append({{"role": "user", "content": '
                "results})`."
            )
            yield (
                module, ran, "The model never gets the answer of its tool",
                "The tool runs, but nothing adds its answer to the conversation. So the next request is refused with a "
                "400 error, or the model asks for the same tool again.", whole,
            )
            return
