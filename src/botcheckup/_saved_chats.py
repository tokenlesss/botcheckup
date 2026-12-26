"""Checks for a conversation that goes on: whose turn it is, and what happens to it in a file."""

from __future__ import annotations

import ast

from ._changes import words
from ._facts import Facts, assigned, const_str, dict_items, dotted, keyword, walk_here
from ._models import refuses
from ._project import Module
from ._rules import Found, _the_model, more

_LOOPS = (ast.For, ast.AsyncFor, ast.While)


@more("wrong-message")
def claude_speaks_twice(facts: Facts) -> Found:
    """A loop that adds Claude's answer, and then asks for the next one without a message from the user."""
    for module in dict.fromkeys(m for m, api in facts.model_calls.values() if api == "anthropic"):
        for loop in module.of(*_LOOPS):
            inside = walk_here(loop)
            sent = {name for n in inside if isinstance(n, ast.Call) for name in _list_for_claude(facts, module, n)}
            for name in sorted(sent):
                adds = [n for n in inside if isinstance(n, ast.Call) and dotted(n.func) == f"{name}.append"]
                roles = [const_str(dict_items(a.args[0]).get("role")) if a.args and isinstance(a.args[0], ast.Dict)
                         else None for a in adds]
                if not adds or set(roles) != {"assistant"} or any(_may_change(n, name, adds) for n in inside):
                    continue
                if any(isinstance(n, (ast.Break, ast.Return)) for n in loop.body):
                    continue  # there's no second round
                yield (
                    module, adds[0], "Claude has to answer its own message in the next round",
                    f"After this line, the last message in `{name}` is Claude's. Claude wants the last one to come "
                    "from the user, and refuses the next request with a 400 error.",
                    f'Add what it should do next: `{name}.append({{"role": "user", "content": "Go on."}})`.',
                )
                return


def _list_for_claude(facts: Facts, module: Module, call: ast.Call) -> list[str]:
    """The name of the list that this call sends to Claude, directly or through a function of your own."""
    if call in facts.model_calls:
        model, sent = _the_model(module, call), keyword(call, "messages")
        if facts.model_calls[call][1] != "anthropic" or model is None or not refuses(model, "started reply"):
            return []
        if keyword(call, "tools") is not None or any(k.arg is None for k in call.keywords):
            return []  # then it's the results of the tools that come next
        return [sent.id] if isinstance(sent, ast.Name) else []
    if (target := facts.resolve(module, call.func)) is None or target[1] not in facts.callers:
        return []
    names = [a.arg for a in [*target[1].args.posonlyargs, *target[1].args.args] if a.arg not in ("self", "cls")]
    given = dict(zip(names, call.args)) | {k.arg: k.value for k in call.keywords if k.arg}
    calls = [n for n in walk_here(target[1]) if isinstance(n, ast.Call) and n in facts.model_calls]
    if len(calls) != 1:
        return []
    return [value.id for name in _list_for_claude(facts, target[0], calls[0])
            if isinstance(value := given.get(name), ast.Name)]


def _may_change(node: ast.AST, name: str, adds: list[ast.Call]) -> bool:
    """Does something else happen to the list, so that we can't know what's last in it?"""
    if isinstance(node, ast.Name) and node.id == name and not isinstance(node.ctx, ast.Load):
        return True
    if isinstance(node, ast.Subscript) and dotted(node.value) == name and not isinstance(node.ctx, ast.Load):
        return True
    if isinstance(node, ast.Call) and node not in adds:
        return dotted(node.func).startswith(f"{name}.") or any(
            dotted(a) == name for a in node.args if dotted(node.func) in ("trim", "compact", "summarize", "add_user")
        )
    return False


@more("memory-wiped")
def question_as_answer(facts: Facts) -> Found:
    """The answer is added to the conversation with the name of the question in it."""
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            role, text = _added_message(call)
            step = module.parents.get(call)
            block = _block_of(module, step) if role == "assistant" and text and isinstance(step, ast.Expr) else []
            before = block[:block.index(step)] if isinstance(step, ast.Expr) and step in block else []
            asked = next((n for n, s in enumerate(before) if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                          and _added_message(s.value) == ("user", text)
                          and dotted(s.value.func) == dotted(call.func)), None)
            if asked is None:
                continue
            between = [n for s in before[asked + 1:] for n in ast.walk(s)]
            if not any(isinstance(n, ast.Call) for n in between) or any(
                isinstance(n, ast.Name) and n.id == text and not isinstance(n.ctx, ast.Load) for n in between
            ):
                continue
            yield (
                module, call, "Your question is saved as the model's answer",
                f"`{text}` still holds what the user said. So the model never sees its own answers, only every "
                "question twice.",
                "Put the text of the reply here, such as `reply.choices[0].message.content` or `reply.output_text`.",
            )


def _added_message(call: ast.Call) -> tuple[str, str]:
    """The role and the name in messages.append({"role": "user", "content": text})."""
    message = call.args[0] if dotted(call.func).endswith(".append") and len(call.args) == 1 else None
    items = dict_items(message) if isinstance(message, ast.Dict) else {}
    text = items.get("content")
    return const_str(items.get("role")) or "", text.id if isinstance(text, ast.Name) else ""


def _block_of(module: Module, step: ast.AST) -> list[ast.stmt]:
    """The lines of code that this one is among, one level deep."""
    around = module.parents.get(step)
    blocks: list[list[ast.stmt]] = [getattr(around, name, []) for name in ("body", "orelse", "finalbody")]
    return next((block for block in blocks if isinstance(block, list) and step in block), [])


# ---------------------------------------------------------------- a chat in a file

@more("memory-wiped")
def chat_in_a_file(facts: Facts) -> Found:
    """json.load(open("chat.json")) before there is such a file, and json.dump(messages, open("chat.json", "a"))."""
    for module in dict.fromkeys(m for m, _ in facts.model_calls.values()):
        sent = {dotted(value) for call, (m, _) in facts.model_calls.items() if m is module
                if (value := keyword(call, "messages", "input", "contents")) is not None} - {""}
        reads: dict[str, ast.Call] = {}
        writes: dict[str, tuple[ast.Call, str]] = {}
        for call in module.of(ast.Call):
            if dotted(call.func) != "open" or not call.args or (file := _file(module, call.args[0])) is None:
                continue
            mode = const_str(call.args[1] if len(call.args) > 1 else keyword(call, "mode")) or "r"
            use = _json_with(module, call)
            if use == "load" and mode.startswith("r"):
                reads.setdefault(file, call)
            elif use in sent and mode[0] in "wa":
                writes.setdefault(file, (call, mode))
        for file, (write, mode) in writes.items():
            read = reads.get(file)
            if read is None:
                continue
            if mode.startswith("a"):
                yield (
                    module, write, "The saved chat can't be read back",
                    f'With `"a"`, the whole chat is put behind the one that\'s in `{file}` already. After the second '
                    "time that isn't JSON any more, and `json.load` stops with an error.",
                    f'Write the file anew each time: `open("{file}", "w")`.',
                    tuple(c for n in [*write.args[1:2], *(k.value for k in write.keywords)] if const_str(n) == mode
                          for c in words(module, n, "a", "w")),
                )
            elif write.lineno > read.lineno and not _is_careful(module, read):
                yield (
                    module, read, f"There is no `{file}` the first time",
                    "Your program only makes this file later on. Whoever runs it for the first time gets a "
                    "FileNotFoundError here.",
                    f'Start with an empty chat when there is none: `json.load(open("{file}")) if '
                    f'os.path.exists("{file}") else []`.',
                )


def _file(module: Module, node: ast.AST) -> str | None:
    """The name of a file, written out or in a constant."""
    if isinstance(node, ast.Name):
        values = assigned(module.tree, node.id)
        return const_str(values[0]) if len(values) == 1 else None
    return const_str(node)


def _json_with(module: Module, opened: ast.Call) -> str:
    """What happens to this file: "load", or the name of what json.dump puts in it."""
    around = module.parents.get(opened)
    place: list[ast.expr] = [opened]
    if isinstance(around, ast.withitem) and isinstance(around.optional_vars, ast.Name):
        block = module.parents.get(around)
        name = around.optional_vars.id
        calls = [n for n in ast.walk(block) if isinstance(n, ast.Call)] if block is not None else []
        if any(dotted(c.func) == f"{name}.write" for c in calls):
            return ""
        place = [a for c in calls for a in c.args if isinstance(a, ast.Name) and a.id == name]
    for item in place:
        call = module.parents.get(item)
        if isinstance(call, ast.Call) and dotted(call.func) == "json.load":
            return "load"
        if isinstance(call, ast.Call) and dotted(call.func) == "json.dump" and len(call.args) > 1:
            return dotted(call.args[0])
    return ""


def _is_careful(module: Module, read: ast.Call) -> bool:
    """Does the code look whether the file is there, or catch the error?"""
    return any(isinstance(a, (ast.Try, ast.If, ast.IfExp)) for a in module.ancestors(read)) or any(
        dotted(n.func).endswith(("exists", "is_file", "isfile", "touch")) or getattr(n.func, "attr", "") in (
            "exists", "is_file", "touch"
        ) for n in module.of(ast.Call)
    )
