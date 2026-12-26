"""A check for answers that go into a file: Windows can't write an emoji there unless you say how."""

from __future__ import annotations

import ast
from collections.abc import Iterator

from ._changes import Changes, add_argument
from ._facts import Facts, assigned, const_str, dotted, keyword, opened_by, origin, walk_here
from ._project import Module
from ._rules import Found, rule
from ._values import _from_an_answer


@rule("emoji-crash", "risky", "An answer goes into a file in a way that stops at the first emoji on Windows.")
def emoji_crash(facts: Facts) -> Found:
    seen: set[ast.Call] = set()
    tools = {function: module for _, module, function in facts.tool_functions()}
    for module in dict.fromkeys([*(module for module, _ in facts.model_calls.values()), *tools.values()]):
        for call in module.of(ast.Call):
            for text, opens in _written(module, call):
                scope = module.scope_of(call)
                given = {a.arg for a in ast.walk(scope.args) if isinstance(a, ast.arg)} if scope in tools else set()
                asked = isinstance(text, ast.Name) and text.id in given and not assigned(scope, text.id)
                if opens in seen or not asked and not _any_letter(facts, module, text):
                    continue
                seen.add(opens)
                yield (
                    module, opens, f"An emoji {'from the model' if asked else 'in the answer'} stops this on Windows",
                    "Before Python 3.15, Windows writes files in an old alphabet of about 250 characters, unless you "
                    "ask for UTF-8. Models love emojis, so one day you get a UnicodeEncodeError here. Macs and Linux "
                    "don't have this.",
                    'Add `encoding="utf-8"` here, and wherever you open this file again.',
                    _everywhere(module, opens),
                )


def _written(module: Module, call: ast.Call) -> Iterator[tuple[ast.AST, ast.Call]]:
    """What this puts into a file, and the call that opens it, if that doesn't say how letters are written."""
    way = call.func.attr if isinstance(call.func, ast.Attribute) else dotted(call.func)
    if way == "write_text" and len(call.args) == 1 and keyword(call, "encoding") is None:
        yield call.args[0], call
        return
    file: ast.expr | None = None
    if way in ("write", "writelines", "writerow") and len(call.args) == 1 and isinstance(call.func, ast.Attribute):
        file = call.func.value
        if way == "writerow" and isinstance(file, ast.Name):  # writer = csv.writer(file)
            made = assigned(module.scope_of(call), file.id)
            file = made[0].args[0] if len(made) == 1 and isinstance(made[0], ast.Call) and made[0].args else None
    elif dotted(call.func) == "print":
        file = keyword(call, "file")
    elif dotted(call.func) == "json.dump" and len(call.args) == 2 and _as_it_is(call):
        file = call.args[1]
    if file is not None and (opens := _opened(module, file)):
        parts = call.args[:1] if way in ("write", "writelines", "writerow", "dump") else call.args
        for part in parts:
            yield (call if way == "dump" else part), opens


def _as_it_is(call: ast.Call) -> bool:
    kept = keyword(call, "ensure_ascii")
    return isinstance(kept, ast.Constant) and kept.value is False


def _opened(module: Module, file: ast.expr) -> ast.Call | None:
    """The open(...) that made this file, when it writes text and doesn't say in which alphabet."""
    file = opened_by(module, file)
    if not isinstance(file, ast.Call) or any(k.arg in (None, "encoding") for k in file.keywords):
        return None
    if dotted(file.func) == "open" and not origin(module, file.func):
        at, room = 1, 3
    elif isinstance(file.func, ast.Attribute) and file.func.attr == "open" and _is_a_path(module, file.func.value):
        at, room = 0, 2
    else:
        return None
    mode = keyword(file, "mode") or (file.args[at] if len(file.args) > at else None)
    said = const_str(mode) if mode is not None else None
    return file if said and "b" not in said and len(file.args) <= room else None


def _is_a_path(module: Module, node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        made = assigned(module.scope_of(node), node.id) or assigned(module.tree, node.id)
        return len(made) == 1 and not isinstance(made[0], ast.Name) and _is_a_path(module, made[0])
    if isinstance(node, ast.BinOp):
        return _is_a_path(module, node.left)
    return isinstance(node, ast.Call) and dotted(node.func) in ("Path", "pathlib.Path")


def _any_letter(facts: Facts, module: Module, node: ast.AST, depth: int = 3) -> bool:
    """Is this an answer, or a text or row with one in it?"""
    if isinstance(node, ast.Call):
        if dotted(node.func) in ("json.dump", "json.dumps"):
            return bool(node.args) and _as_it_is(node) and _any_letter(facts, module, node.args[0], depth)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "join" and len(node.args) == 1 and depth:
            return _any_letter(facts, module, node.args[0], depth - 1) or _from_an_answer(facts, module, node)
    if _from_an_answer(facts, module, node):
        return True
    if not depth:
        return False
    parts: list[ast.expr] = []
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        parts = [node.left, node.right]
    elif isinstance(node, (ast.List, ast.Tuple)):
        parts = node.elts
    elif isinstance(node, ast.Dict):
        parts = node.values
    elif isinstance(node, ast.Name):
        scope = module.scope_of(node)
        made = assigned(scope, node.id)
        parts = [*made, *(
            c.args[0] for c in walk_here(scope) if isinstance(c, ast.Call) and len(c.args) == 1
            and dotted(c.func) == f"{node.id}.append"
        )] if len(made) == 1 else []
    return any(_any_letter(facts, module, part, depth - 1) for part in parts)


def _everywhere(module: Module, opens: ast.Call) -> Changes:
    """The same words for every place that opens this file, or what was written can't be read back."""
    if dotted(opens.func) != "open":
        others = [c for c in module.of(ast.Call) if c is not opens and keyword(c, "encoding") is None and (
            dotted(c.func) == "open" or isinstance(c.func, ast.Attribute) and c.func.attr in ("open", "read_text")
        )]
        return () if others else add_argument(module, opens, 'encoding="utf-8"')
    same = [
        c for c in module.of(ast.Call) if dotted(c.func) == "open" and c.args and keyword(c, "encoding") is None
        and ast.dump(c.args[0]) == ast.dump(opens.args[0])
    ] if opens.args else [opens]
    return tuple(change for c in same for change in add_argument(module, c, 'encoding="utf-8"'))
