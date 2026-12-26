"""Checks for values that aren't what they seem: one text used as a list, and pieces used as a text."""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterator

from ._bots import _is_an_answer
from ._changes import swap
from ._facts import FUNCTIONS, Facts, assigned, const_str, dotted, keyword, opened_by, unwrap, walk_here
from ._mixups import _kind
from ._project import Module
from ._rules import Found, more, rule

_ONE_LETTER = re.compile(r"(c|ch|char\w*|letter\w*|symbol\w*|_|x|i)$|.*(_char|_letter)$", re.I)
_SAME_TEXT = {"strip", "lstrip", "rstrip", "lower", "upper", "replace", "title", "removeprefix", "removesuffix"}
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


# ---------------------------------------------------------------- one text, used as a list

@rule("letter-by-letter", "breaks", "A text is used as a list, so the code goes through its letters.")
def letter_by_letter(facts: Facts) -> Found:
    """for name in answer:"""
    for module in facts.project.modules if facts.model_calls else ():
        for name, text, body in _turns(module):
            if not _a_text(facts, module, text) or _wants_letters(name, body):
                continue
            shown = _short(text)
            asks = any(facts.calls_model(module, step) for step in body)
            better, written = _as_a_list(text)
            yield (
                module, text, f"`for {name} in {shown}` goes through the letters",
                f"It's one text and not a list, so `{name}` is a single letter each time."
                + (" You pay for an AI call for every letter." if asks else ""),
                better or (
                    f"For lines, use `{shown}.splitlines()`. For parts of a long text, make a list: "
                    f"`[{shown}[i:i + 8000] for i in range(0, len({shown}), 8000)]`."
                    if isinstance(unwrap(text), ast.Name) else "Give it a name, and go through `text.splitlines()`."
                ),
                swap(module, text, written) if written else (),
            )
        for call in module.of(ast.Call):
            way = dotted(call.func)
            joins = isinstance(call.func, ast.Attribute) and call.func.attr == "join"
            glue = const_str(call.func.value) if joins and isinstance(call.func, ast.Attribute) else None
            picks = way in ("random.choice", "random.sample") and call.args
            if not (glue or picks and len(call.args) <= 2) or not call.args or not _a_text(facts, module, call.args[0]):
                continue
            shown = _short(call.args[0])
            yield (
                module, call, f"This {'picks one letter' if picks else 'puts every letter on its own'}",
                f"`{shown}` is one text and not a list. " + (
                    "Python picks from its letters." if picks else "`join` puts something between all of its letters."
                ),
                f"Use `{shown}.splitlines()` when every line is one item." if picks else f"Use `{shown}` as it is.",
                () if picks else swap(module, call, shown) if isinstance(unwrap(call.args[0]), ast.Name) else (),
            )


def _turns(module: Module) -> Iterator[tuple[str, ast.expr, list[ast.AST]]]:
    """Every loop through something: the name, the thing, and what's done with it."""
    found: list[tuple[ast.expr, ast.expr, list[ast.AST]]] = [
        (loop.target, loop.iter, list(loop.body)) for loop in module.of(ast.For)
    ]
    for made in module.of(*_COMPREHENSIONS):
        if len(made.generators) == 1:
            first = made.generators[0]
            found.append((first.target, first.iter, [made]))
    for target, through, body in found:
        if isinstance(through, ast.Call) and dotted(through.func) == "enumerate" and through.args:
            through = through.args[0]
            target = target.elts[1] if isinstance(target, ast.Tuple) and len(target.elts) == 2 else target
        if isinstance(target, ast.Name):
            yield target.id, through, body


def _wants_letters(name: str, body: list[ast.AST]) -> bool:
    """Typing an answer out letter by letter, or counting them, is fine."""
    if _ONE_LETTER.match(name):
        return True
    for step in body:
        for node in ast.walk(step):
            if isinstance(node, ast.Call):
                way = dotted(node.func)
                if way in ("print", "ord", "time.sleep", "asyncio.sleep") and (way != "print" or keyword(node, "end")):
                    return True
                if way.endswith((".write", ".isalpha", ".isdigit", ".isspace", ".isalnum", ".isupper", ".islower")):
                    return True
            elif isinstance(node, ast.Compare):
                if any(dotted(side) == name for side in (node.left, *node.comparators)):
                    return True
    return False


def _a_text(facts: Facts, module: Module, node: ast.AST, depth: int = 3) -> bool:
    """Is this one text for sure: an answer, a file that was read, or "Oslo, Rome"?"""
    node = unwrap(node)
    if not depth:
        return False
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and bool(re.fullmatch(r"\s*[\w ]{2,}(,\s*[\w ]{2,})+\s*", node.value))
    if isinstance(node, ast.Name):
        scope = module.scope_of(node)
        made = assigned(scope, node.id) or ([] if _changed_here(scope, node.id) else assigned(module.tree, node.id))
        return bool(made) and not _changed_here(scope, node.id) and all(
            _a_text(facts, module, m, depth - 1) for m in made
        )
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in _SAME_TEXT:
            return _a_text(facts, module, node.func.value, depth)
        if node.func.attr == "read_text" or node.func.attr == "read" and _text_file(module, node.func.value):
            return True
    return _is_an_answer(facts, module, node) and _not_a_list(facts, module, node)


def _not_a_list(facts: Facts, module: Module, node: ast.AST, depth: int = 4) -> bool:
    """`reply.content` is a list with Claude, and `message.content` is a text with OpenAI."""
    node = unwrap(node)
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, (ast.Attribute, ast.Subscript)):
        written = ast.unparse(node)
        return written.endswith((".message.content", "['message']['content']", ".output_text", ".text")) or (
            _kind(facts, module, node) or ""
        ).endswith(" text")
    if not depth:
        return False
    if isinstance(node, ast.BoolOp):
        return _not_a_list(facts, module, node.values[0], depth - 1)
    if isinstance(node, ast.Name):
        made = assigned(module.scope_of(node), node.id)
        return len(made) == 1 and _not_a_list(facts, module, made[0], depth - 1)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and (node.func.attr == "join" or node.func.attr in _SAME_TEXT):
            return node.func.attr == "join" or _not_a_list(facts, module, node.func.value, depth - 1)
        if target := facts.resolve(module, node.func):
            given = [n.value for n in walk_here(target[1]) if isinstance(n, ast.Return) and n.value is not None]
            return len(given) == 1 and _not_a_list(facts, target[0], given[0], depth - 1)
    return False


def _changed_here(scope: ast.AST, name: str) -> bool:
    """Given a value in another way: a parameter, a loop, a `with`, or a, b = ..."""
    if isinstance(scope, FUNCTIONS) and name in {a.arg for a in ast.walk(scope.args) if isinstance(a, ast.arg)}:
        return True
    plain = {id(t) for n in walk_here(scope) if isinstance(n, ast.Assign) for t in n.targets} | {
        id(n.target) for n in walk_here(scope) if isinstance(n, (ast.AnnAssign, ast.NamedExpr))
    }
    return any(
        isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store) and id(n) not in plain
        for n in walk_here(scope)
    )


def _text_file(module: Module, file: ast.expr) -> bool:
    return (opens := _opens(module, file)) is not None and "b" not in _mode(opens)


def _opens(module: Module, file: ast.expr) -> ast.Call | None:
    """The open(...) behind a file."""
    made = opened_by(module, file)
    return made if isinstance(made, ast.Call) and dotted(made.func) == "open" and made.args else None


def _mode(opens: ast.Call) -> str:
    mode = opens.args[1] if len(opens.args) > 1 else keyword(opens, "mode")
    return "r" if mode is None else const_str(mode) or "b"


def _short(node: ast.AST) -> str:
    written = ast.unparse(node)
    return written if len(written) <= 40 else "..."


def _as_a_list(text: ast.expr) -> tuple[str, str]:
    """["Oslo", "Rome"] for "Oslo, Rome"."""
    words = const_str(text)
    if not words:
        return "", ""
    written = json.dumps([word.strip() for word in words.split(",")], ensure_ascii=False)
    return f"Make it a list: `{written}`.", written


# ---------------------------------------------------------------- pieces that are never picked up

@more("wrong-reply")
def prints_the_pieces(facts: Facts) -> Found:
    """print(ask("Hi")), where ask() has a yield"""
    for module in facts.project.modules if facts.model_calls else ():
        for call in module.of(ast.Call):
            if dotted(call.func) != "print":
                continue
            for given in call.args:
                node = given
                if isinstance(node, ast.Name):
                    made = assigned(module.scope_of(call), node.id)
                    node = made[0] if len(made) == 1 else node
                target = facts.resolve(module, node.func) if isinstance(node, ast.Call) else None
                if target is None or target[1] not in facts.callers or not isinstance(target[1], ast.FunctionDef):
                    continue
                yields = any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in walk_here(target[1]))
                if target[1].decorator_list or not yields:
                    continue
                yield (
                    module, call, f"`{target[1].name}` gives pieces, not a text",
                    f"There's a `yield` in it. So this prints `<generator object {target[1].name}>`, and the model "
                    "isn't even asked.",
                    f"Go through the pieces: `for piece in {_short(node)}:` and then "
                    "`print(piece, end=\"\", flush=True)`.",
                )
