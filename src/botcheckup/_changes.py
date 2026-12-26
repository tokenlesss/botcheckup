"""Small changes to a file, for the mistakes that have one certain fix. A check hands them over with what it found."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from ._project import FunctionNode, Module


@dataclass(frozen=True)
class Change:
    """A piece of a file, and what belongs there. Places are (line, bytes from the start), as in Python's ast."""

    module: Module
    start: tuple[int, int]
    end: tuple[int, int]
    text: str
    needs: str = ""  # a package to import, such as "json"


Changes = tuple[Change, ...]


def swap(module: Module, node: ast.AST, text: str, needs: str = "") -> Changes:
    """Write something else there."""
    start, end = _ends(node)
    return () if _inside_an_f_string(module, node) else (Change(module, start, end, text, needs),)


def wrap(module: Module, node: ast.AST, left: str, right: str = "", needs: str = "") -> Changes:
    """Put something around it."""
    start, end = _ends(node)
    if _inside_an_f_string(module, node):
        return ()
    if not right:
        return (Change(module, start, start, left, needs),)
    return (Change(module, start, start, left, needs), Change(module, end, end, right))


def keep(module: Module, node: ast.AST, left: str = "", right: str = "", inside: ast.AST | None = None) -> Changes:
    """Leave only a part of it, such as the x of str(x), and put something around that."""
    start, end = _ends(node)
    first, last = _ends(inside or node)
    if _inside_an_f_string(module, node):
        return ()
    return (Change(module, start, first, left), Change(module, last, end, right))


def rename_attribute(module: Module, node: ast.Attribute, name: str) -> Changes:
    """reply.name in place of reply.text"""
    _, (line, end) = _ends(node)
    if _inside_an_f_string(module, node):
        return ()
    return (Change(module, (line, end - len(node.attr.encode())), (line, end), name),)


def is_an_expression(text: str) -> bool:
    try:
        ast.parse(text, mode="eval")
    except SyntaxError:
        return False
    return True


def words(module: Module, node: ast.AST, old: str, new: str) -> Changes:
    """Change a word in a text or a name, and keep the rest as it is written."""
    written = source_of(module, node)
    return swap(module, node, written.replace(old, new)) if written.count(old) == 1 else ()


def source_of(module: Module, node: ast.AST) -> str:
    (first, start), (last, end) = _ends(node)
    lines = [line.encode() for line in module.lines[first - 1:last]]
    if not lines:
        return ""
    lines[-1] = lines[-1][:end]
    lines[0] = lines[0][start:]
    return b"\n".join(lines).decode(errors="replace")


# ---------------------------------------------------------------- arguments

def add_argument(module: Module, call: ast.Call, text: str) -> Changes:
    given = _arguments(call)
    if _inside_an_f_string(module, call):
        return ()
    if not given:
        _, (line, column) = _ends(call)
        return (Change(module, (line, column - 1), (line, column - 1), text),)
    start, end = _ends(given[-1])
    own_line = len(given) > 1 and _ends(given[-2])[1][0] < start[0] and not _before(module, start).strip()
    gap = ",\n" + _before(module, start) if own_line else ", "
    if isinstance(given[-1], ast.keyword) and given[-1].arg is None:  # **settings has to stay the last one
        return (Change(module, start, start, text + gap),)
    return (Change(module, end, end, gap + text),)


def first_parameter(module: Module, function: FunctionNode, name: str) -> Changes:
    line = module.lines[function.lineno - 1].encode()
    found = re.compile(rb"def\s+" + function.name.encode() + rb"\s*\(\s*").search(line, function.col_offset)
    if found is None:
        return ()
    place = (function.lineno, found.end())
    others = any(isinstance(n, ast.arg) for n in ast.walk(function.args))
    return (Change(module, place, place, f"{name}, " if others else name),)


def rename_argument(module: Module, argument: ast.keyword, name: str) -> Changes:
    line, column = argument.lineno, argument.col_offset
    if argument.arg is None or _inside_an_f_string(module, argument):
        return ()
    return (Change(module, (line, column), (line, column + len(argument.arg.encode())), name),)


def drop_argument(module: Module, call: ast.Call, argument: ast.expr | ast.keyword) -> Changes:
    given = _arguments(call)
    start, end = _ends(argument)
    if argument not in given or _inside_an_f_string(module, call):
        return ()
    after = module.lines[end[0] - 1].encode()[end[1]:].decode().split("#")[0].strip()
    if not _before(module, start).strip() and after in (",", "") and end[0] < len(module.lines):  # on a line of its own
        return (Change(module, (start[0], 0), (end[0] + 1, 0), ""),)
    at = given.index(argument)
    if at:
        return (Change(module, _ends(given[at - 1])[1], end, ""),)
    return (Change(module, start, _ends(given[1])[0] if len(given) > 1 else end, ""),)


def _arguments(call: ast.Call) -> list[ast.expr | ast.keyword]:
    return sorted([*call.args, *call.keywords], key=lambda n: _ends(n)[0])


# ---------------------------------------------------------------- lines

def line_above(module: Module, step: ast.stmt, text: str, needs: str = "") -> Changes:
    start = (step.lineno, 0)
    if _before(module, _ends(step)[0]).strip():
        return ()  # a; b
    return (Change(module, start, start, f"{_before(module, _ends(step)[0])}{text}\n", needs),)


def line_below(module: Module, node: ast.AST, text: str) -> Changes:
    """Below the step that holds this node."""
    step = next((n for n in [node, *module.ancestors(node)] if isinstance(n, ast.stmt)), None)
    if step is None or step.end_lineno is None or isinstance(step, (ast.With, ast.If, ast.For, ast.While, ast.Try)):
        return ()
    start, (last, column) = _ends(step)
    line = module.lines[last - 1]
    if _before(module, start).strip() or line.encode()[column:].decode().split("#")[0].strip():
        return ()
    end = (last, len(line.encode()))
    return (Change(module, end, end, f"\n{_before(module, start)}{text}"),)


def move_up(module: Module, step: ast.stmt, above: ast.stmt) -> Changes:
    """Take a line away, and put it above an earlier one."""
    if step.col_offset or above.col_offset or step.end_lineno is None or step.lineno <= above.lineno:
        return ()
    text = source_of(module, step)
    if module.lines[step.end_lineno - 1].split("#")[0].strip() != text.splitlines()[-1].strip():
        return ()
    return (
        Change(module, (above.lineno, 0), (above.lineno, 0), f"{text}\n"),
        Change(module, (step.lineno, 0), (step.end_lineno + 1, 0), ""),
    )


def first_line(module: Module, function: FunctionNode, text: str) -> Changes:
    """Above the first step of a function, and below its description."""
    steps = function.body
    described = isinstance(steps[0], ast.Expr) and isinstance(steps[0].value, ast.Constant)
    if described and len(steps) == 1 or steps[0].lineno == function.lineno:
        return ()
    return line_above(module, steps[1 if described else 0], text)


# ---------------------------------------------------------------- places

def in_brackets(module: Module, node: ast.AST) -> bool:
    """Is it written as (x)?"""
    (first, start), (last, end) = _ends(node)
    lines = module.lines
    return lines[first - 1].encode()[:start].endswith(b"(") and lines[last - 1].encode()[end:].startswith(b")")


def one_text(module: Module, node: ast.AST) -> bool:
    """Is it one piece of text, without letters in front? And not "a" "b"."""
    written = source_of(module, node)
    if written[:1] not in ("'", '"'):
        return False
    quote = written[:3] if written[:3] in ("\"\"\"", "'''") else written[0]
    return re.sub(r"\\.", "", written, flags=re.S).count(quote) == 2


def _ends(node: ast.AST) -> tuple[tuple[int, int], tuple[int, int]]:
    line, column = getattr(node, "end_lineno", None), getattr(node, "end_col_offset", None)
    return (node.lineno, node.col_offset), (line or 0, column or 0)  # type: ignore[attr-defined]


def _before(module: Module, place: tuple[int, int]) -> str:
    return module.lines[place[0] - 1].encode()[:place[1]].decode(errors="replace")


def _inside_an_f_string(module: Module, node: ast.AST) -> bool:
    """Before Python 3.12 the places in there are wrong, and quotes would get in each other's way."""
    return any(isinstance(parent, ast.JoinedStr) for parent in module.ancestors(node))
