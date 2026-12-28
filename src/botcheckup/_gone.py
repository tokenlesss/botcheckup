"""Checks for things that aren't there any more, or not yet: a closed file, a second read, a list that is None, and a
name that an error skipped."""

from __future__ import annotations

import ast
import re

from ._bots import _is_an_answer
from ._changes import Change, Changes, first_line, line_above, line_below, rename_attribute, wrap
from ._everyday import _asks_ai
from ._facts import FUNCTIONS, Facts, const_str, dotted, keyword, opened_by, origin, walk_here
from ._messages import _is_text, _one_value, _parameters
from ._project import FunctionNode, Module
from ._rules import Found, more

_LOOPS = (ast.For, ast.AsyncFor, ast.While)
_READS = {"read", "readlines", "readline"}


# ---------------------------------------------------------------- files

@more("unread-file")
def file_that_is_closed(facts: Facts) -> Found:
    """with open("a.csv") as f: rows = csv.reader(f), and then `for row in rows:` below the `with`"""
    for module in facts.project.modules if _asks_ai(facts) else ():
        for block in module.of(ast.With):
            file = _opened_here(module, block)
            if file is None:
                continue
            lazy = {file: "file"}
            for step in block.body:
                if isinstance(step, ast.Assign) and isinstance(step.targets[0], ast.Name):
                    if _still_reads(module, step.value, file):
                        lazy[step.targets[0].id] = "rows"
            for name, kind in lazy.items():
                use = next((n for n in _after(module, block) if _reads_from(module, n, name, kind)), None)
                if use is None or not _set_once(module, block, name):
                    continue
                yield (
                    module, use, "This file is closed already",
                    f"`with open(...)` closes it where the block ends, and `{name}` " + (
                        "only reads a line when you ask for one. " if kind == "rows" else "can't be read after that. "
                    ) + 'So Python stops here with "I/O operation on closed file".',
                    f"Read everything inside the block: `{name} = list(...)`." if kind == "rows" else
                    f"Move this line into the block, or keep the text there: `text = {file}.read()`.",
                    _as_a_list(module, block, name) if kind == "rows" else (),
                )
                break


def _opened_here(module: Module, block: ast.With) -> str | None:
    for item in block.items:
        made = item.context_expr
        if isinstance(item.optional_vars, ast.Name) and isinstance(made, ast.Call):
            if dotted(made.func) == "open" and "open" not in {n.id for n in module.of(ast.Name)
                                                              if isinstance(n.ctx, ast.Store)}:
                return item.optional_vars.id
    return None


def _still_reads(module: Module, value: ast.expr, file: str) -> bool:
    """csv.reader(f), and other things that read a line at a time"""
    if isinstance(value, ast.Call):
        made = origin(module, value.func)
        return made in ("csv.reader", "csv.DictReader") and bool(value.args) and dotted(value.args[0]) == file
    return isinstance(value, ast.GeneratorExp) and dotted(value.generators[0].iter) == file


def _after(module: Module, block: ast.stmt) -> list[ast.AST]:
    """Everything in the steps behind this one, in the same function."""
    steps = [step for step in _behind(module, block) if not isinstance(step, FUNCTIONS)]
    return [n for step in steps for n in [step, *walk_here(step)]]


def _behind(module: Module, step: ast.stmt) -> list[ast.stmt]:
    around = module.parents.get(step)
    for field in ("body", "orelse", "finalbody"):
        steps = getattr(around, field, None)
        if isinstance(steps, list) and step in steps:
            return steps[steps.index(step) + 1:]
    return []


def _reads_from(module: Module, node: ast.AST, name: str, kind: str) -> bool:
    if isinstance(node, (ast.For, ast.comprehension)):
        return dotted(node.iter) == name
    if not isinstance(node, ast.Call):
        return False
    if kind == "file" and isinstance(node.func, ast.Attribute) and dotted(node.func.value) == name:
        return node.func.attr in _READS | {"write", "writelines"}
    if kind == "rows" and dotted(node.func) in ("list", "next", "enumerate", "sorted", "tuple"):
        return bool(node.args) and dotted(node.args[0]) == name
    return False


def _set_once(module: Module, block: ast.With, name: str) -> bool:
    scope = module.scope_of(block)
    return _times_set(scope, name) == 1 and not (isinstance(scope, FUNCTIONS) and name in _parameters(scope))


def _times_set(scope: ast.AST, name: str) -> int:
    return sum(isinstance(n, ast.Name) and n.id == name and not isinstance(n.ctx, ast.Load) for n in walk_here(scope))


def _as_a_list(module: Module, block: ast.With, name: str) -> Changes:
    value = next(s.value for s in block.body if isinstance(s, ast.Assign) and dotted(s.targets[0]) == name)
    return wrap(module, value, "list(", ")")


@more("unread-file")
def nothing_left_to_read(facts: Facts) -> Found:
    """print(f.read()), and then ask(f.read())"""
    for module in facts.project.modules if _asks_ai(facts) else ():
        for scope in module.scopes:
            here = walk_here(scope)
            reads: dict[str, list[ast.Call]] = {}
            for call in here:
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and not call.args:
                    if call.func.attr in ("read", "readlines") and isinstance(call.func.value, ast.Name):
                        reads.setdefault(call.func.value.id, []).append(call)
            for name, calls in reads.items():
                calls.sort(key=lambda c: (c.lineno, c.col_offset))
                if len(calls) < 2 or any(
                    isinstance(n, ast.Attribute) and n.attr == "seek" and dotted(n.value) == name for n in here
                ):
                    continue
                first, second = calls[0], calls[1]
                made = opened_by(module, first.func.value)  # type: ignore[attr-defined]
                if made is not opened_by(module, second.func.value) or not isinstance(  # type: ignore[attr-defined]
                    made, ast.Call
                ) or dotted(made.func) not in ("open", "st.file_uploader", "st.sidebar.file_uploader"):
                    continue
                if not _follows(module, first, second):
                    continue
                yield (
                    module, second, f"`{name}` has nothing left to read here",
                    f"`{ast.unparse(first)}` on line {first.lineno} went to the end of the file, and a second read "
                    "goes on from there. So this gives an empty text, without an error.",
                    f"Read it once, and keep it: `text = {name}.read()`.",
                )


def _follows(module: Module, first: ast.AST, second: ast.AST) -> bool:
    """Does the second one always come after the first, in the same round?"""
    steps = [n for n in [first, *module.ancestors(first)] if isinstance(n, ast.stmt)]
    if any(isinstance(n, (ast.IfExp, ast.BoolOp)) for n in module.ancestors(first)):
        return False
    step = steps[0]
    if isinstance(step, (ast.If, ast.While, ast.For, ast.With, ast.Try)):
        return False
    around = [n for n in [second, *module.ancestors(second)] if isinstance(n, ast.stmt)]
    return step in around[:1] or any(later in around for later in _behind(module, step))


# ---------------------------------------------------------------- texts

@more("unread-file")
def only_the_last_part(facts: Facts) -> Found:
    """text = "", and then `text = page.extract_text()` for every page"""
    for module in facts.project.modules if _asks_ai(facts) else ():
        for loop in module.of(ast.For, ast.AsyncFor):
            before = _step_before(module, loop)
            for step in loop.body:
                if not isinstance(step, ast.Assign) or not isinstance(step.targets[0], ast.Name):
                    continue
                name = step.targets[0].id
                if const_str(before.get(name)) != "" or not _is_a_part(loop, step.value):
                    continue
                inside = [n for n in walk_here(loop) if isinstance(n, ast.Name) and n.id == name]
                if len(inside) != 1 or any(isinstance(n, (ast.Break, ast.Return)) for n in walk_here(loop)):
                    continue
                if not any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)
                           for n in _after(module, loop)):
                    continue
                shown = ast.unparse(step.value)
                shown = shown if len(shown) < 40 else "..."
                yield (
                    module, step, f"`{name}` only keeps the last one",
                    f"`=` puts the new text in the place of the old one, in every round. After the loop, `{name}` "
                    "has only the last part in it, and that's all the model gets.",
                    f"Add to it: `{name} += {shown}`.",
                    _add_instead(module, step),
                )


def _is_a_part(loop: ast.For | ast.AsyncFor, value: ast.expr) -> bool:
    """The text of a page or a paragraph. A stream may hand out everything so far each time, so that isn't one."""
    shown = ast.unparse(value)
    return bool(re.search(r"\b(extract_text|get_text|getText|page_content|text_content|read|read_text)\b", shown)) or (
        shown.endswith(".text")
        and bool(re.match(r"p(age|ara\w*)?$|slide|shape|cell|doc", ast.unparse(loop.target), re.I))
    )


def _add_instead(module: Module, step: ast.Assign) -> Changes:
    """text += ... in place of text = ..."""
    target = step.targets[0]
    line, end = step.lineno, target.end_col_offset or 0
    if len(step.targets) > 1 or not module.lines[line - 1].encode()[end:].startswith(b" = "):
        return ()
    return (Change(module, (line, end + 1), (line, end + 1), "+"),)


def _step_before(module: Module, loop: ast.stmt) -> dict[str, ast.expr]:
    """What names were set to in the steps right above a loop."""
    steps = getattr(module.parents.get(loop), "body", [])
    if loop not in steps:
        return {}
    return {
        step.targets[0].id: step.value for step in steps[max(0, steps.index(loop) - 4):steps.index(loop)]
        if isinstance(step, ast.Assign) and isinstance(step.targets[0], ast.Name)
    }


_NEW_TEXT = {
    "replace", "strip", "lstrip", "rstrip", "lower", "upper", "title", "format", "removeprefix", "removesuffix",
}


@more("broken-prompt")
def text_that_stays_the_same(facts: Facts) -> Found:
    """prompt.replace("NAME", name) on a line of its own"""
    for module in facts.project.modules if _asks_ai(facts) else ():
        for step in module.of(ast.Expr):
            call = step.value
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                continue
            text, does = call.func.value, call.func.attr
            if does not in _NEW_TEXT or not isinstance(text, ast.Name) or does == "replace" and len(call.args) < 2:
                continue
            if module.cells is not None or not _is_text(module, text):
                continue  # a notebook shows the last value of a cell
            if does == "format" and any(isinstance(n, ast.Try) for n in module.ancestors(step)):
                continue  # to see whether it can be filled in
            yield (
                module, step, f"This line doesn't change `{text.id}`",
                f"A text in Python never changes. `{does}` gives back a new one, and nothing here keeps it.",
                f"Write `{text.id} = {text.id}.{does}(...)`.", wrap(module, step, f"{text.id} = "),
            )


# ---------------------------------------------------------------- lists

@more("python-slip")
def no_list_yet(facts: Facts) -> Found:
    """results = pool.map(ask, questions), and then results[0]"""
    for module in facts.project.modules if _asks_ai(facts) else ():
        told: set[str] = set()
        for use in module.of(ast.Subscript, ast.Call):
            if isinstance(use, ast.Call):
                name = use.args[0] if dotted(use.func) == "len" and len(use.args) == 1 else None
            else:
                name = use.value if isinstance(use.ctx, ast.Load) else None
            if not isinstance(name, ast.Name) or name.id in told:
                continue
            value = _one_value(module, name)
            if value is None or value is name or (what := _comes_one_by_one(module, value)) is None:
                continue
            stored = [n for n in module.of(ast.Name) if n.id == name.id and not isinstance(n.ctx, ast.Load)]
            if len(stored) != 1:
                continue
            told.add(name.id)
            whole = ast.unparse(value)
            yield (
                module, use, f"`{name.id}` isn't a list",
                f"`{what}` hands out its values one by one, to a `for` loop. It has no "
                f"{'length' if isinstance(use, ast.Call) else 'places with a number'}, so Python stops here with a "
                "TypeError.",
                f"Make a list of it: `{name.id} = list({whole if len(whole) < 40 else '...'})`.",
                wrap(module, value, "list(", ")"),
            )


def _comes_one_by_one(module: Module, value: ast.expr) -> str | None:
    if isinstance(value, ast.GeneratorExp):
        return "(... for ... in ...)"
    if not isinstance(value, ast.Call):
        return None
    name = dotted(value.func)
    if name in ("map", "filter", "zip") and not any(
        n.id == name and isinstance(n.ctx, ast.Store) for n in module.of(ast.Name)
    ) and not any(f.name == name for f in module.of(*FUNCTIONS)) and name not in (module.origins or {}):
        return name
    if isinstance(value.func, ast.Attribute) and value.func.attr == "map":
        pool = value.func.value
        made = opened_by(module, pool)
        if isinstance(made, ast.Call) and origin(module, made.func).startswith("concurrent.futures."):
            return f"{dotted(pool)}.map"
    return None


@more("python-slip")
def none_has_no_append(facts: Facts) -> Found:
    """def ask(question, history=None): history.append(...)"""
    for module in facts.project.modules if _asks_ai(facts) else ():
        for function in module.of(*FUNCTIONS):
            for name in _none_by_default(function):
                uses = sorted((n for n in walk_here(function) if isinstance(n, ast.Name) and n.id == name),
                              key=lambda n: (n.lineno, n.col_offset))
                if not uses or not (call := _needs_a_list(module, uses[0])):
                    continue
                if any(isinstance(n, (ast.If, ast.Try, ast.IfExp, ast.BoolOp)) for n in module.ancestors(uses[0])
                       if module.scope_of(n) is function):
                    continue
                left_out = next((c for c in _calls(facts, module, function) if not _gives(function, c, name)), None)
                if left_out is None:
                    continue
                yield (
                    module, call, f"`{name}` is `None` here",
                    f"Line {left_out.lineno} calls `{function.name}` without it, so it gets the `None` from the first "
                    "line of the function. That isn't a list, and Python stops here with an error.",
                    f"Write this at the start of the function: `if {name} is None: {name} = []`.",
                    first_line(module, function, f"if {name} is None:\n{_deep(module, function)}    {name} = []"),
                )
                break


def _deep(module: Module, function: FunctionNode) -> str:
    return " " * function.body[0].col_offset


def _none_by_default(function: FunctionNode) -> list[str]:
    spec = function.args
    names = [*spec.posonlyargs, *spec.args]
    pairs = [*zip(names[len(names) - len(spec.defaults):], spec.defaults), *zip(spec.kwonlyargs, spec.kw_defaults)]
    return [a.arg for a, d in pairs if isinstance(d, ast.Constant) and d.value is None]


def _needs_a_list(module: Module, use: ast.Name) -> ast.AST | None:
    parent = module.parents.get(use)
    if isinstance(parent, ast.Attribute) and parent.attr in ("append", "extend", "insert"):
        return parent
    if isinstance(parent, ast.Starred) and isinstance(module.parents.get(parent), ast.List):
        return parent
    return parent if isinstance(parent, ast.For) and parent.iter is use else None


def _calls(facts: Facts, module: Module, function: FunctionNode) -> list[ast.Call]:
    return [
        c for c in module.of(ast.Call) if dotted(c.func).split(".")[-1] == function.name
        and (target := facts.resolve(module, c.func)) and target[1] is function
    ]


def _gives(function: FunctionNode, call: ast.Call, name: str) -> bool:
    if any(k.arg in (None, name) for k in call.keywords) or any(isinstance(a, ast.Starred) for a in call.args):
        return True
    names = [a.arg for a in [*function.args.posonlyargs, *function.args.args] if a.arg not in ("self", "cls")]
    return name in names and len(call.args) > names.index(name)


# ---------------------------------------------------------------- after an error

_ONLY_TELLS = re.compile(r"(print|st\.\w+|traceback\.print_exc|(\w+\.)*(log|logger|logging)\.\w+|\w+\.showerror)")


@more("python-slip")
def skipped_by_an_error(facts: Facts) -> Found:
    """except Exception as e: print(e), and below that the reply that never came"""
    for module in facts.project.modules if _asks_ai(facts) else ():
        for block in module.of(ast.Try):
            if block.finalbody or block.orelse:
                continue
            made = [
                step.targets[0].id for step in block.body if isinstance(step, ast.Assign)
                and isinstance(step.targets[0], ast.Name) and facts.calls_model(module, step)
            ]
            if not made or not any(_only_tells(handler) for handler in block.handlers):
                continue
            scope = module.scope_of(block)
            follows = _behind(module, block)
            for name in made if follows else ():
                if _times_set(scope, name) != 1 or isinstance(scope, FUNCTIONS) and name in _parameters(scope):
                    continue
                use = next((n for n in [follows[0], *walk_here(follows[0])] if isinstance(n, ast.Name)
                            and n.id == name), None)
                if use is None or isinstance(follows[0], (ast.If, ast.Try, *FUNCTIONS)):
                    continue
                again = any(isinstance(a, _LOOPS) for a in module.ancestors(block))
                handler = next(h for h in block.handlers if _only_tells(h))
                leave = "continue" if again else "return" if isinstance(scope, FUNCTIONS) else "raise"
                yield (
                    module, use, f"After an error, there's no `{name}`",
                    f"Line {handler.lineno} catches the error, and then the program goes on here. " + (
                        "In the first round, Python stops with a NameError. Later, it takes the reply of the round "
                        "before, so you get an old answer." if again else
                        f"But `{name}` was never made, so Python stops with a second error, which hides the first one."
                    ),
                    f"Write `{leave}` as the last line under `except`, or move this line into the `try`.",
                    line_below(module, handler.body[-1], leave),
                )
                break


def _only_tells(handler: ast.ExceptHandler) -> bool:
    return all(
        isinstance(step, ast.Pass) or isinstance(step, ast.Expr) and isinstance(step.value, ast.Call)
        and _ONLY_TELLS.fullmatch(dotted(step.value.func)) and dotted(step.value.func) != "st.stop"
        for step in handler.body
    )


# ---------------------------------------------------------------- settings and patterns

_NO = {"false", "0", "no", "off", "n", "f"}
_YES = {"0": "1", "no": "yes", "off": "on", "n": "y", "f": "t"}


@more("always-true")
def no_is_a_text_too(facts: Facts) -> Found:
    """DEBUG = os.getenv("DEBUG", "False"), and then `if DEBUG:`"""
    for module in facts.project.modules if _asks_ai(facts) else ():
        told = set()
        for test in _tests(module):
            value = _one_value(module, test) if isinstance(test, (ast.Name, ast.Call)) else None
            if not isinstance(value, ast.Call) or origin(module, value.func) not in ("os.getenv", "os.environ.get"):
                continue
            other = const_str(value.args[1]) if len(value.args) == 2 else None
            if other is None or other.lower() not in _NO or value in told:
                continue
            told.add(value)
            yes = _YES.get(other.lower(), "true")
            better = f'{ast.unparse(value)}.lower() == "{yes}"'
            uses = [n for n in module.of(ast.Name) if isinstance(test, ast.Name) and n.id == test.id
                    and isinstance(n.ctx, ast.Load)]
            every = _tests(module)
            yield (
                module, test, f"`{ast.unparse(test) if len(ast.unparse(test)) < 40 else other}` counts as yes",
                f'A setting from outside is always a text. `"{other}"` is a text with something in it, and Python '
                "takes that for true.",
                f"Compare it: `{better}`.",
                wrap(module, value, "", f'.lower() == "{yes}"') if all(u in every for u in uses) else (),
            )


def _tests(module: Module) -> list[ast.expr]:
    """Everything that Python only looks at for a yes or no."""
    found: list[ast.expr] = [n.test for n in module.of(ast.If, ast.While, ast.IfExp, ast.Assert)]
    found += [n.operand for n in module.of(ast.UnaryOp) if isinstance(n.op, ast.Not)]
    found += [n.args[0] for n in module.of(ast.Call) if dotted(n.func) == "bool" and len(n.args) == 1]
    return found + [v for n in module.of(ast.BoolOp) if n in found for v in n.values]


@more("exact-answer")
def pattern_that_is_not_there(facts: Facts) -> Found:
    """re.search(r"Action: (.*)", reply).group(1)"""
    for module in facts.project.modules:
        for use in module.of(ast.Attribute, ast.Subscript):
            if isinstance(use, ast.Attribute) and use.attr not in ("group", "groups", "start", "end", "span"):
                continue
            found = use.value
            if isinstance(found, ast.Name):
                value = _one_value(module, found)
                if value is None or _looked_at(module, found):
                    continue
                found = value
            if not isinstance(found, ast.Call) or not found.args:
                continue
            made, first = origin(module, found.func), isinstance(use, ast.Subscript)
            if made not in ("re.search", "re.match", "re.fullmatch") and not (made == "re.findall" and first):
                continue
            if len(found.args) < 2 or not _is_an_answer(facts, module, found.args[1]) or _is_safe(module, use):
                continue
            yield (
                module, use, "The reply may not have this pattern in it",
                "A model doesn't always write what you asked for in the same way. Then " + (
                    "the list is empty, and Python stops here with an IndexError." if made == "re.findall" else
                    f"`{made}` gives `None`, and Python stops here with an AttributeError."
                ),
                f"Look first: `found = {made}(...)`, and then `if not found:` ask again, or say what the model wrote.",
            )


def _looked_at(module: Module, name: ast.Name) -> bool:
    scope = module.scope_of(name)
    for node in walk_here(scope):
        if isinstance(node, (ast.If, ast.While, ast.IfExp, ast.Assert)) and any(
            isinstance(n, ast.Name) and n.id == name.id for n in ast.walk(node.test)
        ):
            return True
    return False


def _is_safe(module: Module, node: ast.AST) -> bool:
    return any(isinstance(n, (ast.Try, ast.IfExp, ast.BoolOp)) for n in module.ancestors(node))


# ---------------------------------------------------------------- too early

@more("too-early")
def plan_that_never_starts(facts: Facts) -> Found:
    """schedule.run_pending() without a loop"""
    for module in facts.project.modules if _asks_ai(facts) else ():
        looks = [c for c in module.of(ast.Call) if origin(module, c.func) == "schedule.run_pending"]
        if len(looks) != 1 or module.of(ast.While, ast.For) or module.of(ast.FunctionDef) and (
            module.scope_of(looks[0]) is not module.tree
        ):
            continue
        yield (
            module, looks[0], "The program ends before it's time",
            "This looks once whether something has to run now. Nothing does yet, so the program is done.",
            "Keep looking: `while True:`, with `schedule.run_pending()` and `time.sleep(1)` in it.",
        )


@more("too-early")
def password_before_the_lock(facts: Facts) -> Found:
    """smtplib.SMTP("smtp.gmail.com", 587).login(...) without starttls()"""
    for module in facts.project.modules if _asks_ai(facts) or facts.tools else ():
        for call in module.of(ast.Call):
            if origin(module, call.func) != "smtplib.SMTP":
                continue
            given = call.args[1] if len(call.args) > 1 else keyword(call, "port")
            port = _one_value(module, given) if given is not None else None
            number = port.value if isinstance(port, ast.Constant) else None
            does = {a.attr for a in module.of(ast.Attribute)}
            if number == 465:
                yield (
                    module, call, "This port wants another way to connect",
                    "A mail server speaks in code on port 465, from the first word on. `smtplib.SMTP` waits for a "
                    "normal greeting, which never comes, so your program hangs.",
                    "Write `smtplib.SMTP_SSL(...)`.", _with_ssl(module, call),
                )
            elif number == 587 and "login" in does and "starttls" not in does:
                login = next(a for a in module.of(ast.Attribute) if a.attr == "login")
                name = dotted(login.value)
                step = next((n for n in module.ancestors(login) if isinstance(n, ast.stmt)), None)
                yield (
                    module, login, "The mail server doesn't take a password yet",
                    "On port 587, the connection starts without a lock. Until you ask for one, the server refuses the "
                    'password, and this line stops with "SMTP AUTH extension not supported by server".',
                    f"Write `{name or 'server'}.starttls()` on the line above.",
                    line_above(module, step, f"{name}.starttls()") if name and isinstance(step, ast.Expr) else (),
                )


def _with_ssl(module: Module, call: ast.Call) -> Changes:
    return rename_attribute(module, call.func, "SMTP_SSL") if isinstance(call.func, ast.Attribute) else ()
