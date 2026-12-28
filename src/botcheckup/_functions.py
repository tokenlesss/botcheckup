"""Checks for functions around an AI call: ones that give nothing back, run too early, or get the wrong things."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator

from . import _paid as _paid  # these come first, because some checks here add to theirs
from . import _prompts as _prompts
from . import _webapps as _webapps
from ._bots import _is_an_answer
from ._changes import first_line, first_parameter, in_brackets, keep, source_of, swap, wrap
from ._facts import FUNCTIONS, Facts, assigned, const_str, dotted, keyword, opened_by, origin, unwrap, walk_here
from ._project import FunctionNode, Module
from ._rules import _LIMIT_WORDS, Found, _leaves, more, rule


def _own_calls(facts: Facts) -> Iterator[tuple[Module, ast.Call, Module, FunctionNode]]:
    """Calls to the project's own functions that ask a model, with that function."""
    names = {getattr(f, "name", "") for f in facts.callers}
    for module in facts.project.modules if names else ():
        for call in module.of(ast.Call):
            if dotted(call.func).split(".")[-1] in names and (target := facts.resolve(module, call.func)):
                if target[1] in facts.callers:
                    yield module, call, *target


def _params(function: FunctionNode) -> list[str]:
    spec = function.args
    return [a.arg for a in [*spec.posonlyargs, *spec.args] if a.arg not in ("self", "cls")]


# ---------------------------------------------------------------- an answer that doesn't come back

@rule("no-return", "breaks", "A function asks the model, and doesn't hand back the answer.")
def no_return(facts: Facts) -> Found:
    """story = write("A dog"), where write() only prints the story, or does nothing with it"""
    done = set()
    for module, call, home, function in _own_calls(facts):
        if function in done or function.decorator_list or any(
            isinstance(n, (ast.Yield, ast.YieldFrom)) or isinstance(n, ast.Return) and n.value is not None
            for n in walk_here(function)
        ):
            continue
        if isinstance(function, ast.AsyncFunctionDef) and not isinstance(module.parents.get(call), ast.Await):
            continue  # job = ask() is a job for later, and no answer
        if not (use := _used(module, call)):
            continue
        done.add(function)
        last = function.body[-1]
        value = last.value if isinstance(last, ast.Expr) else None
        if isinstance(value, ast.Call) and dotted(value.func) == "print" and len(value.args) == 1:
            value = value.args[0]
        if value is not None and not _is_an_answer(facts, home, value):
            value = None
        shown = ast.unparse(value) if value is not None else ""
        fix = f"`return {shown}`" if shown and len(shown) < 50 else "`return` and the answer"
        yield (
            module, call, f"`{function.name}` gives nothing back",
            f"It asks the model, but has no `return`. So the answer stays inside, and {use} is `None`.",
            f"End `{function.name}` with {fix} (line {home.place(last.lineno)[1]}).",
            keep(home, last, "return ", inside=value) if value is not None else (),
        )


def _used(module: Module, call: ast.Call) -> str:
    """How the code calls what it hopes to get, when it does something with it."""
    node: ast.AST = call
    if isinstance(module.parents.get(node), ast.Await):
        node = module.parents[node]
    parent = module.parents.get(node)
    if isinstance(parent, ast.Assign) and isinstance(parent.targets[0], ast.Name):
        name = parent.targets[0].id
        scope = module.scope_of(call)
        for read in walk_here(scope):
            if isinstance(read, ast.Name) and read.id == name and isinstance(read.ctx, ast.Load):
                user = module.parents.get(read)
                looks = (ast.If, ast.While, ast.BoolOp, ast.UnaryOp, ast.Compare, ast.IfExp, ast.Return)
                if not isinstance(user, looks) and len(assigned(scope, name)) == 1:
                    return f"`{name}`"
        return ""
    if isinstance(parent, (ast.BinOp, ast.JoinedStr, ast.FormattedValue)):
        return f"`{ast.unparse(call.func)}(...)`"
    if isinstance(parent, ast.Call) and node in parent.args and dotted(parent.func).split(".")[-1] in (
        "write", "append", "print", "len", "str", "split"
    ) or isinstance(parent, (ast.Attribute, ast.Subscript)) and parent.value is node:
        return f"`{ast.unparse(call.func)}(...)`"
    return ""


@more("empty-text")
def nothing_after_an_error(facts: Facts) -> Found:
    """answer = ask("Hi"); answer.upper(), where ask() only prints an error, or tries three times, and then ends"""
    looks = (ast.If, ast.While, ast.BoolOp, ast.UnaryOp, ast.Compare, ast.IfExp)
    does = (ast.Attribute, ast.Subscript, ast.BinOp)
    for module, call, _, function in _own_calls(facts):
        gives_up = _ends_without_an_answer(function)
        parent = module.parents.get(call)
        if not gives_up:
            continue
        shown, reads = f"{ast.unparse(call.func)}(...)", [call]
        if isinstance(parent, ast.Assign) and isinstance(parent.targets[0], ast.Name):
            shown = parent.targets[0].id
            names = [n for n in walk_here(module.scope_of(call)) if isinstance(n, ast.Name) and n.id == shown]
            reads = [n for n in names if isinstance(n.ctx, ast.Load)]  # type: ignore[misc]
            if any(isinstance(module.parents.get(r), looks) for r in reads):
                continue
        for read in reads:
            if isinstance(module.parents.get(read), does):
                yield (
                    module, read, f"`{shown}` is `None` when the AI call failed",
                    f"`{function.name}` then {gives_up} and ends without an answer. This line can't do anything "
                    "with that, and stops with a second, confusing error.",
                    ("Keep it in a name and check it first: `if answer is None:`." if read is call else
                     f"Check it first: `if {shown} is None:`.")
                    + (f" Or put `raise` at the end of `{function.name}`, so the program stops with a clear reason."
                       if gives_up.startswith("stops") else
                       f" Or leave out the `try` in `{function.name}`, so the real error stops the program."),
                )
                break


def _ends_without_an_answer(function: FunctionNode) -> str:
    """What it does after an error, when that is no `return` and no `raise`."""
    last, does = function.body[-1], "prints the error"
    if isinstance(last, ast.For) and not last.orelse and dotted(getattr(last.iter, "func", last.iter)) == "range":
        if any(isinstance(n, ast.Raise) for n in walk_here(last)):
            return ""  # at the last try, probably
        last, does = last.body[-1], "stops trying"
    if not isinstance(last, ast.Try) or last.finalbody:
        return ""
    if not any(isinstance(n, ast.Return) and n.value is not None for n in walk_here(last)):
        return ""
    silent = [h for h in last.handlers if not any(isinstance(n, (ast.Return, ast.Raise)) or (
        isinstance(n, ast.Call) and dotted(n.func).split(".")[-1] == "exit") for n in walk_here(h))]
    return does if silent else ""


@more("lost-work")
def never_collected(facts: Facts) -> Found:
    """pool.submit(ask, topic), and nothing that calls .result()"""
    for module in facts.project.modules if facts.callers else ():
        ways = {n.attr for n in module.of(ast.Attribute)} | {n.id for n in module.of(ast.Name)}
        if {"result", "as_completed", "add_done_callback", "wrap_future", "exception"} & ways:
            continue
        for call in module.of(ast.Call):
            if not isinstance(call.func, ast.Attribute) or call.func.attr != "submit" or not call.args:
                continue
            made = opened_by(module, call.func.value)
            made = made.func if isinstance(made, ast.Call) else made
            if not re.search("executor|pool", dotted(made), re.I):
                continue  # box.submit(answer, ...) in a page of Gradio
            target = facts.resolve(module, call.args[0])
            if target and target[1] in facts.callers and any(
                isinstance(n, ast.Return) and n.value is not None for n in walk_here(target[1])
            ):
                yield (
                    module, call, "Nobody picks up these answers",
                    "`submit` starts the AI call and gives back a kind of receipt. The answer only comes out with "
                    "`.result()`, and so does an error: without it, a failed call says nothing.",
                    "Keep the receipts in a list, and write `answers = [f.result() for f in futures]` after the loop.",
                )
                break


# ---------------------------------------------------------------- a function that runs too early

_LATER = {"target", "command", "on_click", "on_change", "on_submit", "callback"}
_HANDS_OVER = re.compile(r"(^|\.)(do|Thread|Timer|submit|to_thread|run_in_executor|add_job|add_done_callback|after)$")


@rule("too-early", "breaks", "Something runs too early, or is used before it's there.")
def too_early(facts: Facts) -> Found:
    """Thread(target=ask("bees")), schedule.every().day.do(news()), Button(command=ask())"""
    for module, call, _, function in _own_calls(facts):
        user = module.parents.get(call)
        word = user.arg if isinstance(user, ast.keyword) else ""
        taker = module.parents.get(user) if isinstance(user, ast.keyword) else user
        if not isinstance(taker, ast.Call) or isinstance(function, ast.AsyncFunctionDef):
            continue
        way = dotted(taker.func) or ast.unparse(taker.func)
        if not (word in _LATER or not word and call in taker.args and _HANDS_OVER.search(way)):
            continue
        if any(isinstance(n, ast.Return) and n.value is not None and _makes_function(module, function, n.value)
               for n in walk_here(function)):
            continue
        name, given = ast.unparse(call.func), [source_of(module, a) for a in [*call.args, *call.keywords]]
        inside = ", ".join(given)
        if not given:
            fix, new = f"Leave out the brackets: `{f'{word}=' if word else ''}{name}`.", name
        elif word == "target":
            new = f"{name}, args=({inside}{',' if len(given) == 1 else ''})"
            fix = f"Write `target={new}`."
        elif word or way.endswith("after"):
            new = f"lambda: {name}({inside})"
            fix = f"Write `{f'{word}=' if word else ''}{new}`."
        else:
            fix, new = f"Give them separately: `{name}, {inside}`.", f"{name}, {inside}"
        yield (
            module, call, f"`{name}` runs right here, and not later",
            f"With `(...)` behind its name, Python calls `{name}` while it reads this line, and hands over what comes "
            "back. So the AI call happens once, at the wrong moment.", fix,
            () if word == "target" and call.keywords else swap(module, call, new),
        )


def _makes_function(module: Module, function: FunctionNode, value: ast.expr) -> bool:
    inner = {n.name for n in ast.walk(function) if isinstance(n, FUNCTIONS) and n is not function}
    return isinstance(value, ast.Lambda) or dotted(value) in inner or (
        isinstance(value, ast.Call) and dotted(value.func).split(".")[-1] == "partial"
    )


@more("wrong-argument")
def loose_args(facts: Facts) -> Found:
    """Thread(target=ask, args=("bees")), where the brackets do nothing without a comma"""
    for module in facts.project.modules if facts.model_calls or facts.agents else ():
        for call in module.of(ast.Call):
            args = keyword(call, "args")
            if args is None or origin(module, call.func) not in ("threading.Thread", "threading.Timer", "Thread"):
                continue
            values = [args] if not isinstance(args, ast.Name) else assigned(module.scope_of(call), args.id)
            if len(values) == 1 and (
                isinstance(values[0], ast.JoinedStr) or const_str(values[0]) is not None
                or isinstance(values[0], ast.Call) and dotted(values[0].func) == "input"
                or args is values[0] and in_brackets(module, args) and isinstance(args, (ast.Attribute, ast.Subscript))
            ) or isinstance(args, ast.Name) and in_brackets(module, args) and not values:
                yield (
                    module, args, "`args` needs a comma here",
                    "Brackets around one value do nothing without a comma. So Python takes a text apart here, and "
                    "gives your function every letter as a separate value. The thread stops with a TypeError.",
                    f"Write `args=({source_of(module, args)},)`.",
                    wrap(module, args, *(("", ",") if in_brackets(module, args) else ("(", ",)"))),
                )


# ---------------------------------------------------------------- the wrong things

@more("wrong-argument")
def swapped(facts: Facts) -> Found:
    """ask(question, system), for def ask(system, question)"""
    for module, call, _, function in _own_calls(facts):
        wanted, given = _params(function), [dotted(a) for a in call.args]
        for at, name in enumerate(given[:len(wanted)]):
            if name in wanted and wanted.index(name) != at and wanted[at] not in given:
                right = wanted.index(name)
                if right < len(given) and given[right] == name:
                    continue
                yield (
                    module, call, f"`{name}` ends up in the wrong place",
                    f"`{function.name}` takes `{', '.join(wanted)}`, in that order. Here `{name}` becomes its "
                    f"`{wanted[at]}`. Nothing stops, and the model gets a mixed-up question.",
                    f"Say which is which: `{name}={name}`.",
                )
                break


_TO_READ = re.compile(
    r"(^|_)(questions?|prompt|texts?|context|facts?|notes?|topic|message|history|documents?|docs|research|draft|"
    r"feedback|review|summary|plan|outline|content|query|instructions?|articles?|answers?|data|results?|findings|story|"
    r"code|error|report|transcript|email|mail|comments?|examples?|sources?|chunks|input|request|task|goal|rules)$"
)


@more("unused-prompt")
def never_asked(facts: Facts) -> Found:
    """def write(facts): ... with a prompt that doesn't have the facts in it"""
    done = set()
    for module, call, home, function in _own_calls(facts):
        if function in done or function.decorator_list or home.class_of(function):
            continue
        if not any(n in facts.model_calls for n in walk_here(function)):
            continue
        names = {n.id for n in ast.walk(function) if isinstance(n, ast.Name)}
        if "locals" in names:
            continue
        wanted = _params(function)
        given = {**dict(zip(wanted, call.args)), **{k.arg: k.value for k in call.keywords if k.arg}}
        for name, value in given.items():
            if name in names or name not in wanted or not _TO_READ.search(name) or isinstance(value, ast.Constant):
                continue
            done.add(function)
            spot = next(a for a in function.args.args + function.args.posonlyargs if a.arg == name)
            yield (
                home, spot, f"The model never sees `{name}`",
                f"`{function.name}` gets `{name}`, and does nothing with it. The model answers without it, and makes "
                "something up.", f"Put it in the prompt: `f\"... {{{name}}}\"`.",
            )
            break


@more("broken-prompt")
def name_in_quotes(facts: Facts) -> Found:
    """{"role": "user", "content": "question"}, next to a variable called question"""
    for module in facts.project.modules if facts.model_calls else ():
        for item in module.of(ast.Dict):
            keys = [const_str(k) for k in item.keys if k is not None]
            if "role" not in keys or "content" not in keys or len(keys) != len(item.values):
                continue
            value = item.values[keys.index("content")]
            name = const_str(value) or ""
            if not name.isidentifier() or len(name) < 3:
                continue
            scope = module.scope_of(item)
            known = assigned(scope, name) or isinstance(scope, FUNCTIONS) and name in _params(scope)
            if known or assigned(module.tree, name):
                yield (
                    module, value, f"The model gets the word \"{name}\"",
                    f"Between quotes this is text, and not your variable `{name}`. So the model never sees what's in "
                    "it.", f"Leave out the quotes: `\"content\": {name}`.",
                    swap(module, value, name),
                )


# ---------------------------------------------------------------- slips that Python only notices when it gets there

@rule("python-slip", "breaks", "A function that asks the model trips over a rule of Python itself.")
def python_slip(facts: Facts) -> Found:
    """history = history + [...] without `global history`, and def ask(question) in a class, without self"""
    for module in facts.project.modules if facts.callers else ():
        for function in module.of(*FUNCTIONS):
            if function not in facts.callers:
                continue
            if found := _new_name(module, function):
                step, name = found
                yield (
                    module, step, f"`{name}` has no value here yet",
                    f"This function sets `{name}`, so Python takes it for a new name that belongs to this function, "
                    "and not for the one above. The line stops with an UnboundLocalError.",
                    f"Write `global {name}` as the first line of `{function.name}`.",
                    first_line(module, function, f"global {name}"),
                )
    for module in facts.project.modules if facts.callers else ():
        for call in module.of(ast.Call):
            if not isinstance(call.func, ast.Attribute) or call.keywords or any(
                isinstance(a, ast.Starred) for a in call.args
            ):
                continue
            method = _method(facts, module, call.func)
            if method is None or method not in facts.callers or method.decorator_list or method.args.vararg:
                continue
            spec = [a.arg for a in [*method.args.posonlyargs, *method.args.args]]
            if len(call.args) == len(spec) and spec[:1] != ["self"]:
                yield (
                    module, call, f"`{method.name}` lacks `self`",
                    f"Python always gives a method its object first. So `{method.name}` gets {len(spec) + 1} values "
                    f"and takes {len(spec)}, and this line stops with a TypeError.",
                    f"Write `def {method.name}({', '.join(['self', *spec])}):`.",
                    first_parameter(module, method, "self"),
                )


def _new_name(module: Module, function: FunctionNode) -> tuple[ast.stmt, str] | None:
    inside = walk_here(function)
    shared = {n for s in inside if isinstance(s, (ast.Global, ast.Nonlocal)) for n in s.names}
    given = {a.arg for a in ast.walk(function.args) if isinstance(a, ast.arg)}
    set_on: dict[str, int] = {}
    for node in inside:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            set_on[node.id] = min(node.lineno, set_on.get(node.id, node.lineno))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            given |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, ast.ExceptHandler) and node.name:
            given.add(node.name)
    for step in inside:
        if isinstance(step, ast.AugAssign) and isinstance(step.target, ast.Name):
            name, reads = step.target.id, True
        elif isinstance(step, ast.Assign) and len(step.targets) == 1 and isinstance(step.targets[0], ast.Name):
            name = step.targets[0].id
            reads = any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)
                        for n in walk_here(step.value))
        else:
            continue
        if reads and name not in shared | given and set_on.get(name) == step.lineno and assigned(module.tree, name):
            holders = [a for a in module.ancestors(function) if isinstance(a, FUNCTIONS)]
            if not any(assigned(h, name) for h in holders):
                return step, name
    return None


def _method(facts: Facts, module: Module, func: ast.Attribute) -> FunctionNode | None:
    """The method behind bob.ask, for bob = Agent("Bob") in the same file."""
    if not isinstance(func.value, ast.Name):
        return None
    if func.value.id == "self":
        owner = module.class_of(func)
    else:
        values = assigned(module.scope_of(func), func.value.id) or assigned(module.tree, func.value.id)
        made = dotted(values[0].func) if len(values) == 1 and isinstance(values[0], ast.Call) else ""
        owners = [c for c in module.of(ast.ClassDef) if c.name == made]
        owner = owners[0] if len(owners) == 1 else None
    return facts.methods.get((owner, func.attr)) if owner else None


# ---------------------------------------------------------------- answers as numbers, and lists for gather

@rule("text-as-number", "breaks", "An answer is used as a number, and it's text.")
def text_as_number(facts: Facts) -> Found:
    """if rate(mail) > 5"""
    for module in facts.project.modules if facts.model_calls else ():
        for node in module.of(ast.Compare, ast.BinOp, ast.Call):
            if isinstance(node, ast.Compare):
                if len(node.ops) != 1 or not isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                    continue
                pairs = [(node.left, node.comparators[0]), (node.comparators[0], node.left)]
            elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Div)):
                pairs = [(node.left, node.right), (node.right, node.left)]
            elif isinstance(node, ast.Call) and dotted(node.func) == "sum" and len(node.args) == 1:
                kept = _kept_answers(facts, module, node.args[0])
                pairs = [(kept, ast.Constant(0))] if kept is not None else []
            else:
                continue
            for text, number in pairs:
                if not isinstance(number, ast.Constant) or type(number.value) not in (int, float):
                    continue
                if _is_an_answer(facts, module, text):
                    yield (
                        module, node, "This answer is text, and not a number",
                        "A model always answers with text, also when it's only `8`. Python can't count with that or "
                        "compare it with a number, and stops with a TypeError.",
                        "Take the number out: `int(re.search(r\"\\d+\", answer)[0])`, and ask for only the number.",
                    )
                    break


def _kept_answers(facts: Facts, module: Module, node: ast.expr) -> ast.expr | None:
    """What goes into the list, for scores.append(answer) and [rate(x) for x in texts]."""
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        return node.elt
    if not isinstance(node, ast.Name):
        return None
    values = assigned(module.scope_of(node), node.id)
    if len(values) == 1 and isinstance(values[0], ast.ListComp):
        return values[0].elt
    for call in walk_here(module.scope_of(node)):
        if isinstance(call, ast.Call) and dotted(call.func) == f"{node.id}.append" and len(call.args) == 1:
            return call.args[0]
    return None


@more("missing-await")
def gather_a_list(facts: Facts) -> Found:
    """asyncio.gather([ask("a"), ask("b")])"""
    for module in facts.project.modules if facts.model_calls or facts.agents else ():
        for call in module.of(ast.Call) if "asyncio" in module.imports else ():
            if origin(module, call.func) != "asyncio.gather" or len(call.args) != 1:
                continue
            given = call.args[0]
            values = assigned(module.scope_of(call), given.id) if isinstance(given, ast.Name) else [given]
            if values and all(isinstance(v, (ast.List, ast.ListComp, ast.GeneratorExp)) for v in values):
                shown = ast.unparse(given)
                yield (
                    module, call, "`asyncio.gather` doesn't take a list",
                    "It wants the calls one by one, and stops with a TypeError when it gets a list. None of them runs.",
                    f"Put a star in front: `asyncio.gather(*{shown if len(shown) < 40 else '[...]'})`.",
                    swap(module, given, f"(*{shown})") if isinstance(given, ast.GeneratorExp) else
                    wrap(module, given, "*"),
                )


# ---------------------------------------------------------------- two agents that keep each other busy

@more("endless-loop")
def until_it_agrees(facts: Facts) -> Found:
    """while "APPROVED" not in editor(draft): draft = writer(draft)"""
    for module in facts.project.modules if facts.model_calls else ():
        for loop in module.of(ast.While):
            assert isinstance(loop, ast.While)
            if isinstance(loop.test, ast.Constant) or not facts.calls_model(module, loop):
                continue
            if not any(_from_the_model(facts, module, loop, n) for n in ast.walk(loop.test)):
                continue
            test = loop.test.operand if isinstance(loop.test, ast.UnaryOp) else loop.test
            if not isinstance(test, ast.Call) and not any(const_str(n) for n in ast.walk(test)) and (
                not isinstance(test, ast.Name) or any(isinstance(n, ast.Try) for n in walk_here(loop))
            ):
                continue  # while answer is None: try ... is about the service, and not about what the model says
            inside = walk_here(loop)
            if any(isinstance(n, ast.AugAssign) for n in inside) or _LIMIT_WORDS.search(ast.unparse(loop.test)):
                continue
            if any(isinstance(n, ast.Name) and _LIMIT_WORDS.search(n.id) for n in inside):
                continue
            if any(isinstance(n, ast.If) and _leaves(n) for n in inside) or any(
                isinstance(n, ast.Call) and dotted(n.func) in ("input", "len") for n in ast.walk(loop)
            ):
                continue
            yield (
                module, loop, "Only the model can end this loop",
                "It goes round until an answer says what you hope for. A model that's never satisfied keeps it going, "
                "and you pay for every round.",
                "Replace it with `for attempt in range(5):`, and `break` as soon as the answer is good.",
            )


def _from_the_model(facts: Facts, module: Module, loop: ast.While, node: ast.AST) -> bool:
    """Is this an AI call in the test of a loop, or a name that gets an answer in it?"""
    if isinstance(node, ast.Call):
        target = facts.resolve(module, node.func)
        return node in facts.model_calls or target is not None and target[1] in facts.callers
    if not isinstance(node, ast.Name):
        return False
    for step in walk_here(loop):
        if isinstance(step, ast.Assign) and node.id in [dotted(t) for t in step.targets]:
            calls = [n for n in ast.walk(unwrap(step.value)) if isinstance(n, ast.Call)]
            return any(_from_the_model(facts, module, loop, call) for call in calls)
    return False
