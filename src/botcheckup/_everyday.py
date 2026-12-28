"""Checks for small rules of Python that get in the way of a first AI project, such as `input = input("You: ")`."""

from __future__ import annotations

import ast
import builtins
import re
from collections.abc import Iterator

from ._changes import source_of, swap, wrap
from ._facts import FUNCTIONS, Facts, _is_parameter, assigned, const_str, dotted, keyword, origin, walk_here
from ._functions import _makes_function, _own_calls, _params
from ._messages import _short
from ._mixups import _kind
from ._project import FunctionNode, Module
from ._rules import Found, _sent, more

_LOOPS = (ast.For, ast.AsyncFor, ast.While)
_BUILT_IN = {
    "input", "print", "str", "list", "dict", "set", "int", "float", "len", "open", "type", "sum", "max", "min", "range",
    "sorted", "format", "filter", "round", "next", "tuple", "bool", "any", "all", "zip", "map", "id", "iter",
}


def _asks_ai(facts: Facts) -> bool:
    return bool(facts.model_calls or facts.agents or facts.web_requests)


# ---------------------------------------------------------------- names

@more("python-slip")
def name_of_a_function(facts: Facts) -> Found:
    """input = input("You: ") in a loop"""
    for module in facts.project.modules if _asks_ai(facts) else ():
        for scope in module.scopes:
            if not isinstance(scope, (*FUNCTIONS, ast.Module)):
                continue
            here = walk_here(scope)
            calls: dict[str, list[ast.Call]] = {}
            for n in here:
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _BUILT_IN:
                    calls.setdefault(n.func.id, []).append(n)
            for step in here if calls else ():
                if not isinstance(step, ast.Assign) or not isinstance(step.targets[0], ast.Name):
                    continue
                name = step.targets[0].id
                if name not in calls or not _no_function(step.value) or _is_parameter(module, step.targets[0]):
                    continue
                if any(isinstance(n, (ast.Global, ast.Nonlocal)) and name in n.names for n in here):
                    continue
                again = [c for c in calls[name] if c in set(ast.walk(step.value))]
                loop = any(isinstance(a, _LOOPS) and module.scope_of(a) is scope for a in module.ancestors(step))
                later = [c for c in calls[name] if c.lineno > (step.end_lineno or 0)]
                if isinstance(scope, FUNCTIONS) and len(later) < len(calls[name]):
                    broken, when = calls[name][0], "Inside a function, Python takes the name for the new one from " \
                                                   "the start. It stops with an UnboundLocalError."
                elif again and loop:
                    broken, when = again[0], "The first time it works. The second time around, Python stops with a " \
                                             "TypeError, because a text can't be called."
                elif later and not any(isinstance(a, ast.If) for a in module.ancestors(step)):
                    broken, when = later[0], "After that, Python stops with a TypeError when you call it."
                else:
                    continue
                better = "question" if name == "input" else f"my_{name}"
                yield (
                    module, broken if broken in later else step,
                    f"`{name}` isn't a function any more",
                    f"`{name} = ...` puts something else under the name of Python's own `{name}`. {when}",
                    f"Use another name: `{better} = {_short(step.value)}`.",
                )
                break


def _no_function(value: ast.expr) -> bool:
    """Is this surely a value that can't be called?"""
    if isinstance(value, ast.Call):
        made = value.func.value if isinstance(value.func, ast.Attribute) else value.func
        return isinstance(value.func, ast.Name) and value.func.id in _BUILT_IN - {"type", "next"} or (
            isinstance(made, ast.Call) and _no_function(made)  # input("You: ").strip()
        )
    return isinstance(value, (ast.Constant, ast.JoinedStr, ast.List, ast.Dict, ast.Set, ast.Tuple, ast.ListComp))


@more("wrong-argument")
def function_as_text(facts: Facts) -> Found:
    """client.responses.create(model=..., input=input)"""
    for call, (module, _) in facts.model_calls.items():
        sent = _sent(facts, call)
        places = [sent] if isinstance(sent, ast.Name) else [
            v for d in ast.walk(sent) if isinstance(d, ast.Dict) for k, v in zip(d.keys, d.values)
            if const_str(k) in ("content", "text")
        ] if sent is not None else []
        for place in places:
            shown = place
            if isinstance(place, ast.Name) and place.id != "input":
                values = assigned(module.scope_of(place), place.id)
                place = values[0] if len(values) == 1 else place
            if not isinstance(place, ast.Name) or place.id != "input" or _is_parameter(module, place) or any(
                isinstance(n, ast.Name) and n.id == "input" and isinstance(n.ctx, ast.Store)
                for n in module.of(ast.Name)
            ):
                continue
            yield (
                module, shown, "`input` is a function here, and not what someone types",
                "Without brackets, nobody is asked anything. The package can't send a function, and stops.",
                'Ask first: `question = input("You: ")`, and send `question`.',
                swap(module, place, 'input("You: ")'),
            )


@more("typo")
def ways_to_read_a_key(facts: Facts) -> Found:
    """os.environ.get["OPENAI_API_KEY"], os.environ("OPENAI_API_KEY") and os.getenv(OPENAI_API_KEY)"""
    for module in facts.project.modules if any("os" in m.imports for m in facts.project.modules) else ():
        for node in module.of(ast.Call, ast.Subscript):
            way = origin(module, node.func if isinstance(node, ast.Call) else node.value)
            if way not in ("os.environ", "os.getenv", "os.environ.get"):
                continue
            asked = node.slice if isinstance(node, ast.Subscript) else node.args[0] if node.args else None
            taker = ast.unparse(node.func if isinstance(node, ast.Call) else node.value)
            round_ = isinstance(node, ast.Call)
            if round_ == (way == "os.environ"):  # the other kind of brackets
                given = source_of(module, asked) if asked is not None else "..."
                better = f"{taker}[{given}]" if round_ else f"{taker}({given})"
                yield (
                    module, node, f"`{taker}` wants {'square' if round_ else 'round'} brackets",
                    "Python stops here with a TypeError.", f"Write `{better}`.",
                    swap(module, node, better) if asked is not None else (),
                )
            elif isinstance(asked, ast.Name) and asked.id.isupper() and not _is_known(module, asked):
                yield (
                    module, node, f"`{asked.id}` lacks its quotes",
                    "Without quotes, Python looks for something of yours with that name, and stops with a NameError.",
                    f'Write `"{asked.id}"`.', swap(module, asked, f'"{asked.id}"'),
                )


def _is_known(module: Module, name: ast.Name) -> bool:
    """Does the file set this name somewhere, or could it come from another one?"""
    if name.id in dir(builtins) or any(a.name == "*" for n in module.of(ast.ImportFrom) for a in n.names):
        return True
    return any(n.id == name.id and not isinstance(n.ctx, ast.Load) for n in module.of(ast.Name)) or any(
        isinstance(n, ast.arg) and n.arg == name.id for n in ast.walk(module.tree)
    ) or any(name.id in (a.asname, a.name) for n in module.of(ast.ImportFrom, ast.Import) for a in n.names)


# ---------------------------------------------------------------- what never runs, and what runs once

@more("always-true")
def name_of_the_main_file(facts: Facts) -> Found:
    """if __name__ == "main":"""
    for module in facts.project.modules if _asks_ai(facts) else ():
        for node in module.of(ast.If):
            test = node.test
            if not isinstance(test, ast.Compare) or not isinstance(test.ops[0], ast.Eq):
                continue
            if dotted(test.left) != "__name__":
                continue
            word = const_str(test.comparators[0])
            if word in ("main", "_main_", "__main", "main__", "__Main__", "__MAIN__", "__name__"):
                yield (
                    module, node, "This part never runs",
                    f"Python calls the file that you start `__main__`, with two lines on both sides. It's never "
                    f"`{word}`.",
                    'Write `if __name__ == "__main__":`.', swap(module, test.comparators[0], '"__main__"'),
                )


@more("python-slip")
def never_started(facts: Facts) -> Found:
    """main, on a line of its own"""
    for module in facts.project.modules if _asks_ai(facts) and not module_is_notebook(facts) else ():
        for step in module.of(ast.Expr):
            if not isinstance(step.value, (ast.Name, ast.Attribute)):
                continue
            target = facts.resolve(module, step.value)
            if target is None or target[1] not in facts.callers and target[1].name not in ("main", "run", "start"):
                continue
            name = ast.unparse(step.value)
            waits = isinstance(target[1], ast.AsyncFunctionDef)
            better = f"asyncio.run({name}())" if waits else f"{name}()"
            yield (
                module, step, f"`{name}` never runs",
                "Without brackets, this line only names the function. Python does nothing, and doesn't complain.",
                f"Write `{better}`.",
                wrap(module, step.value, "", "()") if not waits and not _wants(target[1]) else (),
            )


def module_is_notebook(facts: Facts) -> bool:
    return all(m.name.endswith(".ipynb") for m in facts.project.modules)  # there, a name shows what's in it


def _wants(function: FunctionNode) -> int:
    """How many things it has to get."""
    return len(_params(function)) - len(function.args.defaults)


@more("python-slip")
def only_the_first_turn(facts: Facts) -> Found:
    """for question in questions: return ask(question)"""
    for module in facts.project.modules if _asks_ai(facts) else ():
        for loop in module.of(ast.For):
            assert isinstance(loop, ast.For)
            last = loop.body[-1]
            inside = [n for step in loop.body for n in [step, *walk_here(step)]]
            if not isinstance(last, ast.Return) or any(isinstance(n, ast.Continue) for n in inside):
                continue
            if (_kind(facts, module, loop.iter) or "").endswith(" stream"):
                yield (
                    module, last, "This gives back only the first piece",
                    "The answer comes in many small pieces. `return` ends the whole function at the first one.",
                    'Collect them: `answer = ""` above the loop, `answer += ...` in it, and `return answer` below it. '
                    "Or write `yield` in the place of `return`, if whoever calls it goes through the pieces.",
                )
                continue
            if not any(facts.calls_model(module, step) for step in loop.body):
                continue
            if isinstance(loop.iter, ast.Call) and dotted(loop.iter.func) == "range" and not (
                loop.iter.args and isinstance(loop.iter.args[0], ast.Call)  # range(len(questions))
            ):
                continue  # tries, and not things to do
            what = _short(last.value) if last.value is not None else "answer"
            yield (
                module, last, "This loop stops after the first turn",
                "`return` ends the whole function, so the model only gets the first one.",
                f"Collect the answers: put `answers = []` above the loop, `answers.append({what})` in the place of "
                "this line, and `return answers` below the loop, as far to the left as `for`.",
            )


# ---------------------------------------------------------------- the wrong thing is sent

@more("wrong-argument")
def number_of_the_question(facts: Facts) -> Found:
    """for i in range(len(questions)): ask(i)"""
    for module, call, _, _ in _own_calls(facts):
        for given in call.args:
            if not isinstance(given, ast.Name):
                continue
            loop = next((a for a in module.ancestors(call) if isinstance(a, ast.For)), None)
            if loop is None or dotted(loop.target) != given.id or not isinstance(loop.iter, ast.Call):
                continue
            counted = loop.iter.args[0] if dotted(loop.iter.func) == "range" and len(loop.iter.args) == 1 else None
            if not isinstance(counted, ast.Call) or dotted(counted.func) != "len" or not counted.args:
                continue
            many = ast.unparse(counted.args[0])
            if any(isinstance(n, ast.Subscript) and given.id in ast.unparse(n.slice) for n in ast.walk(loop)):
                continue
            yield (
                module, given, f"`{given.id}` is a number, and not one of `{many}`",
                f"`range(len({many}))` counts 0, 1, 2. So the model gets a number, and never sees what's in the list.",
                f"Write `{many}[{given.id}]`. Or simpler: `for item in {many}:`, and `{ast.unparse(call.func)}(item)`.",
                swap(module, given, f"{many}[{given.id}]"),
            )


_READS_A_TABLE = ("read_csv", "read_excel", "read_json", "read_parquet", "read_sql", "DataFrame")


@more("unread-file")
def whole_column(facts: Facts) -> Found:
    """df["summary"] = ask(df["text"])"""
    for module, call, _, _ in _own_calls(facts):
        step = module.parents.get(call)
        if "pandas" not in module.imports or len(call.args) != 1 or call.keywords:
            continue
        if not isinstance(step, ast.Assign) or not isinstance(step.targets[0], ast.Subscript):
            continue
        column, name = call.args[0], dotted(step.targets[0].value)
        if not isinstance(column, ast.Subscript) or const_str(column.slice) is None or dotted(column.value) != name:
            continue
        made = assigned(module.scope_of(call), name) or assigned(module.tree, name)
        if not made or not isinstance(made[0], ast.Call) or not dotted(made[0].func).endswith(_READS_A_TABLE):
            continue
        asks, shown = ast.unparse(call.func), ast.unparse(column)
        yield (
            module, call, "This sends the whole column at once",
            f"`{shown}` is every row together, so the model doesn't get one text per row. Every row then gets the same "
            "answer, or Python stops because it can't send a column.",
            f"Ask once for each row: `{shown}.apply({asks})`. That's one AI call per row, so try it with "
            f"`{name}.head(3)` first.",
            swap(module, call, f"{source_of(module, column)}.apply({asks})"),
        )


@more("too-early")
def apply_gets_an_answer(facts: Facts) -> Found:
    """df["text"].apply(ask(df["text"]))"""
    for module, call, _, function in _own_calls(facts):
        taker = module.parents.get(call)
        if not isinstance(taker, ast.Call) or call not in taker.args[:1] or isinstance(function, ast.AsyncFunctionDef):
            continue
        by_name = dotted(taker.func) == "map"
        if not by_name and not (isinstance(taker.func, ast.Attribute) and taker.func.attr in ("apply", "map")):
            continue
        if any(isinstance(n, ast.Return) and n.value is not None and _makes_function(module, function, n.value)
               for n in walk_here(function)):
            continue
        name, way = ast.unparse(call.func), f"{'' if by_name else '.'}{dotted(taker.func).split('.')[-1] or 'apply'}"
        yield (
            module, call, f"`{name}` runs right here, and not for each row",
            f"`{way}` wants the function itself, so it can call it for every one. With the brackets, Python calls it "
            "once and hands over the answer.",
            f"Leave out the brackets: `{way}({name}{', ...' if by_name else ''})`.",
            swap(module, call, name) if len(call.args) <= 1 and not call.keywords else (),
        )


_WANTS_NUMBERS = {"dot", "norm", "array", "asarray", "cosine_similarity", "cosine"}


@more("wrong-reply")
def reply_as_numbers(facts: Facts) -> Found:
    """np.dot(a, b), where a is the whole reply of client.embeddings.create"""
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "openai" in module.imports else ():
            if dotted(call.func).split(".")[-1] not in _WANTS_NUMBERS:
                continue
            for given in call.args:
                values = given.elts if isinstance(given, ast.List) else [given]
                kinds = [_kind(facts, module, v) for v in values]
                kind = next((k for k in kinds if k in ("embeddings reply", "embeddings item")), None)
                if kind is not None:
                    value = values[kinds.index(kind)]
                    inside = ".data[0].embedding" if kind == "embeddings reply" else ".embedding"
                    yield (
                        module, call, "The numbers are deeper inside this reply",
                        f"`{ast.unparse(value)}` is the whole reply, and not the list of numbers that stands for your "
                        "text.", f"Use `{ast.unparse(value)}{inside}`.",
                    )
                    break
            else:
                continue
            break


# ---------------------------------------------------------------- prompts

@more("broken-prompt")
def number_in_a_text(facts: Facts) -> Found:
    """"I am " + age, where age is a number"""
    for module in facts.project.modules if _asks_ai(facts) else ():
        for total in module.of(ast.BinOp):
            if not isinstance(total.op, ast.Add) or isinstance(module.parents.get(total), ast.BinOp):
                continue
            parts = list(_added(total))
            number = next((p for p in parts if _is_number(module, p)), None)
            if number is None or not any(const_str(p) is not None or isinstance(p, ast.JoinedStr) for p in parts):
                continue
            shown = ast.unparse(number)
            yield (
                module, total, f"`{shown}` is a number, and `+` only adds texts to texts",
                "Python stops here with a TypeError.",
                f"Write `str({shown})`, or put it in an f-string: `f\"... {{{shown}}}\"`.",
                wrap(module, number, "str(", ")"),
            )


def _added(node: ast.expr) -> Iterator[ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        yield from _added(node.left)
        yield from _added(node.right)
    else:
        yield node


_COUNTED = {
    "input_tokens", "output_tokens", "prompt_tokens", "completion_tokens", "total_tokens", "cache_read_input_tokens",
    "prompt_token_count", "candidates_token_count", "total_token_count",
}


def _is_number(module: Module, node: ast.expr, depth: int = 2) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    if isinstance(node, ast.Call):
        return dotted(node.func) in ("int", "float", "len", "round") and not _own_name(module, dotted(node.func))
    if isinstance(node, ast.Attribute):  # reply.usage.input_tokens
        return node.attr in _COUNTED and bool(re.search(r"usage(_metadata)?$", dotted(node.value)))
    if isinstance(node, ast.Name) and depth and not _is_parameter(module, node):
        scope = module.scope_of(node)
        values = assigned(scope, node.id) or assigned(module.tree, node.id)
        stored = [n for n in module.of(ast.Name) if n.id == node.id and not isinstance(n.ctx, ast.Load)]
        return len(values) == len(stored) == 1 and _is_number(module, values[0], depth - 1)
    return False


def _own_name(module: Module, name: str) -> bool:
    return any(n.id == name and isinstance(n.ctx, ast.Store) for n in module.of(ast.Name))


@more("broken-prompt")
def format_behind_the_wrong_bracket(facts: Facts) -> Found:
    """ask("Write about {}").format(topic)"""
    for module in facts.project.modules if _asks_ai(facts) else ():
        for call in module.of(ast.Call):
            if not isinstance(call.func, ast.Attribute) or call.func.attr != "format":
                continue
            asks = call.func.value
            text = asks.args[0] if isinstance(asks, ast.Call) and len(asks.args) == 1 else None
            if not isinstance(asks, ast.Call) or text is None or "{" not in (const_str(text) or ""):
                continue
            target = facts.resolve(module, asks.func)
            if dotted(asks.func) != "print" and (target is None or target[1] not in facts.callers):
                continue
            name = ast.unparse(asks.func)
            filled = source_of(module, call)[len(source_of(module, asks)):]
            yield (
                module, call, "`.format` comes after the wrong bracket",
                f"It belongs to the text, and here it's behind `{name}(...)`. So "
                + ("the braces are shown as they are, and Python stops with an AttributeError." if name == "print" else
                   "the model gets the prompt with the braces still in it."),
                f"Move the bracket: `{name}(\"...\".format(...))`.",
                swap(module, call, f"{name}({source_of(module, text)}{filled})"),
            )


# ---------------------------------------------------------------- the first request, and a setting out of range

@more("wrong-message")
def nothing_to_answer_yet(facts: Facts) -> Found:
    """The call comes before the first messages.append(...)"""
    for call, (module, api) in facts.model_calls.items():
        sent = _sent(facts, call)
        if api not in ("chat", "anthropic", "responses", "ollama") or not isinstance(sent, ast.Name):
            continue
        scope, name = module.scope_of(call), sent.id
        made = assigned(scope, name)
        if len(made) != 1 or not isinstance(made[0], ast.List) or made[0].elts or keyword(call, "instructions"):
            continue
        uses = [n for n in walk_here(scope) if isinstance(n, ast.Name) and n.id == name and n is not sent]
        start = module.parents.get(made[0])
        first = [n for n in uses if n.lineno <= call.lineno and module.parents.get(n) is not start]
        adds = [n for n in uses if n.lineno > call.lineno and isinstance(p := module.parents.get(n), ast.Attribute)
                and p.attr in ("append", "extend")]
        if first or not adds or any(isinstance(n, (ast.Global, ast.Nonlocal)) for n in walk_here(scope)):
            continue
        made_in = [a for a in module.ancestors(made[0]) if isinstance(a, _LOOPS)]
        if made_in != [a for a in module.ancestors(call) if isinstance(a, _LOOPS)][-len(made_in) or None:] and made_in:
            continue
        yield (
            module, call, "The first request has no message in it",
            f"`{name}` is still empty here, because the first question comes later. The AI service refuses the "
            "request.",
            f"Ask the question and add it to `{name}` first. Then call the model.",
        )


_MOST = {"chat": 2, "responses": 2, "gemini": 2, "anthropic": 1}


@more("old-setting")
def too_hot(facts: Facts) -> Found:
    """temperature=5"""
    for call, (module, api) in facts.model_calls.items():
        places = [call, *(c for c in ast.walk(call) if isinstance(c, ast.Call) and c is not call)]
        for place in places if api in _MOST else ():
            heat = keyword(place, "temperature")
            value = heat.value if isinstance(heat, ast.Constant) else None
            if isinstance(value, (int, float)) and value > _MOST[api] and heat is not None:
                yield (
                    module, heat, f"`temperature` can't be more than {_MOST[api]}",
                    "The request is refused with a 400 error.",
                    "Leave it out, or use a number from 0 to 1. A higher one makes the answers less predictable, and "
                    "not better.",
                )
