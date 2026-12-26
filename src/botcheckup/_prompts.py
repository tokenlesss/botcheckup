"""Checks for prompts: names in braces that are never filled in, braces that confuse .format, and lost instructions."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from string import Formatter

from ._changes import one_text, swap, wrap
from ._facts import (
    FUNCTIONS,
    Facts,
    assigned,
    const_str,
    dict_items,
    dotted,
    keyword,
    origin,
    uses_langchain,
    walk_here,
)
from ._project import Module
from ._rules import Found, model_loops, more, rule

_PLACE = re.compile(r"(?<!\{)\{([A-Za-z_]\w*)(\.\w+|\[[^\]{}]*\])*\}(?!\})")
_TIDIES = ("dedent", "cleandoc", "strip")
_SENT_AS = ("messages", "input", "contents", "system", "instructions", "prompt")


@rule("broken-prompt", "breaks", "A prompt isn't filled in the way you meant.")
def missing_f(facts: Facts) -> Found:
    """input="Summarise this: {text}", without the f in front."""
    told: set[ast.AST] = set()
    for call, (module, _) in facts.model_calls.items():
        scope = module.scope_of(call)
        given = [k.value for k in call.keywords if k.arg in _SENT_AS] + call.args[:1]
        names = {n.id for part in given for n in ast.walk(part) if isinstance(n, ast.Name)}
        for place in walk_here(scope):  # messages.append({"role": "user", "content": "..."}), and messages = [...]
            if isinstance(place, ast.Call) and dotted(place.func).endswith(".append"):
                if dotted(place.func).split(".")[0] in names:
                    given += [a for a in place.args if isinstance(a, ast.Dict)]
            elif isinstance(place, ast.Assign) and isinstance(place.value, ast.List):
                given += [place.value] if dotted(place.targets[0]) in names else []
        for text in dict.fromkeys(t for part in given for t in _texts(module, scope, part)):
            words = const_str(text) or ""
            known = [m[1] for m in _PLACE.finditer(words) if _is_a_variable(module, scope, m[1])]
            if known and text not in told:
                told.add(text)
                yield (
                    module, text, f"The model sees `{{{known[0]}}}`, and not what's in it",
                    "Python only fills in names between braces when there's an `f` in front of the text.",
                    'Write `f"..."` in place of `"..."`' + (
                        ", and write the other braces twice: `{{` and `}}`." if _braces(words) == "loose" else "."
                    ),
                    wrap(module, text, "f") if _braces(words) != "loose" and one_text(module, text) else (),
                )


def _texts(module: Module, scope: ast.AST, node: ast.AST) -> Iterator[ast.expr]:
    """The plain texts that are sent as they are."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node
    elif isinstance(node, ast.Name):
        place = scope if assigned(scope, node.id) else module.tree
        values = assigned(place, node.id)
        used = [module.parents.get(n) for n in module.of(ast.Name) if n.id == node.id and isinstance(n.ctx, ast.Load)]
        if len(values) == 1 and const_str(values[0]) and not any(
            isinstance(u, (ast.Attribute, ast.BinOp, ast.Subscript)) or isinstance(u, ast.Call) and node in u.args
            and len(u.args) + len(u.keywords) > 1 for u in used
        ):
            yield values[0]
    elif isinstance(node, (ast.List, ast.Tuple)):
        for item in node.elts:
            yield from _texts(module, scope, item) if not isinstance(item, ast.Name) else ()
    elif isinstance(node, ast.Dict):
        for key, value in dict_items(node).items():
            if key in ("content", "text", "parts"):
                yield from _texts(module, scope, value)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        yield from _texts(module, scope, node.left)
        yield from _texts(module, scope, node.right)
    elif isinstance(node, ast.Call) and dotted(node.func).split(".")[-1] in _TIDIES and len(node.args) <= 1:
        yield from _texts(module, scope, node.args[0]) if node.args else ()
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _TIDIES:
        yield from _texts(module, scope, node.func.value)


def _is_a_variable(module: Module, scope: ast.AST, name: str) -> bool:
    if isinstance(scope, FUNCTIONS) and name in {a.arg for a in ast.walk(scope.args) if isinstance(a, ast.arg)}:
        return True
    return any(
        isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)
        for place in {scope, module.tree} for n in walk_here(place)
    )


def _braces(text: str) -> str | set[str]:
    """The names that .format would fill in, or "loose" when it stops at the braces."""
    try:
        found = [field for _, field, _, _ in Formatter().parse(text) if field is not None]
    except ValueError:
        return "loose"
    fields = {re.split(r"[.\[]", field, maxsplit=1)[0] for field in found}
    return "loose" if any(field and not field.isidentifier() and not field.isdigit() for field in fields) else fields


@more("broken-prompt")
def braces_for_format(facts: Facts) -> Found:
    """'Answer like {"name": "x"}: {text}'.format(text=text)"""
    asks = facts.model_calls or facts.agents or facts.web_requests
    for module in facts.project.modules:
        for call in module.of(ast.Call) if asks or uses_langchain(module) else ():
            if not isinstance(call.func, ast.Attribute):
                continue
            if call.func.attr == "format":
                texts, filler = [call.func.value], "`.format`"
            elif call.func.attr in ("from_template", "from_messages") and call.args and (
                re.match(r"langchain(_core)?\.", origin(module, call.func)) and keyword(call, "template_format") is None
            ):
                texts, filler = _templates(call.args[0]), "LangChain"
            else:
                continue
            for node in texts:
                text = _the_text(module, call, node)
                fields = _braces(text) if text else set()
                if fields == "loose":
                    yield (
                        module, node if filler == "LangChain" else call,
                        f"The braces in this prompt confuse {filler}",
                        "It takes everything between `{` and `}` for a name to fill in, so also the ones that belong "
                        "to your example. Python stops here with an error.",
                        'Write the braces that should stay twice, like this: `{{"name": "Sam"}}`.',
                    )
                    break
                missing = sorted(f for f in fields if f and not f.isdigit() and f not in {k.arg for k in call.keywords})
                if filler == "`.format`" and missing and all(k.arg for k in call.keywords):
                    yield (
                        module, call, f"Nothing fills in `{{{missing[0]}}}`",
                        "The prompt asks for it, but `.format` doesn't get it. Python stops here with a KeyError.",
                        f"Add `{missing[0]}=...` between the brackets of `.format(...)`.",
                    )


def _templates(node: ast.expr) -> list[ast.expr]:
    """The texts in from_template("...") and from_messages([("system", "..."), ...])."""
    if not isinstance(node, ast.List):
        return [node]
    return [item.elts[1] for item in node.elts if isinstance(item, ast.Tuple) and len(item.elts) == 2]


def _the_text(module: Module, call: ast.AST, node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        values = assigned(module.scope_of(call), node.id) or assigned(module.tree, node.id)
        return const_str(values[0]) if len(values) == 1 else None
    return const_str(node)


# ---------------------------------------------------------------- instructions and answers that get lost

@more("memory-wiped")
def trimmed_instructions(facts: Facts) -> Found:
    """messages = messages[-10:], when the first one holds the instructions."""
    for module in dict.fromkeys(m for m, api in facts.model_calls.values() if api in ("chat", "responses", "ollama")):
        made = module.of(ast.Assign)
        lists = {dotted(node.targets[0]) for node in made if _starts_with_instructions(node.value)} - {""}
        for node in made:
            name, cut = dotted(node.targets[0]), node.value
            if name not in lists or not isinstance(cut, ast.Subscript) or dotted(cut.value) != name:
                continue
            start = cut.slice.lower if isinstance(cut.slice, ast.Slice) and cut.slice.upper is None else None
            if not isinstance(start, ast.UnaryOp) or not isinstance(start.op, ast.USub):
                continue
            if any(isinstance(n, ast.Call) and dotted(n.func) == f"{name}.insert" for n in module.of(ast.Call)):
                continue
            if not any(dotted(value) == name for call, (m, _) in facts.model_calls.items() if m is module
                       if (value := keyword(call, "messages", "input")) is not None):
                continue  # the instructions may be added in the call
            kept = ast.unparse(start)
            yield (
                module, node, f"The instructions fall out of `{name}`",
                "This line keeps only the last messages. The first one, which tells the model how to behave, is thrown "
                "away too.",
                f"Keep the first one: `{name} = {name}[:1] + {name}[1:][{kept}:]`.",
            )


def _starts_with_instructions(node: ast.AST) -> bool:
    first = node.elts[0] if isinstance(node, ast.List) and node.elts else None
    return isinstance(first, ast.Dict) and const_str(dict_items(first).get("role")) in ("system", "developer")


@more("no-memory")
def id_that_stays_empty(facts: Facts) -> Found:
    """previous_response_id=last, where last is None and stays None."""
    for call, (module, api) in facts.model_calls.items():
        given = keyword(call, "previous_response_id")
        if api != "responses" or not isinstance(given, ast.Name):
            continue
        if any(isinstance(n, ast.arg) and n.arg == given.id for n in ast.walk(module.scope_of(call))):
            continue
        times = [n for n in module.of(ast.Name) if n.id == given.id and isinstance(n.ctx, ast.Store)]
        values = [a.value for a in module.of(ast.Assign) if dotted(a.targets[0]) == given.id]
        empty = [v for v in values if isinstance(v, ast.Constant) and v.value is None]
        if values and len(times) == len(values) == len(empty):
            yield (
                module, call, "This chat forgets what was said before",
                f"`{given.id}` is always `None`, so OpenAI starts a new conversation with every question.",
                f"After each call, keep the id of the reply: `{given.id} = reply.id`.",
            )


_NO_TOOL = re.compile(
    r"not [\w.]*\b(tool_calls|function_calls|calls)|[\w.]*tool_calls is None"
    r"|[\w.\[\]]*(stop|finish)_reason (!= '(tool_use|tool_calls)'|== '(end_turn|stop)')"
)


@more("endless-loop")
def always_a_tool(facts: Facts) -> Found:
    """tool_choice="required" in a loop that ends when the model doesn't ask for a tool."""
    for loop in model_loops(facts):
        inside = walk_here(loop.node)
        exits = [n for n in inside if isinstance(n, (ast.Break, ast.Return, ast.Raise))]
        for call in inside:
            choice = keyword(call, "tool_choice") if isinstance(call, ast.Call) and call in facts.model_calls else None
            kind = const_str(dict_items(choice).get("type")) if isinstance(choice, ast.Dict) else const_str(choice)
            if choice is None or kind not in ("required", "any", "tool", "function") or not exits:
                continue
            ways_out = [next((a for a in loop.module.ancestors(e) if isinstance(a, ast.If)), None) for e in exits]
            if all(way is not None and _NO_TOOL.fullmatch(ast.unparse(way.test)) for way in ways_out):
                yield (
                    loop.module, choice, "The model can never finish",
                    f"`tool_choice={ast.unparse(choice)}` makes it ask for a tool on every step. The loop waits for an "
                    "answer without one, so it only stops at your limit, and you pay for each step.",
                    "Delete `tool_choice` from this call. Then the model asks for a tool when it needs one.",
                )
                break


_NAME_OF_A_KEY = re.compile(r"[A-Z][A-Z0-9_]*_(KEY|TOKEN)")


@more("wrong-argument")
def name_of_the_key(facts: Facts) -> Found:
    """OpenAI(api_key="OPENAI_API_KEY")"""
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            key = keyword(call, "api_key")
            name = const_str(key) or ""
            if key is None or not _NAME_OF_A_KEY.fullmatch(name) or not re.match(
                r"(openai|anthropic|google\.genai|langchain_\w+|litellm)\.", origin(module, call.func)
            ):
                continue
            yield (
                module, call, f'"{name}" is the name of the key, and not the key',
                "The service gets these words as your key, and refuses every request with a 401 error.",
                f'Write `api_key=os.environ["{name}"]`. Or leave `api_key` out: the package finds the usual names by '
                "itself.",
                swap(module, key, f'os.environ["{name}"]', "os"),
            )
