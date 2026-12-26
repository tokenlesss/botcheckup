"""Numbers that don't fit the model: an answer that may get too long, and settings for thinking."""

from __future__ import annotations

import ast

from ._changes import Change, Changes, drop_argument, source_of, swap
from ._facts import FUNCTIONS, Facts, assigned, const_str, dict_items, dotted, keyword, walk_here
from ._models import longest_answer, refuses
from ._project import Module
from ._rules import Found, _defaults, _the_model, more, rule

_WITHOUT_STREAM = 21_333  # above this, the anthropic package wants a stream: 128,000 tokens an hour, for 10 minutes


@rule("long-answer", "breaks", "The code asks for a longer answer than it can get.")
def long_answer(facts: Facts) -> Found:
    for call, (module, api) in facts.model_calls.items():
        if api not in ("anthropic", "chat", "responses"):
            continue
        asked = [k for k in call.keywords if k.arg in ("max_tokens", "max_completion_tokens", "max_output_tokens")]
        tokens = _number(module, call, asked[0].value) if len(asked) == 1 else None
        if tokens is None:
            continue
        node, name, model = asked[0].value, asked[0].arg, _the_model(module, call)
        most = longest_answer(model) if model else None
        at_once = api == "anthropic" and _waits_for_all(facts, call)  # and then it has a lower limit too
        if most is not None and tokens > most and not _somewhere_else(facts):
            yield (
                module, node, f"`{model}` can't write {tokens:,} tokens in one answer",
                f"It stops at {most:,}, and a request for more is refused with a 400 error.",
                f"Set `{name}` to {21000 if at_once else most} or less. That's the length of the answer, not of the "
                "question." + (" For a longer answer, use `client.messages.stream`." if at_once else ""),
                swap(module, node, str(21000 if at_once else most)) if isinstance(node, ast.Constant) else (),
            )
        elif at_once and tokens > _WITHOUT_STREAM:
            yield (
                module, node, "An answer this long has to come in pieces",
                f"`{name}` is {tokens:,}. Above {_WITHOUT_STREAM:,}, the `anthropic` package stops with an error "
                "before it asks Claude, because the answer could take longer than 10 minutes.",
                "Use `with client.messages.stream(...) as stream:` with the same settings, and "
                "`reply = stream.get_final_message()` inside it. If your answers are shorter than that, set "
                f"`{name}` to 21000 or less.",
                _in_a_stream(module, call),
            )


def _somewhere_else(facts: Facts) -> bool:
    """Other services keep their own models under the same names."""
    return any(
        keyword(c, "base_url") or dotted(c.func).split(".")[-1] in ("AzureOpenAI", "AsyncAzureOpenAI")
        for module in facts.project.modules for c in module.of(ast.Call)
        if dotted(c.func).endswith(("OpenAI", "Anthropic"))
    )


_PLACES = ("", "Bedrock", "BedrockMantle", "Vertex", "Foundry")
_CLIENTS = tuple(f"{way}Anthropic{place}" for way in ("", "Async") for place in _PLACES)


def _waits_for_all(facts: Facts, call: ast.Call) -> bool:
    """Is it a call without a stream, and does nobody say how long to wait?"""
    if dotted(call.func).split(".")[-1] == "stream" or facts.project.pins_old("anthropic"):
        return False
    if any(k.arg in (None, "stream", "timeout") for k in call.keywords):
        return False
    if any(k.arg in (None, "timeout") for c in ast.walk(call.func) if isinstance(c, ast.Call) for k in c.keywords):
        return False  # client.with_options(timeout=900).messages.create(...)
    clients = [
        c for module in facts.project.modules for c in module.of(ast.Call) if dotted(c.func).split(".")[-1] in _CLIENTS
    ]
    return bool(clients) and not any(k.arg in (None, "timeout", "http_client") for c in clients for k in c.keywords)


def _in_a_stream(module: Module, call: ast.Call) -> Changes:
    """reply = client.messages.create(...), as `with client.messages.stream(...) as stream:` and a line inside it."""
    func, above = call.func, [*module.ancestors(call), None, None]
    waits = isinstance(above[0], ast.Await)
    step = above[1 if waits else 0]
    if not isinstance(func, ast.Attribute) or func.attr != "create" or not isinstance(step, (ast.Assign, ast.Return)):
        return ()
    if isinstance(step, ast.Assign) and (len(step.targets) > 1 or not isinstance(step.targets[0], ast.Name)):
        return ()
    if any(isinstance(n, ast.Name) and n.id == "stream" for n in ast.walk(module.tree)):
        return ()
    if step.end_lineno is None or step.end_col_offset is None or func.end_lineno is None or func.end_col_offset is None:
        return ()
    line, column = step.lineno, step.col_offset
    indent = module.lines[line - 1].encode()[:column].decode()
    after = module.lines[step.end_lineno - 1].encode()[step.end_col_offset:].decode().split("#")[0]
    if indent.strip() or after.strip() or source_of(module, step)[-1:] != ")" or call.end_lineno != step.end_lineno:
        return ()
    if call.end_col_offset != step.end_col_offset:
        return ()
    takes = "return " if isinstance(step, ast.Return) else f"{source_of(module, step.targets[0])} = "
    start, end = (line, column), (step.end_lineno, step.end_col_offset)
    ways = ("async ", "await ") if waits else ("", "")
    opened = f"{ways[0]}with {source_of(module, func.value)}.stream"
    return (
        Change(module, start, (func.end_lineno, func.end_col_offset), opened),
        Change(module, end, end, f" as stream:\n{indent}    {takes}{ways[1]}stream.get_final_message()"),
    )


@more("old-setting")
def thinking_settings(facts: Facts) -> Found:
    """Numbers and levels for thinking that don't go with each other, or not with this model."""
    for call, (module, api) in facts.model_calls.items():
        model = _the_model(module, call) if api == "anthropic" else None
        if model is None or not model.startswith(("claude-", "anthropic/claude-")):
            continue
        thinking, config = keyword(call, "thinking"), keyword(call, "output_config")
        asked = dict_items(thinking) if isinstance(thinking, ast.Dict) else {}
        effort = dict_items(config).get("effort") if isinstance(config, ast.Dict) else None
        kind, level = const_str(asked.get("type")), const_str(effort)
        if thinking is not None and kind == "adaptive" and refuses(model, "adaptive"):
            yield (
                module, thinking, f"`{model}` can't decide for itself how long to think",
                "`adaptive` came with later models. This one refuses the request with a 400 error.",
                'Use `thinking={"type": "enabled", "budget_tokens": 2000}` with a `max_tokens` above that number, or '
                "a newer model.",
            )
        if effort is not None and refuses(model, "effort"):
            yield (
                module, effort, f"`{model}` doesn't take an `effort`",
                "Other models do. This one refuses the request with a 400 error.",
                'Delete `effort`. To make this model think first, use `thinking={"type": "enabled", '
                '"budget_tokens": 2000}` with a `max_tokens` above that number.',
            )
        if thinking is not None and kind == "disabled" and level in ("xhigh", "max"):
            if refuses(model, "off with much effort"):
                yield (
                    module, thinking, f"Thinking can't be off with an effort of `{level}`",
                    f"`{model}` refuses the request with a 400 error.",
                    'Delete `thinking` from this call, or set the effort to "high" or less.',
                    tuple(c for k in call.keywords if k.arg == "thinking" for c in drop_argument(module, call, k)),
                )
        if kind == "enabled" and not refuses(model, "budget"):
            yield from _budget(module, call, asked.get("budget_tokens"), keyword(call, "max_tokens"))


def _budget(module: Module, call: ast.Call, budget: ast.expr | None, most: ast.expr | None) -> Found:
    thinks, all_of_it = _number(module, call, budget), _number(module, call, most)
    if budget is None or thinks is None:
        return
    if thinks < 1024:
        yield (
            module, budget, f"A thinking budget of {thinks} is too small",
            "Claude wants 1024 at least, and refuses the request with a 400 error.",
            "Set `budget_tokens` to 1024 or more, and `max_tokens` to a higher number than that.",
        )
    elif most is not None and all_of_it is not None and all_of_it <= thinks and "interleaved" not in ast.dump(call):
        enough = thinks + 4000
        yield (
            module, most, "`max_tokens` leaves no room for the answer",
            f"Thinking counts towards it. Claude may think for {thinks:,} tokens here, and `max_tokens` is "
            f"{all_of_it:,}, so the request is refused with a 400 error.",
            "Make `max_tokens` higher than `budget_tokens`" + (
                f", for example {enough}." if enough <= _WITHOUT_STREAM else ", or `budget_tokens` lower."
            ),
            swap(module, most, str(enough)) if isinstance(most, ast.Constant) and enough <= _WITHOUT_STREAM else (),
        )


def _number(module: Module, call: ast.Call, node: ast.expr | None) -> int | None:
    """The number itself, also when it's in a name that is set once."""
    if isinstance(node, ast.Name):
        scope = module.scope_of(call)
        values = assigned(scope, node.id)
        if isinstance(scope, FUNCTIONS):
            values = values + [d for a, d in _defaults(scope.args) if a.arg == node.id and d is not None]
            if not values and node.id in {a.arg for a in ast.walk(scope.args) if isinstance(a, ast.arg)}:
                return None
        values = values or assigned(module.tree, node.id)
        changes = any(isinstance(n, ast.AugAssign) and dotted(n.target) == node.id for n in walk_here(scope))
        node = values[0] if len(values) == 1 and not changes else None
    value = node.value if isinstance(node, ast.Constant) else None
    return value if type(value) is int else None
