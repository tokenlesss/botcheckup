"""Checks for replies that come in pieces, and for things that run side by side."""

from __future__ import annotations

import ast

from ._changes import wrap
from ._facts import Facts, assigned, const_str, dotted, keyword, names_in, walk_here
from ._gaps import _looks_at
from ._mixups import _kind, _reads
from ._project import Module
from ._rules import _STARTS_WITH_TEXT, Found, more

_TEXT_OF = {
    "chat stream": 'Take the text out: `chunk.choices[0].delta.content or ""`.',
    "responses stream": 'Take the text out: `event.delta`, when `event.type` is `"response.output_text.delta"`.',
    "anthropic stream": "Go through `stream.text_stream` instead. That gives you only the text.",
    "gemini stream": 'Take the text out: `chunk.text or ""`.',
}


@more("wrong-reply")
def whole_pieces(facts: Facts) -> Found:
    """for text in stream: print(text, end=""), where each piece is more than its text."""
    for module, loop in _reads(facts, ast.For, ast.AsyncFor):
        assert isinstance(loop, (ast.For, ast.AsyncFor))
        kind = _kind(facts, module, loop.iter)
        if kind not in _TEXT_OF or not isinstance(loop.target, ast.Name):
            continue
        name = loop.target.id
        used = [n for n in walk_here(loop) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)]
        shown = [n for n in used if _is_shown(module, n)]
        if shown and len(shown) == len(used):
            yield (
                module, shown[0], f"`{name}` isn't text here",
                "Each piece of a reply is an object with more in it than the text. You'd see things like "
                f"`{'ChatCompletionChunk' if kind == 'chat stream' else 'Event'}(type=...)`, or get a TypeError.",
                _TEXT_OF[kind],
            )


def _is_shown(module: Module, name: ast.Name) -> bool:
    """print(name, end=""), or answer += name."""
    parent = module.parents.get(name)
    if isinstance(parent, ast.Call):
        return dotted(parent.func) == "print" and const_str(keyword(parent, "end")) == "" or (
            dotted(parent.func) in ("sys.stdout.write", "st.write")
        )
    return isinstance(parent, ast.AugAssign) and parent.value is name


@more("first-block-text")
def every_delta(facts: Facts) -> Found:
    """if event.type == "content_block_delta": print(event.delta.text)"""
    for module, node in _reads(facts, ast.Attribute):
        assert isinstance(node, ast.Attribute)
        delta = node.value
        if node.attr != "text" or not isinstance(delta, ast.Attribute) or delta.attr != "delta":
            continue
        if _kind(facts, module, delta.value) != "anthropic event" or not _looks_at(module, delta.value, "type"):
            continue
        if _looks_at(module, delta, "type") or _only_sends_text(facts, module):
            continue
        yield (
            module, node, "Not every piece of the reply is text",
            "Current Claude models think first, and ask for tools. Those pieces have no `text`, so Python stops here "
            "with an AttributeError.",
            'Check it first: `if event.type == "content_block_delta" and event.delta.type == "text_delta":`.',
        )
        return


def _only_sends_text(facts: Facts, module: Module) -> bool:
    """Older Claude models don't think unless you ask."""
    calls = [call for call, (m, api) in facts.model_calls.items() if m is module and api == "anthropic"]
    return all(
        (model := const_str(keyword(call, "model"))) and _STARTS_WITH_TEXT.search(model)
        and not (keyword(call, "tools") or keyword(call, "thinking")) for call in calls
    )


@more("text-arguments")
def arguments_in_pieces(facts: Facts) -> Found:
    """json.loads(delta.tool_calls[0].function.arguments), for every piece of a stream."""
    for module, node in _reads(facts, ast.Call):
        assert isinstance(node, ast.Call)
        if dotted(node.func) != "json.loads" or not node.args or any(
            isinstance(a, ast.Try) for a in module.ancestors(node)
        ):
            continue
        read = node.args[0]
        part = isinstance(read, ast.Attribute) and read.attr == "partial_json" and "delta" in names_in(read)
        if part or _kind(facts, module, read) == "piece of arguments":
            given = ast.unparse(read)
            yield (
                module, node, "The model's arguments come in pieces",
                f"Each `{given if len(given) < 40 else 'arguments'}` is a small part, such as `{{\"ci`. Python stops "
                "at the first one with a JSONDecodeError.",
                "Add the pieces together in one text, and read that with `json.loads` after the loop. Or leave out "
                "`stream=True` in calls with tools." if not part else
                "Use `with client.messages.stream(...) as stream:`, and take the finished tool requests from "
                "`stream.get_final_message()`.",
            )


@more("missing-await")
def gather_without_await(facts: Facts) -> Found:
    """answers = asyncio.gather(ask(1), ask(2)), and then a loop over the answers."""
    for module in dict.fromkeys(module for module, _ in facts.model_calls.values()):
        for call in module.of(ast.Call):
            scope = module.scope_of(call)
            if dotted(call.func) != "asyncio.gather" or not isinstance(scope, ast.AsyncFunctionDef):
                continue
            parent = module.parents.get(call)
            used = parent
            if isinstance(parent, ast.Assign) and isinstance(parent.targets[0], ast.Name):
                name = parent.targets[0].id
                if len(assigned(scope, name)) != 1:
                    continue
                users = [module.parents.get(n) for n in walk_here(scope)
                         if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)]
                if not users or not all(isinstance(u, (ast.For, ast.comprehension, ast.Subscript)) for u in users):
                    continue
            elif not isinstance(used, (ast.For, ast.comprehension, ast.Expr)):
                continue
            yield (
                module, call, "`asyncio.gather` is never awaited",
                "It starts everything, but without `await` nobody waits for the answers.",
                "Write `await asyncio.gather(...)`.",
                wrap(module, call, "await "),
            )
