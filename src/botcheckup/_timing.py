"""Checks for things that are read at the wrong moment: too early, too late, or for the second time."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator

from ._facts import Facts, assigned, dotted, keyword, walk_here
from ._mixups import _kind
from ._project import Module
from ._rules import Found, more, rule

_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_TAKES_ALL = {"list", "tuple", "set", "sorted", "sum", "enumerate"}


@rule("used-up-stream", "breaks", "A stream is read a second time, when nothing is left in it.")
def used_up_stream(facts: Facts) -> Found:
    for module in dict.fromkeys(module for module, _ in facts.model_calls.values()):
        read: dict[tuple[ast.AST, str], list[tuple[ast.AST, ast.expr]]] = {}  # by the step that made the stream
        for reader, stream in sorted(_readers(module), key=lambda pair: (pair[1].lineno, pair[1].col_offset)):
            base = stream.value if isinstance(stream, ast.Attribute) and stream.attr == "text_stream" else stream
            if isinstance(base, ast.Name) and (made := _made_in(facts, module, base)):
                read.setdefault((made, base.id), []).append((reader, stream))
        for (_, name), places in read.items():
            if len(places) > 1 and _both_happen(module, places[0][0], places[1][0]):
                claude = "anthropic" in module.imports
                yield (
                    module, places[1][1], f"Nothing is left in `{name}` here",
                    f"A stream can be read once. Line {places[0][1].lineno} took everything out of it, so this gets "
                    "nothing, and no error says so.",
                    "Keep the pieces while you read them: `pieces.append(text)` in the first loop, and "
                    '`"".join(pieces)` after it.'
                    + (" With `client.messages.stream`, `stream.get_final_message()` has it too." if claude else ""),
                )


def _readers(module: Module) -> Iterator[tuple[ast.AST, ast.expr]]:
    for loop in module.of(ast.For, ast.AsyncFor):
        yield loop, loop.iter
    for made in module.of(*_COMPREHENSIONS):
        yield made, made.generators[0].iter
    for call in module.of(ast.Call):
        joins = isinstance(call.func, ast.Attribute) and call.func.attr == "join"
        if len(call.args) == 1 and (joins or dotted(call.func) in _TAKES_ALL):
            yield call, call.args[0]


def _made_in(facts: Facts, module: Module, name: ast.Name) -> ast.AST | None:
    """The step that made this stream, if it is one: a `with` around it, or the only `stream = ...`."""
    scope = module.scope_of(name)
    blocks = [
        (block, item.context_expr) for block in walk_here(scope) if isinstance(block, (ast.With, ast.AsyncWith))
        for item in block.items if isinstance(item.optional_vars, ast.Name) and item.optional_vars.id == name.id
    ]
    for block in module.ancestors(name):
        for other, made in blocks:
            if other is block:  # with client.messages.stream(...) as stream:
                is_one = made in facts.model_calls and dotted(getattr(made, "func", made)).endswith(".stream")
                return block if is_one else None
    values = assigned(scope, name.id)
    if blocks or len(values) != 1 or not (_kind(facts, module, name) or "").endswith(" stream"):
        return None
    return values[0]


def _both_happen(module: Module, first: ast.AST, second: ast.AST) -> bool:
    """Does the second always come after the first, and has the first gone through everything by then?"""
    if any(isinstance(n, (ast.Break, ast.Return)) for n in walk_here(first)):
        return False
    around = [first, *module.ancestors(first)]
    others = {id(n) for n in [second, *module.ancestors(second)]}
    for step, block in zip(around, around[1:]):
        if id(block) in others:
            return id(step) not in others and not isinstance(block, (ast.If, ast.IfExp, ast.Try, ast.Match))
        if not isinstance(block, (ast.With, ast.AsyncWith, ast.Expr, ast.Assign, ast.Call, ast.keyword, ast.Starred)):
            return False
    return False


@more("reply-not-saved")
def cut_in_two(facts: Facts) -> Found:
    """messages = messages[-6:], in a conversation with tools"""
    for module in dict.fromkeys(module for module, _ in facts.model_calls.values()):
        for node in module.of(ast.Assign, ast.Delete):
            piece = node.value if isinstance(node, ast.Assign) else node.targets[0]
            if not isinstance(piece, ast.Subscript) or not isinstance(piece.slice, ast.Slice):
                continue
            name, cut = dotted(piece.value), piece.slice
            if isinstance(node, ast.Assign):
                if name not in {dotted(t.value if isinstance(t, ast.Subscript) else t) for t in node.targets}:
                    continue
                if cut.upper is not None or not isinstance(cut.lower, ast.UnaryOp):
                    continue
            elif cut.lower is not None or not isinstance(cut.upper, ast.Constant):
                continue
            calls = [
                c for c, (m, api) in facts.model_calls.items() if m is module and keyword(c, "tools") is not None
                and api in ("chat", "anthropic", "ollama") and (sent := keyword(c, "messages")) is not None
                and dotted(sent) == name
            ]
            saved = any(
                n in facts.result_dicts for c in module.of(ast.Call)
                if dotted(c.func) in (f"{name}.append", f"{name}.extend") for n in ast.walk(c)
            )
            if not name or not calls or not saved or _looks_where_it_cuts(module, name):
                continue
            yield (
                module, node, "This can cut a tool's answer from its request",
                "It counts messages, and doesn't look at what they are. When the first one that's left is a tool's "
                "answer, the model's request before it is gone, and the AI service refuses the conversation with a 400 "
                "error.",
                "Cut right before a question from the user, so that a request and its answers stay together.",
            )
            break


def _looks_where_it_cuts(module: Module, name: str) -> bool:
    """messages[0]["role"], or any other place where one message is looked at to decide something"""
    for node in module.of(ast.Subscript):
        if dotted(node.value) == name and not isinstance(node.slice, ast.Slice):
            return True
    return any(
        isinstance(n, ast.Compare) and re.search(r"['\"](tool|tool_result|user|role)['\"]", ast.unparse(n))
        for n in module.of(ast.Compare)
    )


@more("wrong-argument")
def not_kept(facts: Facts) -> Found:
    """previous_response_id=first.id, where first was made with store=False"""
    for call, (module, api) in facts.model_calls.items():
        before = keyword(call, "previous_response_id") if api == "responses" else None
        scope = module.scope_of(call)
        if isinstance(before, ast.Name):
            found = [v for v in assigned(scope, before.id) if not isinstance(v, ast.Constant)]
            before = found[0] if len(found) == 1 else None
        if not isinstance(before, ast.Attribute) or before.attr != "id" or not isinstance(before.value, ast.Name):
            continue
        made = assigned(scope, before.value.id) or assigned(module.tree, before.value.id)
        stores = [keyword(m, "store") for m in made if isinstance(m, ast.Call) and m in facts.model_calls]
        off = [s for s in stores if isinstance(s, ast.Constant) and s.value is False]
        if made and len(off) == len(made):
            yield (
                module, off[0], "OpenAI doesn't keep this reply, and the next request needs it",
                "`previous_response_id` asks OpenAI to go on from an earlier reply. With `store=False` it isn't there, "
                "so the next request is refused with a 400 error.",
                "Leave out `store=False`. Or keep the conversation in a list, and send all of it as `input`.",
            )


@more("too-early")
def batch_too_early(facts: Facts) -> Found:
    """client.messages.batches.results(batch.id), right after the batch was made"""
    for module in facts.project.modules:
        made = {
            target.id for node in module.of(ast.Assign) for target in node.targets if isinstance(target, ast.Name)
            and isinstance(node.value, ast.Call) and dotted(node.value.func).endswith("batches.create")
        }
        if not made or not module.imports & {"openai", "anthropic"}:
            continue
        if {"retrieve", "processing_status", "status"} & {n.attr for n in module.of(ast.Attribute)}:
            continue
        for call in module.of(ast.Call):
            given = call.args[0] if call.args else keyword(call, "message_batch_id", "file_id")
            if not isinstance(given, ast.Attribute) or not isinstance(given.value, ast.Name):
                continue
            way = dotted(call.func)
            if given.value.id in made and (way.endswith("batches.results") and given.attr == "id" or (
                way.endswith("files.content") and given.attr == "output_file_id"
            )):
                name, claude = given.value.id, way.endswith("results")
                ask = f"{way.rsplit('.', 1)[0] if claude else 'client.batches'}.retrieve({name}.id)"
                yield (
                    module, call, "The batch isn't done yet",
                    "A batch can take up to a day. Right after it was made there are no answers, so this line stops "
                    "with an error.",
                    f"First ask how it's going, once a minute: `{name} = {ask}`. It's done when "
                    + (f'`{name}.processing_status == "ended"`.' if claude else f'`{name}.status == "completed"`.'),
                )
                break
