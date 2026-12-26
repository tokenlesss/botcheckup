"""Checks for a whole reply that is used where only its text will do."""

from __future__ import annotations

import ast
import re

from ._changes import is_an_expression, swap
from ._facts import Facts, assigned, const_str, dotted, keyword, origin, unwrap
from ._mixups import _CHAT_TEXT, _CLAUDE_TEXT, _asks_what_it_is, _kind, _reads
from ._project import Module
from ._rules import Found, more

_TEXT_OF = {
    "chat reply": _CHAT_TEXT, "chat choices": _CHAT_TEXT, "chat choice": _CHAT_TEXT, "chat message": _CHAT_TEXT,
    "responses reply": "reply.output_text", "anthropic reply": _CLAUDE_TEXT, "anthropic parts": _CLAUDE_TEXT,
    "gemini reply": "reply.text", "ollama reply": "reply.message.content", "ollama message": "reply.message.content",
    "langchain reply": "reply.text", "transcript reply": "reply.text", "whisper reply": 'reply["text"]',
}
_ONLY_TEXT_HAS = {"strip", "split", "splitlines", "lower", "upper", "replace", "startswith", "endswith", "title"}


@more("wrong-reply")
def reply_used_as_text(facts: Facts) -> Found:
    """"Answer: " + reply, file.write(reply), reply.strip(), json.loads(reply)."""
    done: set[Module] = set()
    for module, node in _reads(facts, ast.BinOp, ast.Call, ast.Return):
        for value in _places_for_text(module, node) if module not in done else ():
            kind = _whole(facts, module, value)
            if kind is None or _asks_what_it_is(module, value):
                continue
            done.add(module)
            written = ast.unparse(value)
            better = _TEXT_OF[kind]
            if isinstance(value, ast.Name) and kind.endswith("reply"):
                better = re.sub("^reply|(?<=in )reply", value.id, better)
            title = f"`{written}` isn't text" if len(written) < 40 else "A reply isn't text"
            what = "The reply of a model is an object with more in it, such as what it cost."
            if kind in ("transcript reply", "whisper reply"):
                title = f"`{written}` holds more than text" if len(written) < 40 else "A transcript isn't text yet"
                what = "What comes back also says how long it was, or when each word was said."
            yield (
                module, node, title, f"{what} Python stops here with an error.",
                f"Take the text out: `{better}`.",
                swap(module, value, better) if isinstance(value, ast.Name) and is_an_expression(better) else (),
            )
            break


def _heard(module: Module, call: ast.Call) -> str | None:
    """What a program that listens gives back. It isn't a text yet."""
    way = dotted(call.func)
    if way.endswith(("audio.transcriptions.create", "audio.translations.create")) and "openai" in module.imports:
        form = keyword(call, "response_format")
        whole = form is None or const_str(form) in ("json", "verbose_json", "diarized_json")
        pieces = keyword(call, "stream") or any(k.arg is None for k in call.keywords)
        return "transcript reply" if whole and not pieces else None
    if way.endswith(".transcribe") and "whisper" in module.imports and isinstance(call.func, ast.Attribute):
        made = call.func.value
        if isinstance(made, ast.Name):
            values = assigned(module.scope_of(made), made.id) or assigned(module.tree, made.id)
            made = values[0] if len(values) == 1 else made
        if isinstance(made, ast.Call) and origin(module, made.func) == "whisper.load_model":
            return "whisper reply"
    return None


def _places_for_text(module: Module, node: ast.AST) -> list[ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [node.right] if const_str(node.left) is not None or isinstance(node.left, ast.JoinedStr) else []
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in _ONLY_TEXT_HAS:
            return [node.func.value]
        if node.func.attr in ("write", "write_text", "reply_text") and len(node.args) == 1 or (
            dotted(node.func) == "json.loads" and node.args
        ):
            return [node.args[0]] if not dotted(node.func).startswith(("st.", "streamlit.")) else []
    if isinstance(node, ast.Return) and node.value is not None and "flask" in module.imports:
        scope = module.scope_of(node)
        ways = [dotted(d.func) for d in getattr(scope, "decorator_list", []) if isinstance(d, ast.Call)]
        if any(way.endswith((".route", ".get", ".post")) for way in ways):
            return [node.value]
    return []


def _whole(facts: Facts, module: Module, node: ast.AST) -> str | None:
    kind = _kind(facts, module, node)
    if kind is not None:
        return kind if kind in _TEXT_OF else None
    if isinstance(node, ast.Name):
        values = assigned(module.scope_of(node), node.id)
        node = values[0] if len(values) == 1 else node
    node = unwrap(node)
    if isinstance(node, ast.Await):
        node = node.value
    if isinstance(node, ast.Call) and (heard := _heard(module, node)):
        return heard
    if isinstance(node, ast.Call) and facts.model_calls.get(node, (module, ""))[1] == "langchain":
        return "langchain reply" if dotted(node.func).endswith("invoke") else None
    return None
