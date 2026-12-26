"""Checks for messages with more than text in them, such as a picture."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator

from ._changes import wrap
from ._facts import Facts, assigned, const_str, dict_items, dotted, origin, walk_here
from ._messages import _conversations, _home, _messages, _one_value
from ._project import Module
from ._rules import Found, _served_elsewhere, more

_CLAUDE_PICTURE = (
    '`{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ...}}`, or '
    '`"source": {"type": "url", "url": ...}`'
)
_CHAT_PICTURE = '`{"type": "image_url", "image_url": {"url": ...}}`'
_RESPONSES_PICTURE = '`{"type": "input_image", "image_url": ...}`'
_CHAT_FILE = '`{"type": "file", "file": {"filename": ..., "file_data": ...}}`'
_CLAUDE_FILE = (
    '`{"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": ...}}`'
)
# What each service calls these, when they're written the way another one wants.
_OTHER = {
    "chat": {
        "image": _CHAT_PICTURE, "input_image": _CHAT_PICTURE, "input_text": '`{"type": "text", "text": ...}`',
        "document": _CHAT_FILE, "input_file": _CHAT_FILE,
    },
    "responses": {
        "image": _RESPONSES_PICTURE, "image_url": _RESPONSES_PICTURE, "text": '`{"type": "input_text", "text": ...}`',
        "document": '`{"type": "input_file", ...}`', "file": '`{"type": "input_file", ...}`',
    },
    "anthropic": {
        "image_url": _CLAUDE_PICTURE, "input_image": _CLAUDE_PICTURE, "input_text": '`{"type": "text", "text": ...}`',
        "file": _CLAUDE_FILE, "input_file": _CLAUDE_FILE,
    },
}
_WANTS = {"chat": "OpenAI's Chat Completions", "responses": "OpenAI's Responses", "anthropic": "Claude"}


@more("wrong-message")
def parts_of_a_message(facts: Facts) -> Found:
    told = set()
    for module, _, api, sent in _conversations(facts):
        if api not in (*_OTHER, "ollama") or _served_elsewhere(module):
            continue
        first, others = _messages(module, sent)
        for message in [*first, *others]:
            items = dict_items(message) if isinstance(message, ast.Dict) else {}
            if const_str(items.get("role")) not in ("user", "system"):
                continue
            for node, title, why, fix in _wrong_parts(facts, module, api, items.get("content")):
                if (module, title) not in told:
                    told.add((module, title))
                    yield module, node, title, why, fix


def _wrong_parts(
    facts: Facts, module: Module, api: str, content: ast.expr | None
) -> Iterator[tuple[ast.AST, str, str, str]]:
    value = _one_value(module, content) if content is not None else None
    if not isinstance(value, ast.List):
        return
    if any(isinstance(part, ast.JoinedStr) or const_str(part) is not None for part in value.elts):
        word = "input_text" if api == "responses" else "text"
        yield (
            value, "`content` takes one text, or a list of parts",
            "A list of texts is neither, so the request is refused."
            if api != "ollama" else "The `ollama` package stops here with an error.",
            "Put the texts in one: `\"content\": first + second`." + (
                f' Or make each one a part: `{{"type": "{word}", "text": first}}`.' if api != "ollama" else ""
            ),
        )
        return
    parts = [part for part in value.elts if isinstance(part, ast.Dict)]
    kinds = [const_str(dict_items(part).get("type")) for part in parts]
    if api == "ollama":
        if any(kind in ("text", "image", "image_url") for kind in kinds):
            yield (
                value, "Ollama wants only text in `content`", "The `ollama` package stops here with an error.",
                'Pictures have a place of their own: `{"role": "user", "content": question, "images": ["cat.jpg"]}`.',
            )
        return
    for part, kind in zip(parts, kinds):
        picture = dict_items(part).get("image_url")
        if right := _OTHER[api].get(kind or ""):
            yield (
                part, f"{_WANTS[api]} doesn't know `{kind}`",
                "That's how another service writes this part of a message. The request is refused with a 400 error.",
                f"Write it like this: {right}.",
            )
        elif address := _on_this_computer(api, kind, part):
            sort = "image/" + address[1].lower().rsplit(".", 1)[1].replace("jpg", "jpeg")
            yield (
                address[0], f"The AI service can't open `{address[1]}`",
                "That's a file on your computer, and it can only open an address that starts with `https://`. The "
                "request is refused with a 400 error.",
                f"Send the picture itself: `data = base64.b64encode(open('{address[1]}', 'rb').read()).decode()`. " + (
                    f'Then write `"source": {{"type": "base64", "media_type": "{sort}", "data": data}}`.'
                    if api == "anthropic" else f'Then write `f"data:{sort};base64,{{data}}"` as the address.'),
            )
        elif bare := _without_its_kind(facts, module, api, kind, part):
            shown = ast.unparse(bare)
            yield (
                bare, "This isn't an address yet, only the picture itself",
                "The AI service wants to know what kind of picture it is, and refuses the request without that.",
                'Write `f"data:image/jpeg;base64,{' + (shown if len(shown) < 40 and '"' not in shown else "picture")
                + '}"`. For a `.png` file, write `image/png`.',
            )
        elif api == "chat" and kind == "image_url" and isinstance(picture, (ast.Constant, ast.JoinedStr)):
            yield (
                part, "The address of a picture goes one level deeper",
                "The request is refused with a 400 error.", f"Write it like this: {_CHAT_PICTURE}.",
            )
        elif api == "responses" and kind == "input_image" and isinstance(picture, ast.Dict):
            yield (
                part, "The address of a picture isn't a dict here",
                "The request is refused with a 400 error.", f"Write it like this: {_RESPONSES_PICTURE}.",
            )


def _on_this_computer(api: str, kind: str | None, part: ast.Dict) -> tuple[ast.AST, str] | None:
    """The name of a file, where the address of a picture belongs."""
    items = dict_items(part)
    if api == "anthropic":
        source = items.get("source") if kind == "image" else None
        address = dict_items(source).get("url") if isinstance(source, ast.Dict) else None
    else:
        address = items.get("image_url")
        address = dict_items(address).get("url") if isinstance(address, ast.Dict) else address
    text = const_str(address)
    if address is None or not text or ":" in text or not re.search(r"\.(png|jpe?g|gif|webp)$", text, re.I):
        return None
    return address, text


def _without_its_kind(facts: Facts, module: Module, api: str, kind: str | None, part: ast.Dict) -> ast.expr | None:
    """The letters of a picture in the place of its address, without data:image/png;base64, in front."""
    if kind != {"chat": "image_url", "responses": "input_image"}.get(api):
        return None
    address = dict_items(part).get("image_url")
    address = dict_items(address).get("url") if isinstance(address, ast.Dict) else address
    return address if address is not None and _is_base64_text(facts, module, address) else None


def _is_base64_text(facts: Facts, module: Module, node: ast.expr, depth: int = 3) -> bool:
    """base64.b64encode(data).decode(), a name for that, or a function that gives it back"""
    value = _one_value(module, node)
    if not isinstance(value, ast.Call) or not depth:
        return False
    if isinstance(value.func, ast.Attribute) and value.func.attr == "decode":
        return _is_base64_bytes(facts, module, value.func.value)
    if target := facts.resolve(module, value.func):
        ends = [n.value for n in walk_here(target[1]) if isinstance(n, ast.Return) and n.value is not None]
        return len(ends) == 1 and _is_base64_text(facts, target[0], ends[0], depth - 1)
    return False


@more("wrong-message")
def picture_as_bytes(facts: Facts) -> Found:
    """f"data:image/png;base64,{base64.b64encode(data)}", where .decode() is missing."""
    for module in facts.project.modules:
        for text in module.of(ast.JoinedStr, ast.BinOp, ast.Dict) if "base64" in module.imports else ():
            if isinstance(text, ast.JoinedStr):
                pairs = zip(text.values, text.values[1:])
                raw = [
                    part.value for before, part in pairs if isinstance(part, ast.FormattedValue)
                    and (const_str(before) or "").endswith("base64,") and part.conversion == -1
                ]
                why = "The text gets `b'...'` around the picture, so the AI service can't read it."
            elif isinstance(text, ast.BinOp):
                raw = [text.right] if isinstance(text.op, ast.Add) and (
                    const_str(text.left) or ""
                ).endswith("base64,") else []
                why = "Python can't add bytes to text, and stops here with a TypeError."
            else:
                items = dict_items(text)
                raw = [items["data"]] if const_str(items.get("type")) == "base64" and "data" in items else []
                why = "Bytes can't go in a request, so Python stops with a TypeError."
            for value in raw:
                if _is_base64_bytes(facts, module, value):
                    yield (
                        module, value, "The picture is still bytes, not text",
                        f"`base64.b64encode` gives back bytes. {why}",
                        "Turn it into text: `base64.b64encode(data).decode()`.",
                        wrap(module, value, "", ".decode()"),
                    )


def _is_base64_bytes(facts: Facts, module: Module, node: ast.expr, depth: int = 3) -> bool:
    if isinstance(node, ast.Name) and depth:
        values = assigned(_home(module, node, node.id), node.id)
        return bool(values) and all(_is_base64_bytes(facts, module, value, depth - 1) for value in values)
    if not isinstance(node, ast.Call):
        return False
    if origin(module, node.func) == "base64.b64encode":
        return True
    target = facts.resolve(module, node.func) if depth and dotted(node.func) else None
    if target is None or target[1].decorator_list:
        return False
    given = [n.value for n in ast.walk(target[1]) if isinstance(n, ast.Return) and n.value is not None]
    return bool(given) and all(_is_base64_bytes(facts, target[0], value, depth - 1) for value in given)
