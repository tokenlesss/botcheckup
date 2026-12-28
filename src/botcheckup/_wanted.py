"""Checks for values that are nearly what's wanted: the whole file where its id belongs, a kind of picture that Claude
doesn't know, a list of numbers used as one number."""

from __future__ import annotations

import ast
import re

from ._changes import swap, wrap
from ._facts import FUNCTIONS, Facts, const_str, dict_items, dotted, keyword, opened_by, origin, walk_here
from ._messages import _is_text, _one_value
from ._project import Module
from ._rules import Found, _served_elsewhere, more

# ---------------------------------------------------------------- pictures

_KNOWN = {"image/jpeg", "image/png", "image/gif", "image/webp"}
_ENDS = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "gif": "image/gif", "webp": "image/webp"}
_TAKES = "It takes `image/jpeg`, `image/png`, `image/gif` and `image/webp`, and refuses the rest with a 400 error."


@more("wrong-message")
def kind_of_picture(facts: Facts) -> Found:
    """"media_type": "image/jpg", or "image/png" for holiday.jpg"""
    for module in facts.project.modules:
        if "anthropic" not in module.imports or _served_elsewhere(module):
            continue
        for part in module.of(ast.Dict):
            items = dict_items(part)
            if const_str(items.get("type")) != "base64" or "media_type" not in items or not _is_a_picture(module, part):
                continue
            node = items["media_type"]
            value = _one_value(module, node)
            kind = const_str(value)
            if value is None:
                continue
            if kind is not None and kind.startswith("image/") and kind not in _KNOWN:
                small = kind.lower()
                right = "image/jpeg" if small in ("image/jpg", "image/pjpeg") else small if small in _KNOWN else ""
                yield (
                    module, value, f"Claude doesn't know `{kind}`", _TAKES,
                    f'Write `"{right}"`, also for a file that ends in `.jpg`.' if right == "image/jpeg" else
                    f'Write `"{right}"`.' if right else
                    "Turn the picture into a `.png` file first. With Pillow: `Image.open(...).save(\"picture.png\")`.",
                    swap(module, value, f'"{right}"') if right else (),
                )
            elif isinstance(value, ast.JoinedStr) and (end := _from_the_name(module, value)):
                yield (
                    module, value, "This goes wrong for a file that ends in `.jpg`",
                    f"Then it says `image/jpg`, and Claude only knows that kind as `image/jpeg`. {_TAKES}",
                    "Let Python find the kind: `mimetypes.guess_type(path)[0]`, after `import mimetypes`. "
                    f"Or write `{{{end}.replace('jpg', 'jpeg')}}`.",
                )
            elif kind in _KNOWN and (file := _picture_file(module, items.get("data"))):
                right = _ENDS[file.lower().rsplit(".", 1)[1]]
                if right != kind:
                    yield (
                        module, value, f"`{file}` isn't `{kind}`",
                        "Claude looks at the picture itself. When it's of another kind than you say, the request is "
                        "refused with a 400 error.",
                        f'Write `"{right}"`.', swap(module, value, f'"{right}"'),
                    )


def _is_a_picture(module: Module, source: ast.Dict) -> bool:
    outer = module.parents.get(source)
    return isinstance(outer, ast.Dict) and const_str(dict_items(outer).get("type")) == "image"


def _from_the_name(module: Module, text: ast.JoinedStr) -> str:
    """f"image/{path.split('.')[-1]}", where nothing makes jpeg of jpg"""
    if len(text.values) != 2 or const_str(text.values[0]) != "image/":
        return ""
    place = text.values[1]
    inner = place.value if isinstance(place, ast.FormattedValue) else None
    value = _one_value(module, inner) if inner is not None else None
    shown = ast.unparse(value) if value is not None else ""
    if inner is None or not re.search(r"\.r?split\(['\"]\.['\"]|splitext\(|\.suffix\b", shown):
        return ""
    scope = module.scope_of(text)
    if any("jpeg" in (const_str(n) or "") for n in ast.walk(scope)):
        return ""
    return ast.unparse(inner)


def _picture_file(module: Module, data: ast.expr | None, depth: int = 4) -> str | None:
    """The name of the picture that base64.b64encode(open("holiday.jpg", "rb").read()).decode() holds."""
    value = _one_value(module, data) if data is not None else None
    if not isinstance(value, ast.Call) or not depth:
        return None
    if origin(module, value.func) in ("base64.b64encode", "base64.standard_b64encode") and value.args:
        return _picture_file(module, value.args[0], depth - 1)
    if not isinstance(value.func, ast.Attribute):
        return None
    if value.func.attr == "decode":
        return _picture_file(module, value.func.value, depth - 1)
    if value.func.attr in ("read", "read_bytes"):
        made: ast.expr | None = opened_by(module, value.func.value)
        made = _one_value(module, made) if isinstance(made, ast.Name) else made
        if isinstance(made, ast.Call) and dotted(made.func) in ("open", "Path", "pathlib.Path") and made.args:
            name = const_str(_one_value(module, made.args[0]))
            if name and name.lower().rsplit(".", 1)[-1] in _ENDS and "." in name:
                return name
    return None


# ---------------------------------------------------------------- ids

_IDS = {
    "file_id", "input_file_id", "previous_response_id", "vector_store_id", "batch_id", "container_id", "training_file",
}
_MAKES_ONE = re.compile(r"\.(files|responses|vector_stores|batches|containers|uploads)\.(create|upload)(_and_poll)?$")


@more("wrong-argument")
def whole_thing_for_its_id(facts: Facts) -> Found:
    """{"type": "input_file", "file_id": file}, with file = client.files.create(...)"""
    for module in facts.project.modules:
        if not {"openai", "anthropic"} & module.imports:
            continue
        given = [(k.arg, k.value) for c in module.of(ast.Call) for k in c.keywords]
        given += [(key, value) for d in module.of(ast.Dict) for key, value in dict_items(d).items()]
        lists = [(e, "vector_store_ids") for name, v in given if name == "vector_store_ids" and isinstance(v, ast.List)
                 for e in v.elts]
        for name, value in [*given, *((word, e) for e, word in lists)]:
            if name not in _IDS | {"vector_store_ids"} or not isinstance(value, ast.Name):
                continue
            made = _one_value(module, value)
            if not isinstance(made, ast.Call) or not _MAKES_ONE.search(ast.unparse(made.func)):
                continue
            if any(k.arg == "stream" for k in made.keywords):
                continue
            what = {"files": "file", "responses": "reply", "batches": "batch"}.get(
                dotted(made.func).split(".")[-2] if dotted(made.func).count(".") else "", "object"
            )
            yield (
                module, value, f"`{value.id}` isn't an id",
                f"It's everything the AI service knows about this {what}, and `{name}` wants only its id. The request "
                "is refused with an error.",
                f"Write `{value.id}.id`.", wrap(module, value, "", ".id"),
            )


# ---------------------------------------------------------------- replies

_PARTS_OF_A_CHECK = {"flagged", "categories", "category_scores"}


@more("wrong-reply")
def check_of_a_text(facts: Facts) -> Found:
    """client.moderations.create(...).flagged"""
    for module in facts.project.modules if any("openai" in m.imports for m in facts.project.modules) else ():
        for use in module.of(ast.Attribute):
            if use.attr not in _PARTS_OF_A_CHECK:
                continue
            made = _one_value(module, use.value)
            if isinstance(made, ast.Call) and ast.unparse(made.func).endswith(".moderations.create"):
                start = ast.unparse(use.value)
                yield (
                    module, use, f"There's no `{use.attr}` here yet",
                    "You can check more than one text at once, so the results are in a list. Python stops here with an "
                    "AttributeError.",
                    f"Write `{start if len(start) < 40 else 'reply'}.results[0].{use.attr}`.",
                    wrap(module, use.value, "", ".results[0]"),
                )


@more("wrong-search")
def meaning_is_a_list(facts: Facts) -> Found:
    """a * b, for two embeddings"""
    for module in facts.project.modules if any("openai" in m.imports for m in facts.project.modules) else ():
        for sum_ in module.of(ast.BinOp):
            if not isinstance(sum_.op, (ast.Mult, ast.Sub, ast.MatMult, ast.Div)):
                continue
            sides = [_one_value(module, side) for side in (sum_.left, sum_.right)]
            if not all(
                isinstance(side, ast.Attribute) and side.attr == "embedding"
                and isinstance(side.value, ast.Subscript) and dotted(side.value.value).endswith("data")
                or isinstance(side, ast.Attribute) and side.attr == "embedding" and ".data[" in ast.unparse(side)
                for side in sides
            ):
                continue
            left, right = ast.unparse(sum_.left), ast.unparse(sum_.right)
            short = len(left) + len(right) < 60
            yield (
                module, sum_, "Python can't calculate with a list of numbers like this",
                "An embedding is a normal list with hundreds of numbers. This line stops with a TypeError.",
                "Compare two of them like this: `" + (
                    f"np.dot({left}, {right})" if short else "np.dot(a, b)"
                ) + "`, after `import numpy as np`. The nearer to 1, the more alike they are.",
            )


_TEXT_ONLY = {
    "strip", "split", "splitlines", "lower", "upper", "startswith", "endswith", "replace", "find", "partition",
}


@more("wrong-reply")
def whole_chat_from_a_pipeline(facts: Facts) -> Found:
    """pipe(messages)[0]["generated_text"] + "!", where it's the list of messages"""
    for module in facts.project.modules:
        if "transformers" not in module.imports:
            continue
        for use in module.of(ast.Subscript):
            if const_str(use.slice) != "generated_text" or not isinstance(use.value, ast.Subscript):
                continue
            call = _one_value(module, use.value.value)
            if not isinstance(call, ast.Call) or not call.args or keyword(call, "return_full_text") is not None:
                continue
            pipe = _one_value(module, call.func)
            if not isinstance(pipe, ast.Call) or origin(module, pipe.func) != "transformers.pipeline" or not pipe.args:
                continue
            if const_str(pipe.args[0]) != "text-generation" or keyword(pipe, "return_full_text") is not None:
                continue
            sent = _one_value(module, call.args[0])
            if not isinstance(sent, ast.List) or not sent.elts or not isinstance(sent.elts[0], ast.Dict):
                continue
            if _used_as_text(module, use):
                yield (
                    module, use, "This is the whole conversation, and not the answer",
                    "When you give a list of messages, you get that list back, with the answer as the last one in it. "
                    "So this isn't text.",
                    f'Write `{ast.unparse(use)}[-1]["content"]`.', wrap(module, use, "", '[-1]["content"]'),
                )


def _used_as_text(module: Module, node: ast.expr) -> bool:
    uses: list[ast.AST] = [node]
    parent = module.parents.get(node)
    if isinstance(parent, ast.Assign) and isinstance(parent.targets[0], ast.Name):
        name = parent.targets[0].id
        uses = [n for n in walk_here(module.scope_of(node)) if isinstance(n, ast.Name) and n.id == name
                and isinstance(n.ctx, ast.Load)]
        stored = [n for n in module.of(ast.Name) if n.id == name and not isinstance(n.ctx, ast.Load)]
        if len(stored) != 1:
            return False
    for use in uses:
        parent = module.parents.get(use)
        if isinstance(parent, ast.FormattedValue):
            return True
        if isinstance(parent, ast.Attribute) and parent.attr in _TEXT_ONLY:
            return True
        if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Add) and (
            _is_text(module, parent.left) or _is_text(module, parent.right)
        ):
            return True
        if isinstance(parent, ast.Call) and dotted(parent.func) == "json.loads" and use in parent.args:
            return True
    return False


# ---------------------------------------------------------------- web apps

_ANSWERS = {"get", "post", "put", "api_route"}


@more("wrong-reply")
def stream_for_the_browser(facts: Facts) -> Found:
    """return client.chat.completions.create(..., stream=True), in a FastAPI app"""
    for module in facts.project.modules:
        if "fastapi" not in module.imports:
            continue
        for function in module.of(*FUNCTIONS):
            if not any(
                isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr in _ANSWERS
                for d in function.decorator_list
            ):
                continue
            for end in walk_here(function):
                if not isinstance(end, ast.Return) or end.value is None:
                    continue
                given, wrapped = end.value, False
                if isinstance(given, ast.Call) and dotted(given.func).endswith("StreamingResponse") and given.args:
                    given, wrapped = given.args[0], True
                made = _one_value(module, given)
                made = made.value if isinstance(made, ast.Await) else made
                if not isinstance(made, ast.Call) or made not in facts.model_calls:
                    continue
                api, stream = facts.model_calls[made][1], keyword(made, "stream")
                if api not in _PIECE or not isinstance(stream, ast.Constant) or stream.value is not True:
                    continue
                yield (
                    module, given, "The browser can't read this stream",
                    "The pieces are objects of the AI package, and not text. " + (
                        "The first one stops the answer with an AttributeError." if wrapped else
                        "FastAPI can't make JSON of them, so everyone gets a 500 error."
                    ),
                    f"Hand out the text: write `def pieces():` with `for {_PIECE[api]}` in it, and "
                    "`return StreamingResponse(pieces(), media_type=\"text/plain\")`.",
                )


_PIECE = {
    "chat": "part in stream: yield part.choices[0].delta.content or \"\"",
    "responses": "event in stream: if event.type == \"response.output_text.delta\": yield event.delta",
    "anthropic": "event in stream: if event.type == \"content_block_delta\" and event.delta.type == \"text_delta\": "
                 "yield event.delta.text",
}


@more("result-not-text")
def reply_for_json(facts: Facts) -> Found:
    """json.dump(reply, file)"""
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "json" in module.imports else ():
            if origin(module, call.func) not in ("json.dumps", "json.dump") or not call.args:
                continue
            if keyword(call, "default", "cls") is not None or any(k.arg is None for k in call.keywords):
                continue
            given = call.args[0]
            made = _one_value(module, given)
            made = made.value if isinstance(made, ast.Await) else made
            if not isinstance(made, ast.Call) or made not in facts.model_calls or keyword(made, "stream") is not None:
                continue
            if "ChatCompletion." in dotted(made.func):
                continue  # OpenAI's first package gave a dict
            _, api = facts.model_calls[made]
            if api not in ("chat", "responses", "anthropic") or not {"openai", "anthropic"} & module.imports:
                continue
            shown = given.id if isinstance(given, ast.Name) else "reply"
            yield (
                module, call, "JSON has no way to write a whole reply",
                f"`{shown}` is an object of the AI package, and `{dotted(call.func)}` stops with a TypeError.",
                f"Write `{shown}.model_dump_json()`, which gives you the text. Or `{shown}.model_dump()` for a dict.",
                wrap(module, given, "", '.model_dump(mode="json")'),
            )
