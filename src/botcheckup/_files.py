"""Checks for files: names that hide a package, and sound, pictures and documents that go to a model or come from it."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator

from ._changes import add_argument, wrap
from ._facts import Facts, assigned, const_str, dotted, keyword, origin
from ._project import Module
from ._rules import Found, more, rule
from ._services import _maker, _uses

# Files with these names, next to your own, stop `import openai` or `import anthropic`: tried with both on Python 3.12.
_NEEDED = {
    "ast", "base64", "bisect", "calendar", "concurrent", "contextvars", "copy", "dataclasses", "datetime", "decimal",
    "email", "enum", "fractions", "glob", "heapq", "hmac", "http", "inspect", "ipaddress", "json", "logging", "numbers",
    "pathlib", "random", "re", "selectors", "socket", "ssl", "string", "struct", "subprocess", "tempfile", "textwrap",
    "threading", "token", "tokenize", "traceback", "typing", "urllib", "uuid", "warnings", "weakref", "zoneinfo",
}


def _next_to_a_script(facts: Facts) -> Iterator[tuple[Module, str, str]]:
    """The files that a plain `import name` finds before the packages, with their folder and that name."""
    names = {m.name: m for m in facts.project.modules if not m.cells}
    packages = {
        name.rpartition("/")[0] for name, module in names.items()
        if name.endswith("__init__.py") or any(n.level for n in module.of(ast.ImportFrom))
    }
    inside = {  # folders whose files are imported as folder.file
        (node.module or "").split(".")[0] for m in facts.project.modules for node in m.of(ast.ImportFrom)
    } | {a.name.split(".")[0] for m in facts.project.modules for node in m.of(ast.Import) for a in node.names}
    top = min((name.count("/") - name.endswith("/__init__.py") for name in names), default=0)
    started = {name.rpartition("/")[0] for name, m in names.items() if "__main__" in "".join(
        ast.unparse(n.test) for n in m.of(ast.If) if m.parents.get(n) is m.tree)}
    for name, module in names.items():
        folder, _, file = name.rpartition("/")
        if file == "__init__.py":
            folder, _, file = folder.rpartition("/")
        if folder.count("/") + bool(folder) > top and folder not in started:
            continue  # maybe a part of something bigger, that isn't started from here
        above = {folder, *("/".join(folder.split("/")[:n]) for n in range(1, folder.count("/") + 1))}
        if not above & packages and folder.rpartition("/")[2] not in inside:
            yield module, folder, file.removesuffix(".py")


@rule("same-name", "breaks", "A file has the same name as a package, so Python takes the wrong one.")
def same_name(facts: Facts) -> Found:
    """openai.py, with `from openai import OpenAI` in it or next to it."""
    for module, folder, name in _next_to_a_script(facts):
        around = [m for m in facts.project.modules if m.name.rpartition("/")[0] == folder and not m.cells]
        if name in _NEEDED:
            asks = [m for m in around if m.imports & {"openai", "anthropic"}]
            if not asks:
                continue
            starts = asks[0].name.rpartition("/")[2]
            why = f"`{starts}` starts the AI package, which needs Python's own `{name}`"
        else:
            wanted = [
                a.name for m in around for n in m.of(ast.ImportFrom)
                if n.module == name and not n.level for a in n.names if a.name != "*"
            ]
            lost = next((w for w in wanted if w not in _defines(module, name)), "")
            if name not in _PACKAGES or not lost:
                continue
            why = f"`from {name} import {lost}` should come from the package"
        shown = f"{name}.py" if not module.name.endswith("__init__.py") else f"{name}/"
        kind = "file" if shown.endswith(".py") else "folder"
        yield (
            module, module.tree, f"Your {kind} `{shown}` hides the package `{name}`",
            f"{why}, but Python looks next to your own files first, and finds this {kind}. The program stops with an "
            "error before it has done anything.",
            f"Give the {kind} another name, such as `my_{shown}`.",
        )


_PACKAGES = {
    "openai", "anthropic", "ollama", "litellm", "langchain", "langgraph", "crewai", "agents", "mcp", "fastmcp",
    "discord", "telegram", "streamlit", "gradio", "dotenv", "requests", "tiktoken", "smolagents", "pydantic_ai",
    "flask", "fastapi", "chromadb", "groq", "instructor", "dspy", "pydantic", "httpx",
}


def _defines(module: Module, name: str) -> set[str]:
    """Everything this file has at its top, without what it hopes to get from the package it hides."""
    found = set()
    for node in module.of(ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef):
        found.add(node.name)
    for node in module.of(ast.Name):
        if isinstance(node.ctx, ast.Store):
            found.add(node.id)
    for node in module.of(ast.Import, ast.ImportFrom):
        if not (isinstance(node, ast.ImportFrom) and node.module == name and not node.level):
            found |= {(a.asname or a.name).split(".")[0] for a in node.names}
            if any(a.name == "*" for a in node.names):
                return _Everything()
    return found


class _Everything(set[str]):
    def __contains__(self, item: object) -> bool:
        return True


# ---------------------------------------------------------------- files that go to a model

_UPLOADS = re.compile(
    r"\.(audio\.(transcriptions|translations)\.create|files\.(create|upload)|images\.(edit|create_variation))$"
)


@more("wrong-argument")
def name_of_a_file(facts: Facts) -> Found:
    """client.audio.transcriptions.create(file="meeting.mp3")"""
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            if not _UPLOADS.search(dotted(call.func)):
                continue
            made = _maker(module, call)
            if made is None or not re.match(r"(openai|anthropic)\.", origin(module, made.func)):
                continue
            given = keyword(call, "file", "image")
            if given is None or (found := _named_file(module, given)) is None:
                continue
            field = "file" if keyword(call, "file") is not None else "image"
            if isinstance(found, ast.Call):
                yield (
                    module, found, "This file is opened as text",
                    "Sound, pictures and documents aren't text. The package only takes a file that was opened with "
                    "`\"rb\"`, and stops with an error.", f"Write `open({ast.unparse(found.args[0])}, \"rb\")`.",
                    add_argument(module, found, '"rb"') if len(found.args) == 1 and not found.keywords else (),
                )
            else:
                yield (
                    module, given, "This is the name of a file, and not the file",
                    f"The package wants the file itself for `{field}`, and stops with an error when it gets text.",
                    f"Open it: `{field}=open({ast.unparse(given)}, \"rb\")`.",
                    wrap(module, given, "open(", ', "rb")'),
                )


def _named_file(module: Module, node: ast.expr) -> ast.AST | None:
    """The text that should have been a file, or the open(...) that lacks "rb"."""
    if isinstance(node, ast.Name):
        for block in module.of(ast.With):
            for item in block.items:
                if dotted(item.optional_vars) == node.id if item.optional_vars else False:
                    return _named_file(module, item.context_expr) if node in ast.walk(block) else None
        values = assigned(module.scope_of(node), node.id) or assigned(module.tree, node.id)
        return _named_file(module, values[0]) if len(values) == 1 and not isinstance(values[0], ast.Name) else None
    if isinstance(node, ast.JoinedStr) or isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node
    if isinstance(node, ast.Call) and dotted(node.func) == "open" and node.args:
        mode = node.args[1] if len(node.args) > 1 else keyword(node, "mode")
        return node if mode is None or const_str(mode) in ("r", "rt") else None
    if isinstance(node, ast.Call) and dotted(node.func) in ("input", "os.path.join"):
        return node.func
    return None


# ---------------------------------------------------------------- files that come from a model

@more("wrong-reply")
def address_of_a_picture(facts: Facts) -> Found:
    """client.images.generate(...).data[0].url"""
    for module, call in _made_with(facts, r"\.images\.(generate|edit)$"):
        for use in _parts(module, call):
            if isinstance(use, ast.Attribute) and use.attr == "url":
                start = ast.unparse(use.value)
                yield (
                    module, use, "The picture isn't at an address",
                    "OpenAI's older models gave a link to the picture. They're gone, and today's models send the "
                    "picture itself, as text in `b64_json`. So `url` is always `None`.",
                    "Save it to a file: `open(\"picture.png\", \"wb\").write(base64.b64decode("
                    f"{start if len(start) < 40 else 'picture.data[0]'}.b64_json))`.",
                )
                break
        style = keyword(call, "response_format")
        if style is not None and const_str(style) in ("url", "b64_json"):
            yield (
                module, style, "Today's picture models don't take `response_format`",
                "It was for OpenAI's older models, which are gone. The ones of today always send the picture itself, "
                "in `data[0].b64_json`, and refuse this setting.", "Delete `response_format`.",
            )


@more("wrong-reply")
def written_sound(facts: Facts) -> Found:
    """file.write(client.audio.speech.create(...))"""
    for module, call in _made_with(facts, r"\.audio\.speech\.create$"):
        for write in module.of(ast.Call):
            if not isinstance(write.func, ast.Attribute) or write.func.attr != "write" or len(write.args) != 1:
                continue
            given = write.args[0]
            values = assigned(module.scope_of(write), given.id) if isinstance(given, ast.Name) else [given]
            if values == [call]:
                yield (
                    module, write, "This isn't the sound itself",
                    "What comes back is a reply with the sound in it, and a file can't take that. This line stops with "
                    "a TypeError.",
                    f"Write `{given.id if isinstance(given, ast.Name) else 'speech'}.write_to_file(\"speech.mp3\")`, "
                    "without `open`.",
                )
                break


def _made_with(facts: Facts, way: str) -> Iterator[tuple[Module, ast.Call]]:
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            if re.search(way, dotted(call.func)):
                made = _maker(module, call)
                if made and origin(module, made.func) in ("openai.OpenAI", "openai.AsyncOpenAI") and not made.keywords:
                    yield module, call


def _parts(module: Module, call: ast.Call) -> list[ast.AST]:
    """Everything that is read from a reply, however deep: picture.data[0].url"""
    awaited = module.parents.get(call)
    node = awaited if isinstance(awaited, ast.Await) else call
    waiting: list[ast.AST] = [*_uses(module, node)]
    for part in waiting:
        parent = module.parents.get(part)
        if isinstance(parent, (ast.Attribute, ast.Subscript)) and parent.value is part:
            waiting.append(parent)
    return waiting


# ---------------------------------------------------------------- the file with the key

@more("late-key")
def never_loaded(facts: Facts) -> Found:
    """load_dotenv, without the () that make it do something"""
    for module in facts.project.modules if any("dotenv" in m.imports for m in facts.project.modules) else ():
        for step in module.of(ast.Expr):
            if dotted(step.value).split(".")[-1] == "load_dotenv" and not isinstance(step.value, ast.Call):
                yield (
                    module, step, "`load_dotenv` never runs",
                    "Without `()` behind it, this line does nothing. The key stays in your `.env` file, and the "
                    "program doesn't find it.", "Write `load_dotenv()`.",
                    wrap(module, step.value, "", "()"),
                )
