"""Checks for the schema of a tool, which tells the model what to send."""

from __future__ import annotations

import ast
from collections.abc import Iterator

from ._changes import keep
from ._facts import Facts, assigned, const_str, dict_items, dotted, has_spread, keyword, unwrap
from ._messages import _one_value
from ._mixups import _is_the_real_package, _tools_given
from ._project import Module
from ._rules import Found, _served_elsewhere, more

_TYPES = {"string", "number", "integer", "boolean", "array", "object", "null"}
_MEANT = {
    "str": "string", "text": "string", "date": "string", "int": "integer", "float": "number", "double": "number",
    "bool": "boolean", "list": "array", "tuple": "array", "set": "array", "dict": "object", "map": "object",
    "none": "null",
}
_NOT_A_SCHEMA = {"enum", "const", "default", "example", "examples"}  # these hold values
_OTHER_FORMS = {"$ref", "anyOf", "oneOf", "allOf", "type"}
Problem = tuple[ast.AST, str, str, str]


@more("wrong-tool-shape")
def schema_of_a_tool(facts: Facts) -> Found:
    for call, (module, api) in facts.model_calls.items():
        if api not in ("chat", "responses", "anthropic") or _served_elsewhere(module) or (
            not _is_the_real_package(module, call, api)
        ):
            continue
        for tool in _tools_given(module, call):
            items = dict_items(tool)
            inside = items.get("function")
            if isinstance(inside, ast.Dict):
                items = dict_items(inside)
            schema = items.get("input_schema" if api == "anthropic" else "parameters")
            strict = isinstance(items.get("strict"), ast.Constant) and getattr(items["strict"], "value", None) is True
            if isinstance(schema, ast.Dict) and not has_spread(schema):
                if problem := next(_wrong_schema(schema, api, strict), None):
                    yield module, *problem
                    break


_SAYS_THE_FORM = {"chat": "response_format", "responses": "text", "anthropic": "output_config"}


@more("wrong-argument")
def schema_of_an_answer(facts: Facts) -> Found:
    """response_format={"type": "json_schema", ...}, with a schema that isn't closed"""
    for call, (module, api) in facts.model_calls.items():
        if api not in ("chat", "responses", "anthropic") or _served_elsewhere(module) or (
            not _is_the_real_package(module, call, api)
        ):
            continue
        items = _dict_of(module, keyword(call, _SAYS_THE_FORM[api]))
        if api != "chat":
            items = _dict_of(module, items.get("format"))
        if const_str(items.get("type")) != "json_schema":
            continue
        if api == "chat":
            items = _dict_of(module, items.get("json_schema"))
        says = items.get("strict")
        strict = api == "anthropic" or isinstance(says, ast.Constant) and says.value is True
        schema = _one_value(module, items["schema"]) if "schema" in items else None
        if isinstance(schema, ast.Dict) and not has_spread(schema):
            if problem := next(_wrong_schema(schema, api, strict, answer=True), None):
                yield module, *problem


def _dict_of(module: Module, node: ast.expr | None) -> dict[str, ast.expr]:
    value = _one_value(module, node) if node is not None else None
    return dict_items(value) if isinstance(value, ast.Dict) else {}


@more("wrong-tool-shape")
def two_with_one_name(facts: Facts) -> Found:
    """A tool that was copied, and still has the name of the first one."""
    for call, (module, api) in facts.model_calls.items():
        if api not in ("chat", "responses", "anthropic"):
            continue
        seen: dict[str, str] = {}
        for tool in _tools_given(module, call):
            items = dict_items(tool)
            inside = items.get("function")
            items = dict_items(inside) if isinstance(inside, ast.Dict) else items
            name, whole = const_str(items.get("name")), ast.dump(tool)
            if name and name in seen:
                yield (
                    module, items["name"], f"Two tools have the name `{name}`",
                    "Claude refuses the request with a 400 error." if api == "anthropic" else
                    "The model can't tell which one it asks for, and neither can your code.",
                    "Take one of them out." if seen[name] == whole else
                    "Give each tool a name of its own, and use the new name where your code picks the function too.",
                )
                break
            seen[name or ""] = whole


@more("wrong-tool-shape")
def tools_that_are_no_dicts(facts: Facts) -> Found:
    """tools=[get_weather], which Ollama and Gemini take, and tools=json.dumps(TOOLS)."""
    for call, (module, api) in facts.model_calls.items():
        given = keyword(call, "tools")
        if api not in ("chat", "responses", "anthropic") or not _is_the_real_package(module, call, api):
            continue
        if dotted(call.func).split(".")[-1] != "create":
            continue
        if isinstance(given, ast.Name):
            found = assigned(module.scope_of(call), given.id) or assigned(module.tree, given.id)
            given = found[0] if len(found) == 1 else None
        if isinstance(given, ast.Call) and dotted(given.func) == "json.dumps":
            yield (
                module, given, "`tools` has to be a list, and not text",
                "The package turns it into JSON by itself. Text is refused with a 400 error.",
                "Leave out `json.dumps`, and give the list.",
                keep(module, given, inside=given.args[0]) if len(given.args) == 1 and not given.keywords else (),
            )
        if api != "anthropic" and isinstance(given, ast.Attribute) and given.attr == "tools" and any(
            dotted(unwrap(v)).endswith(".list_tools") or isinstance(unwrap(v), ast.Call)
            and dotted(unwrap(v).func).endswith(".list_tools")  # type: ignore[attr-defined]
            for v in assigned(module.scope_of(call), dotted(given.value))
        ):
            schema = "inputSchema" if facts.project.pins_old("mcp", before=2) else "input_schema"
            inside = f'"name": t.name, "description": t.description, "parameters": t.{schema}'
            shape = f'{{"type": "function", "function": {{{inside}}}}}' if api == "chat" else (
                f'{{"type": "function", {inside}}}'
            )
            yield (
                module, given, "OpenAI doesn't take the tools of an MCP server as they are",
                "They're written in another shape. The request is refused with a 400 error.",
                f"Write `tools=[{shape} for t in {ast.unparse(given)}]`.",
            )
        for tool in given.elts if isinstance(given, ast.List) else []:
            target = facts.resolve(module, tool) if isinstance(tool, ast.Name) else None
            if target is None or target[1].decorator_list or assigned(module.scope_of(call), dotted(tool)):
                continue
            maker = "Claude" if api == "anthropic" else "OpenAI"
            yield (
                module, tool, f"{maker} doesn't take a Python function as a tool",
                "Ollama and Gemini do, but this package can't send one. Python stops here with a TypeError.",
                f"Describe `{target[1].name}` in a dict, with a name, a description and a schema. "
                "`botcheckup explain vague-tool` shows one." if api != "anthropic" else
                f"Put `@beta_tool` above `{target[1].name}` and use `client.beta.messages.tool_runner(...)`. Or "
                "describe it in a dict with a name, a description and an `input_schema`.",
            )
            break


def _wrong_schema(schema: ast.Dict, api: str, strict: bool, answer: bool = False) -> Iterator[Problem]:
    refused = "The request is refused with a 400 error."
    if not _OTHER_FORMS & set(dict_items(schema)) and (schema.keys or api == "anthropic"):
        yield (
            schema, f"The schema of this {'answer' if answer else 'tool'} has no `type`",
            f"It must say that {'the answer is' if answer else 'the arguments are'} an object. {refused}",
            'Write it like this: `{"type": "object", "properties": {...}}`.',
        )
    for part in _parts(schema):
        items = dict_items(part)
        kind = const_str(items.get("type"))
        if kind is not None and kind not in _TYPES:
            right = _MEANT.get(kind.lower(), kind.lower())
            yield (
                items["type"], f"A schema doesn't know the type `{kind}`",
                f"The words come from JSON, and not from Python. {refused}",
                f'Write `"{right}"`.' if right in _TYPES else
                'Use `"string"`, `"number"`, `"integer"`, `"boolean"`, `"array"` or `"object"`.',
            )
        elif kind == "array" and api != "anthropic" and not {"items", "prefixItems"} & set(items):
            yield (
                part, "This list doesn't say what's in it", f"OpenAI wants to know. {refused}",
                'Add `"items": {"type": "string"}`, or another type.',
            )
        elif strict and kind == "object" and not has_spread(part):
            inside = items.get("properties")
            names = dict_items(inside) if isinstance(inside, ast.Dict) else {}
            needed = items.get("required")
            listed = {const_str(e) for e in needed.elts} if isinstance(needed, ast.List) else set()
            closed = items.get("additionalProperties")
            if closed is None or isinstance(closed, ast.Constant) and closed.value is not False:
                who = "Claude wants" if api == "anthropic" and answer else "With `strict`,"
                yield (
                    part, f"{'This schema' if who == 'Claude wants' else '`strict`'} needs one more line",
                    f"{who} a schema {'to' if who == 'Claude wants' else 'has to'} say that nothing else may be sent. "
                    f"{refused}",
                    'Add `"additionalProperties": False`, next to `"properties"`.',
                )
            elif api != "anthropic" and (missing := [n for n in names if n not in listed]) and (
                needed is None or isinstance(needed, ast.List)
            ):
                yield (
                    part, f"`strict` wants every {'field' if answer else 'argument'} in `required`",
                    f"`{missing[0]}` isn't in that list. {refused}",
                    f'Add `"{missing[0]}"` to `required`. If it may be left out, give it the type '
                    '`["string", "null"]`.',
                )


def _parts(schema: ast.Dict) -> Iterator[ast.Dict]:
    """The schema, and the ones inside it."""
    yield schema
    for key, value in dict_items(schema).items():
        if key in _NOT_A_SCHEMA:
            continue
        if key in ("properties", "$defs", "definitions") and isinstance(value, ast.Dict):
            inside = list(value.values)
        else:
            inside = value.elts if isinstance(value, ast.List) else [value]
        for item in inside:
            if isinstance(item, ast.Dict):
                yield from _parts(item)
