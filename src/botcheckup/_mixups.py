"""Checks for code that uses one AI service the way another one works.

They follow the reply of an AI call through the code: ``message = reply.choices[0].message`` makes ``message`` a "chat
message". A name counts only when everything it's set to is the same kind of thing.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator

from ._changes import Changes, add_argument, keep, rename_argument, swap, wrap
from ._facts import FUNCTIONS, Facts, assigned, const_str, dict_items, dotted, has_spread, keyword, names_in, walk_here
from ._project import Module
from ._rules import Found, _is_or_extends, _sent, _served_elsewhere, more, rule

_EACH = "[]"  # one item of a list
_PARTS = {
    ("chat reply", "choices"): "chat choices",
    ("chat choices", _EACH): "chat choice",
    ("chat choice", "message"): "chat message",
    ("chat message", "tool_calls"): "chat calls",
    ("chat message", "content"): "chat text",
    ("chat calls", _EACH): "chat call",
    ("chat call", "function"): "chat function",
    ("chat function", "arguments"): "text arguments",
    ("responses reply", "output"): "responses items",
    ("responses items", _EACH): "responses item",
    ("responses item", "arguments"): "text arguments",
    ("anthropic reply", "content"): "anthropic parts",
    ("anthropic parts", _EACH): "anthropic part",
    ("anthropic part", "input"): "dict arguments",
    ("gemini reply", "function_calls"): "gemini calls",
    ("gemini calls", _EACH): "gemini call",
    ("gemini call", "args"): "dict arguments",
    ("ollama reply", "message"): "ollama message",
    ("ollama message", "tool_calls"): "ollama calls",
    ("ollama calls", _EACH): "ollama call",
    ("ollama call", "function"): "ollama function",
    ("ollama function", "arguments"): "dict arguments",
    ("chat reply", "usage"): "chat usage",
    ("responses reply", "usage"): "responses usage",
    ("anthropic reply", "usage"): "anthropic usage",
    ("gemini reply", "usage_metadata"): "gemini usage",
    ("embeddings reply", "data"): "embeddings items",
    ("embeddings items", _EACH): "embeddings item",
    ("embeddings item", "embedding"): "embeddings numbers",
    # with stream=True
    ("chat stream", _EACH): "chat chunk",
    ("chat chunk", "choices"): "chat pieces",
    ("chat pieces", _EACH): "chat piece",
    ("chat piece", "delta"): "chat delta",
    ("chat delta", "content"): "piece of text",
    ("chat delta", "tool_calls"): "chat begun calls",
    ("chat begun calls", _EACH): "chat begun call",
    ("chat begun call", "function"): "chat begun function",
    ("chat begun function", "arguments"): "piece of arguments",
    ("gemini stream", _EACH): "gemini chunk",
    ("gemini chunk", "text"): "piece of text",
    ("anthropic stream", _EACH): "anthropic event",
    ("responses stream", _EACH): "responses event",
}
_LIST_OF = {one: many for (many, how), one in _PARTS.items() if how == _EACH}

_CHAT_TEXT = "reply.choices[0].message.content"
_CLAUDE_TEXT = '"".join(part.text for part in reply.content if part.type == "text")'
_CLAUDE_TOOLS = '[part for part in reply.content if part.type == "tool_use"]'
# What each thing doesn't have, though another service's does, and what to write instead.
_LACKS = {
    "chat reply": {
        "content": _CHAT_TEXT, "text": _CHAT_TEXT, "output_text": _CHAT_TEXT, "message": "reply.choices[0].message",
        "tool_calls": "reply.choices[0].message.tool_calls", "stop_reason": "reply.choices[0].finish_reason",
        "finish_reason": "reply.choices[0].finish_reason",
    },
    "chat choices": {"message": "reply.choices[0].message"},
    "chat choice": {"text": "choice.message.content", "content": "choice.message.content"},
    "chat message": {"text": "message.content", "function_calls": "message.tool_calls"},
    "chat text": {"text": _CHAT_TEXT},
    "chat call": {
        "name": "call.function.name", "arguments": "json.loads(call.function.arguments)",
        "input": "json.loads(call.function.arguments)", "args": "json.loads(call.function.arguments)",
    },
    "chat function": {"args": "json.loads(call.function.arguments)", "input": "json.loads(call.function.arguments)"},
    "responses reply": {
        "choices": "reply.output_text", "content": "reply.output_text", "message": "reply.output_text",
        "tool_calls": '[item for item in reply.output if item.type == "function_call"]',
    },
    "responses item": {"function": "item.name and json.loads(item.arguments)"},
    "anthropic reply": {
        "choices": _CLAUDE_TEXT, "message": _CLAUDE_TEXT, "text": _CLAUDE_TEXT, "output_text": _CLAUDE_TEXT,
        "tool_calls": _CLAUDE_TOOLS, "finish_reason": "reply.stop_reason",
    },
    "anthropic parts": {"text": _CLAUDE_TEXT, "input": _CLAUDE_TOOLS},
    "anthropic part": {"arguments": "part.input", "args": "part.input", "function": "part.name and part.input"},
    "gemini reply": {
        "choices": "reply.text", "content": "reply.text", "message": "reply.text", "output_text": "reply.text",
        "tool_calls": "reply.function_calls", "usage": "reply.usage_metadata",
    },
    "gemini usage": {
        "prompt_tokens": "reply.usage_metadata.prompt_token_count",
        "input_tokens": "reply.usage_metadata.prompt_token_count",
        "completion_tokens": "reply.usage_metadata.candidates_token_count",
        "output_tokens": "reply.usage_metadata.candidates_token_count",
        "total_tokens": "reply.usage_metadata.total_token_count",
    },
    "gemini call": {"arguments": "call.args", "input": "call.args", "function": "call.name and call.args"},
    "ollama reply": {
        "choices": "reply.message.content", "content": "reply.message.content", "text": "reply.message.content",
        "tool_calls": "reply.message.tool_calls", "usage": "reply.prompt_eval_count + reply.eval_count",
    },
    "chat usage": {"input_tokens": "reply.usage.prompt_tokens", "output_tokens": "reply.usage.completion_tokens"},
    "responses usage": {"prompt_tokens": "reply.usage.input_tokens", "completion_tokens": "reply.usage.output_tokens"},
    "anthropic usage": {
        "prompt_tokens": "reply.usage.input_tokens", "completion_tokens": "reply.usage.output_tokens",
        "total_tokens": "reply.usage.input_tokens + reply.usage.output_tokens",
    },
    "ollama call": {"name": "call.function.name", "arguments": "call.function.arguments"},
    "chat stream": {"choices": "for chunk in reply:"},
    "chat piece": {"message": "chunk.choices[0].delta.content", "text": "chunk.choices[0].delta.content"},
    "responses stream": {"output_text": "for event in reply:", "output": "for event in reply:"},
    "anthropic stream": {"content": "for event in reply:", "stop_reason": "for event in reply:"},
    "ollama stream": {"message": "for chunk in reply:"},
}
_IN_PIECES = {
    "chat stream": 'Read it like this: `for chunk in reply: print(chunk.choices[0].delta.content or "", end="")`.',
    "responses stream": 'Read it like this: `for event in reply:`, and print `event.delta` when `event.type` is '
                        '`"response.output_text.delta"`.',
    "anthropic stream": "Use `with client.messages.stream(...) as stream:` without `stream=True`, and go through "
                        "`stream.text_stream`.",
    "ollama stream": 'Read it like this: `for chunk in reply: print(chunk.message.content, end="")`.',
}
_SERVICE = {
    "chat": "OpenAI", "responses": "OpenAI", "embeddings": "OpenAI", "anthropic": "Claude", "gemini": "Gemini",
    "ollama": "Ollama",
}
_CALLED = {"part": "part", "item": "item", "call": "tool call", "function": "tool call", "message": "message",
           "choice": "choice", "choices": "list of choices", "parts": "list of parts", "reply": "reply",
           "piece": "piece of a reply", "usage": "count of tokens", "text": "text"}
# These give back something of their own for the same call.
_WRAPPERS = {"instructor", "litellm", "huggingface_hub", "langfuse", "portkey_ai", "aisuite"}


def _is_the_real_package(module: Module, call: ast.Call, api: str) -> bool:
    if module.imports & _WRAPPERS:
        return False
    if api == "gemini":  # the first Gemini package has other names
        return "generativeai" not in "".join(ast.unparse(n) for n in module.of(ast.Import, ast.ImportFrom)) and (
            dotted(call.func).endswith((
                "models.generate_content", "models.generate_content_stream", ".send_message", ".send_message_stream",
            ))
        )
    package = {"chat": "openai", "responses": "openai"}.get(api, api)
    return package in module.imports and "ChatCompletion" not in dotted(call.func)


def _kind(facts: Facts, module: Module, node: ast.AST) -> str | None:
    """What part of a reply this is, or None when that isn't sure."""
    if node not in facts.kinds:
        facts.kinds[node] = None  # for a name that is set to something made from itself
        facts.kinds[node] = _find_kind(facts, module, node)
    return facts.kinds[node]


def _find_kind(facts: Facts, module: Module, node: ast.AST) -> str | None:
    def of(inside: ast.AST) -> str:
        return _kind(facts, module, inside) or ""

    if isinstance(node, ast.Await):
        return of(node.value) or None
    if isinstance(node, ast.Attribute):
        return _PARTS.get((of(node.value), node.attr))
    if isinstance(node, ast.Subscript):
        owner, key = of(node.value), const_str(node.slice)
        if isinstance(node.slice, ast.Slice):
            return owner or None
        return _PARTS.get((owner, key if key and owner.startswith("ollama") else _EACH))
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or) and len(node.values) == 2:
        nothing = node.values[1]  # message.tool_calls or []
        return of(node.values[0]) or None if isinstance(nothing, (ast.List, ast.Tuple)) and not nothing.elts else None
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        return _LIST_OF.get(of(node.elt))
    if isinstance(node, ast.Name):
        return _same([_PARTS.get((of(value), _EACH)) if each else of(value) for value, each in _values(module, node)])
    if not isinstance(node, ast.Call):
        return None
    if node in facts.model_calls:
        api, stream = facts.model_calls[node][1], keyword(node, "stream")
        whole = stream is None or isinstance(stream, ast.Constant) and not stream.value
        plain = whole and dotted(node.func).split(".")[-1] in ("create", "generate_content", "send_message", "chat")
        in_pieces = _in_pieces(node, api)
        if any(k.arg is None or k.arg == "response_model" for k in node.keywords) or not (plain or in_pieces):
            return None
        return f"{api} {'stream' if in_pieces else 'reply'}" if _is_the_real_package(module, node, api) else None
    if dotted(node.func).endswith("embeddings.create") and "openai" in module.imports:
        return "embeddings reply" if not module.imports & _WRAPPERS else None
    if dotted(node.func) == "next" and node.args:
        return _PARTS.get((of(node.args[0]), _EACH))
    if target := facts.resolve(module, node.func):
        values = [n.value for n in walk_here(target[1]) if isinstance(n, ast.Return) and n.value is not None]
        return _same([_kind(facts, target[0], value) for value in values])
    return None


def _in_pieces(call: ast.Call, api: str) -> bool:
    """Is this a call that gives a stream?"""
    name, stream = dotted(call.func).split(".")[-1], keyword(call, "stream")
    if name in ("generate_content_stream", "send_message_stream") or name == "stream" and api == "anthropic":
        return True
    asks = "chat" if api == "ollama" else "create"
    return name == asks and isinstance(stream, ast.Constant) and stream.value is True


def _same(kinds: list[str | None]) -> str | None:
    return kinds[0] or None if kinds and len(set(kinds)) == 1 else None


def _values(module: Module, name: ast.Name) -> list[tuple[ast.AST, bool]]:
    """Everything a name is set to, and whether it goes through that one by one."""
    for parent in module.ancestors(name):
        if isinstance(parent, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)):
            for part in parent.generators:
                if name.id in {n.id for n in ast.walk(part.target) if isinstance(n, ast.Name)}:
                    return [(part.iter, isinstance(part.target, ast.Name))] if part.iter is not name else []
        elif isinstance(parent, ast.Lambda):
            return []
        elif isinstance(parent, FUNCTIONS):
            break
    scope = module.scope_of(name)
    if isinstance(scope, FUNCTIONS) and name.id in {a.arg for a in ast.walk(scope.args) if isinstance(a, ast.arg)}:
        return []
    for place in dict.fromkeys((scope, module.tree)):
        loops, times = _names_set(module, place).get(name.id, ([], 0))
        if times:
            values = assigned(place, name.id)
            if len(values) + len(loops) != times:
                return []  # set in some other way too, such as a, b = ...
            return [
                *((v, False) for v in values if not (isinstance(v, ast.Constant) and v.value is None)),
                *loops,
            ]
    return []


def _names_set(module: Module, scope: ast.AST) -> dict[str, tuple[list[tuple[ast.AST, bool]], int]]:
    """For each name set in a scope: where it comes from in `for name in ...` (one by one) and `with ... as name`, and
    how many times it's set in all."""
    known: dict[str, tuple[list[tuple[ast.AST, bool]], int]] | None = getattr(scope, "_botcheckup_names_set", None)
    if known is None:
        known = {}
        for node in walk_here(scope):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                parent = module.parents.get(node)
                if isinstance(parent, ast.comprehension):
                    continue
                loops, times = known.get(node.id, ([], 0))
                if isinstance(parent, (ast.For, ast.AsyncFor)):
                    loops = [*loops, (parent.iter, True)]
                elif isinstance(parent, ast.withitem):
                    loops = [*loops, (parent.context_expr, False)]
                known[node.id] = loops, times + 1
        setattr(scope, "_botcheckup_names_set", known)
    return known


def _asks_what_it_is(module: Module, node: ast.AST) -> bool:
    """The code is ready for another kind: hasattr(reply, "choices"), isinstance(args, str), or a second way to read it
    when the first fails."""
    for item in walk_here(module.scope_of(node)):
        if isinstance(item, ast.Call) and dotted(item.func) in ("hasattr", "isinstance", "getattr", "type"):
            if item.args and names_in(item.args[0]) & names_in(node):
                return True
    same, child = ast.dump(node), node
    for parent in module.ancestors(node):
        if isinstance(parent, ast.Try) and child in parent.body:
            if any(ast.dump(n) == same for handler in parent.handlers for n in ast.walk(handler)):
                return True
        child = parent
    return False


def _reads(facts: Facts, *kinds: type[ast.AST]) -> Iterator[tuple[Module, ast.AST]]:
    """These nodes in every file that calls an AI service, in reading order."""
    for module in dict.fromkeys(module for module, _ in facts.model_calls.values()):
        yield from ((module, node) for node in sorted(module.of(*kinds), key=lambda n: (n.lineno, n.col_offset)))


_KEYS = {"function_call", "role", "id", "type"}
_KEYS |= {key for lacks in _LACKS.values() for key in lacks} | {how for _, how in _PARTS}


@rule("wrong-reply", "breaks", "A reply is read in a way that works elsewhere, but not here.")
def wrong_reply(facts: Facts) -> Found:
    seen: set[tuple[str, str, bool]] = set()
    for module, node in _reads(facts, ast.Attribute, ast.Subscript):
        assert isinstance(node, (ast.Attribute, ast.Subscript))
        key = node.attr if isinstance(node, ast.Attribute) else const_str(node.slice)
        if key not in _KEYS or not isinstance(node.ctx, ast.Load):
            continue
        kind = _kind(facts, module, node.value)
        if kind is None or kind.split()[0] not in _SERVICE:
            continue
        service, thing = _SERVICE[kind.split()[0]], _CALLED.get(kind.split()[1], "list")
        better = _LACKS.get(kind, {}).get(key)
        brackets = isinstance(node, ast.Subscript) and service != "Ollama" and kind != "chat text"
        if kind == "chat message" and key == "function_call" and not brackets:
            old = any(keyword(c, "functions") for c, (m, _) in facts.model_calls.items() if m is module)
            if not old and (kind, key, brackets) not in seen and not _asks_what_it_is(module, node.value):
                seen.add((kind, key, brackets))
                yield (
                    module, node, "`function_call` is always empty here",
                    "It belongs to the old way of giving tools to OpenAI. With `tools=...` the requests are in "
                    "`tool_calls`, so your tools never run.",
                    "Loop over `message.tool_calls`, and answer each one with a message that has the role `tool`.",
                )
            continue
        if not better and not brackets or (kind, key, brackets) in seen or _asks_what_it_is(module, node.value):
            continue
        if brackets and service == "OpenAI" and facts.project.pins_old("openai"):
            continue
        seen.add((kind, key, brackets))
        written = ast.unparse(node)
        if kind in _IN_PIECES:
            yield (
                module, node, "This reply comes in pieces",
                f"With `stream=True` you get the reply bit by bit, so it has no `{key}`. Python stops here with an "
                "error.",
                _IN_PIECES[kind],
            )
        elif better:
            other = "how another AI service does it" if kind != "chat piece" else "for a reply without `stream=True`"
            yield (
                module, node, f"{service}'s {thing} has no `{key}`",
                f"`{written if len(written) < 60 else key}` is {other}. Python stops here with an error.",
                f"Use `{better}`.",
            )
        else:
            yield (
                module, node, f"{service}'s {thing} isn't a dict",
                f'`["{key}"]` worked in old versions of the package. Now Python stops here with a TypeError.',
                f"Use a dot: `{ast.unparse(node.value)}.{key}`.",
                keep(module, node, "", f".{key}", node.value),
            )


@rule("text-arguments", "breaks", "What the model sends to a tool is used as a dict while it's text, or the other way.")
def text_arguments(facts: Facts) -> Found:
    for module, node in _reads(facts, ast.Subscript, ast.Call):
        used: ast.AST | None = None
        if isinstance(node, ast.Subscript):
            used = node.value if const_str(node.slice) is not None else None
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("get", "items", "keys", "values"):
                used = node.func.value
            else:
                used = next((k.value for k in node.keywords if k.arg is None), None)
            if dotted(node.func) == "json.loads" and node.args:
                read = node.args[0]
                if _kind(facts, module, read) == "dict arguments" and not _asks_what_it_is(module, read):
                    given = ast.unparse(read)
                    yield (
                        module, node, "These arguments are a dict already",
                        f"`json.loads` only takes text. OpenAI sends the arguments as text, but `{given}` has been "
                        "read for you. Python stops here with a TypeError.",
                        f"Use `{given}` as it is, without `json.loads`.",
                        keep(module, node, inside=read),
                    )
                continue
        if used is not None and _kind(facts, module, used) == "text arguments" and not _asks_what_it_is(module, used):
            given = ast.unparse(used)
            yield (
                module, node, "The model's arguments are still text",
                f"`{given}` is a piece of text such as '{{\"city\": \"Oslo\"}}', not a dict. Python stops here with an "
                "error.",
                "Read it first: `args = json.loads({})`.".format(given if "." in given else "call.function.arguments"),
                wrap(module, _only_a_dict(module, used) or used, "json.loads(", ")", "json"),
            )


def _only_a_dict(module: Module, used: ast.AST) -> ast.expr | None:
    """The value of `args = call.function.arguments`, when all that follows takes it for a dict."""
    if not isinstance(used, ast.Name):
        return None
    scope = module.scope_of(used)
    users = [
        module.parents.get(n) for n in walk_here(scope)
        if isinstance(n, ast.Name) and n.id == used.id and isinstance(n.ctx, ast.Load)
    ]
    values = assigned(scope, used.id)
    as_a_dict = all(
        isinstance(u, ast.Subscript) or isinstance(u, ast.keyword) and u.arg is None
        or isinstance(u, ast.Attribute) and u.attr in ("get", "items", "keys", "values") for u in users
    )
    return values[0] if len(values) == 1 and as_a_dict else None


@more("wrong-reply")
def text_with_brackets(facts: Facts) -> Found:
    """reply.text(), where the text isn't a function."""
    for module, node in _reads(facts, ast.Call):
        assert isinstance(node, ast.Call)
        read = node.func
        if not isinstance(read, ast.Attribute) or read.attr not in ("text", "output_text", "content"):
            continue
        kind = _kind(facts, module, read.value)
        if (kind, read.attr) in _JUST_TEXT and not _asks_what_it_is(module, read.value):
            yield (
                module, node, f"`{read.attr}` is text, not a function",
                "The brackets try to run it. Python stops here with a TypeError.", f"Write `{ast.unparse(read)}`.",
                keep(module, node, inside=read),
            )


_JUST_TEXT = {
    ("gemini reply", "text"), ("gemini chunk", "text"), ("responses reply", "output_text"), ("chat message", "content"),
    ("chat delta", "content"), ("anthropic part", "text"), ("ollama message", "content"),
}
_ENDS = {"tool_use": "tool_calls", "end_turn": "stop", "max_tokens": "length", "stop_sequence": "stop"}
_ENDS_BACK = {"tool_calls": "tool_use", "function_call": "tool_use", "stop": "end_turn", "length": "max_tokens"}


@rule("wrong-word", "breaks", "The reason a reply stopped is compared with a word of another AI service.")
def wrong_word(facts: Facts) -> Found:
    for module, node in _reads(facts, ast.Compare):
        assert isinstance(node, ast.Compare)
        field, value = node.left, const_str(node.comparators[0])
        same = len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq))
        if not same or not isinstance(field, ast.Attribute):
            continue
        apis = {api if _is_the_real_package(module, call, api) else "" for call, (m, api) in facts.model_calls.items()
                if m is module}
        if field.attr == "stop_reason" and apis == {"anthropic"}:
            service, right = "Claude", _ENDS_BACK.get(value or "")
        elif field.attr == "finish_reason" and apis == {"chat"}:
            service, right = "OpenAI", _ENDS.get(value or "")
        else:
            continue
        ends = [n for n in walk_here(module.scope_of(node)) if isinstance(n, ast.Compare) and (
            isinstance(n.left, ast.Attribute) and n.left.attr == field.attr
        )]
        if right and not any(const_str(n) == right for end in ends for n in ast.walk(end)):  # or it knows both words
            yield (
                module, node, f"{service} never says `{value}`",
                f"That's the word of another AI service. {service} says `{right}`, so this is "
                f"{'never' if isinstance(node.ops[0], ast.Eq) else 'always'} true.",
                f'Compare with `"{right}"`.',
                swap(module, node.comparators[0], f'"{right}"'),
            )


# Settings of one service that the package of another refuses, and what to use there.
_REFUSED = {
    "chat": {
        "system": 'a first message: `{"role": "system", "content": ...}`', "input": "`messages`",
        "prompt": "`messages`", "instructions": 'a first message: `{"role": "system", "content": ...}`',
        "stop_sequences": "`stop`", "max_output_tokens": "`max_completion_tokens`", "contents": "`messages`",
        "thinking": "`reasoning_effort`", "effort": "`reasoning_effort`",
    },
    "responses": {
        "messages": "`input`", "system": "`instructions`", "max_tokens": "`max_output_tokens`",
        "max_completion_tokens": "`max_output_tokens`", "response_format": "`text`", "reasoning_effort": "`reasoning`",
        "functions": "`tools`", "thinking": "`reasoning`", "effort": '`reasoning={"effort": "low"}`',
    },
    "anthropic": {
        "stop": "`stop_sequences`", "max_completion_tokens": "`max_tokens`", "max_output_tokens": "`max_tokens`",
        "functions": "`tools`", "response_format": "`output_config`", "input": "`messages`", "prompt": "`messages`",
        "instructions": "`system`", "reasoning_effort": '`output_config={"effort": "low"}`',
        "effort": '`output_config={"effort": "low"}`', "reasoning": '`thinking={"type": "adaptive"}`',
    },
    "gemini": {
        "messages": "`contents`", "prompt": "`contents`", "input": "`contents`",
        "tools": "`config=types.GenerateContentConfig(tools=...)`",
        "temperature": "`config=types.GenerateContentConfig(temperature=...)`",
        "system_instruction": "`config=types.GenerateContentConfig(system_instruction=...)`",
        "max_output_tokens": "`config=types.GenerateContentConfig(max_output_tokens=...)`",
    },
    "ollama": {
        "temperature": '`options={"temperature": ...}`', "max_tokens": '`options={"num_predict": ...}`',
        "system": 'a first message: `{"role": "system", "content": ...}`', "prompt": "`messages`",
        "top_p": '`options={"top_p": ...}`',
    },
}


_ARGUMENTS = {
    "chat": ("messages",), "responses": ("input",), "anthropic": ("max_tokens", "messages"),
    "gemini": ("contents", "config"),
}


@rule("wrong-argument", "breaks", "An AI call lacks something it needs, or gets something it doesn't take.")
def wrong_argument(facts: Facts) -> Found:
    for call, (module, api) in facts.model_calls.items():
        if api not in _REFUSED or not _is_the_real_package(module, call, api) or any(
            isinstance(parent, ast.ExceptHandler) for parent in module.ancestors(call)  # a second try, another way
        ):
            continue
        given = {k.arg for k in call.keywords}
        wrong = next((k for k in call.keywords if k.arg in _REFUSED[api]), None)
        name = dotted(call.func)
        by_place = [a for a in call.args if not isinstance(a, ast.Starred) and ast.unparse(a) != "..."]
        if by_place and name.split(".")[-1] in ("create", "parse", "generate_content", "generate_content_stream"):
            wanted = ("model", *_ARGUMENTS[api][: len(by_place) - 1])
            yield (
                module, call, f"`{name}` wants a name for every argument",
                "It doesn't go by their order, so Python stops here with a TypeError.",
                f"Write `{', '.join(f'{word}=...' for word in wanted)}`.",
            )
        elif wrong is not None and api == "responses" and wrong.arg == "response_format" and _is_a_form(
            facts, dotted(wrong.value)
        ):
            yield (
                module, wrong, f"`{name}` doesn't take `response_format`",
                "That belongs to the older Chat Completions. Python stops here with a TypeError.",
                f"Write `{name.removesuffix('.create').removesuffix('.parse')}.parse(..., "
                f"text_format={dotted(wrong.value)})`.",
            )
        elif wrong is not None:
            yield (
                module, wrong, f"`{name}` doesn't take `{wrong.arg}`",
                f"That is a setting of another AI service. {_SERVICE[api]}'s package stops with a TypeError.",
                f"Use {_REFUSED[api][str(wrong.arg)]} instead.",
                _other_name(module, api, wrong),
            )
        elif api == "anthropic" and name.endswith("messages.create") and not call.args and None not in given and (
            not given & {"max_tokens", "max_token", "maxtokens", "max_tokes"}  # those have a check of their own
        ):
            yield (
                module, call, "Claude needs `max_tokens`",
                "It says how long the reply may get. Without it, the `anthropic` package stops with a TypeError.",
                "Add `max_tokens=4000`, or more for long answers.",
                add_argument(module, call, "max_tokens=4000"),
            )


_SAME_THING = {  # only the name differs
    ("chat", "stop_sequences"): "stop", ("chat", "max_output_tokens"): "max_completion_tokens",
    ("responses", "messages"): "input", ("responses", "system"): "instructions",
    ("responses", "max_tokens"): "max_output_tokens", ("responses", "max_completion_tokens"): "max_output_tokens",
    ("anthropic", "stop"): "stop_sequences", ("anthropic", "instructions"): "system",
    ("anthropic", "max_completion_tokens"): "max_tokens", ("anthropic", "max_output_tokens"): "max_tokens",
}


def _other_name(module: Module, api: str, wrong: ast.keyword) -> Changes:
    name = _SAME_THING.get((api, str(wrong.arg)))
    return rename_argument(module, wrong, name) if name else ()


@more("wrong-argument")
def settings_in_another_form(facts: Facts) -> Found:
    """response_format="json", thinking=True, or a class of Pydantic in create()."""
    for call, (module, api) in facts.model_calls.items():
        if api not in _FORMS or _served_elsewhere(module) or not _is_the_real_package(module, call, api):
            continue
        for setting in call.keywords:
            value = setting.value
            if setting.arg == "output_format" and dotted(call.func).endswith("messages.create") and not (
                isinstance(value, ast.Name) and _is_a_form(facts, value.id) or facts.project.pins_old("anthropic")
            ):
                yield (
                    module, setting, "`create` doesn't take `output_format`",
                    "It's a part of `output_config` now. Python stops here with a TypeError.",
                    'Write `output_config={"format": ...}`, with the same thing in it.',
                    () if keyword(call, "output_config") else (
                        *wrap(module, value, '{"format": ', "}"), *rename_argument(module, setting, "output_config"),
                    ),
                )
            elif setting.arg in ("response_format", "text_format", "output_format") and isinstance(value, ast.Name):
                if dotted(call.func).endswith(".create") and _is_a_form(facts, value.id):
                    parse = dotted(call.func).removesuffix(".create") + ".parse"
                    name = {"chat": "response_format", "responses": "text_format"}.get(api, "output_format")
                    yield (
                        module, setting, "`create` doesn't take a class",
                        f"Only `parse` can turn `{value.id}` into a form for the reply. Python stops here with a "
                        "TypeError.",
                        f"Write `{parse}(..., {name}={value.id})`.",
                    )
            elif api == "anthropic" and setting.arg == "stop_sequences" and const_str(value) is not None:
                yield (
                    module, setting, "`stop_sequences` has to be a list", "The request is refused with a 400 error.",
                    f"Write `stop_sequences=[{ast.unparse(value)}]`.", wrap(module, value, "[", "]"),
                )
            elif api == "anthropic" and setting.arg == "system" and isinstance(value, ast.Dict) and (
                "content" in dict_items(value)
            ):
                text = dict_items(value)["content"]
                yield (
                    module, setting, "`system` takes the text itself, and not a message",
                    "The request is refused with a 400 error.",
                    "Give it only the text: `system=\"You are...\"`.", keep(module, value, inside=text),
                )
            elif setting.arg in _FORMS[api] and isinstance(value, ast.Constant) and value.value not in (None, False):
                right = _FORMS[api][setting.arg]
                if setting.arg == "reasoning" and isinstance(value.value, str):
                    right = f'{{"effort": "{value.value}"}}'
                yield (
                    module, setting, f"`{setting.arg}` has to be a dict here",
                    "The request is refused with a 400 error.",
                    f"Write `{setting.arg}={right}`."
                    + (" OpenAI also wants the word JSON in your message." if "json_object" in right else ""),
                    () if "json_object" in right else swap(module, value, right),
                )


_FORMS = {
    "chat": {"response_format": '{"type": "json_object"}'},
    "responses": {"reasoning": '{"effort": "low"}', "text": '{"format": {"type": "json_object"}}'},
    "anthropic": {"thinking": '{"type": "adaptive"}', "output_config": '{"effort": "low"}'},
}


def _is_a_form(facts: Facts, name: str) -> bool:
    """Is this a class of the project that is made with Pydantic?"""
    return any(
        node.name == name and any(dotted(base).split(".")[-1] == "BaseModel" for base in node.bases)
        for module in facts.project.modules for node in module.of(ast.ClassDef)
    )


@more("wrong-argument")
def gemini_chat_settings(facts: Facts) -> Found:
    """client.chats.create(model=..., tools=[...]), where everything goes in config."""
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "google" in module.imports else ():
            name = dotted(call.func)
            wrong = next((k for k in call.keywords if k.arg in _REFUSED["gemini"]), None)
            if wrong is not None and re.search(r"(^|\.)chats\.create$", name):
                right = "`history`" if wrong.arg == "messages" else _REFUSED["gemini"][str(wrong.arg)]
                if right == "`contents`":
                    right = "`chat.send_message(...)`"
                yield (
                    module, wrong, f"`{name}` doesn't take `{wrong.arg}`",
                    "Python stops here with a TypeError.", f"Use {right} instead.",
                )


@more("wrong-argument")
def tool_choice(facts: Facts) -> Found:
    """tool_choice="get_weather", where each service has its own way to say which tool."""
    for call, (module, api) in facts.model_calls.items():
        choice = keyword(call, "tool_choice")
        if choice is None or api not in ("chat", "responses", "anthropic") or _served_elsewhere(module) or (
            not _is_the_real_package(module, call, api)
        ):
            continue
        word = const_str(choice)
        kind = const_str(dict_items(choice).get("type")) if isinstance(choice, ast.Dict) else None
        if api == "anthropic":
            if word is None and kind not in ("function", "required"):
                continue
            fix = f'`tool_choice={{"type": "{word}"}}`' if word in ("auto", "none") else ""
            fix = f"Write {fix}." if fix else (
                "Delete `tool_choice`, and say in the prompt which tool to use and when. The newest Claude models "
                "can't be forced to use a tool."
            )
        elif word is not None and word not in ("auto", "none", "required"):
            named = f'"name": "{word}"'
            fix = 'Write `"required"`.' if word == "any" else 'Write `tool_choice={"type": "function", %s}`.' % (
                f'"function": {{{named}}}' if api == "chat" else named
            )
        else:
            continue
        yield (
            module, choice, f"{_SERVICE[api]} doesn't take this `tool_choice`",
            "It's written in a way this service doesn't know, so the request is refused with a 400 error.", fix,
        )


@rule("wrong-tool-shape", "breaks", "A tool or its result is written in a way that this AI service refuses.")
def wrong_tool_shape(facts: Facts) -> Found:
    for call, (module, api) in facts.model_calls.items():
        if api not in ("chat", "responses", "anthropic") or not _is_the_real_package(module, call, api):
            continue
        for tool in _tools_given(module, call):
            items = dict_items(tool)
            nested, kind = "function" in items, const_str(items.get("type"))
            title, fix = "", ""
            inside = items.get("function")
            name = const_str(dict_items(inside).get("name") if isinstance(inside, ast.Dict) else items.get("name"))
            if name is not None and not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
                yield (
                    module, tool, f"`{name}` can't be the name of a tool",
                    "Only letters, digits, `_` and `-` are allowed in it, so the request is refused with a 400 error.",
                    f"Call it `{re.sub(r'[^a-zA-Z0-9_-]+', '_', name).strip('_') or 'my_tool'}`, here and where you "
                    "run it.",
                )
                break
            if api == "anthropic" and (nested or "parameters" in items and "input_schema" not in items):
                title = "Claude wants tools in another shape"
                fix = '`{"name": ..., "description": ..., "input_schema": {...}}`'
            elif api == "chat" and not nested and ("input_schema" in items or "parameters" in items):
                title = "This tool isn't in the shape that `chat.completions` wants"
                fix = '`{"type": "function", "function": {"name": ..., "description": ..., "parameters": {...}}}`'
            elif api == "responses" and (nested or "input_schema" in items and kind is None):
                title = "This tool isn't in the shape that `responses` wants"
                fix = '`{"type": "function", "name": ..., "description": ..., "parameters": {...}}`'
            if title:
                other = "the shape for another AI service" if api == "anthropic" or "input_schema" in items else (
                    "the shape for OpenAI's `chat.completions`" if nested else "the shape for OpenAI's `responses`"
                )
                yield (
                    module, tool, title, f"It has {other}, so the request is refused with a 400 error.",
                    f"Write it like this: {fix}.",
                )
                break


    for answer, module in facts.result_dicts.items():
        yield from _result_shape(facts, module, answer)


def _result_shape(facts: Facts, module: Module, answer: ast.Dict) -> Found:
    """A tool result that is added to the conversation in the shape for another AI service."""
    kind = const_str(dict_items(answer).get("type")) or "tool"
    id_ = dict_items(answer).get("call_id")
    if kind == "function_call_output" and isinstance(id_, ast.Attribute) and id_.attr == "id":
        if _kind(facts, module, id_.value) == "responses item":
            owner = ast.unparse(id_.value)
            yield (
                module, answer, "This tool result has the wrong id",
                f"A tool call from `responses` has two. `{owner}.id` is the id of the item, and OpenAI looks for the "
                "other one, so it refuses the request.",
                f'Use `"call_id": {owner}.call_id`.',
            )
            return
    around = module.parents.get(answer)
    if kind == "tool_result" and isinstance(around, ast.List) and "anthropic" in {
        api for m, api in facts.model_calls.values() if m is module
    }:
        first = around.elts[0]
        if isinstance(first, ast.Dict) and const_str(dict_items(first).get("type")) == "text":
            yield (
                module, first, "Text comes before the tool result",
                "Claude wants the results first in the message. With text before them, the request is refused with a "
                "400 error.",
                "Put the text after the last tool result.",
            )
            return
    call = next((a for a in module.ancestors(answer) if isinstance(a, ast.Call)), None)
    if call is None or not isinstance(call.func, ast.Attribute) or call.func.attr not in ("append", "extend"):
        return
    target = dotted(call.func.value)
    sent = [
        (c, api) for c, (m, api) in facts.model_calls.items()
        if m is module and (list_ := _sent(facts, c)) is not None and _is_or_extends(list_, target)
        and (target.startswith("self.") or module.scope_of(c) is module.scope_of(call))
    ]
    wanted = {"anthropic": "tool_result", "chat": "tool", "responses": "function_call_output"}
    apis = {api if _is_the_real_package(module, c, api) else "" for c, api in sent}
    api = apis.pop() if len(apis) == 1 else ""
    if api in wanted and wanted[api] != kind:
        yield (
            module, answer, f"{_SERVICE[api]} wants tool results in another shape",
            "This is how another AI service takes them. Here the request is refused with a 400 error.",
            f"Write it like this: {_RESULTS[api]}.",
        )


_RESULTS = {
    "anthropic": '`{"role": "user", "content": [{"type": "tool_result", "tool_use_id": block.id, "content": text}]}`',
    "chat": '`{"role": "tool", "tool_call_id": call.id, "content": text}`',
    "responses": '`{"type": "function_call_output", "call_id": item.call_id, "output": text}`',
}


def _tools_given(module: Module, call: ast.Call) -> list[ast.Dict]:
    value = keyword(call, "tools")
    if isinstance(value, ast.Name):
        found = assigned(module.scope_of(call), value.id) or assigned(module.tree, value.id)
        value = found[0] if len(found) == 1 else None
    if not isinstance(value, ast.List):
        return []
    given: list[ast.Dict] = []
    for tool in value.elts:
        if isinstance(tool, ast.Name):
            tool = (assigned(module.scope_of(call), tool.id) or assigned(module.tree, tool.id) or [tool])[0]
        if isinstance(tool, ast.Dict) and not has_spread(tool):
            given.append(tool)
    return given


@rule("reply-saved-twice", "breaks", "The model's message is saved again for every tool call in it.")
def reply_saved_twice(facts: Facts) -> Found:
    for module, loop in _reads(facts, ast.For, ast.AsyncFor):
        assert isinstance(loop, (ast.For, ast.AsyncFor))
        kind = _kind(facts, module, loop.iter)
        if kind not in ("chat calls", "anthropic parts") or any(isinstance(n, ast.Break) for n in walk_here(loop)):
            continue
        over = loop.iter.values[0] if isinstance(loop.iter, ast.BoolOp) else loop.iter  # message.tool_calls or []
        source = over.value if isinstance(over, ast.Attribute) else None
        if source is None:
            continue
        steps = list(loop.body)
        for step in steps:
            if isinstance(step, ast.If) and dotted(loop.target) in {dotted(n) for n in ast.walk(step.test)}:
                steps += step.body
            call = step.value if isinstance(step, ast.Expr) else None
            if not isinstance(call, ast.Call) or not call.args or not dotted(call.func).endswith(".append"):
                continue
            saved = call.args[0]
            if kind == "anthropic parts" and isinstance(saved, ast.Dict):
                saved = dict_items(saved).get("content", saved)
                same = ast.dump(saved) == ast.dump(over)
            else:
                same = ast.dump(saved) == ast.dump(source)
            if same:
                yield (
                    module, step, "The model's message is saved once for each tool call",
                    "When the model asks for two tools, its message ends up in the conversation twice, with one answer "
                    "after each. The API wants all the answers right after it, and refuses the request.",
                    "Move this line above the loop, so the message is saved once.",
                )
                break
