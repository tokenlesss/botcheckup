"""Checks for messages that are written in a way the AI service refuses."""

from __future__ import annotations

import ast
from collections.abc import Iterator

from ._facts import (
    FUNCTIONS,
    Facts,
    assigned,
    const_str,
    dict_items,
    dotted,
    has_spread,
    origin,
    uses_langchain,
)
from ._mixups import _is_the_real_package, _kind
from ._project import FunctionNode, Module
from ._rules import Found, _sent, more, rule

_ROLES = {
    "chat": ("system", "developer", "user", "assistant", "tool", "function"),
    "responses": ("system", "developer", "user", "assistant"),
    "anthropic": ("user", "assistant", "system"),
    "ollama": ("system", "user", "assistant", "tool"),
    "gemini": ("user", "model", "tool", "function"),
    "langchain": ("system", "developer", "user", "human", "assistant", "ai", "tool", "function", "remove"),
}
_NAMES = {"chat": "OpenAI", "responses": "OpenAI", "anthropic": "Claude", "ollama": "Ollama", "gemini": "Gemini",
          "langchain": "LangChain"}
_REFUSES = {
    "chat": "The request is refused with a 400 error.",
    "responses": "The request is refused with a 400 error.",
    "anthropic": "The request is refused with a 400 error.",
    "ollama": "The `ollama` package stops here with an error.",
    "gemini": "The `google-genai` package stops here with a ValidationError.",
    "langchain": "LangChain stops here with a ValueError.",
}
_THE_MODEL = {"ai", "bot", "model", "assistant", "chatbot", "gpt", "chatgpt", "claude", "gemini", "llm", "agent"}
_THE_PERSON = {"human", "person", "me", "customer", "client", "you"}
_OTHER_TEXT_KEYS = ("text", "message", "parts", "msg", "value", "body", "prompt", "contents")
_GIVES_TEXT = {"strip", "lstrip", "rstrip", "lower", "upper", "format", "join", "replace", "title", "capitalize"}


@rule("wrong-message", "breaks", "A message is written in a way that this AI service refuses.")
def wrong_message(facts: Facts) -> Found:
    told = set()
    for module, call, api, sent in _conversations(facts):
        for node, title, why, fix in _problems(facts, module, call, api, sent):
            if (module, title) not in told:
                told.add((module, title))
                yield module, node, title, why, fix


def _conversations(facts: Facts) -> Iterator[tuple[Module, ast.Call, str, ast.expr]]:
    """What is sent to a model: the call, the kind of service, and the messages."""
    for call, (module, api) in facts.model_calls.items():
        real = uses_langchain(module) if api == "langchain" else _is_the_real_package(module, call, api)
        if api in _ROLES and real and (sent := _sent(facts, call)) is not None:
            yield module, call, api, sent
    for module in facts.project.modules:
        if not uses_langchain(module):
            continue
        for call in module.of(ast.Call):
            way = call.func.attr if isinstance(call.func, ast.Attribute) else ""
            first = call.args[0] if call.args else None
            if way in ("invoke", "ainvoke", "stream", "astream") and isinstance(first, ast.Dict):  # an agent
                if isinstance(messages := dict_items(first).get("messages"), (ast.List, ast.Name)):
                    yield module, call, "langchain", messages


def _problems(
    facts: Facts, module: Module, call: ast.Call, api: str, sent: ast.expr
) -> Iterator[tuple[ast.AST, str, str, str]]:
    who = _NAMES[api]
    place = next((k.arg for k in call.keywords if k.value is sent), None) or "messages"
    one = _one_value(module, sent)
    if api in ("chat", "anthropic", "ollama") and _is_text(module, sent):
        yield (
            sent, f"`{place}` is only text here", f"It has to be a list of messages. {_REFUSES[api]}",
            f'Write `{place}=[{{"role": "user", "content": {_short(sent)}}}]`.',
        )
        return
    if api != "gemini" and isinstance(one, ast.Dict) and {"role", "content"} <= set(dict_items(one)):
        yield (
            sent, "This is one message, and not a list", f"{who} wants a list, also for one message. {_REFUSES[api]}",
            f"Put square brackets around it: `[{_short(sent)}]`.",
        )
        return
    first, others = _messages(module, sent)
    for message in [*first, *others]:
        if api in ("chat", "anthropic", "responses", "ollama") and _is_text(module, message):
            yield (
                message, "This message is only text", f"{who} also needs to know whose message it is. {_REFUSES[api]}",
                f'Write `{{"role": "user", "content": {_short(message)}}}`.',
            )
        elif isinstance(message, ast.Dict) and not has_spread(message) and message not in facts.result_dicts:
            yield from _one_message(module, api, message, bool(first) and message is first[0])
        elif api == "langchain" and isinstance(message, ast.Tuple) and len(message.elts) == 2:
            yield from _wrong_role(api, message, const_str(message.elts[0]))


def _one_message(
    module: Module, api: str, message: ast.Dict, is_first: bool
) -> Iterator[tuple[ast.AST, str, str, str]]:
    items = dict_items(message)
    role = const_str(items.get("role"))
    if role is None:
        return
    if api == "anthropic" and role == "system" and is_first:
        yield (
            message, "Claude's instructions don't go in the first message",
            f"A conversation with Claude has to start with the user. {_REFUSES[api]}",
            "Take this message out, and give its text to the call as `system=...`.",
        )
    yield from _wrong_role(api, message, role)
    if api == "gemini":
        parts = items.get("parts")
        words = parts.elts if isinstance(parts, ast.List) else [parts] if parts is not None else []
        text_key = next((key for key in ("content", "text", "message") if key in items), "")
        if parts is None and text_key:
            text = _short(items[text_key])
        elif text_part := next((part for part in words if _is_text(module, part)), None):
            text = _short(text_part)
        else:
            return
        yield (
            message, "Gemini wants the text of a message in `parts`",
            f"This is another shape. {_REFUSES[api]}", f'Write `"parts": [{{"text": {text}}}]`.',
        )
    elif "content" not in items and role in ("user", "system", "developer"):
        if other := next((key for key in _OTHER_TEXT_KEYS if key in items), None):
            yield (
                message, f"The text of a message goes in `content`, not in `{other}`",
                "The model gets an empty message this way." if api == "ollama" else _REFUSES[api],
                f'Write `"content": {_short(items[other]) if other != "parts" else "..."}`.',
            )


def _wrong_role(api: str, message: ast.expr, role: str | None) -> Iterator[tuple[ast.AST, str, str, str]]:
    known = _ROLES[api]
    if role is None or role in known or api == "langchain" and role == "placeholder":
        return
    right = "user" if role.lower() in _THE_PERSON else ("model" if api == "gemini" else "assistant") if (
        role.lower() in _THE_MODEL
    ) else role.lower() if role.lower() in known else ""
    if api == "gemini" and role in ("system", "developer"):
        fix = "Take this message out, and give its text as `config={\"system_instruction\": ...}`."
    elif api == "anthropic" and role == "developer":
        fix = "Take this message out, and give its text to the call as `system=...`."
    elif right:
        fix = f'Write `"{right}"`.'
    else:
        fix = "Use one of " + ", ".join(f'`"{name}"`' for name in known[:4]) + "."
    why = {
        "gemini": "Gemini refuses the request with a 400 error.",
        "ollama": "With Qwen 3.5, for one, the whole request fails.",
    }
    yield (
        message, f"{_NAMES[api]} doesn't know the role `{role}`",
        f"The role says whose message it is, in a fixed word. {why.get(api, _REFUSES[api])}", fix,
    )


# A whole reply where a message or its text belongs, and what to write instead. "content": first, append() second.
_AS_TEXT = {"chat": "reply.choices[0].message.content", "responses": "reply.output_text", "anthropic": "reply.content"}
_AS_MESSAGE = {
    "chat": "messages.append(reply.choices[0].message)", "responses": "messages += reply.output",
    "anthropic": 'messages.append({"role": "assistant", "content": reply.content})',
}
_TOO_MUCH = {
    "chat": (
        {"chat reply", "chat choices", "chat choice", "chat message"},
        {"chat reply", "chat choices", "chat choice", "chat text"},
    ),
    "responses": ({"responses reply", "responses items", "responses item"}, {"responses reply", "responses items"}),
    "anthropic": ({"anthropic reply", "anthropic part"}, {"anthropic reply", "anthropic parts", "anthropic part"}),
}


@more("wrong-message")
def whole_reply(facts: Facts) -> Found:
    """{"role": "assistant", "content": reply}, and messages.append(reply)."""
    told = set()
    for module, _, api, sent in _conversations(facts):
        if api not in _TOO_MUCH:
            continue
        first, others = _messages(module, sent)
        for message in [*first, *others]:
            as_text = isinstance(message, ast.Dict)
            value = dict_items(message).get("content") if isinstance(message, ast.Dict) else message
            if value is None or message in facts.result_dicts or value in told:
                continue
            if _kind(facts, module, value) in _TOO_MUCH[api][0 if as_text else 1]:
                told.add(value)
                size = "only the text" if _kind(facts, module, value) == "chat text" else "another part"
                yield (
                    module, value, f"`{_short(value)}` isn't {'the text of a message' if as_text else 'a message'}",
                    f"It's {size} of {_NAMES[api]}'s reply. {_REFUSES[api]}",
                    f'Write `"content": {_AS_TEXT[api]}`.' if as_text else f"Write `{_AS_MESSAGE[api]}`.",
                )


@more("wrong-message")
def too_many_marks(facts: Facts) -> Found:
    """cache_control on every new message, and never taken off the old ones."""
    for module, call, api, sent in _conversations(facts):
        if api != "anthropic" or not isinstance(sent, (ast.Name, ast.Attribute)):
            continue
        marks = [n for n in module.of(ast.Constant) if n.value == "cache_control"]
        if any(not isinstance(p := next(iter(module.ancestors(n)), None), ast.Dict) or n not in p.keys for n in marks):
            continue  # message["cache_control"], or message.pop("cache_control")
        for message in _messages(module, sent)[1]:
            mark = next((n for n in marks if message in module.ancestors(n)), None)
            above = [*module.ancestors(message)]
            if mark is None or not any(isinstance(n, ast.Call) for n in above[:1]):
                continue
            scope = module.scope_of(message)
            home = module.tree if "." in dotted(sent) else _home(module, message, dotted(sent))
            inside = above[: above.index(scope)] if scope in above else above
            if home is scope and not any(isinstance(n, (ast.While, ast.For, ast.AsyncFor)) for n in inside):
                continue
            yield (
                module, mark, "More and more messages get a `cache_control`",
                "Claude takes four in one request. In a longer conversation, the fifth one brings a 400 error.",
                'Take it out of the messages, and give `cache_control={"type": "ephemeral"}` to '
                "`client.messages.create` itself. Then it moves along with the conversation.",
            )
            break


@more("wrong-argument")
def text_for_gemini(facts: Facts) -> Found:
    """types.Part.from_text("Hi"), where it only takes text="Hi"."""
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            if call.args and dotted(call.func).endswith("Part.from_text") and not isinstance(call.args[0], ast.Starred):
                if origin(module, call.func).startswith("google.genai") and not facts.project.pins_old("google-genai"):
                    yield (
                        module, call, "`from_text` needs the name `text`",
                        "It takes no other arguments, so Python stops here with a TypeError.",
                        f"Write `{dotted(call.func)}(text={_short(call.args[0])})`.",
                    )


# ---------------------------------------------------------------- following names

def _short(node: ast.AST) -> str:
    text = ast.unparse(node)
    return text if len(text) <= 40 else "..."


def _home(module: Module, node: ast.AST, name: str) -> ast.AST:
    """The function that a name belongs to, or the file."""
    scope = module.scope_of(node)
    if isinstance(scope, FUNCTIONS) and (name in _parameters(scope) or assigned(scope, name)):
        return scope
    return module.tree


def _parameters(function: FunctionNode) -> dict[str, ast.arg]:
    args = function.args
    return {a.arg: a for a in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg] if a}


def _one_value(module: Module, node: ast.expr, depth: int = 3) -> ast.expr | None:
    """The value itself, or the only one that a name is ever set to."""
    if not isinstance(node, ast.Name):
        return node
    home = _home(module, node, node.id)
    values = assigned(home, node.id)
    if len(values) != 1 or not depth or isinstance(home, FUNCTIONS) and node.id in _parameters(home):
        return None
    return _one_value(module, values[0], depth - 1)


def _is_text(module: Module, node: ast.AST | None, depth: int = 3) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)) and depth:
        return _is_text(module, node.left, depth - 1) or _is_text(module, node.right, depth - 1)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute):
            return node.func.attr in _GIVES_TEXT and _is_text(module, node.func.value, depth)
        return dotted(node.func) in ("input", "str")
    if not isinstance(node, ast.Name) or not depth:
        return False
    home = _home(module, node, node.id)
    values = assigned(home, node.id)
    if isinstance(home, FUNCTIONS) and node.id in _parameters(home):
        if not _is_given_text(module, home, node.id, depth - 1):
            return False
    elif not values:
        return False
    return all(_is_text(module, value, depth - 1) for value in values)


def _is_given_text(module: Module, function: FunctionNode, name: str, depth: int) -> bool:
    """Does the function say that this is text, or does it get text everywhere it's called?"""
    if (says := _parameters(function)[name].annotation) is not None:
        return isinstance(says, ast.Name) and says.id == "str"
    names = [a.arg for a in [*function.args.posonlyargs, *function.args.args] if a.arg not in ("self", "cls")]
    given = [
        next((k.value for k in call.keywords if k.arg == name), None)
        or (call.args[names.index(name)] if name in names and len(call.args) > names.index(name) else None)
        for call in module.of(ast.Call) if dotted(call.func).split(".")[-1] == function.name
    ]
    # chat(question) inside chat(question) says nothing new
    given = [v for v in given if not (isinstance(v, ast.Name) and v.id == name and module.scope_of(v) is function)]
    return bool(given) and all(_is_text(module, value, depth) for value in given)


def _in_session(node: ast.AST) -> str:
    """One name for st.session_state.messages and st.session_state["messages"], or nothing."""
    if isinstance(node, ast.Subscript) and dotted(node.value).endswith("st.session_state"):
        return f"st.session_state.{const_str(node.slice)}" if const_str(node.slice) else ""
    way = dotted(node)
    return way if way.startswith("st.session_state.") and way.count(".") == 2 else ""


def _messages(module: Module, sent: ast.expr) -> tuple[list[ast.expr], list[ast.expr]]:
    """The messages a conversation starts with, and those that are added to it. Nothing when that isn't sure."""
    if isinstance(sent, ast.List):
        first: list[ast.expr] = []
        others: list[ast.expr] = []
        for i, item in enumerate(sent.elts):
            start, more_ = _messages(module, item.value) if isinstance(item, ast.Starred) else ([item], [])
            if i == 0:
                first, others = start, more_
            else:
                others += [*start, *more_]
        return ([] if sent.elts and not first else first), others
    if isinstance(sent, ast.BinOp) and isinstance(sent.op, ast.Add):
        (first, others), (start, more_) = _messages(module, sent.left), _messages(module, sent.right)
        return first, [*others, *start, *more_]
    if isinstance(sent, ast.Name):
        name, home = sent.id, _home(module, sent, sent.id)
        is_given = isinstance(home, FUNCTIONS) and name in _parameters(home)
        values = assigned(home, name)
    elif isinstance(sent, ast.Attribute) and dotted(sent).startswith("self."):
        name, home, is_given = dotted(sent), module.class_of(sent) or module.tree, False
        values = [
            n.value for n in module.of(ast.Assign, ast.AnnAssign) if n.value is not None and module.class_of(n) is home
            and dotted(n.targets[0] if isinstance(n, ast.Assign) else n.target) == name
        ]
    elif name := _in_session(sent):
        home, is_given = module.tree, False
        values = [
            n.value for n in module.of(ast.Assign, ast.AnnAssign) if n.value is not None
            and _in_session(n.targets[0] if isinstance(n, ast.Assign) else n.target) == name
        ]
    else:
        return [], []
    if any(not isinstance(value, ast.List) for value in values):
        return [], []  # made in another way too, so what's added may be turned into something else
    starts = [value.elts for value in values if isinstance(value, ast.List) and value.elts]
    first = [elts[0] for elts in starts if not isinstance(elts[0], ast.Starred)][:1] if not is_given else []
    others = [e for elts in starts for e in elts if not isinstance(e, ast.Starred) and e not in first]
    for node in module.of(ast.Call, ast.AugAssign):
        target = node.func.value if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) else (
            node.target if isinstance(node, ast.AugAssign) else None
        )
        if target is None or (_in_session(target) or dotted(target)) != name:
            continue
        if home is not ((module.class_of(node) or module.tree) if "." in name else _home(module, node, name)):
            continue
        if isinstance(node, ast.AugAssign):
            others += node.value.elts if isinstance(node.value, ast.List) else []
        elif node.args and isinstance(node.func, ast.Attribute):
            if node.func.attr == "append":
                others.append(node.args[0])
            elif node.func.attr == "extend" and isinstance(node.args[0], ast.List):
                others += node.args[0].elts
            elif node.func.attr == "insert" and len(node.args) == 2 and ast.unparse(node.args[0]) == "0":
                first = [node.args[1]]
    return first, [e for e in others if not isinstance(e, ast.Starred)]
