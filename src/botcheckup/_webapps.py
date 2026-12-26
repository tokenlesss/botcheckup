"""Checks for the app around an agent: Streamlit, Gradio and Discord, saved chats, and instructions nobody sends."""

from __future__ import annotations

import ast
import re

from ._facts import FUNCTIONS, Facts, assigned, const_str, dict_items, dotted, keyword, names_in, origin, walk_here
from ._mixups import _asks_what_it_is, _kind
from ._project import Module
from ._rules import Found, _sent, _starts_fresh, more, rule

_LOOPS = (ast.For, ast.AsyncFor, ast.While)


def _added(scope: ast.AST, name: str) -> list[ast.Call]:
    """Every name.append(...) in a scope."""
    return [
        n for n in walk_here(scope)
        if isinstance(n, ast.Call) and n.args and isinstance(n.func, ast.Attribute) and n.func.attr == "append"
        and dotted(n.func.value) == name
    ]


@more("memory-wiped")
def streamlit_starts_again(facts: Facts) -> Found:
    """messages = [] in a Streamlit app, which runs from the top after every click."""
    for call, (module, _) in facts.model_calls.items():
        sent = _sent(facts, call)
        if "streamlit" not in module.imports or not isinstance(sent, ast.Name):
            continue
        if module.scope_of(call) is not module.tree or any(isinstance(a, _LOOPS) for a in module.ancestors(call)):
            continue
        name, made = sent.id, assigned(module.tree, sent.id)
        if len(made) != 1 or not isinstance(made[0], ast.List):
            continue
        if not any(added.lineno > call.lineno for added in _added(module.tree, name)):
            continue  # one question, and nothing to remember
        if any(
            isinstance(n, ast.stmt) and not isinstance(n, (ast.If, ast.With, ast.For)) and name in names_in(n)
            and "session_state" in ast.unparse(n) for n in walk_here(module.tree)
        ):
            continue
        yield (
            module, made[0], f"Streamlit empties `{name}` after every message",
            f"It runs the whole file again each time someone writes or clicks. So `{name}` starts over, and the model "
            "never sees what was said before.",
            'Keep the list in `st.session_state`: `if "messages" not in st.session_state: '
            f'st.session_state.messages = []`, and then `{name} = st.session_state.messages`.',
        )
        return


@more("no-memory")
def gradio_history(facts: Facts) -> Found:
    """gr.ChatInterface(chat), where chat(message, history) doesn't look at the history."""
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "gradio" in module.imports else ():
            if origin(module, call.func) != "gradio.ChatInterface":
                continue
            given = call.args[0] if call.args else keyword(call, "fn")
            target = facts.resolve(module, given) if given is not None else None
            if target is None or len(target[1].args.args) < 2:
                continue
            history = target[1].args.args[1].arg
            asks = [n for n in walk_here(target[1]) if isinstance(n, ast.Call) and n in facts.model_calls]
            if len(asks) != 1 or history.startswith("_") or any(
                isinstance(n, ast.Name) and n.id == history for n in ast.walk(target[1])
            ):
                continue
            if _starts_fresh(facts, target[0], asks[0], target[1]):
                yield (
                    target[0], target[1], "This chat forgets what was said before",
                    f"Gradio gives your function the earlier messages in `{history}`, but it doesn't send them. \"Make "
                    'it shorter" means nothing to the model.',
                    f'Send them too: `messages=[*({{"role": m["role"], "content": m["content"]}} for m in {history}), '
                    '{"role": "user", "content": ' + target[1].args.args[0].arg + "}]`.",
                )


_KNOWS_ITS_OWN = re.compile(r"\b(author|bot|webhook_id|startswith|(raw_)?mentions|mentioned_in|process_commands)\b")


@more("endless-loop")
def answers_itself(facts: Facts) -> Found:
    """A Discord bot that answers every message, so its own too."""
    for module in facts.project.modules:
        for function in module.of(ast.AsyncFunctionDef) if "discord" in module.imports else ():
            if function.name != "on_message" or not facts.calls_model(module, function):
                continue
            body = "\n".join(ast.unparse(line) for line in function.body)
            if _KNOWS_ITS_OWN.search(body) or not re.search(r"\.(send|reply)\(", body):
                continue
            words = [a.arg for a in function.args.args if a.arg != "self"]
            made = [dotted(d.func if isinstance(d, ast.Call) else d) for d in function.decorator_list]
            owner = made[0].split(".")[0] if made else "self"
            yield (
                module, function, "This bot answers itself",
                "Discord also tells a bot about the messages it wrote itself. It answers those too, and then that "
                "answer, and never stops. You pay for every one.",
                f"Make this the first line: `if {words[0] if words else 'message'}.author == {owner}.user: return`.",
            )


@more("shared-memory")
def list_of_the_class(facts: Facts) -> Found:
    """class Agent: messages = [], which is one list for every agent."""
    done: set[tuple[ast.AST, str]] = set()
    for call, (module, _) in facts.model_calls.items():
        name, owner = dotted(_sent(facts, call) or call.func), module.class_of(call)
        if owner is None or not re.fullmatch(r"self\.\w+", name) or (owner, name) in done:
            continue
        done.add((owner, name))
        made = [v for v in assigned(owner, name[5:]) if isinstance(v, ast.List)]
        if not made or owner.bases or owner.keywords or owner.decorator_list:
            continue  # a base such as Pydantic's can give each object its own list
        inside = list(ast.walk(owner))
        if any(isinstance(n, ast.Attribute) and dotted(n) == name and isinstance(n.ctx, ast.Store) for n in inside):
            continue
        if any(isinstance(n, ast.Call) and dotted(n.func) in (f"{name}.append", f"{name}.extend") for n in inside):
            yield (
                module, made[0], f"Every `{owner.name}` has the same conversation",
                "Python makes this list once, for the class. If you make two of them, both add to it, and the model "
                "mixes the two up.",
                f"Delete this line, and write `{name} = []` in `__init__`.",
            )


@more("wrong-reply")
def objects_among_the_messages(facts: Facts) -> Found:
    """messages.append(reply.choices[0].message), and then message["content"] or json.dump(messages, file)."""
    for module in dict.fromkeys(module for module, _ in facts.model_calls.values()):
        for scope in module.scopes:
            lists = [
                dotted(n.func.value) for n in walk_here(scope)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "append"
            ]
            for name in filter(None, dict.fromkeys(lists)):
                if objects := [c for c in _added(scope, name) if _object_in(facts, module, c.args[0])]:
                    yield from _read_as_dicts(facts, module, scope, name, objects)


def _object_in(facts: Facts, module: Module, added: ast.AST) -> str | None:
    """What kind of object of the package this message is or holds."""
    if isinstance(added, ast.Dict):
        content = dict_items(added).get("content")
        return "anthropic parts" if content is not None and _kind(facts, module, content) == "anthropic parts" else None
    return "chat message" if _kind(facts, module, added) == "chat message" else None


def _read_as_dicts(
    facts: Facts, module: Module, scope: ast.AST, name: str, objects: list[ast.Call],
) -> Found:
    first, kind = objects[0], _object_in(facts, module, objects[0].args[0])

    def later(node: ast.AST) -> bool:
        """Can this run once the object is in the list?"""
        around = {a for a in module.ancestors(first) if isinstance(a, _LOOPS)}
        return getattr(node, "lineno", 0) > first.lineno or bool(around & set(module.ancestors(node)))

    for node in walk_here(scope):
        if isinstance(node, ast.Call) and dotted(node.func) in ("json.dump", "json.dumps") and node.args:
            if dotted(node.args[0]) == name and later(node) and keyword(node, "default", "cls") is None and not (
                any(isinstance(a, ast.Try) for a in module.ancestors(node))
            ):
                added = ast.unparse(first.args[0])
                yield (
                    module, node, f"`{name}` holds something that can't be written as JSON",
                    "The model's messages in it are objects of the package, and not dicts. Python stops here with a "
                    "TypeError.",
                    f"Add them as dicts: `{name}.append({added}.to_dict())`." if kind == "chat message" else
                    'Add them as dicts: `"content": [part.to_dict() for part in reply.content]`.',
                )
                return
        if kind != "chat message" or not isinstance(node, ast.Subscript) or const_str(node.slice) is None:
            continue
        if not isinstance(node.ctx, ast.Load) or not later(node) or _asks_what_it_is(module, node.value):
            continue
        if _is_the_object(module, scope, name, node.value, first):
            key = const_str(node.slice)
            yield (
                module, node, "The model's messages aren't dicts",
                f"`{name}` also holds objects of the package, which the model's messages are. Python stops here with a "
                "TypeError when it comes to one.",
                f"Add them as dicts: `{name}.append({ast.unparse(first.args[0])}.to_dict())`."
                if isinstance(node.value, ast.Name) else f"Use a dot: `{ast.unparse(node.value)}.{key}`.",
            )
            return


def _is_the_object(module: Module, scope: ast.AST, name: str, read: ast.AST, first: ast.Call) -> bool:
    """Is this m in `for m in messages`, or messages[-1] after a loop that ends on the model's message?"""
    if isinstance(read, ast.Name):
        for parent in module.ancestors(read):
            if isinstance(parent, ast.For) and isinstance(parent.target, ast.Name) and parent.target.id == read.id:
                return dotted(parent.iter) == name
            if isinstance(parent, (ast.ListComp, ast.GeneratorExp)) and len(parent.generators) == 1:
                part = parent.generators[0]
                if isinstance(part.target, ast.Name) and part.target.id == read.id:
                    return dotted(part.iter) == name and not part.ifs
        return False
    if not isinstance(read, ast.Subscript) or dotted(read.value) != name or ast.unparse(read.slice) != "-1":
        return False
    loops = {a for a in module.ancestors(first) if isinstance(a, _LOOPS)}
    if loops & set(module.ancestors(read)):
        return False
    return not any(c.lineno > first.lineno and not loops & set(module.ancestors(c)) for c in _added(scope, name))


_INSTRUCTIONS = re.compile(
    r"_?(SYSTEM(_?(PROMPT|MESSAGE|MSG|INSTRUCTIONS?|TEXT))?|AGENT_?(PROMPT|INSTRUCTIONS?)|INSTRUCTIONS?)", re.I
)


@rule("unused-prompt", "breaks", "The instructions for the model are written down, but never sent.")
def unused_prompt(facts: Facts) -> Found:
    asking = dict.fromkeys(module for module, _ in facts.model_calls.values())
    if not asking or facts.finds_by_name:
        return
    used: set[str] = set()
    for module in facts.project.modules:
        exported = assigned(module.tree, "__all__")
        used.update(str(n.value) for v in exported for n in ast.walk(v) if isinstance(n, ast.Constant))
        for node in module.of(ast.Name, ast.Attribute, ast.ImportFrom):
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Store):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                used.add(node.attr)
            elif isinstance(node, ast.ImportFrom):
                used.update(alias.name for alias in node.names)
    for module in asking:
        if {"locals", "globals", "vars", "*"} & used:
            continue
        for node in module.of(ast.Assign):
            target = node.targets[0]
            if len(node.targets) != 1 or not isinstance(target, ast.Name) or target.id in used:
                continue
            if module.class_of(node) and not isinstance(module.scope_of(node), FUNCTIONS):
                continue  # a part of a class can be read from outside
            text = node.value if not isinstance(node.value, ast.Call) else None
            words = const_str(text) or (ast.unparse(text) if isinstance(text, ast.JoinedStr) else "")
            if _INSTRUCTIONS.fullmatch(target.id) and len(words.split()) >= 3:
                yield (
                    module, node, f"`{target.id}` never reaches the model",
                    "You wrote down how the model should behave, but nothing sends it. The model answers without "
                    "knowing any of this.",
                    _HOW_TO_SEND.get(
                        next(api for m, api in facts.model_calls.values() if m is module),
                        "Send it along with each question.",
                    ).replace("NAME", target.id),
                )


_HOW_TO_SEND = {
    "anthropic": "Add `system=NAME` to `client.messages.create(...)`.",
    "chat": 'Make it the first message: `{"role": "system", "content": NAME}`.',
    "ollama": 'Make it the first message: `{"role": "system", "content": NAME}`.',
    "responses": "Add `instructions=NAME` to `client.responses.create(...)`.",
    "gemini": "Add `config=types.GenerateContentConfig(system_instruction=NAME)` to the call.",
    "langchain": 'Make it the first message: `("system", NAME)`.',
}
