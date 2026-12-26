"""Checks for programs where everyone waits for one answer, can't be stopped, or hide what went wrong."""

from __future__ import annotations

import ast
import re

from ._facts import Facts, assigned, dotted, made_by, origin, walk_here
from ._gaps import _for_telegram
from ._project import FunctionNode, Module
from ._rules import Found, more, rule

# What many people use at the same time, and the decorator that gives it a function
_APPS = {
    "discord", "nextcord", "disnake", "telegram", "aiogram", "pyrogram", "fastapi", "starlette", "quart", "chainlit",
    "slack_bolt", "slack_sdk", "mcp", "fastmcp",
}
_HANDLER = re.compile(
    r"\.(event|listen|command|slash_command|get|post|put|delete|route|websocket|message|message_handler|on_message|tool)$"
)


def _for_everyone(module: Module, function: FunctionNode) -> bool:
    """Does an app run this function for each message or visitor?"""
    if not _APPS & module.imports:
        return False
    if _for_telegram(module, function) or function.name in ("on_message", "on_ready"):
        return True
    return any(_HANDLER.search(dotted(d.func if isinstance(d, ast.Call) else d)) for d in function.decorator_list)


def _together(facts: Facts, module: Module) -> set[ast.AST]:
    """The functions that asyncio.gather should run at the same time."""
    found: set[ast.AST] = set()
    for call in module.of(ast.Call):
        if origin(module, call.func) == "asyncio.gather":
            for inner in [n for a in call.args for n in ast.walk(a) if isinstance(n, ast.Call)]:
                if target := facts.resolve(module, inner.func):
                    found.add(target[1])
    return found


@rule("everyone-waits", "risky", "One slow answer makes everyone else wait.")
def everyone_waits(facts: Facts) -> Found:
    for module in facts.project.modules:
        together = _together(facts, module) if "asyncio" in module.imports else set()
        for function in module.of(ast.AsyncFunctionDef):
            assert isinstance(function, ast.AsyncFunctionDef)
            if function not in together and not _for_everyone(module, function):
                continue
            for call in walk_here(function):
                if not isinstance(call, ast.Call) or isinstance(module.parents.get(call), ast.Await):
                    continue
                if not (fix := _holds_up(facts, module, call)):
                    continue
                slow = "sleeps" if "sleep" in dotted(call.func) else "waits for this"
                what = "it can do nothing else, and nobody else gets an answer."
                if function in together:
                    what = "the others can't start, so they still run one after the other."
                yield (
                    module, call, "Everyone else waits for this line",
                    f"`{function.name}` is async, so that the program can go on with other things. But while it "
                    f"{slow}, {what}", fix,
                )
                break


def _holds_up(facts: Facts, module: Module, call: ast.Call) -> str | None:
    """How to write a call that stops the whole program until it's done, or None when it doesn't."""
    given = ", ".join(ast.unparse(a) for a in [*call.args, *call.keywords])
    aside = f"`await asyncio.to_thread({ast.unparse(call.func)}, {given if len(given) < 60 else '...'})`"
    source = origin(module, call.func)
    if source == "time.sleep":
        return f"Write `await asyncio.sleep({given})`."
    if re.fullmatch(r"requests\.(get|post|put|delete|patch|head|request)|urllib\.request\.urlopen", source):
        return f"Write {aside}, which waits in another thread."
    if call in facts.model_calls:
        return _other_client(module, call, aside)
    target = facts.resolve(module, call.func)
    if target and target[1] in facts.callers and isinstance(target[1], ast.FunctionDef):
        if any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in walk_here(target[1])):
            return None
        return f"Write {aside}, which waits in another thread."
    return None


def _other_client(module: Module, call: ast.Call, aside: str) -> str | None:
    chain = dotted(call.func).split(".")
    if chain[-1] == "invoke":
        return f"Write `await {'.'.join(chain[:-1])}.ainvoke(...)`."
    if chain in (["litellm", "completion"], ["completion"]):
        return f"Write `await {'.'.join([*chain[:-1], 'acompletion'])}(...)`."
    if chain == ["ollama", "chat"]:
        return "Write `await ollama.AsyncClient().chat(...)`."
    if chain[-1] == "stream" or "aio" in chain:
        return None
    values = assigned(module.scope_of(call), chain[0]) or assigned(module.tree, chain[0])
    makers = [maker for v in values for maker in (made_by(module, v) if isinstance(v, ast.Call) else [""])]
    if len(makers) != 1 or makers[0] not in ("OpenAI", "Anthropic", "AzureOpenAI", "Client"):
        return None
    if makers[0] == "Client":
        if "google" not in module.imports:
            return None
        return f"Write `await {'.'.join([chain[0], 'aio', *chain[1:]])}(...)`."
    return f"Use `Async{makers[0]}()` for `{chain[0]}`, and write `await {dotted(call.func)}(...)`."


@more("wrong-reply")
def nothing_to_wait_for(facts: Facts) -> Found:
    """await client.responses.create(...), with the client that isn't async"""
    for call, (module, _) in facts.model_calls.items():
        if isinstance(module.parents.get(call), ast.Await) and (fix := _other_client(module, call, "")):
            yield (
                module, call, "`await` doesn't work on this AI call",
                f"`{dotted(call.func)}` isn't async: it gives the reply itself, and not something to wait for. Python "
                "makes the call, you pay for it, and then it stops with a TypeError.", fix,
            )


# ---------------------------------------------------------------- errors

def _asks(facts: Facts, module: Module, steps: list[ast.stmt]) -> bool:
    for call in [n for step in steps for n in [step, *walk_here(step)] if isinstance(n, ast.Call)]:
        if call in facts.model_calls or (target := facts.resolve(module, call.func)) and target[1] in facts.callers:
            return True
    return False


@more("endless-loop")
def cannot_be_stopped(facts: Facts) -> Found:
    """while True: try: ... except: print("Something went wrong")"""
    for module in facts.project.modules if facts.model_calls or facts.agents else ():
        for loop in module.of(ast.While):
            assert isinstance(loop, ast.While)
            if not (isinstance(loop.test, ast.Constant) and loop.test.value):
                continue
            for attempt in walk_here(loop):
                if not isinstance(attempt, ast.Try) or not _asks(facts, module, attempt.body):
                    continue
                last = attempt.handlers[-1] if attempt.handlers else None
                named = {dotted(n) for h in attempt.handlers[:-1] if h.type for n in ast.walk(h.type)}
                if last is None or {"KeyboardInterrupt", "SystemExit", "BaseException"} & named:
                    continue
                if last.type is not None and dotted(last.type) != "BaseException" or _ends(last):
                    continue
                inside = {id(n) for step in attempt.body for n in ast.walk(step)}
                if any(isinstance(n, ast.Call) and id(n) not in inside and _WAITS_FOR_YOU.search(dotted(n.func))
                       for n in ast.walk(loop)):
                    continue  # Ctrl+C works there
                written = "`except:`" if last.type is None else "`except BaseException`"
                yield (
                    module, last, "Ctrl+C doesn't stop this loop",
                    f"{written} catches everything, and Ctrl+C too. So the loop goes on, and keeps costing money, "
                    "until you close the window.",
                    "Write `except Exception:`. It catches errors, and lets Ctrl+C through.",
                )
                break


_WAITS_FOR_YOU = re.compile(r"(^|[._])(input|prompt|ask|listen|read_?line|get_message)\w*$", re.I)


def _ends(handler: ast.ExceptHandler) -> bool:
    return any(
        isinstance(n, (ast.Break, ast.Return, ast.Raise))
        or isinstance(n, ast.Call) and dotted(n.func).split(".")[-1] in ("exit", "_exit", "quit")
        for n in walk_here(handler)
    )


@rule("hidden-error", "tip", "When an AI call fails, nothing says why.")
def hidden_error(facts: Facts) -> Found:
    for module in facts.project.modules if facts.model_calls else ():
        for attempt in module.of(ast.Try):
            assert isinstance(attempt, ast.Try)
            for handler in attempt.handlers:
                if handler.type is not None and dotted(handler.type).split(".")[-1] not in _ALL_ERRORS:
                    continue
                if len(handler.body) != 1 or not _says_nothing(handler.body[0]):
                    continue
                if not _asks(facts, module, attempt.body):
                    continue
                if any("#" in line for line in module.lines[handler.lineno - 1:handler.body[0].lineno]):
                    continue  # somebody thought about it
                line = 'print(f"The AI call failed: {error}")'
                again = "" if isinstance(handler.body[0], ast.Pass) else ", above the line that's there now"
                yield (
                    module, handler, "When this AI call fails, nobody hears why",
                    "A wrong key, no money left, a model that's gone: they all end here without a word. The agent just "
                    "seems to do nothing.", f"Write `except Exception as error:`, and `{line}` under it{again}.",
                )


_ALL_ERRORS = {"Exception", "BaseException", "APIError", "OpenAIError", "AnthropicError", "APIStatusError"}


def _says_nothing(step: ast.stmt) -> bool:
    if isinstance(step, ast.Return):
        value = step.value
        if isinstance(value, ast.Constant):
            return value.value in (None, "")
        return value is None or ast.unparse(value) in ("[]", "{}", "()")
    return isinstance(step, ast.Pass)


