"""Checks for tools made with a framework, by the rules of that framework. Each was tried with the real package."""

from __future__ import annotations

import ast
import re

from . import _mixups as _mixups  # has one of the checks that get more to look for here
from ._changes import Changes, keep
from ._facts import (
    FUNCTIONS,
    Facts,
    assigned,
    const_str,
    dotted,
    keyword,
    origin,
    tool_kit,
    uses_langchain,
    walk_here,
)
from ._project import FunctionNode, Module
from ._rules import Found, _guarded, _never_awaited, more, rule

_KITS = {
    "langchain": "LangChain", "langgraph": "LangGraph", "crewai": "CrewAI", "smolagents": "smolagents",
    "agents": "The OpenAI Agents SDK", "pydantic_ai": "Pydantic AI", "strands": "Strands",
    "google": "Google's agent kit (ADK)",
}
_ADK_AGENT = "google.adk.Agent"
_WORDS = 'Write what it does in a text between `"""` on the first line of the function.'


def made_with(module: Module, call: ast.Call) -> str:
    """The class or function a call makes something with, by its full name: "pydantic_ai.Agent"."""
    maker = origin(module, call.func)
    return _ADK_AGENT if re.fullmatch(r"google\.adk(\.\w+)*\.(Llm)?Agent", maker) else maker


@rule("refused-tool", "breaks", "A tool is made or called in a way that its framework refuses.")
def refused_tool(facts: Facts) -> Found:
    for module in facts.project.modules:
        for function in module.of(*FUNCTIONS):
            if kit := tool_kit(module, function):
                yield from _made_wrong(facts, module, function, *kit)
        for call in module.of(ast.Call):
            yield from _given_plain(facts, module, call)
            yield from _called(facts, module, call)


def _made_wrong(facts: Facts, module: Module, function: FunctionNode, kit: str, decorator: ast.expr) -> Found:
    name, words = function.name, ast.get_docstring(function)
    spec = function.args
    given = [*spec.posonlyargs, *spec.args, *spec.kwonlyargs]
    if module.class_of(function):  # self comes first
        given = given[1:]
    if kit in ("langchain", "crewai", "smolagents") and not words and not _described(decorator):
        yield (
            module, function, f"The tool `{name}` has no description",
            f"{_KITS[kit]} takes it from the function's docstring. Without one, it stops with an error right here.",
            _WORDS,
        )
    elif kit == "smolagents":
        bare = [a.arg for a in given if a.annotation is None]
        missing = [a.arg for a in given if not re.search(rf"\b{a.arg}\b\s*(\([^)]*\))?\s*:", words or "")]
        if bare or function.returns is None:
            what = f"`{bare[0]}`" if bare else "what it returns"
            fix = f"`{bare[0]}: str`" if bare else f"`def {name}(...) -> str:`"
            yield (
                module, function, f"The tool `{name}` doesn't say what kind of value {what} is",
                "smolagents reads this from the type hints. Without them, it stops with an error right here.",
                f"Write {fix}, or whichever type it has.",
            )
        elif missing:
            yield (
                module, function, f"The tool `{name}` doesn't describe `{missing[0]}`",
                "smolagents wants every argument explained in the docstring. Without that, it stops with an error.",
                f"Add `Args:` to the docstring, and under it `{missing[0]}: what it is`.",
            )
    elif kit == "pydantic_ai" and dotted(_bare(decorator)).endswith(".tool"):
        first = given[0] if given else None
        if spec.vararg or first and (first.annotation is None or not _is_plain_type(first.annotation)):
            return
        agent = dotted(_bare(decorator)).rpartition(".")[0]
        yield (
            module, function, f"The tool `{name}` has no place for the context",
            f"`@{agent}.tool` gives the function a `RunContext` as its first argument, and this one doesn't take it. "
            "It stops with an error.",
            f"Use `@{agent}.tool_plain`, which only gives it what the model sends.",
        )
    elif kit == "pydantic_ai" and given and given[0].annotation is not None and (
        "RunContext" in ast.unparse(given[0].annotation)
    ):
        yield (
            module, function, f"The tool `{name}` asks for a context it never gets",
            "`tool_plain` only gives the function what the model sends. Pydantic AI stops with an error right here.",
            "Use `.tool` instead of `.tool_plain`.",
        )


def _described(decorator: ast.expr) -> bool:
    return isinstance(decorator, ast.Call) and (
        any(k.arg in (None, "description", "args_schema") for k in decorator.keywords)
    )


def _is_plain_type(node: ast.expr) -> bool:
    return dotted(node.value if isinstance(node, ast.Subscript) else node) in {
        "str", "int", "float", "bool", "list", "dict", "List", "Dict", "Optional", "Literal",
    }


# What takes tools, and how a plain function becomes one there. None: a function is fine when it has a docstring.
_TAKES_TOOLS = {
    "agents.Agent": ("`@function_tool`", "from agents import function_tool"),
    "crewai.Agent": ('`@tool("A name")`', "from crewai.tools import tool"),
    "crewai.Task": ('`@tool("A name")`', "from crewai.tools import tool"),
    "smolagents.CodeAgent": ("`@tool`", "from smolagents import tool"),
    "smolagents.ToolCallingAgent": ("`@tool`", "from smolagents import tool"),
    "strands.Agent": ("`@tool`", "from strands import tool"),
    "langchain.agents.create_agent": None,
    "langgraph.prebuilt.create_react_agent": None,
}


def _given_plain(facts: Facts, module: Module, call: ast.Call) -> Found:
    maker = origin(module, call.func)
    binds = isinstance(call.func, ast.Attribute) and call.func.attr == "bind_tools" and uses_langchain(module)
    if maker not in _TAKES_TOOLS and not binds:
        return
    tools = keyword(call, "tools") or (call.args[0] if binds and call.args else None)
    if isinstance(tools, ast.Name):
        values = assigned(module.scope_of(call), tools.id) or assigned(module.tree, tools.id)
        tools = values[0] if len(values) == 1 else None
    for item in [e for e in tools.elts if isinstance(e, ast.Name)] if isinstance(tools, ast.List) else []:
        target = facts.resolve(module, item)
        if not target or target[1].decorator_list or module.class_of(target[1]) or assigned(module.tree, item.id):
            continue
        name = item.id
        if needs := _TAKES_TOOLS.get(maker):
            decorator, line = needs
            kit = _KITS[maker.split(".")[0]]
            stops = "leaves it out, so the model never hears of it" if kit == "Strands" else "stops with an error"
            yield (
                module, item, f"`{name}` is a plain function, not a tool",
                f"{kit} only takes tools here. With a plain function, it {stops}.",
                f"Write {decorator} above `def {name}`, after `{line}`.",
            )
            return
        if not ast.get_docstring(target[1]):
            yield (
                module, item, f"The tool `{name}` has no description",
                "LangChain takes it from the function's docstring. Without one, it stops with an error.", _WORDS,
            )
            return


def _called(facts: Facts, module: Module, call: ast.Call) -> Found:
    """add(2, 3), where `add` was turned into a tool."""
    if not isinstance(call.func, ast.Name) or _guarded(module, call):
        return
    target = facts.resolve(module, call.func)
    kit = tool_kit(*target) if target else None
    if not target or not kit or kit[0] not in ("langchain", "crewai", "agents"):
        return
    scope = module.scope_of(call)
    if scope is target[1] or call.func.id in {a.arg for a in ast.walk(scope) if isinstance(a, ast.arg)}:
        return
    if kit[0] == "langchain" and older_langchain(facts) or assigned(scope, call.func.id):
        return
    name = call.func.id
    mark = f"`@{dotted(_bare(kit[1]))}`"
    fix = f"Move the work to a function without {mark}, and call that one here and in the tool."
    if kit[0] == "langchain":
        values = [*call.args, *(k.value for k in call.keywords if k.arg is None)]  # add(args) or add(**args)
        given = ast.unparse(values[0]) if len(values) == 1 and not any(k.arg for k in call.keywords) else "{...}"
        fix = f"Write `{name}.invoke({given})`, with the arguments in a dict."
    yield (
        module, call, f"`{name}` can't be called like a function any more",
        f"{mark} turned it into a tool. {_KITS[kit[0]]} doesn't let you call one like this, so Python stops here with "
        "a TypeError.", fix,
    )


def _bare(decorator: ast.expr) -> ast.expr:
    return decorator.func if isinstance(decorator, ast.Call) else decorator


def older_langchain(facts: Facts) -> bool:
    return any(facts.project.pins_old(name) for name in ("langchain", "langchain-core", "langchain-openai"))


@more("lost-answer")
def only_printed(facts: Facts) -> Found:
    """A tool that prints what it found, and returns nothing."""
    for tool in facts.tools:
        function = tool.function
        if function is None or tool.takes_dict:
            continue
        nodes = walk_here(function)
        if any(
            isinstance(n, ast.Return) and n.value is not None and not _is_none(n.value)
            or isinstance(n, (ast.Yield, ast.YieldFrom)) for n in nodes
        ):
            continue
        shown = [n for n in nodes if isinstance(n, ast.Call) and dotted(n.func) == "print" and any(
            not isinstance(a, ast.Constant) for a in n.args
        )]
        last = function.body[-1]
        if shown and isinstance(last, ast.Expr) and last.value is shown[-1]:
            yield (
                tool.module, shown[-1], f"The model never sees what `{function.name}` prints",
                "`print` shows it to you, on the screen. The model only gets what a tool returns, and this one returns "
                "nothing.",
                "Use `return` here instead of `print`.",
                _give_back(tool.module, shown[-1]),
            )


def _give_back(module: Module, call: ast.Call) -> Changes:
    """return answer, in place of print(answer)"""
    if len(call.args) != 1 or call.keywords or isinstance(call.args[0], ast.Starred):
        return ()
    return keep(module, call, "return ", inside=call.args[0])


def _is_none(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


# Settings people expect, by the function that doesn't have them, and what to use.
_NO_SUCH_SETTING = {
    "langchain.agents.create_agent": {
        "`system_prompt=`": "prompt instructions system_message", "`model=`": "llm", "`debug=`": "verbose",
        "`checkpointer=InMemorySaver()`, from `langgraph.checkpoint.memory`": "memory",
    },
    "langgraph.prebuilt.create_react_agent": {
        "`prompt=`": "system_prompt state_modifier messages_modifier", "`model=`": "llm",
    },
    "agents.Agent": {
        "`instructions=`": "system_prompt system_message role goal description", "`tools=[...]`": "tool functions",
        "`model=`": "llm", "`output_type=`": "output_schema response_format result_type",
        "`model_settings=ModelSettings(temperature=...)`": "temperature",
    },
    "pydantic_ai.Agent": {
        "`instructions=`": "prompt system system_message", "`tools=[...]`": "tool functions", "`model=`": "llm",
        "`output_type=`": "output_schema response_format", '`model_settings={"temperature": ...}`': "temperature",
        "`message_history=` when you run it": "memory",
    },
    _ADK_AGENT: {
        "`instruction=`": "instructions system_prompt system_instruction prompt role goal",
        "`tools=[...]`": "tool functions", "`model=`": "llm",
        "`generate_content_config=types.GenerateContentConfig(temperature=...)`": "temperature",
    },
}
_MUST_HAVE = {
    "agents.Agent": {"name": 'a name, such as `name="Helper"`'},
    _ADK_AGENT: {"name": 'a name, such as `name="helper"`'},
    "crewai.Agent": {
        "role": "`role=`, what it is", "goal": "`goal=`, what it should reach",
        "backstory": "`backstory=`, a line about it",
    },
    "crewai.Task": {
        "description": "`description=`, what to do",
        "expected_output": "`expected_output=`, what the answer looks like",
    },
}


@more("wrong-argument")
def wrong_setting(facts: Facts) -> Found:
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            maker = made_with(module, call)
            if maker not in _NO_SUCH_SETTING and maker not in _MUST_HAVE or _guarded(module, call):
                continue
            shown, kit = dotted(call.func), _KITS[maker.split(".")[0]]
            instead = {word: new for new, old in _NO_SUCH_SETTING.get(maker, {}).items() for word in old.split()}
            given = {k.arg for k in call.keywords}
            wrong = next((k for k in call.keywords if k.arg in instead), None)
            missing = [
                w for w in _MUST_HAVE.get(maker, {}) if w not in given
            ] if not call.args and not given & {None, "config"} else []
            if wrong is not None:
                yield (
                    module, wrong, f"`{shown}` doesn't take `{wrong.arg}`",
                    f"{kit} has no setting with that name here, so it stops with an error.",
                    f"Use {instead[str(wrong.arg)]}.",
                )
            elif missing:
                yield (
                    module, call, f"`{shown}` needs `{missing[0]}`", f"{kit} stops with an error when it isn't there.",
                    f"Add {' and '.join(_MUST_HAVE[maker][name] for name in missing)}.",
                )
            if maker == _ADK_AGENT and (name := const_str(keyword(call, "name"))) and (
                not name.isidentifier() or name == "user"
            ):
                better = re.sub(r"\W+", "_", name).strip("_").lower()
                better = better if better.isidentifier() and better != "user" else "helper"
                yield (
                    module, keyword(call, "name") or call, f"An agent can't be called `{name}` here",
                    f"{kit} keeps `user` for the person who asks." if name == "user" else
                    f"{kit} only takes names with letters, digits and `_`. With any other, it stops with an error.",
                    f'Write `name="{better}"`.',
                )


# How people try to start an agent, by what made it, and what works.
_ASK = '`{0}.invoke({{"messages": [{{"role": "user", "content": question}}]}})`'
_NO_SUCH_START = {
    "langchain.agents.create_agent": ("run chat", _ASK),
    "langgraph.prebuilt.create_react_agent": ("run chat", _ASK),
    "agents.Agent": ("run run_sync chat invoke", "`Runner.run_sync({0}, question)`"),
    "crewai.Crew": ("run start invoke", "`{0}.kickoff()`"),
    "pydantic_ai.Agent": ("chat invoke ask", "`{0}.run_sync(question)`"),
    _ADK_AGENT: (
        "run_sync chat invoke ask", "`runner = InMemoryRunner(agent={0})`, then `await runner.run_debug(question)`",
    ),
}


@more("old-code")
def no_such_start(facts: Facts) -> Found:
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            if not isinstance(call.func, ast.Attribute) or not isinstance(call.func.value, ast.Name):
                continue
            name, method = call.func.value.id, call.func.attr
            maker = _maker_of(module, call, name)
            starts, right = _NO_SUCH_START.get(maker, ("", ""))
            if method in starts.split() and not _guarded(module, call):
                yield (
                    module, call, f"`{name}` has no `{method}`",
                    f"{_KITS[maker.split('.')[0]]} starts an agent in another way. Python stops here with an "
                    "AttributeError.", f"Write {right.format(name)}.",
                )


def _maker_of(module: Module, node: ast.AST, name: str) -> str:
    """What made the thing with this name, when it can only be one."""
    values = assigned(module.scope_of(node), name) or assigned(module.tree, name)
    return made_with(module, values[0]) if len(values) == 1 and isinstance(values[0], ast.Call) else ""


LANGCHAIN_MODEL = re.compile(r"langchain(_\w+)?(\.\w+)*\.(Chat[A-Z]\w*|init_chat_model)")


@more("old-code")
def old_model_call(facts: Facts) -> Found:
    """llm("Tell me a joke") and llm.predict(...), as LangChain worked before 1.0."""
    if older_langchain(facts):
        return
    for module in facts.project.modules:
        if not uses_langchain(module):
            continue
        for call in module.of(ast.Call):
            attr = call.func.attr if isinstance(call.func, ast.Attribute) else ""
            owner = call.func.value if isinstance(call.func, ast.Attribute) else call.func
            if attr not in ("", "predict", "predict_messages") or not isinstance(owner, ast.Name):
                continue
            maker = _maker_of(module, call, owner.id)
            if not LANGCHAIN_MODEL.fullmatch(maker) or _guarded(module, call):
                continue
            given = ", ".join(ast.unparse(a) for a in call.args) or "question"
            yield (
                module, call, f"`{owner.id}{'.' + attr if attr else ''}(...)` no longer works",
                "LangChain 1.0 took this way of asking a model out. Python stops here with an error.",
                f"Write `{owner.id}.invoke({given}).content`.",
            )


@more("missing-await")
def session_never_made(facts: Facts) -> Found:
    """session_service.create_session(...) in Google's agent kit, which is async."""
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "google_adk" in module.imports else []:
            if isinstance(call.func, ast.Attribute) and call.func.attr == "create_session" and (
                keyword(call, "app_name") is not None and _just_left(module, call)
            ):
                func = ast.unparse(call.func)
                in_async = isinstance(module.scope_of(call), ast.AsyncFunctionDef) or module.cells is not None
                wait = f"await {func}(...)" if in_async else f"asyncio.run({func}(...))"
                yield (
                    module, call, "This session is never made",
                    "`create_session` is async, so without `await` nothing happens. The run then stops with "
                    "\"Session not found\".",
                    f"Write `{wait}`.",
                )


def _just_left(module: Module, call: ast.Call) -> bool:
    """Is the coroutine left as it is, and not awaited or handed to something that runs it?"""
    parent = module.parents.get(call)
    if not isinstance(parent, ast.Assign) or not isinstance(parent.targets[0], ast.Name):
        return _never_awaited(module, call)
    name = parent.targets[0].id
    return all(
        isinstance(n.ctx, ast.Store) or isinstance(module.parents.get(n), ast.Attribute)
        for n in walk_here(module.scope_of(call)) if isinstance(n, ast.Name) and n.id == name
    )


_ASYNC_STREAMS = {"astream", "astream_events", "run_async", "receive_response", "receive_messages"}


@more("missing-await")
def plain_for_over_an_async_stream(facts: Facts) -> Found:
    """for message in query(...), where it has to be `async for`."""
    for module in facts.project.modules:
        if not module.imports & {"claude_agent_sdk", "google_adk"} and not uses_langchain(module):
            continue
        for loop in [*module.of(ast.For), *(g for g in module.of(ast.comprehension) if not g.is_async)]:
            stream = loop.iter
            if not isinstance(stream, ast.Call) or _guarded(module, loop):
                continue
            from_sdk = origin(module, stream.func) == "claude_agent_sdk.query"
            if from_sdk or isinstance(stream.func, ast.Attribute) and stream.func.attr in _ASYNC_STREAMS and (
                stream.func.attr != "run_async" or "google_adk" in module.imports
            ):
                func = dotted(stream.func) or ast.unparse(stream.func)
                scope = module.scope_of(stream)
                inside = isinstance(scope, ast.AsyncFunctionDef) or module.cells is not None
                yield (
                    module, stream, "This needs `async for`",
                    f"`{func}` is async, and a plain `for` can't go through it. Python stops here with a TypeError.",
                    f"Write `async for ... in {func}(...)`." if inside else
                    f"Put `async for ... in {func}(...)` in a function that starts with `async def main():`, and run "
                    "that with `asyncio.run(main())`.",
                )


@more("wrong-argument")
def text_for_a_runner(facts: Facts) -> Found:
    """runner.run(..., new_message="hi") in Google's agent kit."""
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "google_adk" in module.imports else []:
            given = keyword(call, "new_message")
            texts = assigned(module.scope_of(call), given.id) if isinstance(given, ast.Name) else [given]
            if len(texts) == 1 and (const_str(texts[0]) is not None or isinstance(texts[0], ast.JoinedStr) or (
                isinstance(texts[0], ast.Call) and dotted(texts[0].func) == "input"
            )):
                parts = f"[types.Part(text={ast.unparse(given or call)})]"
                yield (
                    module, given or call, "The message is plain text here",
                    "Google's agent kit wants a `Content` in this place. With text, it stops with an AttributeError.",
                    f'Write `new_message=types.Content(role="user", parts={parts})`, after `from google.genai import '
                    "types`.",
                )
