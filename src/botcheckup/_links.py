"""Checks for what holds the parts together: the address of a service, an MCP server, the steps of a graph."""

from __future__ import annotations

import ast
import re

from ._again import _made
from ._changes import swap, wrap
from ._facts import Facts, assigned, const_str, dict_items, dotted, keyword, origin, walk_here
from ._functions import _params
from ._mixups import _is_a_form
from ._project import FunctionNode, Module
from ._rules import Found, more

# ---------------------------------------------------------------- addresses and names of models

_ENDS = re.compile(r"/(chat/completions|completions|responses|messages|embeddings)/?$")


@more("wrong-argument")
def address_with_too_much(facts: Facts) -> Found:
    """OpenAI(base_url="https://openrouter.ai/api/v1/chat/completions")"""
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            maker = origin(module, call.func)
            if maker not in ("openai.OpenAI", "openai.AsyncOpenAI", "anthropic.Anthropic", "anthropic.AsyncAnthropic"):
                continue
            place = keyword(call, "base_url")
            address = const_str(place) or ""
            better = _ENDS.sub("", address)
            if maker.startswith("anthropic"):
                better = re.sub(r"/v1/?$", "", better)
            if place is None or not address or better == address:
                continue
            package = maker.split(".")[0]
            yield (
                module, place, "This address goes too far",
                f"The `{package}` package adds the last part itself, so every call goes to an address that isn't "
                "there. It stops with a 404 error.",
                f'Write `base_url="{better}"`.', swap(module, place, f'"{better}"'),
            )


_OPEN = re.compile(r"(llama-?\d|qwen|gemma|phi-?\d|mistral$|mistral:|mixtral|deepseek-r1|gpt-oss|codellama)", re.I)


@more("other-model")
def whose_model(facts: Facts) -> Found:
    """completion(model="llama3.2") in LiteLLM, and OpenRouter without the maker's name"""
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            model = const_str(keyword(call, "model"))
            if not model or "/" in model or any(k.arg is None for k in call.keywords):
                continue
            node = keyword(call, "model") or call
            if origin(module, call.func) in ("litellm.completion", "litellm.acompletion"):
                if _OPEN.match(model) and not keyword(call, "custom_llm_provider") and not any(
                    re.search("model_alias_map|register_model|custom_provider_map", line) for line in module.lines
                ):
                    yield (
                        module, node, f"LiteLLM can't tell who runs `{model}`",
                        "Many places run this model. Without the name of one, LiteLLM stops with \"LLM Provider NOT "
                        'provided".',
                        f'Put it in front: `model="ollama_chat/{model}"` for Ollama on your own computer, or '
                        '`"groq/..."`, `"together_ai/..."` and so on.',
                    )
            elif isinstance(call.func, ast.Attribute) and call in facts.model_calls:
                start = call.func.value
                while isinstance(start, ast.Attribute):
                    start = start.value
                made = _made(module, start)
                if made is None or not origin(module, made.func).startswith("openai."):
                    continue
                if "openrouter.ai" in (const_str(keyword(made, "base_url")) or ""):
                    maker = next((who for way, who in _MAKERS if re.match(way, model)), "")
                    yield (
                        module, node, f"`{model}` lacks its maker's name",
                        "OpenRouter has the models of many makers, so every name there starts with one of them.",
                        f'Write `model="{maker}/{model}"`.' if maker else
                        "Copy the whole name from https://openrouter.ai/models, such as `openai/gpt-6-luna`.",
                    )


_MAKERS = ((r"gpt-|o\d", "openai"), (r"gemini-", "google"))


# ---------------------------------------------------------------- MCP servers that an agent uses

_SERVERS = ("MCPServerStdio", "MCPServerSse", "MCPServerStreamableHttp")


@more("too-early")
def server_that_isnt_started(facts: Facts) -> Found:
    """Agent(mcp_servers=[MCPServerStdio(...)]) in the OpenAI Agents SDK, without `async with`"""
    for module in facts.project.modules:
        if not any(origin(module, c.func).startswith("agents.mcp") for c in module.of(ast.Call)) or any(
            getattr(n, "attr", "") in ("connect", "enter_async_context") for n in module.of(ast.Attribute)
        ) or any("MCPServerManager" in line for line in module.lines) or not any(
            dotted(c.func).startswith("Runner.run") for m in facts.project.modules for c in m.of(ast.Call)
        ):
            continue
        for call in module.of(ast.Call):
            if dotted(call.func).split(".")[-1] not in ("Agent", "SandboxAgent"):
                continue
            servers = keyword(call, "mcp_servers")
            for server in servers.elts if isinstance(servers, ast.List) else ():
                made = _made(module, server)
                if made is None or origin(module, made.func) not in {f"agents.mcp.{kind}" for kind in _SERVERS}:
                    continue
                name = server.id if isinstance(server, ast.Name) else "server"
                if any(
                    isinstance(n, ast.Name) and n.id == name for block in module.of(ast.AsyncWith)
                    if isinstance(block, ast.AsyncWith) for item in block.items for n in ast.walk(item)
                ):
                    continue
                yield (
                    module, server, "This MCP server is never started",
                    "The agent asks it for its tools before there's a connection. It stops with \"Server not "
                    'initialized".',
                    f"Put the run in `async with {name}:`. That starts the server, and stops it at the end.",
                )
                return


_PROGRAMS = {"python", "python3", "uv", "uvx", "npx", "node", "docker", "npm", "bunx", "deno", "pipx"}


@more("wrong-argument")
def command_in_one_piece(facts: Facts) -> Found:
    """StdioServerParameters(command="python server.py")"""
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            if dotted(call.func).split(".")[-1] not in ("MCPServerStdio", "StdioServerParameters", "StdioTransport"):
                continue
            params = keyword(call, "params")
            items = dict_items(params) if isinstance(params, ast.Dict) else {
                k.arg: k.value for k in call.keywords if k.arg
            }
            place = items.get("command")
            command = (const_str(place) or "").split()
            if place is None or len(command) < 2 or command[0] not in _PROGRAMS:
                continue
            args = items.get("args")
            rest = ", ".join(f'"{word}"' for word in command[1:])
            alone = args is None or isinstance(args, ast.List) and not args.elts
            yield (
                module, place, "The command and its arguments are in one text",
                f"Python looks for a program with the name `{' '.join(command)}`, and stops with a FileNotFoundError.",
                f"Take them apart: `command=\"{command[0]}\"` and `args=[{rest}{'' if alone else ', ...'}]`.",
                (swap(module, place, f'"{command[0]}", "args": [{rest}]') if isinstance(params, ast.Dict) else
                 swap(module, place, f'"{command[0]}", args=[{rest}]')) if args is None else (),
            )


# ---------------------------------------------------------------- the form of a reply

@more("wrong-argument")
def form_that_cant_be_used(facts: Facts) -> Found:
    """text_format=list[Recipe], and a field that is a dict"""
    for call, (module, api) in facts.model_calls.items():
        form = keyword(call, "text_format", "response_format")
        if api not in ("chat", "responses") or not dotted(call.func).endswith(".parse") or form is None:
            continue
        if isinstance(form, ast.Subscript) and dotted(form.value).split(".")[-1] in ("list", "List"):
            one = ast.unparse(form.slice)
            yield (
                module, form, "The form has to be a class, and not a list",
                "Python stops here with a TypeError.",
                f"Make a class with a list in it: `class All(BaseModel): items: list[{one}]`. Use that one, and read "
                "`.items`.",
            )
        elif isinstance(form, ast.Name) and _is_a_form(facts, form.id):
            for home, field, about in _fields(facts, form.id):
                kind = field.annotation
                kind = kind.value if isinstance(kind, ast.Subscript) else kind
                if dotted(kind).split(".")[-1] in ("dict", "Dict") and isinstance(field.target, ast.Name):
                    yield (
                        home, field, f"OpenAI doesn't take the dict in `{about}`",
                        "The form has to name every field, and a dict can hold anything. The request is refused with a "
                        "400 error.",
                        f"Make a small class for one entry, such as `class Entry(BaseModel): name: str; value: str`, "
                        f"and write `{field.target.id}: list[Entry]`.",
                    )
                    break


def _fields(facts: Facts, name: str, depth: int = 3) -> list[tuple[Module, ast.AnnAssign, str]]:
    """The fields of a class made with Pydantic, and those of the classes in it."""
    found = []
    for module in facts.project.modules:
        for node in module.of(ast.ClassDef):
            if not isinstance(node, ast.ClassDef) or node.name != name:
                continue
            for field in node.body:
                if isinstance(field, ast.AnnAssign):
                    found.append((module, field, name))
                    for inside in ast.walk(field.annotation) if depth else ():
                        if isinstance(inside, ast.Name) and inside.id != name and _is_a_form(facts, inside.id):
                            found += _fields(facts, inside.id, depth - 1)
    return found


# ---------------------------------------------------------------- LangGraph

@more("wrong-argument")
def steps_of_a_graph(facts: Facts) -> Found:
    """A node that gives back a text, a graph without a start, and an edge to a node that isn't there"""
    for module in facts.project.modules:
        for step in module.of(ast.Assign) if "langgraph" in module.imports else ():
            if not isinstance(step, ast.Assign) or not isinstance(step.targets[0], ast.Name) or not isinstance(
                step.value, ast.Call
            ) or not origin(module, step.value.func).endswith(".StateGraph"):
                continue
            name, scope = step.targets[0].id, module.scope_of(step)
            if len(assigned(scope, name)) == 1:
                yield from _one_graph(facts, module, scope, name, step.value)


def _one_graph(facts: Facts, module: Module, scope: ast.AST, name: str, made: ast.Call) -> Found:
    calls: list[ast.Call] = []
    here = set(walk_here(scope))
    if any(isinstance(n, ast.Name) and n.id == name and n not in here for n in ast.walk(scope)):
        return  # @graph.add_node, or a function that adds more
    for used in walk_here(scope):
        if not isinstance(used, ast.Name) or used.id != name or isinstance(used.ctx, ast.Store):
            continue
        way = module.parents.get(used)
        call = module.parents.get(way) if isinstance(way, ast.Attribute) else None
        if not isinstance(way, ast.Attribute) or not isinstance(call, ast.Call) or call.func is not way:
            return  # it goes somewhere else, where more may be added
        while isinstance(call, ast.Call):  # graph.add_node(...).add_edge(...)
            calls.append(call)
            further = module.parents.get(call)
            call = module.parents.get(further) if isinstance(further, ast.Attribute) else None
    ways = [call.func.attr if isinstance(call.func, ast.Attribute) else "" for call in calls]
    nodes: dict[str, FunctionNode | None] = {}
    for adds in (c for c, way in zip(calls, ways) if way == "add_node" and c.args):
        label, what = const_str(adds.args[0]), adds.args[1] if len(adds.args) > 1 else adds.args[0]
        target = facts.resolve(module, what) if isinstance(what, (ast.Name, ast.Attribute)) else None
        if label is None and target is not None and len(adds.args) == 1:
            label = target[1].name
        if label is None:
            return
        nodes[label] = target[1] if target is not None and target[0] is module else None
    if not nodes or "compile" not in ways or set(ways) - {
        "add_node", "add_edge", "add_conditional_edges", "set_entry_point", "set_finish_point", "compile"
    }:
        return
    for label, function in nodes.items():
        if function is not None:
            yield from _what_a_node_gives(facts, module, label, function, made)
    edges = [c for c, way in zip(calls, ways) if way == "add_edge" and len(c.args) == 2]
    for edge in edges:
        for end in edge.args:
            if (there := const_str(end)) and there not in nodes and there not in ("__start__", "__end__"):
                near = ", ".join(f"`{n}`" for n in nodes)
                yield (
                    module, end, f"There's no node `{there}` in this graph",
                    f"It has {near}. LangGraph stops with a ValueError at `compile()`.",
                    f"Use one of these names, or add the missing one with `{name}.add_node(\"{there}\", ...)`.",
                    swap(module, end, f'"{next(iter(nodes))}"') if len(nodes) == 1 else (),
                )
                return
    starts = [const_str(c.args[0]) or dotted(c.args[0]).split(".")[-1] for c, way in zip(calls, ways)
              if way in ("add_edge", "add_conditional_edges") and c.args]
    last = calls[ways.index("compile")]
    if any(re.search(r"#.*\.\.\.", line) for line in module.lines[made.lineno - 1:last.lineno]):
        return  # "# add your edges here..."
    if "set_entry_point" not in ways and not {"START", "__start__"} & set(starts) and all(
        const_str(c.args[0]) in nodes for c, way in zip(calls, ways)
        if way in ("add_edge", "add_conditional_edges") and c.args
    ):
        first = next(iter(nodes))
        yield (
            module, last, "This graph has no start",
            "LangGraph doesn't know which node comes first, and stops with a ValueError.",
            f'Write `{name}.add_edge(START, "{first}")`, with `START` from `langgraph.graph`.',
        )


def _what_a_node_gives(facts: Facts, module: Module, label: str, function: FunctionNode, made: ast.Call) -> Found:
    state = dotted(made.args[0]).split(".")[-1] if made.args else ""
    for back in walk_here(function):
        value = back.value if isinstance(back, ast.Return) else None
        if value is None:
            continue
        if isinstance(value, ast.Name):
            values = assigned(function, value.id)
            what = values[0] if len(values) == 1 and value.id not in _params(function) else None
        else:
            what = value
        asks = isinstance(what, ast.Call) and isinstance(what.func, ast.Attribute) and what.func.attr == "invoke" and (
            _is_a_chat_model(module, what.func.value) and _has_messages(module, state)
        )
        plain = const_str(what) is not None or isinstance(what, (ast.JoinedStr, ast.List))
        if not asks and not plain:
            continue
        shown = ast.unparse(value)
        key = "messages" if state == "MessagesState" or asks else "..."
        why = "LangGraph only takes the new values of the state"
        yield (
            module, back, f"The node `{label}` has to give back a dict",
            f"{why}. This reply gets lost, and the conversation goes on without it." if asks else
            f"{why}, and stops here with an InvalidUpdateError.",
            f"Write `return {{\"{key}\": {shown if len(shown) < 40 else '...'}}}`.",
            wrap(module, value, '{"messages": ', "}") if state == "MessagesState" else (),
        )
        return


def _is_a_chat_model(module: Module, node: ast.expr) -> bool:
    """llm = ChatOpenAI(...), also with .bind_tools(...). A chain may well give back a dict, and that's fine."""
    made = _made(module, node)
    while made is not None and isinstance(made.func, ast.Attribute) and made.func.attr in ("bind_tools", "bind"):
        made = _made(module, made.func.value)
    return made is not None and bool(re.search(r"(^|\.)(Chat[A-Z]\w+|init_chat_model)$", dotted(made.func)))


def _has_messages(module: Module, state: str) -> bool:
    return state == "MessagesState" or any(
        isinstance(node, ast.ClassDef) and node.name == state and any(
            isinstance(field, ast.AnnAssign) and dotted(field.target) == "messages" for field in node.body
        ) for node in module.of(ast.ClassDef)
    )
