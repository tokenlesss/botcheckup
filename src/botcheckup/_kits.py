"""Checks for code from old tutorials for LangChain and Pydantic AI, and for the result of an agent made with a kit."""

from __future__ import annotations

import ast
import re

from . import _mixups as _mixups  # has two of the checks that get more to look for here
from ._changes import rename_argument, rename_attribute
from ._facts import (
    Facts,
    assigned,
    const_str,
    dict_items,
    dotted,
    keyword,
    made_by,
    origin,
    uses_langchain,
    walk_here,
)
from ._kit_tools import LANGCHAIN_MODEL
from ._project import Module
from ._rules import Found, _guarded, more

# What LangChain 1.0 kept. The rest moved to other packages.
_KEPT = {
    "agents": {"create_agent", "AgentState", "middleware", "structured_output", "factory"},
    "chat_models": {"init_chat_model", "BaseChatModel", "base"},
    "embeddings": {"init_embeddings", "Embeddings", "base"},
    "tools": {
        "tool", "BaseTool", "ToolException", "ToolRuntime", "InjectedState", "InjectedStore", "InjectedToolArg",
        "InjectedToolCallId", "tool_node", "headless",
    },
}
_KEPT_WHOLE = {"messages", "rate_limiters", "mcp"}
_MAKERS = [  # models, by the company that makes them
    (r"(Chat)?OpenAI(Embeddings)?|Azure\w*OpenAI\w*", "langchain_openai"),
    (r"ChatAnthropic", "langchain_anthropic"),
    (r"ChatOllama|OllamaLLM|OllamaEmbeddings", "langchain_ollama"),
    (r"HuggingFace(Embeddings|Pipeline|Endpoint|EndpointEmbeddings)", "langchain_huggingface"),
]
_CORE = [
    (r"\w*Prompt\w*|MessagesPlaceholder", "prompts"),
    (r"(\w*Message|\w*MessageChunk|messages_\w+)", "messages"),
    (r"Document", "documents"),
    (r"Tool|StructuredTool|tool", "tools"),
    (r"(Str|JsonOutput|PydanticOutput|CommaSeparatedListOutput|BaseOutput)Parser", "output_parsers"),
    (r"Runnable\w+", "runnables"),
    (r"(Async|Base|StdOut|StreamingStdOut)?Callback(Manager|Handler)\w*", "callbacks"),
    (r"BaseRetriever", "retrievers"),
    (r"LLMResult|Chat(Result|Generation)|Generation", "outputs"),
    (r"Agent(Action|Finish)", "agents"),
    (r"BaseLanguageModel", "language_models"),
    (r"OutputParserException", "exceptions"),
]


def _still_there(sub: str, name: str) -> bool:
    """Does LangChain 1.0 have this name in this part of itself?"""
    part, _, inside = sub.partition(".")
    if part in _KEPT_WHOLE:
        return True
    if part in _KEPT:
        return name in ("*", *_KEPT[part]) or inside.startswith("_") or inside.split(".")[0] in _KEPT[part]
    return not part and name in {*_KEPT, *_KEPT_WHOLE}


def _where_now(sub: str, name: str) -> str:
    """The package that has what `from langchain.<sub> import <name>` used to give."""
    top = sub.split(".")[0]
    if name == "ChatMessageHistory":
        return "langchain_community.chat_message_histories"
    if name == "load_tools":
        return "langchain_community.agent_toolkits.load_tools"
    if top == "vectorstores" and name in ("Chroma", "Pinecone", "Qdrant"):
        return f"langchain_{name.lower()}"
    if top in ("chat_models", "llms", "embeddings"):
        for names, package in _MAKERS:
            if re.fullmatch(names, name):
                return package
        return f"langchain_community.{top}"
    if top == "text_splitter":
        return "langchain_text_splitters"
    for names, part in _CORE:
        if re.fullmatch(names, name) and top != "memory":
            return f"langchain_core.{part}"
    if top in ("vectorstores", "document_loaders", "utilities") or top == "tools" or name == "get_openai_callback":
        return f"langchain_community.{'callbacks' if top == 'callbacks' else top}"
    return f"langchain_classic.{sub}" if sub else "langchain_classic"


_LANGCHAIN_ITSELF = re.compile(r"(^|/)langchain/__init__\.py$")
_OLD_AGENTS = re.compile(r"AgentExecutor|AgentType|initialize_agent|create_(?!agent$)\w+_agent|ZeroShotAgent")


@more("old-code")
def old_langchain(facts: Facts) -> Found:
    if facts.project.pins_old("langchain") or any(_LANGCHAIN_ITSELF.search(m.name) for m in facts.project.modules):
        return
    for module in facts.project.modules:
        gone: list[tuple[ast.ImportFrom, str, str]] = []
        for node in module.of(ast.ImportFrom):
            top, _, sub = (node.module or "").partition(".")
            if top != "langchain" or node.level or _has_a_plan_b(module, node):
                continue
            gone += [(node, sub, alias.name) for alias in node.names if not _still_there(sub, alias.name)]
        if not gone:
            continue
        gone.sort(key=lambda found: found[0].lineno)
        first, sub, name = gone[0]
        now: dict[str, list[str]] = {}
        agents = [n for _, _, n in gone if _OLD_AGENTS.fullmatch(n)]
        for _, sub_, n in gone:
            if n not in agents and n not in now.setdefault(_where_now(sub_, n), []):
                now[_where_now(sub_, n)].append(n)
        lines = [f"`from {package} import {', '.join(names)}`" for package, names in now.items()]
        fix = f"Write {_and(lines)} instead, and install what's missing." if lines else ""
        if agents:
            fix = (
                "An agent is one line now: `from langchain.agents import create_agent`, then "
                "`agent = create_agent(model, tools=[...])`. It runs the loop for you. " + fix
            ).strip()
        yield (
            module, first, f"`{name}` is no longer in `langchain{'.' + sub if sub else ''}`",
            "LangChain 1.0 moved it out. With the current version, this import stops your program. Older tutorials, "
            "and AI models that learned from them, still use it.",
            fix,
        )


def _has_a_plan_b(module: Module, node: ast.AST) -> bool:
    """Imports that may fail: in a try or its except, or only there for the types."""
    return any(
        isinstance(a, ast.Try)
        or isinstance(a, ast.If) and re.search("TYPE_CHECKING|version", ast.unparse(a.test), re.I)
        for a in module.ancestors(node)
    )


def _and(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


def _older_pydantic_ai(facts: Facts, before: int) -> bool:
    return any(facts.project.pins_old(name, before) for name in ("pydantic-ai", "pydantic-ai-slim"))


@more("old-code")
def old_pydantic_ai(facts: Facts) -> Found:
    old_names_work = _older_pydantic_ai(facts, 2)
    names = {"OpenAIModel": "OpenAIChatModel", "GeminiModel": "GoogleModel"}
    for module in facts.project.modules:
        if "pydantic_ai" not in module.imports:
            continue
        for node in module.of(ast.ImportFrom):
            old = next((a.name for a in node.names if a.name in names and not old_names_work), None)
            if old and (node.module or "").startswith("pydantic_ai.models") and not _has_a_plan_b(module, node):
                source = "openai" if old == "OpenAIModel" else "google"
                yield (
                    module, node, f"`{old}` was removed from Pydantic AI",
                    "With the current version, this import stops your program with an error.",
                    f"Write `from pydantic_ai.models.{source} import {names[old]}`.",
                )
        for call in module.of(ast.Call):
            word = next((k for k in call.keywords if k.arg == "result_type"), None)
            made = dotted(call.func.value if isinstance(call.func, ast.Subscript) else call.func).split(".")[-1]
            if word and made in ("Agent", "run", "run_sync") and not _older_pydantic_ai(facts, 1):
                yield (
                    module, word, "`result_type` was removed from Pydantic AI",
                    "It has another name now. Python stops here with a TypeError.", "Write `output_type=` instead.",
                    rename_argument(module, word, "output_type"),
                )


# How to read the result of an agent: the name of the kit, what the result has, and names that other kits use.
_RESULTS = {
    "pydantic_ai": ("Pydantic AI", "output", {"data", "final_output", "content", "text", "result", "raw"}),
    "agents": ("the OpenAI Agents SDK", "final_output", {"output", "data", "content", "text", "result", "raw"}),
}


@more("wrong-reply")
def wrong_result(facts: Facts) -> Found:
    for module in facts.project.modules:
        for node in module.of(ast.Attribute):
            if not isinstance(node.ctx, ast.Load) or not isinstance(node.value, (ast.Name, ast.Call, ast.Await)):
                continue
            kit = _agent_result(module, node.value)
            if kit is None or node.attr not in _RESULTS[kit][2] or _guarded(module, node):
                continue
            name, right, _ = _RESULTS[kit]
            if kit == "pydantic_ai" and node.attr == "data" and _older_pydantic_ai(facts, 1):
                continue
            yield (
                module, node, f"The result has no `{node.attr}`",
                f"In {name}, the agent's answer has another name. Python stops here with an AttributeError.",
                f"Use `{ast.unparse(node.value) if isinstance(node.value, ast.Name) else 'result'}.{right}`.",
                rename_attribute(module, node, right),
            )
            break


def _agent_result(module: Module, node: ast.AST) -> str | None:
    """The kit behind a value, if it's surely what an agent's run gives."""
    if isinstance(node, ast.Name):
        values = assigned(module.scope_of(node), node.id)
        kits = {_agent_result(module, v) for v in values if not isinstance(v, ast.Name)} if values else {None}
        return kits.pop() if len(kits) == 1 else None
    call = node.value if isinstance(node, ast.Await) else node
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
        return None
    method, owner = call.func.attr, call.func.value
    if method not in ("run", "run_sync") or method == "run" and call is node:
        return None
    if dotted(owner) == "Runner" and "agents" in module.imports:
        return "agents"
    if "pydantic_ai" in module.imports and "agents" not in module.imports and made_by(module, owner) == ["Agent"]:
        return "pydantic_ai"
    return None


_STARTS = {"invoke", "ainvoke", "stream", "astream"}


@more("wrong-argument")
def old_agent_input(facts: Facts) -> Found:
    """create_agent(...).invoke({"input": ...}), as AgentExecutor took it."""
    for module in facts.project.modules:
        if not uses_langchain(module):
            continue
        for call in module.of(ast.Call):
            if not isinstance(call.func, ast.Attribute) or call.func.attr not in _STARTS:
                continue
            given = call.args[0] if call.args else keyword(call, "input")
            made = made_by(module, call.func.value)
            agents = {"create_agent", *(["create_react_agent"] if "langgraph" in module.imports else [])}
            if not made or set(made) - agents or not isinstance(given, ast.Dict):
                continue
            keys = set(dict_items(given))
            if keys and "messages" not in keys and keys <= {"input", "question", "query", "prompt", "chat_history"}:
                if any(k.arg == "state_schema" for c in module.of(ast.Call) for k in c.keywords):
                    continue
                yield (
                    module, given, "The question never reaches the agent",
                    f"This agent only looks at `messages`. What you give it as `{sorted(keys)[0]}` is dropped.",
                    'Use `agent.invoke({"messages": [{"role": "user", "content": question}]})`, and read the answer '
                    'with `result["messages"][-1].content`.',
                )


@more("tool-without-code")
def tools_thrown_away(facts: Facts) -> Found:
    """llm.bind_tools(tools) on a line of its own."""
    for module in facts.project.modules:
        if not uses_langchain(module):
            continue
        for node in module.of(ast.Expr):
            call = node.value
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "bind_tools":
                owner = ast.unparse(call.func.value)
                yield (
                    module, node, "The model never gets these tools",
                    f"`bind_tools` doesn't change `{owner}`. It gives back a new model that knows the tools, and this "
                    "line throws that away.",
                    f"Write `{owner}_with_tools = {ast.unparse(call)}`, and use that one from here on.",
                )


_LAST = '["messages"][-1].content'


@more("wrong-reply")
def wrong_langchain_reply(facts: Facts) -> Found:
    """What create_agent gives is a dict with messages, and what a model gives is a message."""
    for module in facts.project.modules:
        if not uses_langchain(module):
            continue
        for node in module.of(ast.Attribute, ast.Subscript):
            if not isinstance(node.ctx, ast.Load) or not isinstance(node.value, (ast.Name, ast.Call)):
                continue
            made, with_brackets = _langchain_result(module, node.value), isinstance(node, ast.Subscript)
            key = const_str(node.slice) if isinstance(node, ast.Subscript) else node.attr
            name = ast.unparse(node.value) if isinstance(node.value, ast.Name) else "result"
            if made == "agent" and not _guarded(module, node) and (
                key in ("output", "content", "text", "answer", "result", "final_output", "choices")
                and not _has_its_own_state(module)
            ):
                yield (
                    module, node, f"The result has no `{key}`",
                    "This agent gives back a dict with all the messages. The answer is the last one. "
                    f"Python stops here with {'a KeyError' if with_brackets else 'an AttributeError'}.",
                    f"Use `{name}{_LAST}`.",
                )
            elif made == "model" and not _guarded(module, node) and (
                with_brackets and key is not None or not with_brackets and key in {"choices", "message", *_OF_TEXT}
            ):
                taken_for = "a dict" if with_brackets else "text" if key in _OF_TEXT else "a list of choices"
                yield (
                    module, node, f"This reply is a message, not {taken_for}",
                    "LangChain gives back an `AIMessage`, whichever model you use. Python stops here with an error.",
                    f"Use `{name}.content`" + (f", as in `{name}.content.{key}(...)`." if key in _OF_TEXT else "."),
                )


_OF_TEXT = {"split", "strip", "lower", "upper", "replace", "startswith", "endswith", "splitlines", "find"}


def _has_its_own_state(module: Module) -> bool:
    return any(k.arg in ("state_schema", "response_format") for c in module.of(ast.Call) for k in c.keywords)


_LANGCHAIN_AGENTS = {"langchain.agents.create_agent", "langgraph.prebuilt.create_react_agent"}


def _values(module: Module, node: ast.expr) -> list[ast.expr]:
    """What a name was set to, here or at the top of the file."""
    if isinstance(node, ast.Name):
        return assigned(module.scope_of(node), node.id) or assigned(module.tree, node.id)
    return [node]


def _langchain_result(module: Module, node: ast.AST) -> str | None:
    """"agent" for what create_agent(...).invoke(...) gives, "model" for what llm.invoke(...) gives."""
    if isinstance(node, ast.Name):
        values = assigned(module.scope_of(node), node.id)
        only = values[0] if len(values) == 1 and isinstance(values[0], ast.Call) else None
        return _langchain_result(module, only) if only else None
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != "invoke":
        return None
    made = {origin(module, v.func) if isinstance(v, ast.Call) else "" for v in _values(module, node.func.value)}
    if made and made <= _LANGCHAIN_AGENTS:
        return "agent"
    return "model" if made and all(LANGCHAIN_MODEL.fullmatch(m) for m in made) else None


@more("tool-without-code")
def nobody_looks_at_tool_calls(facts: Facts) -> Found:
    """llm.bind_tools(tools), and then only reply.content."""
    if any(_RUNS_TOOLS.search(x) for m in facts.project.modules for x in m.lines if not _IMPORT.match(x)):
        return
    for module in facts.project.modules:
        asks = any(re.search(r"\.a?(invoke|stream|batch)\(", line) for line in module.lines)
        for call in module.of(ast.Call) if asks and uses_langchain(module) else []:
            if isinstance(call.func, ast.Attribute) and call.func.attr == "bind_tools" and not (
                isinstance(module.parents.get(call), (ast.Expr, ast.Return)) or keyword(call, "tool_choice")
            ) and call.args and any(isinstance(value, ast.List) for value in _values(module, call.args[0])):
                yield (
                    module, call, "The model can ask for these tools, but nothing runs them",
                    "`bind_tools` only tells the model about them. When it wants one, `content` is empty and the "
                    "request is in `tool_calls`, and no code here looks there.",
                    "Let LangChain run them: `from langchain.agents import create_agent`, then "
                    "`agent = create_agent(model, tools=[...])`.",
                )
                return


_IMPORT = re.compile(r"\s*(from|import)\s")
_RUNS_TOOLS = re.compile(
    r"tool_calls|ToolNode|tools_condition|create_\w*agent|AgentExecutor|(Output|Tools)Parser|tool_call_chunks"
    r"|ClaudeCode"  # runs them itself
)


_RUNS_A_GRAPH = ("invoke", "ainvoke", "stream", "astream")


@more("wrong-argument")
def graph_not_compiled(facts: Facts) -> Found:
    """graph = StateGraph(State), and then graph.invoke(...)."""
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "langgraph" in module.imports else ():
            if not isinstance(call.func, ast.Attribute) or call.func.attr not in _RUNS_A_GRAPH:
                continue
            values = _values(module, call.func.value)
            if len(values) == 1 and isinstance(values[0], ast.Name):  # app = graph
                values = _values(module, values[0])
            if values and all(origin(module, getattr(v, "func", None)).endswith("StateGraph") for v in values):
                name = dotted(call.func.value)
                yield (
                    module, call, "This graph isn't compiled yet",
                    f"`{name}` is only the plan. It has no `{call.func.attr}`, so Python stops here with an "
                    "AttributeError.",
                    f"Write `app = {name}.compile()` first, and then `app.{call.func.attr}(...)`.",
                )
                break


@more("memory-wiped")
def graph_that_forgets(facts: Facts) -> Found:
    """messages: list in the state of a graph. Each step puts its own list in its place."""
    for module in facts.project.modules:
        if "langgraph" not in module.imports:
            continue
        states = {
            dotted(call.args[0]) for call in module.of(ast.Call)
            if call.args and origin(module, call.func).endswith("StateGraph")
        }
        given = [
            value for node in module.of(ast.Return) if isinstance(node.value, ast.Dict)
            if (value := dict_items(node.value).get("messages")) is not None
        ]
        only_new = bool(given) and all(
            isinstance(value, ast.List) and value.elts and not any(isinstance(e, ast.Starred) for e in value.elts)
            for value in given
        ) and not any(  # state["messages"].append(...)
            isinstance(call.func, ast.Attribute) and call.func.attr in ("append", "extend")
            and "messages" in ast.unparse(call.func.value) for call in module.of(ast.Call)
        )
        for state in module.of(ast.ClassDef):
            field = next((
                n for n in state.body
                if isinstance(n, ast.AnnAssign) and dotted(n.target) == "messages" and re.match(
                    r"(typing\.)?(list|List|Sequence)\b", ast.unparse(n.annotation)
                )
            ), None)
            if state.name in states and field is not None and only_new:
                yield (
                    module, field, "Every step of this graph throws away the messages before it",
                    "A step gives back only its new message, and that takes the place of the whole list. The model "
                    "never sees what was said before.",
                    "Write `messages: Annotated[list, add_messages]`, with `from langgraph.graph.message import "
                    "add_messages`. That adds the new ones to the list.",
                )


_FORGETFUL = {"pydantic_ai", "agents", "langchain", "langgraph"}


@more("no-memory")
def forgetful_agent(facts: Facts) -> Found:
    """A chat with an agent of a framework, that starts over with every question."""
    for module in facts.project.modules:
        for loop in module.of(ast.While) if module.imports & _FORGETFUL else []:
            nodes = walk_here(loop)
            asked = {
                t.id for n in nodes if isinstance(n, ast.Assign) and _asks(n.value) for t in n.targets
                if isinstance(t, ast.Name)
            }
            fixes = [fix for n in nodes if isinstance(n, ast.Call) and (fix := _forgets(module, n, asked))]
            if len(fixes) == 1:
                yield (
                    module, loop, "This chat forgets what was said before",
                    "Every question starts a new conversation, so the agent can't look back: \"make it shorter\" means "
                    "nothing to it.", fixes[0],
                )


def _asks(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Call) and dotted(n.func) == "input" for n in ast.walk(node))


def _forgets(module: Module, call: ast.Call, asked: set[str]) -> str | None:
    """How to give this run a memory, when all it gets is the question."""
    if not isinstance(call.func, ast.Attribute):
        return None
    method, owner = call.func.attr, call.func.value
    given = {k.arg for k in call.keywords}

    def asks(node: ast.AST | None) -> bool:
        return isinstance(node, ast.Name) and node.id in asked or isinstance(node, ast.Call) and _asks(node)

    if method in ("run", "run_sync") and origin(module, owner) == "agents.Runner":
        question = call.args[1] if len(call.args) > 1 else keyword(call, "input")
        if given & {None, "session", "previous_response_id", "conversation_id", "context"} or not asks(question):
            return None
        return (
            'Give it a session: `session = SQLiteSession("chat")` above the loop, from the `agents` package, and '
            "`session=session` in this call."
        )
    values = _values(module, owner)
    maker = values[0] if len(values) == 1 and isinstance(values[0], ast.Call) else None
    made = origin(module, maker.func) if maker else ""
    if method in ("run", "run_sync") and made == "pydantic_ai.Agent":
        question = call.args[0] if call.args else keyword(call, "user_prompt")
        if given & {None, "message_history", "deps", "conversation_id"} or not asks(question):
            return None
        return (
            "Hand over what was said: `history = []` above the loop, `message_history=history` in this call, and "
            "`history = result.all_messages()` after it."
        )
    if maker and method == "invoke" and made in _LANGCHAIN_AGENTS:
        texts = [n for a in call.args[:1] for n in ast.walk(a) if isinstance(n, ast.Name)]
        if keyword(maker, "checkpointer", "store", "middleware") or len(texts) != 1 or not asks(texts[0]):
            return None
        return (
            "Give the agent a memory: `checkpointer=InMemorySaver()` where you make it, from "
            '`langgraph.checkpoint.memory`, and `config={"configurable": {"thread_id": "1"}}` in this call.'
        )
    return None
