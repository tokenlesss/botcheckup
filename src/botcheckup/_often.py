"""Checks for the errors that people ask about most: a package that's too old, a missing `thread_id`, a print in MCP."""

from __future__ import annotations

import ast
import re
import string
from dataclasses import replace
from pathlib import Path

from ._again import _made
from ._around import _at_the_end, _imports, _its_list, _on_this_line, _page
from ._changes import add_argument, swap, wrap
from ._facts import FUNCTIONS, Facts, assigned, const_str, dotted, keyword, origin, walk_here
from ._functions import _params
from ._project import Module
from ._rules import Found, more

# ---------------------------------------------------------------- requirements.txt

# The first versions that work with httpx 0.28 (checked with the packages themselves, December 2026).
_NEEDS_OLD_HTTPX = {"openai": (1, 55, 3), "anthropic": (0, 40, 0), "groq": (0, 13, 0)}
# They hold httpx back themselves, or may do so in one of their versions.
_HOLDS_HTTPX = re.compile(r"\s*(httpx|ollama|supabase|postgrest|gotrue|storage3|realtime|python-telegram-bot|litellm|"
                          r"instructor|langchain|langgraph|llama|crewai|mcp|gradio|chromadb|google-genai)", re.I)


@more("wrong-package-list")
def versions_that_dont_fit(facts: Facts) -> Found:
    """openai==1.40.0 with the httpx of today, and openai==0.28 with `from openai import OpenAI`"""
    lists: dict[Path, dict[str, tuple[Module, ast.AST]]] = {}
    for module in facts.project.modules if facts.project.folders and facts.model_calls else ():
        if module.cells is None and (file := _its_list(facts, module)) is not None:
            for name, node in _imports(module):
                lists.setdefault(file, {}).setdefault(name, (module, node))
    for file, imported in lists.items():
        try:
            page = _page(facts, file)
        except OSError:
            continue
        for number, line in enumerate(page.lines, 1):
            pinned = re.match(r"\s*([A-Za-z]+)\s*(?:\[[^\]]*\])?\s*==\s*(\d+(?:\.\d+)*)\s*(?:$|[;#])", line)
            package = pinned[1].lower() if pinned else ""
            if pinned is None or package not in _NEEDS_OLD_HTTPX:
                continue
            version, enough = tuple(map(int, pinned[2].split("."))), _NEEDS_OLD_HTTPX[package]
            spot = ast.Pass(lineno=number, col_offset=0)
            if package == "openai" and version < (1,):
                if any(name in imported for name in ("openai.OpenAI", "openai.AsyncOpenAI")):
                    yield (
                        page, spot, f"The code needs a newer `openai` than {pinned[2]}",
                        "`OpenAI` came with version 1. Whoever installs this list gets an ImportError.",
                        "Write `openai>=1.55.3`.", _on_this_line(page, number, "openai>=1.55.3", set()),
                    )
            elif version < enough and not any(_HOLDS_HTTPX.match(other) for other in page.lines):
                newer = ".".join(map(str, enough))
                yield (
                    page, spot, f"`{package}` {pinned[2]} doesn't work with today's `httpx`",
                    "It needs `httpx`, and the list doesn't say which one, so pip takes the newest. With that, Python "
                    "stops where you make the client: \"unexpected keyword argument 'proxies'\".",
                    f"Take a newer one: `{package}>={newer}`. Or keep yours, and add the line `httpx<0.28`.",
                    _at_the_end(page, ["httpx<0.28"]),
                )


# ---------------------------------------------------------------- LangChain and LangGraph

_STARTS = {"invoke", "ainvoke", "stream", "astream"}
_MAKES_AN_AGENT = ("create_agent", "create_react_agent", "create_deep_agent")


@more("wrong-argument")
def which_conversation(facts: Facts) -> Found:
    """app = graph.compile(checkpointer=...); app.invoke(...) without a thread_id"""
    for module in facts.project.modules if any("langgraph" in m.imports for m in facts.project.modules) else ():
        for call in module.of(ast.Call):
            func = call.func
            if not isinstance(func, ast.Attribute) or func.attr not in _STARTS or len(call.args) != 1 or call.keywords:
                continue
            made = _made(module, func.value)
            if made is None or not isinstance(func.value, ast.Name) or isinstance(made.func, ast.Attribute) and (
                made.func.attr != "compile"
            ) or not isinstance(made.func, ast.Attribute) and dotted(made.func) not in _MAKES_AN_AGENT:
                continue
            memory = keyword(made, "checkpointer")
            if memory is None or isinstance(memory, ast.Constant) or not isinstance(memory, (ast.Name, ast.Call)):
                continue
            if isinstance(memory, ast.Name) and _made(module, memory) is None:
                continue
            place = '{"configurable": {"thread_id": "1"}}'
            yield (
                module, call, "The memory doesn't know which conversation this is",
                f"`{func.value.id}` has a checkpointer, which keeps every conversation under its own name. Without "
                "a name, LangGraph stops with a ValueError.",
                f"Give it one: `{func.value.id}.{func.attr}(..., {place})`. Use the same one for every question of "
                "a conversation.", add_argument(module, call, place),
            )


@more("wrong-argument")
def index_from_your_disk(facts: Facts) -> Found:
    """FAISS.load_local("index", embeddings)"""
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            if dotted(call.func) != "FAISS.load_local" or not origin(module, call.func).startswith("langchain"):
                continue
            if any(k.arg in (None, "allow_dangerous_deserialization") for k in call.keywords):
                continue
            yield (
                module, call, "LangChain only opens this index when you say it's yours",
                "Such a file can hold code that runs when it's opened. So without your word for it, Python stops here "
                "with a ValueError.",
                "Did you make the index yourself? Then add `allow_dangerous_deserialization=True`. Never do that with "
                "an index from somebody else.",
            )


_TEXTS, _DOCUMENTS = "texts", "documents"
_GIVES = {"split_documents": _DOCUMENTS, "create_documents": _DOCUMENTS, "load_and_split": _DOCUMENTS}
_WANTS = {"split_documents": _DOCUMENTS, "from_documents": _DOCUMENTS, "add_documents": _DOCUMENTS,
          "from_texts": _TEXTS, "add_texts": _TEXTS}


@more("wrong-argument")
def texts_and_documents(facts: Facts) -> Found:
    """splitter.split_documents(open("book.txt").read()), and Chroma.from_documents(splitter.split_text(...))"""
    for module in facts.project.modules:
        for call in module.of(ast.Call) if any("langchain" in i for i in module.imports) else ():
            name = call.func.attr if isinstance(call.func, ast.Attribute) else ""
            if name not in _WANTS or not call.args:
                continue
            given = call.args[0]
            kind = _text_or_documents(module, given)
            if kind is None or kind == _WANTS[name]:
                continue
            shown = ast.unparse(given)
            shown = f"`{shown}`" if len(shown) < 40 else "This"
            if name == "split_documents":
                yield (
                    module, call, "`split_documents` wants documents, and gets a text",
                    f"{shown} is only text. Python stops here with \"'str' object has no attribute 'page_content'\".",
                    "Use `create_documents([text])`. It cuts the text, and gives you documents.",
                    swap(module, call.func, f"{ast.unparse(call.func.value)}.create_documents")
                    + wrap(module, given, "[", "]") if kind == "text" and isinstance(call.func, ast.Attribute) else (),
                )
            elif kind != "text":
                other = name.replace("documents", "texts") if kind == _TEXTS else name.replace("texts", "documents")
                assert isinstance(call.func, ast.Attribute)
                yield (
                    module, call, f"`{name}` wants {_WANTS[name]}, and gets {kind}",
                    f"{shown} holds {'plain texts' if kind == _TEXTS else 'documents, with a text inside'}. "
                    "Python stops here with an error.",
                    f"Write `{other}`.",
                    swap(module, call.func, f"{ast.unparse(call.func.value)}.{other}"),
                )


def _text_or_documents(module: Module, node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        values = assigned(module.scope_of(node), node.id) or assigned(module.tree, node.id)
        node = values[0] if len(values) == 1 else node
    parts = [node.left, node.right] if isinstance(node, ast.BinOp) else [node]  # "a" + b, "a" * 9
    if any(const_str(part) is not None or isinstance(part, ast.JoinedStr) for part in parts):
        return "text"
    made = _made(module, node)
    if made is None or not isinstance(made.func, ast.Attribute):
        return None
    if made.func.attr in ("read", "read_text") and not made.args:
        opened = _made(module, made.func.value)
        opened = opened if opened is not None else next((
            i.context_expr for w in module.ancestors(made) if isinstance(w, ast.With) for i in w.items
            if i.optional_vars is not None and dotted(i.optional_vars) == dotted(made.func.value)
            and isinstance(i.context_expr, ast.Call)
        ), None)
        return "text" if opened is not None and dotted(opened.func) in ("open", "Path", "pathlib.Path") else None
    if made.func.attr == "split_text":  # MarkdownHeaderTextSplitter gives documents here
        splitter = _made(module, made.func.value)
        plain = r"\b(Recursive)?Character|\bToken|\bMarkdownText"
        return _TEXTS if splitter is not None and re.search(plain, dotted(splitter.func)) else None
    return _GIVES.get(made.func.attr)


@more("wrong-argument")
def texts_without_names(facts: Facts) -> Found:
    """docs.add(documents=[...]) in Chroma, without ids"""
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "chromadb" in module.imports else ():
            func = call.func
            if not isinstance(func, ast.Attribute) or func.attr not in ("add", "upsert") or call.args:
                continue
            made = _made(module, func.value)
            if made is None or not dotted(made.func).endswith(("create_collection", ".get_collection")):
                continue
            if keyword(call, "documents", "embeddings") and not any(k.arg in ("ids", None) for k in call.keywords):
                texts = keyword(call, "documents")
                shown = ast.unparse(texts) if isinstance(texts, ast.Name) else "texts"
                yield (
                    module, call, "Chroma wants a name for every text",
                    "Without `ids`, Python stops here with a TypeError.",
                    f"Add `ids=[str(i) for i in range(len({shown}))]`, or names of your own.",
                    add_argument(module, call, f"ids=[str(i) for i in range(len({shown}))]")
                    if isinstance(texts, ast.Name) else (),
                )


@more("wrong-message")
def a_list_for_geminis_chat(facts: Facts) -> Found:
    """chat.send_message([{"role": "user", "content": "Hi"}])"""
    for call, (module, api) in facts.model_calls.items():
        if api != "gemini" or not dotted(call.func).endswith((".send_message", ".send_message_stream")):
            continue
        sent = call.args[0] if call.args else keyword(call, "message")
        first = sent.elts[0] if isinstance(sent, ast.List) and sent.elts else None
        if sent is not None and isinstance(first, ast.Dict) and "role" in [const_str(k) for k in first.keys]:
            yield (
                module, sent, "Gemini's chat wants only what you say now",
                "It keeps the conversation itself, so it doesn't take a list with roles. Python stops here with a "
                "ValueError.",
                "Give it the text: `send_message(question)`.",
            )


# ---------------------------------------------------------------- prompts

@more("broken-prompt")
def place_that_stays_empty(facts: Facts) -> Found:
    """ChatPromptTemplate.from_template("{context} {question}"), and chain.invoke({"question": ...})"""
    for module in facts.project.modules:
        for call in module.of(ast.Call) if any("langchain" in i for i in module.imports) else ():
            func = call.func
            if not isinstance(func, ast.Attribute) or func.attr not in _STARTS or not call.args:
                continue
            prompt = _first_in_the_chain(module, func.value)
            wants = _places(module, prompt) if prompt is not None else None
            given = call.args[0]
            if not wants or not isinstance(given, ast.Dict) or any(const_str(k) is None for k in given.keys):
                continue
            has = [const_str(k) or "" for k in given.keys]
            missing = [name for name in wants if name not in has]
            if missing:
                yield (
                    module, given, f"The prompt has a place for `{missing[0]}`, and nothing goes there",
                    f"LangChain wants all of them: {', '.join(f'`{w}`' for w in wants)}. It gets "
                    f"{', '.join(f'`{h}`' for h in has) or 'nothing'}, and stops with a KeyError.",
                    f'Add it: `{{"{missing[0]}": ..., ...}}`. Are the braces part of your text? Then write them twice: '
                    f"`{{{{{missing[0]}}}}}`.",
                )


def _first_in_the_chain(module: Module, node: ast.expr) -> ast.Call | None:
    """The prompt of `prompt | llm | parser`, when it's sure."""
    for _ in range(9):
        if isinstance(node, ast.Name):
            values = assigned(module.scope_of(node), node.id) or assigned(module.tree, node.id)
            stored = [n for n in module.of(ast.Name) if n.id == node.id and isinstance(n.ctx, ast.Store)]
            if len(values) != 1 or len(stored) != 1:
                return None
            node = values[0]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            node = node.left
        else:
            break
    return node if isinstance(node, ast.Call) else None


def _places(module: Module, prompt: ast.Call) -> list[str] | None:
    """The names in braces, or None when the template isn't plain to see."""
    name = dotted(prompt.func)
    if name not in ("ChatPromptTemplate.from_template", "PromptTemplate.from_template",
                    "ChatPromptTemplate.from_messages") or len(prompt.args) != 1 or prompt.keywords:
        return None
    given = prompt.args[0]
    texts: list[ast.expr] = [given]
    if name.endswith("from_messages"):
        if not isinstance(given, ast.List):
            return None
        texts = []
        for part in given.elts:
            if not isinstance(part, ast.Tuple) or len(part.elts) != 2 or const_str(part.elts[0]) not in (
                "system", "human", "user", "ai", "assistant"
            ):
                return None
            texts.append(part.elts[1])
    found: list[str] = []
    for text in texts:
        if isinstance(text, ast.Name):
            values = assigned(module.scope_of(text), text.id) or assigned(module.tree, text.id)
            text = values[0] if len(values) == 1 else text
        written = const_str(text)
        if written is None:
            return None
        try:
            found += [field for _, field, _, _ in string.Formatter().parse(written) if field]
        except ValueError:
            return None
    return list(dict.fromkeys(found)) if all(f.isidentifier() for f in found) else None


# ---------------------------------------------------------------- MCP, Telegram, Discord

@more("refused-tool")
def print_in_a_server(facts: Facts) -> Found:
    """print("adding") in a tool of an MCP server that talks over standard output"""
    for module in facts.project.modules:
        starts = [c for c in module.of(ast.Call) if isinstance(c.func, ast.Attribute) and c.func.attr == "run"
                  and (made := _made(module, c.func.value))
                  and dotted(made.func).split(".")[-1] in ("MCPServer", "FastMCP")]
        if "mcp" not in module.imports and "fastmcp" not in module.imports or len(starts) != 1:
            continue
        way = keyword(starts[0], "transport") or (starts[0].args[0] if starts[0].args else None)
        if way is not None and const_str(way) != "stdio":
            continue
        for function in module.of(*FUNCTIONS):
            assert isinstance(function, FUNCTIONS)
            if not any(dotted(d).endswith((".tool", ".resource", ".prompt")) for d in (
                getattr(d, "func", d) for d in function.decorator_list
            )):
                continue
            for call in walk_here(function):
                if isinstance(call, ast.Call) and dotted(call.func) == "print" and not any(
                    k.arg in ("file", None) for k in call.keywords
                ):
                    yield (
                        module, call, "This `print` gets in between the server and the app",
                        "An MCP server like this one talks to the app through what it prints. Any other text there "
                        "isn't a message, so the app shows an error or loses the connection.",
                        "Print it somewhere else: `print(..., file=sys.stderr)`.",
                        tuple(replace(c, needs="sys") for c in add_argument(module, call, "file=sys.stderr")),
                    )
                    return


@more("run-inside-async")
def telegram_in_async(facts: Facts) -> Found:
    """async def main(): app.run_polling()"""
    for module in facts.project.modules:
        if "telegram" not in module.imports or "nest_asyncio" in module.imports:
            continue
        for call in module.of(ast.Call):
            scope = module.scope_of(call)
            if not isinstance(call.func, ast.Attribute) or call.func.attr not in ("run_polling", "run_webhook"):
                continue
            if isinstance(scope, ast.AsyncFunctionDef):
                yield (
                    module, call, f"`{call.func.attr}` can't be used here",
                    f"`{scope.name}()` is an async function, so an event loop is running already. "
                    f"`{call.func.attr}` starts its own, and Python stops with a RuntimeError.",
                    f"Make it an ordinary function: `def {scope.name}():`, and start it with `{scope.name}()`, without "
                    "`asyncio.run`.",
                )


@more("chat-app-limit")
def commands_that_never_run(facts: Facts) -> Found:
    """on_message in a commands.Bot, without bot.process_commands(message)"""
    for module in facts.project.modules if any("discord" in m.imports for m in facts.project.modules) else ():
        bots = {
            t.id for step in module.tree.body if isinstance(step, ast.Assign) and isinstance(step.value, ast.Call)
            and dotted(step.value.func) in ("commands.Bot", "discord.ext.commands.Bot", "Bot")
            for t in step.targets if isinstance(t, ast.Name)
        }
        functions = [f for f in module.of(*FUNCTIONS) if isinstance(f, FUNCTIONS)]
        for name in bots:
            listens = [f for f in functions if f.name == "on_message"
                       and any(dotted(d) == f"{name}.event" for d in f.decorator_list)]
            asked = [f for f in functions if any(
                isinstance(d, ast.Call) and dotted(d.func) == f"{name}.command" for d in f.decorator_list
            )]
            if not listens or not asked or any(
                getattr(n, "attr", "") in ("process_commands", "invoke") for n in module.of(ast.Attribute)
            ):
                continue
            message = next(iter(_params(listens[0])), "message")
            yield (
                module, listens[0], f"The command `{asked[0].name}` never runs",
                "Your own `on_message` takes the place of the one that looks for commands.",
                f"Write `await {name}.process_commands({message})` as the last line of `on_message`.",
            )
