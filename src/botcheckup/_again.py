"""Checks for code that works the first time, and stops the next time: a folder or a table that's there already."""

from __future__ import annotations

import ast
import re

from ._changes import rename_attribute, source_of, swap
from ._facts import FUNCTIONS, Facts, assigned, const_str, dotted, keyword, origin, walk_here
from ._kits import _has_a_plan_b
from ._project import FunctionNode, Module
from ._rules import Found, more, rule

_LOOPS = (ast.For, ast.AsyncFor, ast.While)
# A file with such a name is made to be run once.
_ONCE = re.compile(r"setup|set_up|init|install|create|migrat|seed|reset|build|ingest|test|bench|eval", re.I)
_LOOKS_FIRST = {"exists", "isdir", "isfile", "is_dir", "is_file", "lexists", "listdir", "iterdir"}
_CLEANS_UP = {"rmtree", "unlink", "remove", "rmdir", "delete_collection", "list_collections", "reset", "mkdtemp"}


def _runs_again(facts: Facts, module: Module, node: ast.AST) -> bool:
    """Will this line run every time, with nothing that looks or cleans up first?"""
    if _ONCE.search(re.split(r"[/\\]", module.name)[-1]) or "tempfile" in module.imports or module.cells is not None:
        return False
    if not (facts.model_calls or facts.agents) or _has_a_plan_b(module, node):
        return False
    if _maybe_not(module, node):
        return False
    scope = module.scope_of(node)
    if isinstance(scope, FUNCTIONS):
        calls = _calls_of(facts, module, scope)
        if not calls or any(_maybe_not(module, call) for call in calls):
            return False
    return not any(
        isinstance(call.func, ast.Attribute) and call.func.attr in _LOOKS_FIRST | _CLEANS_UP
        for call in module.of(ast.Call)
    )


def _maybe_not(module: Module, node: ast.AST) -> bool:
    """Is it in an `if`, or in something that catches the error?"""
    return any(
        isinstance(outer, (ast.Try, ast.With, ast.Match, ast.ExceptHandler))  # with suppress(FileExistsError):
        or isinstance(outer, (ast.If, ast.IfExp)) and "__name__" not in ast.unparse(outer.test)
        for outer in module.ancestors(node)
    )


def _calls_of(facts: Facts, module: Module, function: ast.AST) -> list[ast.Call]:
    return [
        c for c in module.of(ast.Call)
        if isinstance(c, ast.Call) and (target := facts.resolve(module, c.func)) and target[1] is function
    ]


def _text(module: Module, node: ast.AST | None) -> str | None:
    """The text here, or the one in the name that stands here."""
    if isinstance(node, ast.Name):
        values = assigned(module.scope_of(node), node.id) or assigned(module.tree, node.id)
        node = values[0] if len(values) == 1 else None
    return const_str(node)


@rule("second-run", "breaks", "Something works the first time, and stops the next time.")
def collection_that_is_there(facts: Facts) -> Found:
    """db.create_collection("docs") with chromadb.PersistentClient(...)"""
    for module in facts.project.modules if "chromadb" in {i for m in facts.project.modules for i in m.imports} else ():
        for call in module.of(ast.Call):
            func = call.func
            if not isinstance(func, ast.Attribute) or func.attr != "create_collection":
                continue
            if keyword(call, "get_or_create"):
                continue
            made = _made(module, func.value)
            if made is None or not origin(module, made.func).startswith("chromadb.") or _text(
                module, call.args[0] if call.args else keyword(call, "name")
            ) is None:
                continue
            if dotted(made.func).split(".")[-1] not in ("PersistentClient", "HttpClient", "CloudClient"):
                continue  # the other ones start empty every time
            if _runs_again(facts, module, call):
                yield (
                    module, call, "The second time, this collection is there already",
                    "The database stays on your disk. So this works once, and after that it stops every time with "
                    '"Collection already exists".',
                    f"Write `{ast.unparse(func.value)}.get_or_create_collection(...)`.",
                    rename_attribute(module, func, "get_or_create_collection"),
                )


def _made(module: Module, node: ast.AST) -> ast.Call | None:
    """The call that made what a name stands for."""
    if isinstance(node, ast.Name):
        values = assigned(module.scope_of(node), node.id) or assigned(module.tree, node.id)
        node = values[0] if len(values) == 1 else node
    return node if isinstance(node, ast.Call) else None


_TABLE = re.compile(r"^\s*create\s+table\s+(?!if\s+not\s+exists)", re.I)


@more("second-run")
def table_that_is_there(facts: Facts) -> Found:
    """cursor.execute("CREATE TABLE notes (...)") in a database that stays"""
    for module in facts.project.modules:
        if "sqlite3" not in module.imports:
            continue
        opened = [c for c in module.of(ast.Call) if origin(module, c.func) == "sqlite3.connect"]
        files = [_text(module, c.args[0]) if c.args else None for c in opened]
        if not files or any(not file or ":memory:" in file or "mode=memory" in file for file in files):
            continue
        for call in module.of(ast.Call):
            if not isinstance(call.func, ast.Attribute) or call.func.attr not in ("execute", "executescript"):
                continue
            order = call.args[0] if call.args else None
            text = const_str(order) if order is not None else None
            if order is None or text is None or not _TABLE.search(text) or not _runs_again(facts, module, call):
                continue
            if any(re.search(r"drop\s+table|sqlite_master", other, re.I) for other in facts.strings):
                continue
            written = source_of(module, order)
            better = re.sub(r"(create\s+table)\s", r"\1 IF NOT EXISTS ", written, count=1, flags=re.I)
            yield (
                module, call, "The second time, this table is there already",
                f"The database stays in `{files[0]}`. So this works once, and after that Python stops every time with "
                '"table already exists".',
                "Write `CREATE TABLE IF NOT EXISTS ...`.",
                swap(module, order, better),
            )


@more("second-run")
def folder_that_is_there(facts: Facts) -> Found:
    """os.mkdir("answers")"""
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            way = origin(module, call.func)
            if way in ("os.mkdir", "os.makedirs") and len(call.args) == 1 and not call.keywords:
                folder, shown = _text(module, call.args[0]), source_of(module, call.args[0])
                better = f"{'makedirs' if '.' not in dotted(call.func) else 'os.makedirs'}({shown}, exist_ok=True)"
                if dotted(call.func) == "mkdir":
                    better = f"os.makedirs({shown}, exist_ok=True)"
            elif isinstance(call.func, ast.Attribute) and call.func.attr == "mkdir" and not call.args and not any(
                k.arg in ("exist_ok", None) for k in call.keywords
            ):
                made = _made(module, call.func.value)
                if made is None or origin(module, made.func) != "pathlib.Path" or len(made.args) != 1:
                    continue
                folder = _text(module, made.args[0])
                more_of_it = "".join(f"{source_of(module, k)}, " for k in call.keywords)
                better = f"{source_of(module, call.func)}({more_of_it}exist_ok=True)"
            else:
                continue
            if folder is None or not _runs_again(facts, module, call):
                continue
            yield (
                module, call, f"The second time, the folder `{folder}` is there already",
                "So this works once, and after that Python stops every time with a FileExistsError.",
                f"Write `{better}`.", swap(module, call, better, "os" if better.startswith("os.") else ""),
            )


_ASYNC_CLIENTS = {
    "openai.AsyncOpenAI", "openai.AsyncAzureOpenAI", "anthropic.AsyncAnthropic", "groq.AsyncGroq", "ollama.AsyncClient",
}


@more("second-run")
def loop_that_is_closed(facts: Facts) -> Found:
    """for q in questions: asyncio.run(ask(q)), with one client for all of them"""
    for module in facts.project.modules:
        clients = {
            step.targets[0].id for step in module.tree.body if isinstance(step, ast.Assign)
            and isinstance(step.targets[0], ast.Name) and isinstance(step.value, ast.Call)
            and origin(module, step.value.func) in _ASYNC_CLIENTS
        }
        if not clients or "nest_asyncio" in module.imports:
            continue
        starts = [
            c for c in module.of(ast.Call) if origin(module, c.func) == "asyncio.run" and len(c.args) == 1
            and isinstance(c.args[0], ast.Call) and _uses(facts, module, c.args[0], clients)
        ]
        for call in starts:
            scope = module.scope_of(call)
            loop = next((a for a in module.ancestors(call) if isinstance(a, _LOOPS)), None)
            if loop is None or module.scope_of(loop) is not scope:
                asked = _calls_of(facts, module, scope) if isinstance(scope, FUNCTIONS) else []
                loop = next((a for c in asked for a in module.ancestors(c) if isinstance(a, _LOOPS)), None)
            if loop is None or _has_a_plan_b(module, call):
                continue
            yield (
                module, call, "The second `asyncio.run` finds a closed connection",
                f"`{sorted(clients)[0]}` keeps its connection open for the next question. But `asyncio.run` closes "
                'everything when it ends, so the next one can stop with "Event loop is closed".',
                "Put the loop in one async function, with `await` for every question, and start that one once: "
                "`asyncio.run(main())`.",
            )
            break


def _uses(facts: Facts, module: Module, start: ast.Call, clients: set[str]) -> bool:
    """Does this async function ask the model with one of these clients, itself or one step further?"""
    target = facts.resolve(module, start.func)
    if target is None or target[0] is not module or not isinstance(target[1], ast.AsyncFunctionDef):
        return False
    functions: list[FunctionNode] = [target[1]]
    for inside in walk_here(target[1]):
        if isinstance(inside, ast.Call) and (further := facts.resolve(module, inside.func)) and further[0] is module:
            functions.append(further[1])
    return any(
        isinstance(n, ast.Call) and n in facts.model_calls and dotted(n.func).split(".")[0] in clients
        for function in functions for n in walk_here(function)
    )
