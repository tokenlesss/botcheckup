"""Checks for tools that work with a database, files or tables: what's lost, and what can go too far."""

from __future__ import annotations

import ast
import re

from ._changes import add_argument, line_below
from ._facts import FUNCTIONS, Facts, assigned, const_str, dotted, keyword, names_in, origin, tool_kit, walk_here
from ._project import FunctionNode, Module
from ._rules import Found, more, rule

# The mark that stands for a value in a command
_DATABASES = {
    "sqlite3.connect": "?", "psycopg2.connect": "%s", "psycopg.connect": "%s", "psycopg.Connection.connect": "%s",
    "pymysql.connect": "%s", "MySQLdb.connect": "%s", "mysql.connector.connect": "%s", "pyodbc.connect": "?",
}
_ASKED_FIRST = re.compile(
    r"(^|_)(input|confirm\w*|ask\w*|approv\w*|permission|allow\w*|check\w*|valid\w*|safe\w*)$", re.I
)


def opened_by(facts: Facts, module: Module, node: ast.AST, depth: int = 4) -> tuple[ast.Call, str] | None:
    """The `connect(...)` that a connection or cursor comes from, and which one that is."""
    if depth == 0:
        return None
    if isinstance(node, ast.Call):
        if (maker := origin(module, node.func)) in _DATABASES:
            return node, maker
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("cursor", "execute"):
            return opened_by(facts, module, node.func.value, depth - 1)
        if isinstance(node.func, ast.Name) and (target := facts.resolve(module, node.func)):
            for back in walk_here(target[1]):
                if isinstance(back, ast.Return) and back.value is not None:
                    return opened_by(facts, target[0], back.value, depth - 1)
        return None
    if not (name := dotted(node)):
        return None
    scope = module.scope_of(node)
    if isinstance(scope, FUNCTIONS) and name in {a.arg for a in ast.walk(scope.args) if isinstance(a, ast.arg)}:
        return None
    for place in dict.fromkeys((scope, module.tree)):
        values = list(assigned(place, name))
        for item in walk_here(place):
            if isinstance(item, ast.withitem) and item.optional_vars is not None and dotted(item.optional_vars) == name:
                values.append(item.context_expr)
        if values:
            origins = [opened_by(facts, module, value, depth - 1) for value in values]
            return origins[0] if len({found and found[1] for found in origins}) == 1 else None
    return None


# ---------------------------------------------------------------- another thread

_THREADED_KITS = {
    "langchain": "LangChain runs a tool", "langgraph": "LangGraph runs a tool",
    "agents": "The OpenAI Agents SDK runs a tool", "pydantic_ai": "Pydantic AI runs a tool",
}
_ROUTES = {
    "flask.Flask": "Flask answers every visitor", "flask.Blueprint": "Flask answers every visitor",
    "fastapi.FastAPI": "FastAPI runs a function without `async`",
    "fastapi.APIRouter": "FastAPI runs a function without `async`",
    "fastmcp.FastMCP": "FastMCP runs a tool", "mcp.server.MCPServer": "An MCP server runs a tool",
}


def _threaded(facts: Facts, module: Module, function: FunctionNode) -> str | None:
    """Who runs this function in another thread, as the start of a sentence."""
    if isinstance(function, ast.AsyncFunctionDef):
        return None
    if (kit := tool_kit(module, function)) and kit[0] in _THREADED_KITS:
        return _THREADED_KITS[kit[0]]
    for decorator in function.decorator_list:
        func = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(func, ast.Attribute) and func.attr in ("route", "get", "post", "put", "delete", "tool"):
            for made in assigned(module.tree, dotted(func.value)):
                if isinstance(made, ast.Call) and (who := _ROUTES.get(origin(module, made.func))):
                    return who
    for call in module.of(ast.Call) if "gradio" in module.imports else ():
        given = [*call.args[:1], *filter(None, [keyword(call, "fn")])]
        if function.name in [dotted(g) for g in given]:
            if origin(module, call.func) in ("gradio.ChatInterface", "gradio.Interface") or (
                isinstance(call.func, ast.Attribute) and call.func.attr in ("click", "submit", "change")
            ):
                return "Gradio runs your function"
    return None


@rule("wrong-thread", "breaks", "A tool uses a database that was opened in another thread.")
def wrong_thread(facts: Facts) -> Found:
    for module in facts.project.modules:
        if "sqlite3" not in module.imports:
            continue
        for function in module.of(*FUNCTIONS):
            if not (who := _threaded(facts, module, function)):
                continue
            for node in walk_here(function):
                if not isinstance(node, ast.Name) or not isinstance(node.ctx, ast.Load):
                    continue
                if assigned(function, node.id) or not assigned(module.tree, node.id):
                    continue
                if not (found := opened_by(facts, module, node)) or found[1] != "sqlite3.connect":
                    continue
                call = found[0]
                if any(k.arg in (None, "check_same_thread") for k in call.keywords):
                    continue
                if module.scope_of(call) is not module.tree:  # made by a function, which may do more
                    continue
                yield (
                    module, node, f"`{function.name}` can't use this database",
                    f"{who} in another thread, beside the rest of your program. SQLite only listens to the thread "
                    "that opened the database, so this gives a ProgrammingError.",
                    _in_memory(call) or f"Open it inside `{function.name}`: `with {ast.unparse(call)} as "
                    f"{node.id if opened_here(module, node.id) else 'db'}:`.",
                )
                break
        yield from _kept_by_streamlit(module)


def opened_here(module: Module, name: str) -> bool:
    """Is this the connection itself, and not a cursor?"""
    return any(isinstance(v, ast.Call) and origin(module, v.func) in _DATABASES for v in assigned(module.tree, name))


def _in_memory(call: ast.Call) -> str | None:
    """A database in memory is empty when it's opened again."""
    if call.args and const_str(call.args[0]) == ":memory:":
        return f"Write `sqlite3.connect({ast.unparse(call.args[0])}, check_same_thread=False)`."
    return None


def _kept_by_streamlit(module: Module) -> Found:
    for call in module.of(ast.Call) if "streamlit" in module.imports else ():
        if origin(module, call.func) != "sqlite3.connect" or keyword(call, "check_same_thread"):
            continue
        if any(k.arg is None for k in call.keywords):
            continue
        function, parent = module.scope_of(call), module.parents.get(call)
        kept = isinstance(function, FUNCTIONS) and any(
            dotted(d.func if isinstance(d, ast.Call) else d).endswith("cache_resource") for d in function.decorator_list
        ) or isinstance(parent, ast.Assign) and "session_state" in ast.unparse(parent.targets[0])
        if kept:
            yield (
                module, call, "This database works once, and then no more",
                "Streamlit runs your app again after every click, each time in another thread. SQLite only listens to "
                "the thread that opened the database, so the second time gives a ProgrammingError.",
                f"Write `{ast.unparse(call)[:-1]}, check_same_thread=False)`.",
                add_argument(module, call, "check_same_thread=False"),
            )


# ---------------------------------------------------------------- never saved

_CHANGES = re.compile(r"\s*(INSERT|UPDATE|DELETE|REPLACE)\b", re.I)


@rule("not-saved", "breaks", "A change to a database is never saved.")
def not_saved(facts: Facts) -> Found:
    everything = [n for m in facts.project.modules for n in m.of(ast.Call, ast.With, ast.AsyncWith)]
    for module in facts.project.modules:
        if not any(origin(module, c.func) in _DATABASES for c in module.of(ast.Call)):
            continue
        settings = {n.attr for n in module.of(ast.Attribute)} | {k.arg for c in module.of(ast.Call) for k in c.keywords}
        if settings & {"autocommit", "isolation_level", "set_session"}:
            continue
        for function in module.of(*FUNCTIONS):
            steps = walk_here(function)
            for call in steps:
                if not _writes(call) or not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                    continue
                if not (found := opened_by(facts, module, call.func.value)) or _is_scratch(found[0]):
                    continue
                here = module.scope_of(found[0]) is function
                if any(_saves(n) for n in (steps if here else everything)):
                    continue
                if here and _hands_on(function, found[0], module):
                    continue
                yield (
                    module, call, "This change is never saved",
                    "A database keeps a change on hold until you say `commit()`. Without it, the change is gone as "
                    f"soon as the {'connection closes' if here else 'program stops'}, and nothing tells you.",
                    f"Add `{_connection(module, function, found[0])}.commit()` on the line after this one.",
                    line_below(module, call, f"{_connection(module, function, found[0])}.commit()"),
                )
                break


def _writes(call: ast.AST) -> bool:
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute) or not call.args:
        return False
    if call.func.attr not in ("execute", "executemany"):
        return False
    first = call.args[0]
    text = first.values[0] if isinstance(first, ast.JoinedStr) and first.values else first
    return bool(_CHANGES.match(const_str(text) or ""))


def _is_scratch(call: ast.Call) -> bool:
    """A database in memory or in a temporary folder is thrown away anyway."""
    return bool(call.args) and bool(re.search(r":memory:|te?mp|director", ast.unparse(call.args[0])))


def _saves(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        words = const_str(node.args[0]) if node.args else None
        way = dotted(node.func).split(".")[-1]
        return way in ("commit", "executescript") or (words or "").strip().upper().startswith("COMMIT")
    if isinstance(node, (ast.With, ast.AsyncWith)):  # `with db:` saves at the end
        held = " ".join(ast.unparse(item.context_expr) for item in node.items)
        return "closing" not in held and bool(re.search(r"conn|db|sql|database|transaction|begin|cur|self", held, re.I))
    return False


def _hands_on(function: FunctionNode, call: ast.Call, module: Module) -> bool:
    """The connection goes to another function, or back to the caller, which may save the change."""
    parent = module.parents.get(call)
    names = {dotted(t) for t in parent.targets} if isinstance(parent, ast.Assign) else set()
    return not names or any(
        isinstance(n, ast.Return) and n.value is not None and dotted(n.value) in names
        or isinstance(n, (ast.Yield, ast.YieldFrom))
        or isinstance(n, ast.Call) and any(dotted(a) in names for a in [*n.args, *(k.value for k in n.keywords)])
        for n in walk_here(function)
    )


def _connection(module: Module, function: FunctionNode, call: ast.Call) -> str:
    parent = module.parents.get(call)
    return dotted(parent.targets[0]) if isinstance(parent, ast.Assign) and dotted(parent.targets[0]) else "db"


# ---------------------------------------------------------------- too much freedom

_READ_ONLY = re.compile(r"mode=ro|immutable=1|query_only|set_authorizer|read_?only", re.I)
_INSIDE = {
    "is_relative_to", "relative_to", "resolve", "realpath", "abspath", "commonpath", "basename", "startswith", "name",
}


@more("runs-anything")
def any_command_or_file(facts: Facts) -> Found:
    for name, module, function in facts.tool_functions():
        params = {a.arg for a in [*function.args.args, *function.args.kwonlyargs]} - {"self", "ctx", "context"}
        steps = walk_here(function)
        calls = [n for n in steps if isinstance(n, ast.Call)]
        if any(_ASKED_FIRST.search(dotted(c.func).split(".")[-1]) for c in calls):
            continue
        for call in calls:
            if isinstance(call.func, ast.Attribute) and call.func.attr in ("execute", "executescript") and call.args:
                found = opened_by(facts, module, call.func.value)
                if found and dotted(call.args[0]) in params:
                    if not _READ_ONLY.search(ast.unparse(found[0])) and not _looks_at(function, params):
                        yield module, call, *_any_sql(name, found)
                        break
                elif found and (quoted := _quoted(function, call.args[0], params)):
                    yield module, call, *_loose_quote(call, *quoted, _DATABASES[found[1]])
                    break
            elif (path := _deleted(module, call)) is not None and dotted(path) in params:
                if not any(isinstance(n, ast.Attribute) and n.attr in _INSIDE for n in steps):
                    what = "folder" if call.func and dotted(call.func).endswith("rmtree") else "file"
                    yield (
                        module, call, f"Tool `{name}` can delete any {what} on your computer",
                        f"The model picks the {what}. When it gets a name wrong, or a web page it reads talks it into "
                        "something, there's no way back.",
                        "Ask before each one, or allow only what's in one folder: `if not "
                        f"Path({dotted(path)}).resolve().is_relative_to(FOLDER): return \"Not allowed\"`.",
                    )
                    break


def _looks_at(function: FunctionNode, params: set[str]) -> bool:
    """Does the function look at what the model wrote before it runs it?"""
    made = [n for n in walk_here(function) if isinstance(n, ast.Assign) and names_in(n.value) & params]
    names = params | {dotted(t) for n in made for t in n.targets}
    return any(isinstance(n, (ast.If, ast.IfExp, ast.Assert)) and names_in(n.test) & names for n in walk_here(function))


def _any_sql(name: str, found: tuple[ast.Call, str]) -> tuple[str, str, str]:
    call, maker = found
    fix = "Give it a database user that may only read."
    file = const_str(call.args[0]) if call.args else None
    if maker == "sqlite3.connect":
        address = f'"file:{file}?mode=ro"' if file and "file:" not in file else '"file:my.db?mode=ro"'
        fix = f"Open the database for reading only: `sqlite3.connect({address}, uri=True)`."
    return (
        f"Tool `{name}` can delete your whole database",
        "The model writes the command, and nothing looks at it. One `DROP TABLE`, or a `DELETE` without a `WHERE`, and "
        "the data is gone.",
        f"{fix} If it has to write too, ask before each command that doesn't start with SELECT.",
    )


def _quoted(
    function: FunctionNode, node: ast.expr, params: set[str]
) -> tuple[ast.JoinedStr, ast.FormattedValue] | None:
    """An f-string with a value from the model between quotes: f"... WHERE name = '{name}'"."""
    if isinstance(node, ast.Name):
        values = assigned(function, node.id)
        node = values[0] if len(values) == 1 else node
    if not isinstance(node, ast.JoinedStr):
        return None
    for before, value, after in zip(node.values, node.values[1:], [*node.values[2:], None]):
        if not isinstance(value, ast.FormattedValue) or not names_in(value.value) & params:
            continue
        if re.search(r"['\"]%?$", const_str(before) or "") and re.match(r"%?['\"]", const_str(after) or ""):
            return node, value
    return None


def _loose_quote(call: ast.Call, text: ast.JoinedStr, value: ast.FormattedValue, mark: str) -> tuple[str, str, str]:
    given = ast.unparse(value.value)
    parts = [const_str(v) if not isinstance(v, ast.FormattedValue) else None for v in text.values]
    fix = f"Write `{mark}` there, without quotes, and give the value apart: `execute(\"... = {mark}\", ({given},))`."
    if parts.count(None) == 1:
        before, after = parts[0] or "", (parts[2] or "" if len(parts) > 2 else "")
        percent = before.endswith("%") or after.startswith("%")
        start, end = re.sub(r"['\"]%?$", "", before), re.sub(r"^%?['\"]", "", after)
        whole = f"{start}{mark}{end}"
        if len(whole) < 90 and "\n" not in whole and '"' not in whole:
            wild = f'f"%{{{given}}}%"' if percent else given
            fix = f'Write `{ast.unparse(call.func)}("{whole}", ({wild},))`.'
    return (
        "An apostrophe breaks this command",
        "With a name like `O'Brien`, the quote ends too early and the database stops with an error. And what the model "
        "writes there can change the command itself, so that it shows or changes more than you meant.",
        fix,
    )


def _deleted(module: Module, call: ast.Call) -> ast.expr | None:
    """What this call deletes: os.remove(path), shutil.rmtree(path) and Path(path).unlink()."""
    if origin(module, call.func) in ("os.remove", "os.unlink", "shutil.rmtree", "os.removedirs") and call.args:
        inner = call.args[0]
    elif isinstance(call.func, ast.Attribute) and call.func.attr == "unlink":
        inner = call.func.value
    else:
        return None
    if isinstance(inner, ast.Call) and len(inner.args) == 1 and origin(module, inner.func) == "pathlib.Path":
        return inner.args[0]
    return inner if isinstance(inner, ast.Name) else None


# ---------------------------------------------------------------- a table that's cut off

_WHOLE = {
    "copy", "sort_values", "sort_index", "query", "merge", "join", "dropna", "fillna", "drop_duplicates", "reset_index",
    "rename", "drop", "astype", "assign",
}


@more("lost-answer")
def part_of_a_table(facts: Facts) -> Found:
    """str(table), which shows 10 rows and 50 characters of each cell."""
    for name, module, function in facts.tool_functions():
        if "pandas" not in module.imports or any("display." in (const_str(n) or "") for n in module.of(ast.Constant)):
            continue
        for back in walk_here(function):
            value = back.value if isinstance(back, ast.Return) else None
            if isinstance(value, ast.Call) and dotted(value.func) == "str" and len(value.args) == 1:
                value = value.args[0]
            elif isinstance(value, ast.JoinedStr):
                value = next((v.value for v in value.values if isinstance(v, ast.FormattedValue) and _is_table(
                    facts, module, function, v.value)), None)
            if value is None or not _is_table(facts, module, function, value):
                continue
            shown = ast.unparse(value)
            yield (
                module, back, "The model sees only a part of this table",
                "As text, a big pandas table shows its first and last 5 rows, and 50 characters of each cell. `...` "
                "stands for the rest, so the model has to guess.",
                f"Pick the rows it needs, and return `{shown}.to_csv(index=False)`.",
            )
            break


def _is_table(facts: Facts, module: Module, function: ast.AST, node: ast.AST, depth: int = 5) -> bool:
    if depth == 0:
        return False
    if isinstance(node, ast.Name):
        values = assigned(function, node.id) or assigned(module.tree, node.id)
        return bool(values) and _is_table(facts, module, function, values[-1], depth - 1)
    if isinstance(node, ast.Subscript):
        picks = isinstance(node.slice, (ast.Compare, ast.BinOp, ast.List, ast.Call))
        return picks and _is_table(facts, module, function, node.value, depth - 1)
    if isinstance(node, ast.Call):
        if re.fullmatch(r"pandas\.(read_(csv|excel|sql\w*|json|parquet|table)|DataFrame)", origin(module, node.func)):
            return not keyword(node, "nrows", "chunksize")
        if isinstance(node.func, ast.Attribute) and node.func.attr in _WHOLE:
            return _is_table(facts, module, function, node.func.value, depth - 1)
    return False
