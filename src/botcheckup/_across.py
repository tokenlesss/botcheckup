"""Mistakes between the files of a project: names that aren't there, circles, and calls that don't fit."""

from __future__ import annotations

import ast
import difflib
import re
import sys
from collections.abc import Iterator
from pathlib import Path

from ._around import _PACKAGES
from ._changes import Changes, source_of, swap
from ._facts import FUNCTIONS, Facts, assigned, const_str, dict_items, dotted, keyword, walk_here
from ._project import FunctionNode, Module
from ._prompts import _PLACE, _SENT_AS, _braces, _is_a_variable
from ._rules import Found, more, rule


class Files:
    """The Python files of a project, and what each one imports from the others."""

    def __init__(self, facts: Facts) -> None:
        self.modules = [m for m in facts.project.modules if m.name.endswith(".py")]
        self.by_path = {m.name.replace("\\", "/").removesuffix(".py"): m for m in self.modules}
        self.packages = {p.removesuffix("__init__").rstrip("/") for p in self.by_path if p.endswith("__init__")}
        self.set_somewhere = {
            a.attr for m in facts.project.modules for a in m.of(ast.Attribute) if isinstance(a.ctx, ast.Store)
        }
        self.packages |= {  # without an __init__.py, which Python allows
            m.name.replace("\\", "/").rpartition("/")[0] for m in self.modules if any(
                n.level for n in m.of(ast.ImportFrom)
            )
        }
        self.tops = {folder.resolve() for folder in facts.project.folders}
        self._starts: dict[str, bool] = {}
        self._found: dict[tuple[str, str, int], Module | None] = {}
        self._names: dict[str, dict[str, int] | None] = {}
        self._given: dict[str, dict[str, tuple[Module, str]]] = {}

    def file(self, module: Module, name: str, level: int = 0) -> Module | None:
        """The project's own file behind `from tools.web import search`."""
        folder = module.name.replace("\\", "/").rpartition("/")[0]
        key = (folder, name, level)
        if key not in self._found:
            first = name.partition(".")[0]
            public = not level and (first in sys.stdlib_module_names or first in _PACKAGES)
            self._found[key] = None if public else self._look(folder, name, level)
        return self._found[key]

    def _look(self, folder: str, name: str, level: int) -> Module | None:
        above = [folder]
        while above[-1]:
            above.append(above[-1].rpartition("/")[0])
        for place in above[level - 1:level] if level else [p for p in above if self._is_a_start(p, folder)]:
            start = "/".join(filter(None, [place, *name.split(".")]))
            for found in (self.by_path.get(start), self.by_path.get(f"{start}/__init__")):
                if found is not None:
                    return found
        return None

    def _is_a_start(self, place: str, folder: str) -> bool:
        """Does Python look here for `import tools`? In the folder of the file that you start, or at the top."""
        inside = [part for part in self.packages if f"{place}/".startswith(f"{part}/")]
        if place == folder:
            return not inside
        if place not in self._starts:
            here = Path(place or ".")
            self._starts[place] = not inside and (here.name in ("src", "lib") or here.resolve() in self.tops or any(
                (here / mark).exists() for mark in ("pyproject.toml", "setup.py", "requirements.txt", ".git")
            ))
        return self._starts[place]

    def names(self, module: Module) -> dict[str, int] | None:
        if module.name not in self._names:
            self._names[module.name] = _names(module)
        return self._names[module.name]

    def given(self, module: Module) -> dict[str, tuple[Module, str]]:
        """What `from llm import ask as question` brings in: {"question": (llm.py, "ask")}"""
        if module.name not in self._given:
            self._given[module.name] = {
                alias.asname or alias.name: (other, alias.name) for node in module.of(ast.ImportFrom)
                if (other := self.file(module, node.module or "", node.level)) is not None for alias in node.names
            }
        return self._given[module.name]


def _files(facts: Facts) -> Files:
    known: Files | None = getattr(facts, "_botcheckup_files", None)
    if known is None:
        known = Files(facts)
        setattr(facts, "_botcheckup_files", known)
    return known


_HIDES = ("globals", "locals", "vars", "exec", "setattr", "sys.modules", "import_module")


def _names(module: Module) -> dict[str, int] | None:
    """What another file can import from this one, and the line where it's there. None when that can't be told."""
    names: dict[str, int] = {}

    def add(name: str | None, node: ast.AST) -> None:
        if name:
            line = getattr(node, "end_lineno", 0)
            names[name] = min(line, names.get(name, line))

    if any(a.name == "*" for n in module.of(ast.ImportFrom) for a in n.names) or any(
dotted(c.func) in _HIDES or dotted(c.func).endswith("import_module") for c in module.of(ast.Call)) or any(
        dotted(a) == "sys.modules" for a in module.of(ast.Attribute)
    ):
        return None
    for step in module.of(ast.Global):
        for name in step.names:
            add(name, step)
    for node in module.of(ast.Name, *FUNCTIONS, ast.ClassDef, ast.Import, ast.ImportFrom, ast.ExceptHandler):
        if module.scope_of(node) is not module.tree or module.class_of(node):
            continue
        if isinstance(node, ast.Name):
            add(node.id if isinstance(node.ctx, ast.Store) else None, node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                add(alias.asname or alias.name.split(".")[0], node)
        else:
            add(node.name, node)
    return None if "__getattr__" in names else names


def _may_fail(module: Module, node: ast.AST) -> bool:
    """Is it in a try, or only there for a type checker?"""
    return any(
        isinstance(a, ast.Try) or isinstance(a, ast.If) and "TYPE_CHECKING" in ast.unparse(a.test)
        for a in module.ancestors(node)
    )


def _uses_ai(facts: Facts) -> bool:
    return bool(facts.model_calls or facts.agents or facts.tools or facts.web_requests)


def _file(module: Module) -> str:
    return module.name.replace("\\", "/").rpartition("/")[2]


# ---------------------------------------------------------------- imports

@rule("broken-import", "breaks", "A file imports something of your own that isn't there, or not yet.")
def missing_name(facts: Facts) -> Found:
    """from helpers import ask_ai, where helpers.py calls it ask_model"""
    files = _files(facts)
    for module in files.modules if len(files.modules) > 1 and _uses_ai(facts) else ():
        for node in module.of(ast.ImportFrom):
            other = files.file(module, node.module or "", node.level)
            names = files.names(other) if other is not None and other is not module else None
            if other is None or names is None or _may_fail(module, node):
                continue
            for alias in node.names:
                if alias.name in names or alias.name[:2] in ("__", "*") or _is_a_part(files, other, alias.name):
                    continue
                yield (
                    module, node, f"`{_file(other)}` has no `{alias.name}`",
                    "Python stops at this line with an ImportError.", _or_this(files, alias.name, names, other),
                )
                break
        for plain in module.of(ast.Import):
            for alias in plain.names:
                other = files.file(module, alias.name)
                if other is None or other is module or "." in alias.name or other.name.endswith("__init__.py"):
                    continue
                names, name = files.names(other), alias.asname or alias.name
                if names is None or _is_set(module, name):
                    continue
                for use in module.of(ast.Attribute):
                    if isinstance(use.value, ast.Name) and use.value.id == name and use.attr not in names and (
                        not use.attr.startswith("__") and not _may_fail(module, use)
                        and use.attr not in files.set_somewhere
                    ):
                        yield (
                            module, use, f"`{_file(other)}` has no `{use.attr}`",
                            "Python stops at this line with an AttributeError.",
                            _or_this(files, use.attr, names, other),
                        )
                        break


def _or_this(files: Files, name: str, names: dict[str, int], other: Module) -> str:
    makers = [
        m for m in files.modules if any(n.name == name and n in m.tree.body for n in m.of(*FUNCTIONS, ast.ClassDef))
    ]
    if len(makers) == 1:
        return f"It's in `{_file(makers[0])}`, so import it from there."
    near = difflib.get_close_matches(name, names, 1, 0.5)
    if near:
        return f"It does have `{near[0]}`. Use the same name in both files."
    return f"Write `{name}` in `{_file(other)}`, or import it from the file that has it."


def _is_a_part(files: Files, package: Module, name: str) -> bool:
    """from tools import web, where tools is a folder with web.py in it"""
    folder = package.name.replace("\\", "/").removesuffix("__init__.py")
    if not package.name.endswith("__init__.py"):
        return False
    known = any(path.startswith(f"{folder}{name}") for path in files.by_path)
    return known or any(Path(folder or ".").glob(f"{name}*"))


def _is_set(module: Module, name: str) -> bool:
    """tools = ..., or def run(tools), which makes another thing of it"""
    return any(isinstance(n.ctx, ast.Store) and n.id == name for n in module.of(ast.Name)) or any(
        a.arg == name for a in module.of(ast.arg)
    )


@more("broken-import")
def circle(facts: Facts) -> Found:
    """agent.py starts with `from tools import run`, and tools.py with `from agent import ask`"""
    files = _files(facts)
    needs: dict[tuple[str, str], tuple[ast.ImportFrom, str]] = {}
    for module in files.modules if _uses_ai(facts) else ():
        for node in module.tree.body:
            if not isinstance(node, ast.ImportFrom) or node.module is None and not node.level:
                continue
            other = files.file(module, node.module or "", node.level)
            if other is None or other is module:
                continue
            there = files.names(other) or {}
            for alias in node.names:
                if alias.name in there and not _is_a_part(files, other, alias.name):
                    needs.setdefault((module.name, other.name), (node, alias.name))
    by_name = {module.name: module for module in files.modules}
    for (one, two), (first, wanted) in needs.items():
        if one > two or (two, one) not in needs:
            continue
        second, asked = needs[two, one]
        late, early = files.names(by_name[one]) or {}, files.names(by_name[two]) or {}
        # Whichever file starts, the other one wants something that comes after the import.
        if late.get(asked, 0) >= first.lineno and early.get(wanted, 0) >= second.lineno:
            here, there_ = by_name[two], by_name[one]
            yield (
                here, second, f"`{_file(there_)}` and `{_file(here)}` each need the other one first",
                f"Python reads `{_file(here)}` in the middle of `{_file(there_)}`, and `{asked}` isn't there yet. It "
                "stops with an ImportError.",
                f"Move this line into the function that uses `{asked}`. Or put `{asked}` in a third file that both "
                "import.",
            )


# ---------------------------------------------------------------- calls

def _function(files: Files, module: Module, call: ast.Call, wanted: set[str]) -> FunctionNode | None:
    """The function of the project that this call certainly goes to, when it has one of these names."""
    func = call.func
    if isinstance(func, ast.Name):
        owner, name = files.given(module).get(func.id, (module, func.id))
        if name not in wanted or owner is not module and (
            _is_set(module, func.id) or any(f.name == func.id for f in module.of(*FUNCTIONS))
        ) or owner is module and any((a.asname or a.name) == name for a in module.of(ast.alias)):
            return None
        for place in module.ancestors(call):
            if isinstance(place, FUNCTIONS) and (assigned(place, name) or name in {
                a.arg for a in ast.walk(place.args) if isinstance(a, ast.arg)
            } or any(isinstance(n, (*FUNCTIONS, ast.ClassDef)) and n.name == name for n in walk_here(place))):
                return None
    elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.attr in wanted:
        plain = {(a.asname or a.name): a.name for n in module.of(ast.Import) for a in n.names}
        other = files.file(module, plain[func.value.id]) if func.value.id in plain else None
        if other is None or _is_set(module, func.value.id):
            return None
        owner, name = other, func.attr
    else:
        return None
    made = [
        *(n for n in owner.of(*FUNCTIONS, ast.ClassDef) if n.name == name),
        *(n for n in owner.of(ast.Name) if n.id == name and isinstance(n.ctx, ast.Store)),
        *(n for n in owner.of(ast.alias) if (n.asname or n.name) == name),
    ]
    if len(made) == 1 and isinstance(made[0], FUNCTIONS) and not made[0].decorator_list and made[0] in owner.tree.body:
        return made[0]
    return None


@more("python-slip")
def call_that_doesnt_fit(facts: Facts) -> Found:
    """ask("Hi"), where it's def ask(prompt, system)"""
    files = _files(facts)
    wanted = {getattr(f, "name", "") for f in facts.callers}
    for module in files.modules if wanted else ():
        for call in module.of(ast.Call):
            if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
                continue
            function = _function(files, module, call, wanted)
            if function is None or function not in facts.callers:
                continue
            args, name = function.args, function.name
            spec = [a.arg for a in [*args.posonlyargs, *args.args]]
            takes = {*spec, *(a.arg for a in args.kwonlyargs)}
            given = {*spec[:len(call.args)], *(k.arg or "" for k in call.keywords)}
            needed = [
                *spec[:len(spec) - len(args.defaults)],
                *(a.arg for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is None),
            ]
            missing = [n for n in needed if n not in given]
            strange = [k for k in call.keywords if k.arg not in takes] if args.kwarg is None else []
            if strange:
                near = difflib.get_close_matches(str(strange[0].arg), sorted(takes - given), 1, 0.6)
                yield (
                    module, call, f"`{name}` doesn't take `{strange[0].arg}`",
                    f"Your function is `def {name}({ast.unparse(args)})`. Python stops here with a TypeError.",
                    f"Write `{near[0]}=` here." if near else
                    f"Add `{strange[0].arg}` to the function and use it there, or delete it here.",
                )
            elif len(call.args) > len(spec) and args.vararg is None:
                yield (
                    module, call, f"`{name}` gets {len(call.args)} values, and takes {len(spec) or 'none'}",
                    f"Your function is `def {name}({ast.unparse(args)})`. Python stops here with a TypeError.",
                    "Give it what's between those brackets, or change the function.",
                )
            elif missing:
                yield (
                    module, call, f"`{name}` needs `{missing[0]}` too",
                    f"Your function is `def {name}({ast.unparse(args)})`. Python stops here with a TypeError.",
                    f"Add `{missing[0]}=...` here, or give it a value to fall back on in the function: "
                    f"`{missing[0]}=None`.",
                )


# ---------------------------------------------------------------- prompts, searches and keys in another file

@more("broken-prompt")
def prompt_of_another_file(facts: Facts) -> Found:
    """instructions=prompts.SYSTEM, which says "You help {name}" """
    files = _files(facts)
    for call, (module, _) in facts.model_calls.items() if len(files.modules) > 1 else ():
        scope = module.scope_of(call)
        for part in [k.value for k in call.keywords if k.arg in _SENT_AS]:
            for node in _sent_as_it_is(part):
                text = _text_elsewhere(files, module, node)
                places = {m[1] for m in _PLACE.finditer(text or "")}
                known = sorted(place for place in places if _is_a_variable(module, scope, place))
                if known:
                    filled = ", ".join(f"{place}={place}" for place in sorted(places))
                    written = source_of(module, node)
                    yield (
                        module, node, f"The model sees `{{{known[0]}}}`, and not what's in it",
                        f"`{written}` is a plain text from another file. Nothing puts your `{known[0]}` in it.",
                        f"Write `{written}.format({filled})`.",
                        swap(module, node, f"{written}.format({filled})")
                        if places == set(known) == _braces(text or "") else (),
                    )


def _sent_as_it_is(node: ast.AST) -> Iterator[ast.expr]:
    if isinstance(node, (ast.Name, ast.Attribute)):
        yield node
    elif isinstance(node, (ast.List, ast.Tuple)):
        for item in node.elts:
            yield from _sent_as_it_is(item) if isinstance(item, ast.Dict) else ()
    elif isinstance(node, ast.Dict):
        for key, value in dict_items(node).items():
            yield from _sent_as_it_is(value) if key in ("content", "text", "parts") else ()


def _text_elsewhere(files: Files, module: Module, node: ast.expr) -> str | None:
    """The text behind SYSTEM or prompts.SYSTEM, when another file of the project has it."""
    owner = None
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        name, start = node.attr, node.value.id
        for step in module.of(ast.Import, ast.ImportFrom):
            for alias in step.names:
                if (alias.asname or alias.name) == start:
                    before = step.module if isinstance(step, ast.ImportFrom) else None
                    path = ".".join(filter(None, [before, alias.name]))
                    owner = files.file(module, path, getattr(step, "level", 0))
    elif isinstance(node, ast.Name):
        if assigned(module.scope_of(node), node.id) or assigned(module.tree, node.id):
            return None
        owner, name = files.given(module).get(node.id, (None, ""))
    values = assigned(owner.tree, name) if owner is not None else []
    return const_str(values[0]) if len(values) == 1 else None


@more("wrong-search")
def two_models_in_two_files(facts: Facts) -> Found:
    """ingest.py makes the numbers with one embedding model, and search.py with another."""
    used = []
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            if dotted(call.func).endswith("embeddings.create"):
                model = keyword(call, "model")
                values = assigned(module.scope_of(call), model.id) or assigned(module.tree, model.id) if (
                    isinstance(model, ast.Name)
                ) else [model]
                used.append((module, model, const_str(values[0]) if len(values) == 1 else None))
    if len(used) != 2:
        return
    (one, _, first), (two, node, second) = used
    if one is two or not first or not second or node is None or first == second:
        return
    folders = {m.name.replace("\\", "/").rpartition("/")[0] for m in (one, two)}
    shared = {const_str(c) or "" for c in one.of(ast.Constant)} & {const_str(c) or "" for c in two.of(ast.Constant)}
    if len(folders) == 1 and any(re.fullmatch(r"[\w./ -]+\.\w{2,7}", text) for text in shared):
        yield (
            two, node, "The texts and the question use different embedding models",
            f"`{_file(one)}` uses `{first}`, and this file `{second}`. Their numbers can't be compared. You get an "
            "error, or texts that have nothing to do with the question.",
            "Use the same model in both files, and make the numbers for your texts again if you saved them.",
        )


_CLIENTS = {
    "OpenAI": "openai_api_key", "AsyncOpenAI": "openai_api_key",
    "Anthropic": "anthropic_api_key", "AsyncAnthropic": "anthropic_api_key",
}


@more("late-key")
def key_stays_in_the_settings(facts: Facts) -> Found:
    """class Settings(BaseSettings) reads .env, and OpenAI() doesn't know about it"""
    modules = facts.project.modules
    fields: dict[str, tuple[Module, ast.ClassDef, ast.AnnAssign]] = {}
    for module in modules if any(m.imports & {"pydantic_settings"} for m in modules) else ():
        for owner in module.of(ast.ClassDef):
            if any(dotted(b).endswith("BaseSettings") for b in owner.bases) and "env_file" in ast.unparse(owner):
                for item in owner.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        fields[item.target.id.lower()] = (module, owner, item)
    if not fields or any("dotenv" in m.imports or any(
        dotted(a) in ("os.environ", "os.putenv") for a in m.of(ast.Attribute)) for m in modules
    ):
        return
    for module in modules:
        for call in module.of(ast.Call):
            field = _CLIENTS.get(dotted(call.func).split(".")[-1], "")
            if field not in fields or call.args or call.keywords or not module.imports & {"openai", "anthropic"}:
                continue
            home, owner, item = fields[field]
            holders = [
                t.id for step in home.tree.body if isinstance(step, ast.Assign) and isinstance(step.value, ast.Call)
                and dotted(step.value.func) == owner.name for t in step.targets if isinstance(t, ast.Name)
            ]
            written = f"{holders[0] if holders else 'settings'}.{ast.unparse(item.target)}" + (
                ".get_secret_value()" if "SecretStr" in ast.unparse(item.annotation) else ""
            )
            name = dotted(call.func)
            yield (
                module, call, f"`{name}()` doesn't get the key",
                f"`{owner.name}` reads it from your `.env` file, but keeps it to itself. `{name}()` only looks at the "
                "computer's own settings, and stops when it isn't there.",
                f"Write `{name}(api_key={written})`.",
                _with_key(module, call, name, holders, written),
            )


def _with_key(module: Module, call: ast.Call, name: str, holders: list[str], written: str) -> Changes:
    known = {a.asname or a.name for n in module.of(ast.ImportFrom) for a in n.names} | {
        n.id for n in module.of(ast.Name) if isinstance(n.ctx, ast.Store)
    }
    return swap(module, call, f"{name}(api_key={written})") if holders and holders[0] in known else ()


_FINDS_FILES = re.compile(r"import_module|walk_packages|iter_modules|__import__|run_path|spec_from_file|entry_points")


@more("tool-without-code")
def nobody_imports_the_tools(facts: Facts) -> Found:
    """@tool puts them in TOOLS while Python reads mytools.py, and no file imports that"""
    files = _files(facts)
    calls = (call for module in files.modules for call in module.of(ast.Call))
    if len(files.modules) < 3 or any(_FINDS_FILES.search(dotted(call.func)) for call in calls):
        return
    imported = set()
    for module in files.modules:
        for node in module.of(ast.Import, ast.ImportFrom):
            paths = [a.name for a in node.names] if isinstance(node, ast.Import) else [
                node.module or "", *(".".join(filter(None, [node.module, a.name])) for a in node.names)
            ]
            for path in paths:
                other = files.file(module, path, getattr(node, "level", 0))
                imported.add(other.name if other is not None and other is not module else "")
    for home in files.modules:
        for function in home.tree.body:
            table = _fills(home, function) if isinstance(function, ast.FunctionDef) else None
            if not isinstance(function, ast.FunctionDef) or table is None:
                continue
            users = [m for m in files.modules if m is not home and any(
                dotted(d.func if isinstance(d, ast.Call) else d).split(".")[-1] == function.name
                for f in m.of(*FUNCTIONS) for d in f.decorator_list
            )]
            starts = [m for m in files.modules if m is not home and m not in users and any(
                isinstance(n, ast.Name) and n.id == table for n in m.of(ast.Name)
            )]
            for module in users:
                if module.name in imported or not starts or _runs_by_itself(module):
                    continue
                yield (
                    module, module.tree.body[0], f"Nothing imports `{_file(module)}`, so its tools don't exist",
                    f"`@{function.name}` puts them in `{table}` while Python reads this file. No other file imports "
                    "it, so that never happens, and each call of these tools fails.",
                    f"Write `import {_file(module).removesuffix('.py')}` at the top of `{_file(starts[0])}`.",
                )


def _fills(module: Module, function: ast.FunctionDef) -> str | None:
    """TOOLS, for def tool(fn): TOOLS[fn.__name__] = fn"""
    for node in ast.walk(function):
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Name):
            values = assigned(module.tree, node.value.id)
            if len(values) == 1 and isinstance(values[0], (ast.Dict, ast.Call)):
                return node.value.id
    return None


def _runs_by_itself(module: Module) -> bool:
    return any(
        isinstance(step, ast.If) and "__name__" in ast.unparse(step.test)
        or isinstance(step, ast.Expr) and isinstance(step.value, ast.Call) for step in module.tree.body
    )
