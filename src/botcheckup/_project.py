"""Finds and parses the files to check. Nothing here imports or runs them."""

from __future__ import annotations

import ast
import json
import os
import re
import tokenize
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    "__pycache__", "node_modules", "site-packages", "venv", "env", "build", "dist",
    "tests", "test", "migrations",
}

# Files that say which versions a project uses.
_PINS = re.compile(
    r"[\w.-]*requirements[\w.-]*\.txt|pyproject\.toml|setup\.(py|cfg)|Pipfile|environment\.ya?ml|(uv|poetry)\.lock"
)
_INSTALLED = tuple(  # in the environment of the project: its folder names say the versions
    f"{env}/{packages}/{package}-*.dist-info"
    for env in (".venv", "venv", "env") for packages in ("lib/python*/site-packages", "Lib/site-packages")
    for package in ("openai", "anthropic", "langchain", "pydantic_ai", "pydantic_ai_slim")
)

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


_ONLY_TEXT = {"ctx", "id", "attr", "arg", "kind", "type_comment", "level", "module", "simple", "is_async", "conversion"}
_HOLDS: dict[type, tuple[str, ...]] = {ast.Constant: ()}  # for each type, the fields that can have nodes in them


def children(node: ast.AST) -> list[ast.AST]:
    """ast.iter_child_nodes, without the marks that only say whether a name is read or set."""
    kind = type(node)
    if (names := _HOLDS.get(kind)) is None:
        names = _HOLDS[kind] = tuple(name for name in node._fields if name not in _ONLY_TEXT)
    found: list[ast.AST] = []
    for name in names:
        value = getattr(node, name, None)
        if isinstance(value, list):
            found += [item for item in value if isinstance(item, ast.AST)]
        elif isinstance(value, ast.AST):
            found.append(value)
    return found


@dataclass(eq=False)
class Module:
    """One parsed file."""

    name: str
    tree: ast.Module
    lines: list[str]
    cells: list[tuple[int, int]] | None = None  # notebooks: (cell number, first line)
    nodes: dict[type, list[Any]] = field(default_factory=dict)  # every node in the file, by type
    parents: dict[ast.AST, ast.AST] = field(default_factory=dict)
    imports: set[str] = field(default_factory=set)
    renamed: dict[str, str] = field(default_factory=dict)  # from x import prompt as ask: {"ask": "prompt"}
    origins: dict[str, str] | None = None  # filled in when asked for: {"tool": "langchain.tools.tool"}
    page: Path | None = None  # where it is, when it isn't Python: requirements.txt or .gitignore

    def __post_init__(self) -> None:
        waiting: list[ast.AST] = [self.tree]
        for parent in waiting:  # it grows as it goes, so this is ast.walk, only faster
            self.nodes.setdefault(type(parent), []).append(parent)
            inside = children(parent)
            waiting += inside
            for child in inside:
                self.parents[child] = parent
        for plain in self.of(ast.Import):
            self.imports.update(a.name.split(".")[0] for a in plain.names)
        for named in self.of(ast.ImportFrom):
            if named.module:
                self.imports.add("google_adk" if named.module.startswith("google.adk") else named.module.split(".")[0])
            self.renamed.update((a.asname, a.name) for a in named.names if a.asname)

    def of(self, *kinds: type) -> list[Any]:
        """Every node of these types."""
        return [node for kind in kinds for node in self.nodes.get(kind, [])]

    @property
    def scopes(self) -> list[Any]:
        return [self.tree, *self.of(ast.FunctionDef, ast.AsyncFunctionDef)]

    def ancestors(self, node: ast.AST) -> Iterator[ast.AST]:
        while (node := self.parents.get(node)) is not None:  # type: ignore[assignment]
            yield node

    def scope_of(self, node: ast.AST) -> ast.AST:
        """The function that holds this node, or the module."""
        for parent in self.ancestors(node):
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return parent
        return self.tree

    def class_of(self, node: ast.AST) -> ast.ClassDef | None:
        for parent in self.ancestors(node):
            if isinstance(parent, ast.ClassDef):
                return parent
        return None

    def place(self, line: int) -> tuple[str, int]:
        """The name and line to show, with the cell for a notebook."""
        if self.cells:
            for number, first in reversed(self.cells):
                if line >= first:
                    return f"{self.name} cell {number}", line - first + 1
        return self.name, line

    def text(self, line: int) -> str:
        return self.lines[line - 1].strip() if 0 < line <= len(self.lines) else ""


@dataclass
class Project:
    modules: list[Module] = field(default_factory=list)
    unreadable: list[tuple[str, str]] = field(default_factory=list)
    pins: str = ""  # the text of the files that say which versions it uses
    folders: list[Path] = field(default_factory=list)  # where it was read from. Empty for code in memory
    changed: dict[Path, str] = field(default_factory=dict)  # what --fix wants in files that aren't Python

    def has(self, file: Path) -> bool:
        return file in self.changed or file.is_file()

    def read(self, file: Path) -> str:
        """The text of a file that isn't Python, with its line ends as they are."""
        if file in self.changed:
            return self.changed[file]
        body = file.read_bytes()
        # PowerShell's `pip freeze > requirements.txt` writes UTF-16, and pip reads that too.
        return body.decode("utf-16" if body[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8", errors="replace")

    def is_own(self, package: str) -> bool:
        """Is this the code of the package itself? Then its names are where its own folders have them."""
        files = {m.name.replace("\\", "/") for m in self.modules}
        start = f"{package}/__init__.py"
        return any(
            file == start or file.endswith("/" + start) and file.removesuffix(start) + "__init__.py" not in files
            for file in files
        )

    def pins_old(self, package: str, before: int = 1) -> bool:
        """Does the project keep this package at a version before 1.0, or before another one?"""
        name = re.sub("[-_]", "[-_]", package)
        asked = rf"""(?<![\w./-]){name}(?:\[[^\]]*\])?["']?\s*(=\s*(?:\{{\s*version\s*=\s*)?["'])?([^"'#;\n]*)"""
        for poetry, wanted in re.findall(asked, self.pins, re.I):
            for part in wanted.split(","):
                if version := re.match(r"\s*\(?\s*(===?|~=|<=?|\^|~|=|)\s*(\d+)((?:\.\d+)*)", part):
                    sign, major, rest = version[1], int(version[2]), version[3]
                    below = sign == "<" and major == before and not rest.strip(".0")
                    if (sign or poetry) and (major < before or below):
                        return True
        locked = re.findall(rf"""^name = "{name}"\nversion = "(\d+)""", self.pins, re.M | re.I)
        return any(int(major) < before for major in locked)

    def pins_below(self, package: str, version: str) -> bool:
        """Does the project ask for a version of this package from before this one?"""
        limit = tuple(int(n) for n in version.split("."))
        name = re.sub("[-_]", "[-_]", package)
        asked = rf"""(?<![\w./-]){name}(?:\[[^\]]*\])?["']?\s*(=\s*(?:\{{\s*version\s*=\s*)?["'])?([^"'#;\n]*)"""
        for poetry, wanted in re.findall(asked, self.pins, re.I):
            for part in wanted.split(","):
                if found := re.match(r"\s*\(?\s*(===?|~=|<=?|\^|~|=|)\s*(\d+(?:\.\d+)*)", part):
                    given = tuple(int(n) for n in found[2].split("."))
                    if (found[1] or poetry) and (given < limit or found[1] == "<" and given == limit):
                        return True
        locked = re.findall(rf"""^name = "{name}"\nversion = "(\d+(?:\.\d+)*)""", self.pins, re.M | re.I)
        return any(tuple(int(n) for n in found.split(".")) < limit for found in locked)

    def add_pins(self, folder: Path, files: list[str] | None = None) -> None:
        """Read which versions the files in a folder ask for."""
        try:
            for name in sorted(files if files is not None else os.listdir(folder)):
                if _PINS.fullmatch(name) or folder.name == "requirements" and name.endswith(".txt"):
                    self.pins += (folder / name).read_text(encoding="utf-8", errors="replace") + "\n"
        except OSError:
            pass

    def add_surroundings(self, folder: Path) -> None:
        """The same for the folders above, up to the top of the repository, and for what is installed there."""
        above = [folder, *list(folder.resolve().parents)[:4]]
        top = next((i for i, place in enumerate(above) if (place / ".git").exists()), 0)
        for place in above[:top + 1]:
            self.add_pins(place)
            for installed in (found for pattern in _INSTALLED for found in place.glob(pattern)):
                package, _, version = installed.name.removesuffix(".dist-info").partition("-")
                self.pins += f"{package}=={version}\n"

    def add_source(self, name: str, source: str, cells: list[tuple[int, int]] | None = None) -> None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # such as a stray backslash, which isn't what we look for
                tree = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
            line = getattr(error, "lineno", None)
            reason = getattr(error, "msg", None) or str(error) or type(error).__name__
            here = source.splitlines()[line - 1] if line and line <= len(source.splitlines()) else ""
            reason = f"{reason} (line {line})" if line else reason
            self.unreadable.append((name, reason + _what_to_do(reason, here)))
            return
        self.modules.append(Module(name, tree, source.splitlines(), cells))

    def add_file(self, path: Path, name: str) -> None:
        try:
            if path.suffix == ".ipynb":
                source, cells = _notebook_source(path.read_text(encoding="utf-8"))
                self.add_source(name, source, cells)
            else:
                with tokenize.open(path) as handle:
                    self.add_source(name, handle.read())
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, KeyError, TypeError) as error:
            self.unreadable.append((name, str(error) or type(error).__name__))


def _what_to_do(reason: str, line: str) -> str:
    """More about an error that people get when they copy code from a web page."""
    if re.match(r"\s*(python3? -m )?pip3? install\b", line):
        return ". That line belongs in the terminal, and not in the file"
    if re.search(r"U\+(201[89ABCDEF]|00AB|00BB)", reason):
        return ". These are curly quotes, from a web page or a text document. Type them again as straight ones"
    if re.search(r"non-printable character|U\+(00A0|200B|FEFF|2003|2009)", reason):
        return ". It came along when the code was copied. Delete the spaces on that line, and type them again"
    return ""


def _notebook_source(text: str) -> tuple[str, list[tuple[int, int]]]:
    lines: list[str] = []
    cells: list[tuple[int, int]] = []
    for number, cell in enumerate(json.loads(text)["cells"], 1):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        body = (source if isinstance(source, str) else "".join(source)).splitlines()
        if body and body[0].startswith("%%"):
            continue
        cells.append((number, len(lines) + 1))
        for line in body:
            bare = line.lstrip()
            # "!pip install x" and "%time" are not Python.
            lines.append(line[: len(line) - len(bare)] + "pass" if bare[:1] in ("!", "%") else line)
    return "\n".join(lines) + "\n", cells


def _walk(root: Path) -> Iterator[tuple[Path, list[str]]]:
    """Every folder with its files, without environments, caches and tests."""
    for folder, dirs, files in os.walk(root):
        here = Path(folder)
        dirs[:] = sorted(
            d for d in dirs
            if d not in SKIP_DIRS and not d.startswith(".") and not (here / d / "pyvenv.cfg").exists()
        )
        yield here, files


def _is_code(file: str) -> bool:
    """Is it a .py or .ipynb file, and not a test?"""
    is_test = file.startswith("test_") or file.endswith("_test.py") or file == "conftest.py"
    return file.endswith((".py", ".ipynb")) and not is_test


def load(paths: list[str | os.PathLike[str]]) -> Project:
    project = Project()
    seen: set[Path] = set()

    def add(file: Path) -> None:
        if (key := file.resolve()) not in seen:
            seen.add(key)
            project.add_file(file, _shown_name(file))

    for raw in paths:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"There is no file or folder called {str(raw)!r}.")
        folder = path if path.is_dir() else path.parent
        project.folders.append(folder)
        project.add_surroundings(folder)
        if path.is_file():
            add(path)
            continue
        for folder, files in _walk(path):
            if folder != path:
                project.add_pins(folder, files)
            for name in sorted(filter(_is_code, files)):
                add(folder / name)
    return project


def _shown_name(file: Path) -> str:
    try:
        return file.resolve().relative_to(Path.cwd()).as_posix()
    except ValueError:
        return file.as_posix()
