"""Makes the changes that are certain. Each one has to take away its mistake, and may not bring a new one."""

from __future__ import annotations

import ast
import difflib
import os
import re
import tokenize
import warnings
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

from ._changes import Change, Changes
from ._project import Module, Project, load
from ._report import Report, examine
from ._rules import Finding

_ENDS = re.compile(rb"(?<=\n)|(?<=\r)(?!\n)")  # Python's idea of a line


@dataclass
class Repairs:
    """What changed, and what is left."""

    done: list[Finding] = field(default_factory=list)
    where: dict[str, list[Finding]] = field(default_factory=dict)  # the same, by the file that changed
    before: dict[str, str] = field(default_factory=dict)
    after: dict[str, str] = field(default_factory=dict)
    left: Report = field(default_factory=lambda: Report([]))
    pages: dict[str, Path] = field(default_factory=dict)  # the changed files that aren't Python

    @property
    def files(self) -> list[str]:
        return [name for name, text in self.after.items() if text != self.before[name]]

    def diff(self, name: str) -> list[str]:
        """The lines that changed in this file, each with the one above and below."""
        old, new = (texts[name].splitlines() for texts in (self.before, self.after))
        return list(difflib.unified_diff(old, new, lineterm="", n=1))[2:]


def apply(text: str, changes: Changes) -> str:
    """The text with these changes in it, which may not overlap."""
    lines = _ENDS.split(text.encode())
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    body = text.encode()
    newline = b"\r\n" if b"\r\n" in body else b"\n"
    for change in sorted(changes, key=lambda c: (c.start, c.end), reverse=True):
        first, last = (
            min(starts[min(line, len(starts)) - 1] + at, len(body)) for line, at in (change.start, change.end)
        )
        body = body[:first] + change.text.encode().replace(b"\n", newline) + body[last:]
    return body.decode()


def repair(paths: list[str | os.PathLike[str]], write: bool) -> Repairs:
    """Fix what has one certain fix. With write=False the files stay as they are."""
    project = load(paths or ["."])
    texts, coding = {}, {}
    for module in project.modules:
        if module.cells is None:
            texts[module.name], coding[module.name] = _read(module.name)
    result = mend(project, texts)
    if write:
        for name in result.files:
            Path(name).write_bytes(result.after[name].encode(coding.get(name, "utf-8")))
    return result


def mend(project: Project, texts: dict[str, str]) -> Repairs:
    """The same for a project in memory, with the text of its files."""
    result = Repairs(before=texts, after=dict(texts), left=examine(project))
    refused: set[tuple[str, str, str]] = set()
    for _ in range(20):
        _open_pages(project, result)
        ready = [
            f for f in result.left.findings if f.fixable and (f.file, f.rule, f.code) not in refused
            and all(c.module.name in result.after for c in result.left.changes[f])
        ]
        if not ready:
            break
        together = _that_fit(ready, result.left)
        for group in [together, *([f] for f in together if len(together) > 1)]:
            texts = _with_changes(result, group)
            new_project = _again(project, texts, result.pages) if texts else project
            report = examine(new_project)
            code = [text for name, text in texts.items() if name not in result.pages]
            if all(_compiles(t) for t in code) and _better(result.left, report, group):
                for finding in group:
                    for name in dict.fromkeys(c.module.name for c in result.left.changes[finding]):
                        result.where.setdefault(name, []).append(finding)
                project, result.left, result.after = new_project, report, {**result.after, **texts}
                result.done += group
                break
            if len(group) == 1:
                refused.add((group[0].file, group[0].rule, group[0].code))
        # The places have moved after a change, so it looks again before the next one.
    return result


def _read(name: str) -> tuple[str, str]:
    """The text of a file with its line ends as they are, and its encoding."""
    with open(name, "rb") as file:
        coding, _ = tokenize.detect_encoding(file.readline)
        file.seek(0)
        return file.read().decode(coding), coding


def _that_fit(ready: list[Finding], report: Report) -> list[Finding]:
    """The ones that don't touch the same piece of a file."""
    taken: list[Change] = []
    fit = []
    for finding in ready:
        changes = report.changes[finding]
        if not any(
            a.module is b.module and a.start <= b.end and b.start <= a.end for a in changes for b in taken
        ):
            taken += changes
            fit.append(finding)
    return fit


def _with_changes(result: Repairs, group: list[Finding]) -> dict[str, str]:
    by_file: dict[str, tuple[Module, list[Change]]] = {}
    for finding in group:
        for change in result.left.changes[finding]:
            by_file.setdefault(change.module.name, (change.module, []))[1].append(change)
    texts = {}
    for name, (module, changes) in by_file.items():
        ordered = sorted(changes, key=lambda c: (c.start, c.end))
        if any(a.end > b.start for a, b in zip(ordered, ordered[1:])):
            return {}
        needed = sorted({c.needs for c in changes if c.needs} - _imported(module))
        extra = tuple(_import_line(module, package) for package in reversed(needed))
        texts[name] = apply(result.after[name], (*changes, *extra))
    return texts  # nothing when two changes are in each other's way


def _imported(module: Module) -> set[str]:
    return {a.name for n in module.tree.body if isinstance(n, ast.Import) for a in n.names if not a.asname}


def _import_line(module: Module, package: str) -> Change:
    """Above the first import, or else above the first step."""
    steps = [
        n for n in module.tree.body
        if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))
        and not (isinstance(n, ast.ImportFrom) and n.module == "__future__")
    ]
    place = (steps[0].lineno, 0)
    return Change(module, place, place, f"import {package}\n")


def _open_pages(project: Project, result: Repairs) -> None:
    """Get the text of requirements.txt or .gitignore, once there's something to change in it."""
    for changes in result.left.changes.values():
        for change in changes:
            name, page = change.module.name, change.module.page
            if page and name not in result.pages:
                result.pages[name] = page
                result.before[name] = result.after[name] = project.read(page) if project.has(page) else ""


def _again(project: Project, texts: dict[str, str], pages: dict[str, Path]) -> Project:
    """The same project, with other texts in some of its files."""
    changed = project.changed | {pages[name]: text for name, text in texts.items() if name in pages}
    new = replace(project, modules=[], unreadable=list(project.unreadable), changed=changed)
    for module in project.modules:
        if module.name in texts:
            new.add_source(module.name, texts[module.name])
        else:
            new.modules.append(module)
    return new


def _better(old: Report, new: Report, group: list[Finding]) -> bool:
    """Are these mistakes gone, and is nothing new wrong?"""
    before, after = (Counter(map(_name, report.findings)) for report in (old, new))
    worse = after - (before - Counter(map(_name, group)))
    next_ones = {_name(f) for f in new.findings if f.fixable} - set(map(_name, group))  # it can do these after this one
    return len(new.unreadable) == len(old.unreadable) and set(worse) <= next_ones


def _compiles(text: str) -> bool:
    """Python only notices some mistakes when it compiles, such as `await` in the wrong place. This doesn't run it."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(text, "agent.py", "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    return True


def _name(finding: Finding) -> tuple[str, str, str]:
    return finding.file, finding.rule, finding.title
