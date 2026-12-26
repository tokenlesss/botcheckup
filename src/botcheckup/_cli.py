"""The botcheckup command."""

from __future__ import annotations

import argparse
import difflib
import json
import os
import shutil
import sys
from collections import Counter

from . import __version__, _usage
from ._lessons import LESSONS, LEVELS, explain
from ._repair import Repairs, repair
from ._report import check
from ._rules import RULES


def _explain(names: list[str]) -> int:
    width = min(shutil.get_terminal_size((88, 24)).columns, 100)
    unknown = [name for name in names if name not in LESSONS]
    if not names or names[0] in ("-h", "--help"):
        print("Choose one, such as `botcheckup explain tool-mismatch`.")
        for level, meaning in LEVELS.items():
            print(f"\n{meaning}\n")
            for name in LESSONS:
                if RULES[name].level == level:
                    print(f"  {name:<19} {RULES[name].summary}")
        return 0
    if unknown:
        near = difflib.get_close_matches(unknown[0].lower().replace("_", "-"), LESSONS, 1, 0.65)
        print(
            f"There is no check called {unknown[0]!r}."
            + (f" Did you mean `botcheckup explain {near[0]}`?" if near else "")
            + " To see them all, write `botcheckup explain`.", file=sys.stderr,
        )
        return 2
    print("\n\n\n".join(explain(name, width) for name in names))
    return 0


def _what_changed(repairs: Repairs, fixed: bool, color: bool) -> str:
    """The changes, and what is left to do."""
    left = len(repairs.left.problems)
    things, them = ("thing needs", "it") if left == 1 else ("things need", "them")
    if not repairs.done:
        if not left:
            return repairs.left.to_text()
        return f"There is nothing here that I can fix by myself. {left} {things} you. To see {them}:  botcheckup"
    out = []
    for name in repairs.files:
        out += [f"{name}: {'fixed' if fixed else 'this can be fixed'}", ""]
        titles = Counter(f.title for f in repairs.where[name])
        out += [f"  {title}" + (f" ({n} times)" if n > 1 else "") for title, n in titles.items()]
        out += ["", *(_painted(line, color) for line in repairs.diff(name)), ""]
    if fixed:
        out.append("Now run your agent once, to see that it does what you want.")
        out += [f"{left} more {things} you. To see {them}:  botcheckup"] if left else []
    else:
        out.append("Nothing is changed yet. To make these changes:  botcheckup --fix")
    return "\n".join(out)


def _painted(line: str, color: bool) -> str:
    code = {"-": "31", "+": "32", "@": "2"}.get(line[:1]) if color else None
    return f"  \033[{code}m{line}\033[0m" if code else f"  {line}"


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        code = _run(sys.argv[1:] if argv is None else argv)
        sys.stdout.flush()
        return code
    except BrokenPipeError:  # the reader has seen enough, as with `botcheckup | head`
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1


def _run(argv: list[str]) -> int:
    if argv[:1] == ["usage"]:  # a folder with that name is ./usage
        return _usage.command(argv[1:])
    if argv[:1] == ["explain"]:
        return _explain(argv[1:])
    parser = argparse.ArgumentParser(
        prog="botcheckup",
        description="A checkup for the AI agent you wrote. Reads the code, never runs it.",
        epilog="`botcheckup explain` shows each mistake with the code before and after the fix. "
        "Exit code: 0 when nothing needs fixing, 1 when something does, 2 when the checkup could not be done.",
    )
    parser.add_argument("paths", nargs="*", default=["."], help="files or folders to check (default: this folder)")
    ways = parser.add_mutually_exclusive_group()
    ways.add_argument("--fix", action="store_true", help="make the changes that are certain, and show them")
    ways.add_argument("--diff", action="store_true", help="only show what --fix would change")
    ways.add_argument("--for-agent", action="store_true", help="print the fixes as instructions for a coding agent")
    ways.add_argument("--github", action="store_true", help="also show the findings next to the code on GitHub")
    ways.add_argument("--json", action="store_true", help="print the result as JSON")
    ways.add_argument("--rules", action="store_true", help="list everything it checks")
    parser.add_argument("--version", action="version", version=f"botcheckup {__version__}")
    options = parser.parse_args(argv)

    if options.rules:
        for rule in RULES.values():
            print(f"{rule.name:<19} {rule.level:<7} {rule.summary}")
        return 0
    try:
        repairs = repair(options.paths, write=options.fix) if options.fix or options.diff else None
        report = repairs.left if repairs else check(*options.paths)
    except (FileNotFoundError, PermissionError) as error:
        print(error, file=sys.stderr)
        return 2
    found = {finding.rule: 1 for finding in report.findings}
    _usage.count({
        "checkups": 1, "for_agent": options.for_agent, "json": options.json, "fix": options.fix,
        "github": options.github, "clean": not report.problems, **found
    })
    _usage.send_if_due()
    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    if repairs:
        print(_what_changed(repairs, options.fix, color))
    elif options.json:
        print(json.dumps(report.to_dict(), indent=2))
    elif options.for_agent:
        print(report.to_agent())
    else:
        print(report.to_text(color=color, width=min(shutil.get_terminal_size((88, 24)).columns, 100)))
        if options.github and report.findings:
            print("\n" + report.to_github())
    if report.problems:
        return 1
    return 2 if report.unreadable or report.unfinished or not report.files else 0
