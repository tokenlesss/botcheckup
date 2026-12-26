"""The result of a checkup, as an object, as text, as JSON and as instructions for a coding agent."""

from __future__ import annotations

import gc
import os
import textwrap
from dataclasses import asdict, dataclass, field
from typing import Any

from ._changes import Changes
from ._facts import gather
from ._project import Project, load
from ._rules import LEVELS, Finding, model_loops, run_rules

_LABEL = {"breaks": "BREAKS", "costs": "COSTS", "risky": "RISKY", "tip": "TIP"}
_COLOR = {"breaks": "31", "costs": "33", "risky": "35", "tip": "36"}
_COUNT = {
    "breaks": "will break", "costs": "can cost you money", "risky": "risky", "tip": "worth improving",
}
_SORRY = (
    "botcheckup made a mistake of its own, and couldn't finish: {}. The other checks are done.\n"
    "Please show the code at https://github.com/tokenlesss/botcheckup/issues, so it can be fixed."
)


@dataclass
class Report:
    findings: list[Finding]
    files: int = 0
    model_calls: int = 0
    loops: int = 0
    tools: int = 0
    agents: int = 0  # made with a framework
    unreadable: list[tuple[str, str]] = field(default_factory=list)
    unfinished: list[str] = field(default_factory=list)  # checks that couldn't cope with this code
    changes: dict[Finding, Changes] = field(default_factory=dict, repr=False)  # what `botcheckup --fix` would do

    @property
    def healthy(self) -> bool:
        """True when agent code was found, all of it was read, and only tips are left."""
        return self.found_agent and not self.unreadable and not self.unfinished and not self.problems

    @property
    def found_agent(self) -> bool:
        return bool(self.model_calls or self.loops or self.tools or self.agents)

    @property
    def problems(self) -> list[Finding]:
        """The findings that need fixing: everything but tips."""
        return [f for f in self.findings if f.level != "tip"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "healthy": self.healthy,
            "found_agent": self.found_agent,
            "files": self.files,
            "model_calls": self.model_calls,
            "loops": self.loops,
            "tools": self.tools,
            "agents": self.agents,
            "unreadable": [{"file": f, "reason": r} for f, r in self.unreadable],
            "unfinished": self.unfinished,
            "findings": [asdict(f) for f in self.findings],
        }

    def __str__(self) -> str:
        return self.to_text()

    def to_text(self, color: bool = False, width: int = 88) -> str:
        def paint(text: str, code: str) -> str:
            return f"\033[{code}m{text}\033[0m" if color else text

        def block(text: str) -> list[str]:
            return textwrap.wrap(text, max(width - 10, 40), break_long_words=False, break_on_hyphens=False)

        out = [self._opening(), ""]
        current = None
        told: dict[tuple[str, str, str], Finding] = {}
        for item in self.findings:
            if item.file != current:
                current = item.file
                out += [paint(current, "1"), ""]
            label = paint(f"{_LABEL[item.level]:<7}", f"1;{_COLOR[item.level]}")
            out.append(f"  {label} {paint(item.title, '1')} {paint(f'({item.rule})', '2')}")
            place = f"line {item.line}" + (f": {_short(item.code, width - 22)}" if item.code else "")
            if item.line:  # and not a file as a whole
                out.append(f"          {paint(place, '2')}")
            first = told.setdefault((item.title, item.why, item.fix), item)
            if first is item:
                out += [f"          {line}" for line in block(item.why)]
                fix = block(f"Fix: {item.fix}")
            else:
                where = "" if first.file == item.file else f" of {first.file}"
                fix = block(f"The same as line {first.line}{where}.")
            out.append(f"          {paint(fix[0], '32')}")
            out += [f"          {paint(line, '32')}" for line in fix[1:]]
            out.append("")
        for file, reason in self.unreadable:
            out += [f"Could not read {file}: {reason}", ""]
        if self.unfinished:
            out += [_SORRY.format(", ".join(self.unfinished)), ""]
        out.append(self._closing())
        return "\n".join(out)

    def _opening(self) -> str:
        parts = [_n(self.loops, "agent loop")] if self.loops else []
        if self.agents and not self.loops:
            parts.append(_n(self.agents, "agent"))
        elif self.model_calls and not self.loops:
            parts.append(_n(self.model_calls, "AI call"))
        if self.tools:
            parts.append(_n(self.tools, "tool"))
        read = f"botcheckup read {_n(self.files, 'file')}"
        return f"{read} and found {' and '.join(parts)}." if self.found_agent else f"{read}."

    def _closing(self) -> str:
        if not self.files:
            return (
                "There is no Python file or notebook here that isn't a test. Go to the folder of your project first,\n"
                "or name it: `botcheckup path/to/my_agent`."
            )
        if len(self.unreadable) == self.files:
            return "Python can't run code it can't read, so fix that first. Then try again."
        if not self.found_agent and not self.findings:
            return (
                "No agent found, so there was nothing to check. botcheckup looks for calls made with the\n"
                "Anthropic, OpenAI, Gemini, Ollama, LiteLLM or LangChain packages, for agents made with other\n"
                "frameworks, and for tools."
            )
        if not self.findings:
            if self.unfinished:
                return "Nothing else wrong that I can see. I read the code without running it, so do test it too."
            return "Nothing wrong that I can see. I read the code without running it, so do test it too."
        counts = [f"{n} {_COUNT[level]}" for level in LEVELS if (n := sum(f.level == level for f in self.findings))]
        worst = min(self.findings, key=lambda f: LEVELS.index(f.level)).rule
        ready = sum(f.fixable for f in self.findings)
        by_itself = f"See what I can fix, {ready} of these:"
        return "\n".join([
            f"{', '.join(counts)}.",
            f"See the code before and after a fix:  botcheckup explain {worst}",
            *([f"{by_itself:<38}botcheckup --diff"] if ready else []),
            "Ask your coding agent to fix these:  botcheckup --for-agent",
        ])

    def to_github(self) -> str:
        """The lines that make GitHub show each finding next to the code of a pull request."""
        kinds = {"breaks": "error", "costs": "warning", "risky": "warning", "tip": "notice"}
        out = []
        for f in self.findings:
            place = f"file={_quoted(f.file)}" + (f",line={f.line}" if f.line else "")
            words = f"{f.why}\nFix: {f.fix}\nMore: botcheckup explain {f.rule}"
            out.append(f"::{kinds[f.level]} {place},title={_quoted(f.title)}::{_quoted(words, text=True)}")
        return "\n".join(out)

    def to_agent(self) -> str:
        """Instructions a coding agent can follow to fix everything."""
        if not self.findings:
            return self._closing()
        out = [
            "# Fix these problems in the agent code",
            "",
            "Found by botcheckup, which reads the code without running it. For each one, open the file, check that "
            "the problem is real, and make the smallest change that fixes it. Keep the program's behaviour "
            "otherwise the same. Line numbers are from before your edits.",
            "",
        ]
        if ready := sum(f.fixable for f in self.findings):
            out += [
                f"Start with `botcheckup --fix`. It makes the changes for {ready} of these by itself and shows them. "
                "Check those, and do the rest.",
                "",
            ]
        same: dict[tuple[str, str, str], list[Finding]] = {}
        for item in sorted(self.findings, key=lambda f: LEVELS.index(f.level)):
            same.setdefault((item.title, item.why, item.fix), []).append(item)
        for number, places in enumerate(same.values(), 1):
            item = places[0]
            out += [
                f"## {number}. {item.title}",
                "",
                *(
                    f"- Where: `{at.file}`" + (f", line {at.line}" if at.line else "")
                    + (f": `{_short(at.code, 100)}`" if at.code else "")
                    for at in places
                ),
                f"- Problem ({item.level}): {item.why}",
                f"- Fix: {item.fix}",
                f"- Rule: `{item.rule}`",
                "",
            ]
        for file, reason in self.unreadable:
            out += [f"Also: `{file}` could not be read ({reason}).", ""]
        if self.unfinished:
            out += [_SORRY.format(", ".join(self.unfinished)), ""]
        out += [
            "When you are done, run `botcheckup` again. If something it reports is not a real problem, leave the code "
            "alone, put `# botcheckup: ignore[rule-name]` on that line, and tell the user why. "
            "`botcheckup explain rule-name` shows the code before and after a fix.",
        ]
        return "\n".join(out)


def _quoted(words: str, text: bool = False) -> str:
    """The way GitHub wants it, where a line end would end the message, and a comma the title."""
    for sign in "%\r\n" + ("" if text else ":,"):
        words = words.replace(sign, f"%{ord(sign):02X}")
    return words


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _short(text: str, width: int) -> str:
    return text if len(text) <= width else text[: max(width - 3, 10)] + "..."


def examine(project: Project) -> Report:
    facts = gather(project)
    found = run_rules(facts)
    return Report(
        findings=list(found),
        changes=found,
        files=len(project.modules) + len(project.unreadable),
        model_calls=len(facts.model_calls) + len(facts.web_requests),
        loops=len(model_loops(facts)),
        tools=len(facts.tools),
        agents=facts.agents,
        unreadable=project.unreadable,
        unfinished=list(dict.fromkeys(facts.unfinished)),
    )


def check(*paths: str | os.PathLike[str]) -> Report:
    """Check files or folders. With no path, checks the current folder."""
    # Python's memory clean-up waits meanwhile: in a big project it takes most of the time, and finds nothing to clean.
    was_on = gc.isenabled()
    gc.disable()
    try:
        return examine(load(list(paths) or ["."]))
    finally:
        if was_on:
            gc.enable()


def check_source(source: str, name: str = "agent.py") -> Report:
    """Check Python code held in a string."""
    project = Project()
    project.add_source(name, source)
    return examine(project)
