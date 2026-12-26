"""Counts which features get used. Off until a person says yes to `botcheckup usage on`.

What that yes covers:
- Only the names in COUNTS with whole numbers, and what report() adds. No ID, and no text from the program.
- While it's off, nothing is stored. Turning it off deletes what was stored.
- One ADDRESS. If a later version has another one, nothing is sent until the person says yes again.
- At most one report a week, so the number of reports shows how many computers use the package.

To use it in another package, copy this file and change PACKAGE and COUNTS. Call count() as soon as something is
used, because a server that is stopped by a signal never reaches its end, and again at the end for what came later.
Call send_if_due() when a run starts, and also whenever daily() says so, because a server can run for months. When a run
has several processes, count each feature in one of them only. command() is for `<package> usage`;
set COMMAND if yours has another name.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import sys
import threading
import time
from collections import Counter
from collections.abc import Mapping
from datetime import date
from pathlib import Path

PACKAGE = "botcheckup"
COMMAND = "usage"  # what a person types after the package's name. Only messages use it, so changing it keeps every earlier yes or no.
ADDRESS = ""  # where reports go. Empty: there is no such place yet, so nothing can be sent.
COUNTS = {
    "checkups": "checkups you ran",
    "for_agent": "of those, with --for-agent",
    "fix": "of those, with --fix",
    "json": "of those, with --json",
    "github": "of those, with --github",
    "clean": "of those, with nothing to fix",
    "endless-loop": "checkups that found: The agent's loop has no limit on steps.",
    "memory-wiped": "checkups that found: The conversation is reset while it's still going on, or it can't be read back.",
    "no-memory": "checkups that found: A chat forgets every question as soon as it's answered.",
    "only-first-tool": "checkups that found: Only one of the tool calls in a reply gets an answer.",
    "reply-not-saved": "checkups that found: Tool results are sent without the model's request before them.",
    "rebuilt-call": "checkups that found: Gemini's tool request is written out again, without its signature.",
    "missing-tool-id": "checkups that found: A tool result doesn't say which call it answers.",
    "result-not-text": "checkups that found: A tool result is the wrong kind of value, such as a dict where only text will do.",
    "tool-mismatch": "checkups that found: A tool's definition and its Python function disagree on the arguments.",
    "wrong-tool-shape": "checkups that found: A tool or its result is written in a way that this AI service refuses.",
    "wrong-argument": "checkups that found: An AI call lacks something it needs, or gets something it doesn't take.",
    "wrong-reply": "checkups that found: A reply is read in a way that works elsewhere, but not here.",
    "wrong-word": "checkups that found: The reason a reply stopped is compared with a word of another AI service.",
    "text-arguments": "checkups that found: What the model sends to a tool is used as a dict while it's text, or the other way.",
    "reply-saved-twice": "checkups that found: The model's message is saved again for every tool call in it.",
    "lost-answer": "checkups that found: A tool's answer never reaches the model.",
    "refused-tool": "checkups that found: A tool is made or called in a way that its framework refuses.",
    "wrong-message": "checkups that found: A message is written in a way that this AI service refuses.",
    "tool-without-code": "checkups that found: A tool is offered to the model, but nothing runs it.",
    "tool-crash": "checkups that found: One failing tool call ends the whole run.",
    "first-block-text": "checkups that found: The code assumes the first part of a reply is text.",
    "empty-text": "checkups that found: The code takes for granted that there's text, and sometimes there's nothing.",
    "broken-prompt": "checkups that found: A prompt isn't filled in the way you meant.",
    "wrong-search": "checkups that found: A search in your own texts stops, finds the wrong ones, or is never used.",
    "same-name": "checkups that found: A file has the same name as a package, so Python takes the wrong one.",
    "stops-too-soon": "checkups that found: The agent stops at the first text, while the model still wants to use a tool.",
    "used-up-stream": "checkups that found: A stream is read a second time, when nothing is left in it.",
    "long-answer": "checkups that found: The code asks for a longer answer than it can get.",
    "broken-import": "checkups that found: A file imports something of your own that isn't there, or not yet.",
    "wrong-package-list": "checkups that found: Your `requirements.txt` lacks a package, or asks for one that isn't it.",
    "keys-in-git": "checkups that found: Your keys are about to end up on GitHub, or they are there already.",
    "no-return": "checkups that found: A function asks the model, and doesn't hand back the answer.",
    "too-early": "checkups that found: Something runs too early, or is used before it's there.",
    "python-slip": "checkups that found: A function that asks the model trips over a rule of Python itself.",
    "text-as-number": "checkups that found: An answer is used as a number, and it's text.",
    "wrong-thread": "checkups that found: A tool uses a database that was opened in another thread.",
    "not-saved": "checkups that found: A change to a database is never saved.",
    "letter-by-letter": "checkups that found: A text is used as a list, so the code goes through its letters.",
    "typo": "checkups that found: A command, a setting, a class or a model is misspelled.",
    "unread-file": "checkups that found: The model gets a file's name, raw bytes or half a table, and not what's in the file.",
    "always-true": "checkups that found: A question in the code always gets the same answer.",
    "exact-answer": "checkups that found: The code counts on the exact words of a reply.",
    "no-date": "checkups that found: The model has to guess today's date.",
    "everyone-waits": "checkups that found: One slow answer makes everyone else wait.",
    "hidden-error": "checkups that found: When an AI call fails, nothing says why.",
    "other-model": "checkups that found: The code asks an AI service for a model of another one.",
    "long-text": "checkups that found: A long text doesn't fit in what Ollama reads at once.",
    "lost-work": "checkups that found: Answers you paid for get lost.",
    "asks-again": "checkups that found: The model is asked the same thing more than once.",
    "chat-app-limit": "checkups that found: A chat app refuses an answer that's too long or late, or hides the question.",
    "unused-prompt": "checkups that found: The instructions for the model are written down, but never sent.",
    "bare-request": "checkups that found: A web request to an AI service lacks something the service needs.",
    "no-tool-calls": "checkups that found: The code takes for granted that the model asks for a tool.",
    "late-key": "checkups that found: The key is loaded after the code that needs it, or it has another name.",
    "loose-json": "checkups that found: The code takes for granted that a reply is clean JSON.",
    "old-reply": "checkups that found: A loop keeps looking at the first reply.",
    "shared-memory": "checkups that found: Different people end up in the same conversation.",
    "missing-await": "checkups that found: Something async is never awaited, so it never runs.",
    "second-run": "checkups that found: Something works the first time, and stops the next time.",
    "run-inside-async": "checkups that found: Something that starts its own event loop is used where one is running already.",
    "cut-off-reply": "checkups that found: The code never checks whether a reply was cut off.",
    "gone-model": "checkups that found: The code asks for a model that no longer exists.",
    "leaving-model": "checkups that found: The code asks for a model that is about to be switched off.",
    "old-setting": "checkups that found: The model refuses a setting, or a setting it needs is missing.",
    "old-code": "checkups that found: The code uses a command that doesn't exist, or no longer does.",
    "old-package": "checkups that found: The code uses a package that its maker no longer supports.",
    "key-in-code": "checkups that found: A secret key is written in the code.",
    "runs-anything": "checkups that found: A tool lets the model run or delete anything.",
    "emoji-crash": "checkups that found: An answer goes into a file in a way that stops at the first emoji on Windows.",
    "tool-can-hang": "checkups that found: A tool can wait forever.",
    "whole-page": "checkups that found: A tool sends a whole web page to the model.",
    "vague-tool": "checkups that found: A tool's description is missing or too short to help the model.",
}
_MAX_BYTES = 1_000_000
# On Windows, threads that add a line at the same time can damage each other's. Elsewhere a line goes in whole, and a
# lock could stay locked for ever in a forked process.
_adding = contextlib.nullcontext() if hasattr(os, "fork") else threading.Lock()
_looked = time.monotonic()  # when daily() last said yes


def _folder() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / PACKAGE / "usage"  # not COMMAND: a new name must not lose or invent a yes


def _blocked() -> str:
    """The environment variable that keeps usage counts off, if there is one."""
    return next((v for v in ("DO_NOT_TRACK", "CI") if os.environ.get(v, "").lower() not in ("", "0", "false")), "")


def _agreed() -> str | None:
    """The address the person said yes to ("" if there was none), or None while it's off."""
    try:
        return None if _blocked() else (_folder() / "agreed").read_text("utf-8")
    except (OSError, ValueError, RuntimeError):  # not there, damaged, or no home folder: that's not a yes
        return None


def _read(path: Path) -> tuple[date | None, Counter[str]]:
    """The day of the oldest run in a file of counts, and the totals."""
    first, totals = None, Counter[str]()
    for line in path.read_text("utf-8", errors="replace").splitlines():
        try:
            run = json.loads(line)
            day, counts = date.fromisoformat(run["day"]), {k: int(run["counts"][k]) for k in COUNTS if k in run["counts"]}
        except (ValueError, KeyError, TypeError, OverflowError):
            continue  # a damaged line
        first = min(first or day, day)
        totals.update(counts)
    return first, totals


def report(totals: Mapping[str, int]) -> dict[str, object]:
    """Everything a report holds."""
    import platform  # these are slow to load, so only when they are needed
    from importlib import metadata

    try:
        version = metadata.version(PACKAGE)
    except metadata.PackageNotFoundError:
        version = "unknown"
    return {"package": PACKAGE, "version": version, "python": "{}.{}".format(*sys.version_info), "system": platform.system(), "counts": dict(totals)}


def count(run: Mapping[str, int]) -> None:
    """Add to the counts, if they are on. Give each thing once. Never raises."""
    try:
        counts = {k: int(run[k]) for k in COUNTS if run.get(k)}
        path = _folder() / "counts"
        if not counts or _agreed() is None or (path.exists() and path.stat().st_size > _MAX_BYTES):
            return
        # Always a new line, never a rewrite: with several programs at once, a rewrite can bring back counts that were already sent.
        with _adding, open(path, "a", encoding="utf-8") as f:  # fails if the folder is gone, which means it was just turned off
            f.write(json.dumps({"day": date.today().isoformat(), "counts": counts}) + "\n")
    except Exception:
        pass


def daily() -> bool:
    """True once a day in a program that goes on for long. Then it's time to count what is new and to call send_if_due()."""
    global _looked
    now = time.monotonic()
    if now - _looked < 86400:
        return False
    _looked = now
    return True


def is_on() -> bool:
    return _agreed() is not None


def send_if_due() -> None:
    """Send the counts if the last report was a week ago. Returns at once. Never raises."""
    if ADDRESS and _agreed() == ADDRESS:
        sending = threading.Thread(target=_send, daemon=True)
        sending.start()
        atexit.register(sending.join, 2)  # a short program would end before the report is out


def _send() -> None:
    import socket
    import urllib.error
    import urllib.request

    try:
        path, today = _folder() / "counts", date.today()
        first, _ = _read(path)
        if first is None or (today - first).days < 7:
            return
        # Only one program can take the file, so nothing is sent twice. Each uses a name of its own, because on Windows two
        # that rename it at the same moment can both succeed. The first one then finds its file gone, and stops. The random
        # part is for containers that share a home folder, and for numbers that are used again after a crash.
        os.utime(path)
        taken = path.replace(path.with_name(f"sending-{os.getpid()}-{threading.get_ident()}-{os.urandom(8).hex()}"))
        # A program that crashed right here left its file. It was never sent, and never will be. Only old ones are dropped,
        # so never the file of a program that is busy right now: that one was touched just before it was taken.
        for left in path.parent.glob("sending*"):
            with contextlib.suppress(OSError):  # gone just now, or it can't be deleted: that must not cost this report
                if left != taken and time.time() - left.stat().st_mtime > 86_400:
                    left.unlink()
        for wait in (0, 0.02, 0.05, 0.1, 0.2, 0.4, None):
            try:
                _, totals = _read(taken)
                lines = taken.read_bytes()
                taken.unlink()  # fails if it is gone: then another program sends it
                break
            except PermissionError:  # Windows, while another program that wanted the file, or a virus scanner, still has it open
                if wait is None:
                    raise
                time.sleep(wait)
        if _agreed() != ADDRESS or date.today() != today:
            return  # turned off just now, or the computer slept: drop these
        body = json.dumps(report(totals)).encode()
        try:
            urllib.request.urlopen(urllib.request.Request(ADDRESS, body, {"content-type": "application/json", "user-agent": PACKAGE}), timeout=5).close()
        except urllib.error.URLError as e:
            # Offline, so it certainly didn't leave: keep the counts. After any other failure it may have arrived, and
            # sending it again could count a run twice, so those are dropped.
            if isinstance(e.reason, (socket.gaierror, ConnectionRefusedError)) and _agreed() == ADDRESS and date.today() == today:
                with _adding, open(path, "ab") as f:
                    f.write(lines)
    except Exception:
        pass


def _delete() -> bool:
    folder = _folder()

    def ours() -> list[Path]:
        return [p for p in (folder / "agreed", folder / "counts", *folder.glob("sending*")) if p.exists()]

    for wait in (0, 0.05, 0.2):  # another program may be adding its line right now
        time.sleep(wait)
        try:
            for path in ours():
                path.unlink(missing_ok=True)
            folder.rmdir()
            return True
        except FileNotFoundError:
            return True
        except OSError:
            continue
    return not ours()


def _what() -> str:
    names = "\n".join(f"  {k:<19} {v}" for k, v in COUNTS.items())
    where = (
        f"At most once a week, a report goes to {ADDRESS}. Like any web request, it shows that server your internet address."
        if ADDRESS
        else f"There is nowhere to send reports yet, so the counts stay on this computer, in {_folder()}. If a later version can send them, it won't until you say yes again."
    )
    return f"What {PACKAGE} counts:\n{names}\n\nA report also has the versions of {PACKAGE} and Python, and the system, such as Windows. It never has prompts, answers, code, keys, file names, model names or an ID.\n\n{where}\n"


def _someone_is_there() -> bool:
    """A person can see the question and type an answer. When output is captured nobody sees it, and input() would wait for ever."""
    try:
        os.get_terminal_size(sys.stdout.fileno())  # isatty() isn't enough: Windows calls NUL a terminal
        return sys.stdin.isatty()
    except (AttributeError, OSError, ValueError):
        return False


def command(args: list[str]) -> int:
    """`<package> usage [on|off]`"""
    agreed, blocked = _agreed(), _blocked()
    if args == ["off"]:
        if not _delete():
            print(f"Couldn't delete everything in {_folder()}. Close programs that use {PACKAGE} and try again, or delete that folder yourself.")
            return 1
        print("Usage counts are off, and the stored ones are deleted.")
    elif args == ["on"]:
        print(_what())
        if blocked:
            print(f"They stay off, because {blocked} is set.")
            return 1
        if not _someone_is_there():
            print(f"This needs your own yes. Run `{PACKAGE} {COMMAND} on` yourself, in a terminal.")
            return 1
        try:
            yes = input("Turn usage counts on? [y/N] ").strip().lower() in ("y", "yes")
        except EOFError:  # nobody is there. Windows calls an empty stdin a terminal, so this isn't always caught above.
            print(f"\nNobody answered, so nothing changed. Run `{PACKAGE} {COMMAND} on` yourself, in a terminal.")
            return 1
        if not yes:
            print("Nothing changed.")
            return 0
        _delete()
        _folder().mkdir(parents=True, exist_ok=True)
        (_folder() / "agreed").write_text(ADDRESS, "utf-8")
        print(f"Usage counts are on. Thank you! Turn them off at any time with `{PACKAGE} {COMMAND} off`.")
    elif args:
        print(f"Use `{PACKAGE} {COMMAND}`, `{PACKAGE} {COMMAND} on` or `{PACKAGE} {COMMAND} off`.", file=sys.stderr)
        return 2
    elif agreed is None:
        print(f"Usage counts are off{f', because {blocked} is set' if blocked else ''}. Nothing is stored or sent.\n\n{_what()}\nTurn them on with `{PACKAGE} {COMMAND} on`.")
    else:
        path = _folder() / "counts"
        totals = _read(path)[1] if path.exists() else {}
        state = "they stay on this computer" if not ADDRESS else "reports are sent" if agreed == ADDRESS else f"nothing is sent until you run `{PACKAGE} {COMMAND} on` again, because the address is new"
        print(f"Usage counts are on, and {state}. The next report would be exactly this:\n\n{json.dumps(report(totals), indent=2)}\n\nTurn them off with `{PACKAGE} {COMMAND} off`.")
    return 0
