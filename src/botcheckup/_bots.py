"""Checks for bots on Discord, Telegram and Slack: answers that are too long, or too late, for the app."""

from __future__ import annotations

import ast
import re

from ._changes import drop_argument
from ._facts import FUNCTIONS, Facts, dotted, keyword, unwrap, walk_here
from ._gaps import _whole_text
from ._mixups import _kind, _values
from ._project import Module
from ._rules import Found, more, rule

# The packages for each app, the longest message it takes, and what sends one.
_APPS = (
    ("Discord", {"discord", "nextcord", "disnake"}, 2000, {"send", "reply", "send_message", "edit"}),
    ("Telegram", {"telegram", "telebot", "aiogram", "pyrogram"}, 4096,
     {"reply_text", "send_message", "reply_to", "answer", "reply", "edit_text", "edit_message_text"}),
)


@rule("chat-app-limit", "breaks", "A chat app refuses an answer that's too long or late, or hides the question.")
def too_long(facts: Facts) -> Found:
    """await message.channel.send(reply.output_text)"""
    for module in facts.project.modules if facts.model_calls else ():
        for app, packages, limit, ways in _APPS:
            if not packages & module.imports or _knows_a_limit(module, limit):
                continue
            for call in module.of(ast.Call):
                if not isinstance(call.func, ast.Attribute) or call.func.attr not in ways:
                    continue
                text = _answer_in(facts, module, call)
                if text is None:
                    continue
                name = text.id if isinstance(text, ast.Name) else "text"
                send = ast.unparse(call.func).replace("edit_text", "reply_text") + "("
                send += "".join(f"{ast.unparse(a)}, " for a in call.args if a is not text)
                wait = "await " if isinstance(module.parents.get(call), ast.Await) else ""
                where = "" if isinstance(text, ast.Name) else ", with the answer in `text`"
                stars = " Leave out `parse_mode` too: Telegram refuses an answer with an unpaired `*`."
                yield (
                    module, call, f"{app} refuses messages of more than {limit:,} characters",
                    "An answer from a model is often longer. Then this line stops with an error, and nobody sees the "
                    "answer.",
                    f"Send it in parts{where}: `for i in range(0, len({name}), {limit}): "
                    f"{wait}{send}{name}[i:i + {limit}])`." + (stars if _has_a_style(module, call) else ""),
                )
                break


@more("chat-app-limit")
def half_a_pair_of_stars(facts: Facts) -> Found:
    """reply_text(answer, parse_mode="Markdown")"""
    _, packages, limit, ways = _APPS[1]
    for module in facts.project.modules if facts.model_calls else ():
        for call in module.of(ast.Call) if packages & module.imports else ():
            if not isinstance(call.func, ast.Attribute) or call.func.attr not in ways:
                continue
            if not _has_a_style(module, call) or _answer_in(facts, module, call) is None:
                continue
            if not _knows_a_limit(module, limit):
                break  # too_long says it
            yield (
                module, call, "Telegram refuses an answer with an unpaired `*`",
                "With `parse_mode`, every `*`, `_` and `<` in the text has to be part of a complete pair. A model "
                "doesn't keep to that, so some answers stop with \"Can't parse entities\", and nobody sees them.",
                "Delete `parse_mode`. Then every answer arrives, with its stars.",
                tuple(c for k in call.keywords if k.arg == "parse_mode" for c in drop_argument(module, call, k)),
            )
            break


def _has_a_style(module: Module, call: ast.Call) -> bool:
    """Does Telegram read the stars and lines in this message, without a way out when they're wrong?"""
    mode = keyword(call, "parse_mode")
    return mode is not None and not (isinstance(mode, ast.Constant) and mode.value is None) and not any(
        isinstance(a, ast.Try) for a in module.ancestors(call)
    )


def _answer_in(facts: Facts, module: Module, call: ast.Call) -> ast.expr | None:
    """The answer of a model that this call sends to a chat."""
    given = [*call.args, *(k.value for k in call.keywords if k.arg in ("content", "text"))]
    return next((g for g in given if _is_an_answer(facts, module, g)), None)


def _knows_a_limit(module: Module, limit: int) -> bool:
    """Does the code cut its messages, or tell the model how long they can be?"""
    for node in module.of(ast.Constant):
        parent = module.parents.get(node)
        if isinstance(parent, ast.keyword) and "token" in (parent.arg or ""):
            if isinstance(node.value, int) and node.value <= limit // 5:
                return True  # so few tokens can't get that long
        elif isinstance(node.value, int) and limit * 0.7 <= node.value <= limit:
            return True
        elif isinstance(node.value, str) and re.search(r"\d ?(characters|words)|\bsentences?\b", node.value):
            return True
    return any(dotted(n.func).endswith(("wrap", "chunks", "split_message", "smart_split")) for n in module.of(ast.Call))


def _is_an_answer(facts: Facts, module: Module, node: ast.AST, depth: int = 4) -> bool:
    """Is this the whole text of a reply?"""
    node = unwrap(node)
    if not depth:
        return False
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):  # ... .content or ""
        return _is_an_answer(facts, module, node.values[0], depth - 1)
    if isinstance(node, ast.JoinedStr):
        places = [v.value for v in node.values if isinstance(v, ast.FormattedValue)]
        return any(_is_an_answer(facts, module, place, depth - 1) for place in places)
    if isinstance(node, ast.Name):
        values = _values(module, node)
        if len(values) == 1 and not values[0][1]:
            return _is_an_answer(facts, module, values[0][0], depth - 1)
        return False
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "join" and len(node.args) == 1:
            parts = node.args[0]
            return isinstance(parts, (ast.GeneratorExp, ast.ListComp)) and (
                _kind(facts, module, parts.generators[0].iter) == "anthropic parts"
            )
        if target := facts.resolve(module, node.func):
            given = [n.value for n in walk_here(target[1]) if isinstance(n, ast.Return) and n.value is not None]
            return len(given) == 1 and _is_an_answer(facts, target[0], given[0], depth - 1)
    return _whole_text(facts, module, node) is not None


@more("chat-app-limit")
def too_late(facts: Facts) -> Found:
    """The AI call comes before interaction.response.send_message(...), or before ack()."""
    for module in facts.project.modules if facts.model_calls else ():
        for function in module.of(*FUNCTIONS):
            inside = walk_here(function)
            calls = [n for n in inside if isinstance(n, ast.Call)]
            names = {a.arg for a in ast.walk(function.args) if isinstance(a, ast.arg)}
            if "ack" in names and "slack_bolt" in module.imports:
                app, first = "Slack", [c for c in calls if dotted(c.func) == "ack"]
                fix = "Move `ack()` up, to the first line of the function."
            else:
                app, first = "Discord", [c for c in calls if re.search(
                    r"\.response\.(send_message|defer|edit_message|send_modal)$", dotted(c.func)
                )]
                fix = (
                    "Start the function with `await interaction.response.defer()`, and send the answer with "
                    "`await interaction.followup.send(...)`."
                )
            asks = [c for c in calls if c in facts.model_calls or (
                (target := facts.resolve(module, c.func)) is not None and target[1] in facts.callers
            )]
            if not first or not asks or min(c.lineno for c in asks) >= min(c.lineno for c in first):
                continue
            yield (
                module, min(asks, key=lambda c: c.lineno), f"{app} doesn't wait this long",
                "It wants to hear from you within 3 seconds, and a model often needs more. People then see an error"
                + (", and the answer is lost." if app == "Discord" else ", even when the answer comes later."),
                fix,
            )
