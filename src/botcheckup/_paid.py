"""Checks for answers you pay for and don't keep, or pay for twice."""

from __future__ import annotations

import ast
import re

from ._bots import _is_an_answer
from ._facts import Facts, const_str, dotted, keyword, names_in, walk_here
from ._project import Module
from ._rules import Found, _guarded, more, rule


def _asks(facts: Facts, module: Module, call: ast.AST) -> bool:
    if not isinstance(call, ast.Call):
        return False
    target = facts.resolve(module, call.func)
    return call in facts.model_calls or target is not None and target[1] in facts.callers


@rule("lost-work", "costs", "Answers you paid for get lost.")
def lost_work(facts: Facts) -> Found:
    for module in dict.fromkeys(module for module, _ in facts.model_calls.values()):
        for loop in module.of(ast.For):
            assert isinstance(loop, ast.For)
            inside = walk_here(loop)
            asks = [n for n in inside if _asks(facts, module, n)]
            if not asks:
                continue
            if found := _overwritten(facts, module, loop, inside):
                yield found
            elif _long_list(loop) and not any(_guarded(module, a) for a in asks):
                if not (save := _saved_after(module, loop)):
                    continue
                yield (
                    module, asks[0], "One error, and all the answers are gone",
                    f"They're only saved on line {save.lineno}, after the loop. When call 80 of 100 fails, the program "
                    "stops there, and you pay for the first 79 again.",
                    "Save each answer as soon as you have it: `with open(\"answers.txt\", \"a\") as file: "
                    "file.write(answer + \"\\n\")`, inside the loop.",
                )


def _overwritten(
    facts: Facts, module: Module, loop: ast.For, inside: list[ast.AST]
) -> tuple[Module, ast.AST, str, str, str] | None:
    """for line in lines: ... open("out.txt", "w").write(answer)"""
    changing = {n.id for n in ast.walk(loop) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    for call in inside:
        if not isinstance(call, ast.Call) or dotted(call.func) != "open" or not call.args:
            continue
        mode = call.args[1] if len(call.args) > 1 else keyword(call, "mode")
        if const_str(mode) not in ("w", "wt") or not isinstance(call.args[0], (ast.Constant, ast.Name)):
            continue
        if isinstance(call.args[0], ast.Name) and call.args[0].id in changing:
            continue
        block = next((a for a in module.ancestors(call) if isinstance(a, (ast.With, ast.stmt))), loop)
        writes = [
            n for n in ast.walk(block)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "write"
        ]
        if any(isinstance(n, (ast.Break, ast.Return)) for n in inside):
            continue
        if any(w.args and _is_an_answer(facts, module, w.args[0]) for w in writes):
            name = ast.unparse(call.args[0])
            return (
                module, call, "Every answer replaces the one before",
                "`\"w\"` empties the file each time it's opened. At the end there's only one answer in it, and you "
                "paid for all of them.", f"Write `open({name}, \"a\")`, which adds to what's there.",
            )
    return None


def _long_list(loop: ast.For) -> bool:
    """Could this loop go round often?"""
    source = loop.iter
    if isinstance(source, (ast.List, ast.Tuple)):
        return len(source.elts) > 9
    if isinstance(source, ast.Call) and dotted(source.func) == "range":
        ends = [a.value for a in source.args if isinstance(a, ast.Constant) and isinstance(a.value, int)]
        return not ends or max(ends) > 9
    return True


def _saved_after(module: Module, loop: ast.For) -> ast.Call | None:
    """The first thing that writes the collected answers to a file, after the loop."""
    kept = {""}
    for node in walk_here(loop):
        if isinstance(node, ast.Call):
            way = node.func.attr if isinstance(node.func, ast.Attribute) else dotted(node.func)
            if re.fullmatch(r"write|writelines|dump|writerow|save\w*|commit", way):
                return None
            if isinstance(node.func, ast.Attribute) and way == "append":
                kept.add(dotted(node.func.value))
        elif isinstance(node, ast.Assign):
            kept |= {dotted(t.value) for t in node.targets if isinstance(t, ast.Subscript)}
    kept.remove("")
    holder = module.parents.get(loop)
    for block in (getattr(holder, "body", []), getattr(holder, "orelse", [])):
        if loop in block:
            for step in block[block.index(loop) + 1:]:
                for call in ast.walk(step):
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and (
                        call.func.attr in ("to_csv", "to_excel", "to_json", "write", "writelines", "writerows", "dump")
                    ) and kept & {ast.unparse(n) for n in ast.walk(call) if isinstance(n, (ast.Name, ast.Attribute))}:
                        return call
    return None


# ---------------------------------------------------------------- the same question again

@rule("asks-again", "costs", "The model is asked the same thing more than once.")
def asks_again(facts: Facts) -> Found:
    for module in facts.project.modules if facts.model_calls else ():
        yield from _twice(facts, module)
        if "streamlit" not in module.imports:
            continue
        for call in module.of(ast.Call):
            if not _asks(facts, module, call):
                continue
            scope = module.scope_of(call)
            if scope is not module.tree and getattr(scope, "name", "") != "main":
                continue
            target = None if call in facts.model_calls else facts.resolve(module, call.func)
            if target and (target[1].decorator_list or "st" in names_in(target[1])):
                continue  # it may keep the answer, or wait for a click
            if any(isinstance(a, _MAYBE) for a in module.ancestors(call)):
                continue
            stops = [n for n in module.of(ast.Call) if dotted(n.func).endswith(("st.stop", "st.form_submit_button"))]
            if any(n.lineno < call.lineno for n in stops):
                continue
            yield (
                module, call, "The page asks the model again after every click",
                "Streamlit runs this file from the top each time somebody opens the page or touches something on it. "
                "This call isn't behind an `if`, so you pay every time, even before there's a question.",
                "Put it behind a button: `if st.button(\"Ask\"):`.",
            )
            break


_MAYBE = (ast.If, ast.IfExp, ast.For, ast.While, ast.Try, ast.BoolOp)


def _twice(facts: Facts, module: Module) -> Found:
    """if ask(question): print(ask(question))"""
    for node in module.of(ast.If, ast.IfExp):
        assert isinstance(node, (ast.If, ast.IfExp))
        calls = [c for c in ast.walk(node.test) if isinstance(c, ast.Call) and (c.args or c.keywords)]
        first = {ast.dump(c) for c in calls if _asks(facts, module, c)}
        body = node.body if isinstance(node.body, list) else [node.body]
        for call in [c for step in body for c in ast.walk(step) if isinstance(c, ast.Call)] if first else ():
            if ast.dump(call) in first:
                shown = ast.unparse(call)
                yield (
                    module, call, "This asks the model the same thing twice",
                    "You pay for two answers, and the second one can be different from the one you looked at.",
                    f"Keep the first one: `answer = {shown if len(shown) < 60 else '...'}`, and use `answer` in both "
                    "places.",
                )
                break


@more("empty-text")
def not_there_yet(facts: Facts) -> Found:
    """st.session_state.answer, which only gets a value after a click"""
    for module in facts.project.modules:
        if "streamlit" not in module.imports:
            continue
        attributes = [n for n in module.of(ast.Attribute) if isinstance(n, ast.Attribute)]
        spots = [n for n in attributes if dotted(n.value) == "st.session_state"]
        known = {n.value for n in module.of(ast.Constant) if isinstance(n.value, str)}
        for name in dict.fromkeys(n.attr for n in spots if isinstance(n.ctx, ast.Load)):
            sets = [n for n in spots if n.attr == name and isinstance(n.ctx, ast.Store)]
            if name in known or not sets or not all(_after_a_click(module, s) for s in sets):
                continue
            for read in spots:
                if read.attr != name or not isinstance(read.ctx, ast.Load) or module.scope_of(read) is not module.tree:
                    continue
                if any(isinstance(a, (ast.If, ast.IfExp, ast.Try, ast.BoolOp)) for a in module.ancestors(read)):
                    continue
                yield (
                    module, read, f"`st.session_state.{name}` isn't there yet",
                    "Streamlit runs the whole file as soon as somebody opens the page, so before the first click. This "
                    "line then stops with an AttributeError.",
                    f"Write `if \"{name}\" in st.session_state:` above it.",
                )
                break


def _after_a_click(module: Module, node: ast.AST) -> bool:
    return any(
        isinstance(a, ast.If) and re.search(r"button|chat_input|submitted|text_input|uploader", ast.unparse(a.test))
        for a in module.ancestors(node)
    )
