"""The checks. Each one stays quiet when it can't tell."""

from __future__ import annotations

import ast
import difflib
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date
from itertools import chain

from ._changes import Changes, add_argument, drop_argument, swap, words, wrap
from ._facts import (
    FRAMEWORKS,
    FUNCTIONS,
    Facts,
    Loop,
    Tool,
    assigned,
    const_str,
    dict_items,
    dotted,
    has_spread,
    is_tool_input,
    keyword,
    made_by,
    names_in,
    tool_kit,
    unwrap,
    uses_langchain,
    walk_here,
)
from ._models import ENDINGS, openai_refuses, plain, refuses
from ._project import FunctionNode, Module

LEVELS = ("breaks", "costs", "risky", "tip")


@dataclass(frozen=True)
class Finding:
    """One problem, in plain words."""

    rule: str
    level: str  # "breaks", "costs", "risky" or "tip"
    file: str
    line: int
    title: str
    why: str
    fix: str
    code: str = ""
    fixable: bool = False  # can `botcheckup --fix` do it?


Found = Iterator[  # module, node, title, why, fix, and the change to the code when there is one certain fix
    tuple[Module, ast.AST, str, str, str] | tuple[Module, ast.AST, str, str, str, Changes]
]


@dataclass(frozen=True)
class Rule:
    name: str
    level: str
    summary: str
    run: Callable[[Facts], Found]


RULES: dict[str, Rule] = {}
_WAYS: dict[str, list[Callable[[Facts], Found]]] = {}  # each check, and the other ways to look for the same mistake


def rule(name: str, level: str, summary: str) -> Callable[[Callable[[Facts], Found]], Callable[[Facts], Found]]:
    ways = _WAYS.setdefault(name, [])

    def add(run: Callable[[Facts], Found]) -> Callable[[Facts], Found]:
        ways.insert(0, run)
        RULES[name] = Rule(name, level, summary, lambda facts: chain.from_iterable(way(facts) for way in ways))
        return run
    return add


def more(name: str) -> Callable[[Callable[[Facts], Found]], Callable[[Facts], Found]]:
    """Another way to look for the same mistake."""
    def add(run: Callable[[Facts], Found]) -> Callable[[Facts], Found]:
        _WAYS.setdefault(name, []).append(run)
        return run
    return add


# ---------------------------------------------------------------- loops

_LIMIT_WORDS = re.compile(
    r"limit|budget|max_(?!tokens)|exceed|deadline|timeout|timed_out|expired|cancel|abort|interrupt|shutdown|"
    r"terminated|truncated", re.I
)
_PERSON_WORDS = {
    "input", "prompt", "ask", "recv", "receive", "receive_text", "receive_json", "readline", "read_until", "listen",
    "is_pressed", "read_key", "getch", "prompt_async",
}
_ASKS_A_PERSON = re.compile(
    r"^(?!get_final_message)_*(read|get|wait_for|ask_for|prompt_for)_(\w+_)?(input|line|message|command|question)$"
)
_PROMPT_CLASS = re.compile(r"Prompt\w*\.(run|ask|get)$|^(questionary|inquirer)\.")
_TOOL_REQUESTS = {"tool_calls", "function_calls", "has_tool_calls", "stop_reason", "finish_reason"}
_MODEL_DECIDES = re.compile(r"stop_reason|finish_reason|tool_call|tool_use|function_call|^done$|finished", re.I)


def model_loops(facts: Facts) -> list[Loop]:
    """The innermost loops that call a model."""
    if facts.loops is not None:
        return facts.loops
    loops: list[Loop] = []
    for module in facts.project.modules:
        for node in module.of(ast.While, ast.For, ast.AsyncFor):
            if facts.calls_model(module, node):
                inner = any(
                    isinstance(n, (ast.While, ast.For, ast.AsyncFor)) and facts.calls_model(module, n)
                    for n in walk_here(node)
                )
                if not inner:
                    loops.append(Loop(module, node, module.scope_of(node)))
            elif _is_agent_loop(facts, node):
                loops.append(Loop(module, node, module.scope_of(node)))
    facts.loops = loops
    return loops


def _is_agent_loop(facts: Facts, loop: ast.AST) -> bool:
    """A loop that hands messages and tools to something, and then looks for tool calls in what comes back."""
    nodes = walk_here(loop)
    return any(isinstance(n, ast.Call) and n in facts.indirect_calls for n in nodes) and any(
        isinstance(n, ast.Attribute) and n.attr in _TOOL_REQUESTS for n in nodes
    )


def _is_order(test: ast.AST, counters: set[str]) -> bool:
    """True for a comparison that can act as a limit, such as step >= 20."""
    for node in ast.walk(test):
        if not isinstance(node, ast.Compare):
            continue
        sides = [node.left, *node.comparators]
        for op in node.ops:
            if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                empty_check = any(isinstance(s, ast.Constant) and s.value in (0, 1) for s in sides) and any(
                    isinstance(s, ast.Call) and dotted(s.func) == "len" for s in sides
                )
                if not empty_check:
                    return True
            elif isinstance(op, ast.Eq) and any(isinstance(s, ast.Name) and s.id in counters for s in sides):
                return True
    return False


def _leaves(node: ast.If) -> bool:
    return any(
        isinstance(n, (ast.Break, ast.Return, ast.Raise))
        or isinstance(n, ast.Call) and dotted(n.func) in ("sys.exit", "exit", "quit")
        for n in walk_here(node)
    )


def _has_limit(facts: Facts, loop: Loop) -> bool:
    node = loop.node
    if not facts.calls_model(loop.module, node) and any(_LIMIT_WORDS.search(name) for name in names_in(node)):
        return True  # the model is called somewhere else, so the limit may be there too
    counters = {
        n.target.id for n in walk_here(node) if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name)
    }
    if isinstance(node, ast.While) and (_is_order(node.test, counters) or _LIMIT_WORDS.search(ast.unparse(node.test))):
        return True
    model_here = any(n in facts.model_calls for n in walk_here(node))
    for item in walk_here(node):
        if isinstance(item, ast.If) and _leaves(item):
            if _is_order(item.test, counters) or _LIMIT_WORDS.search(ast.unparse(item.test)):
                return True
        elif isinstance(item, ast.ExceptHandler) and any(
            isinstance(n, ast.If) and _leaves(n) for n in walk_here(item)
        ):
            return True  # it retries after an error, and something decides when to give up
        elif isinstance(item, ast.Call):
            name = dotted(item.func).split(".")[-1]
            name = loop.module.renamed.get(name, name)
            own = facts.resolve(loop.module, item.func)
            if own is not None:
                asks = _asks_inside(facts, *own, 0 if model_here else 3)
            else:
                asks = name in _PERSON_WORDS or name == "get" and not item.args and not item.keywords
            if asks or _ASKS_A_PERSON.match(name) or _PROMPT_CLASS.search(dotted(item.func)):
                return True  # a person or a queue sets the pace
    if any(_waits_long(n) for n in node.body):
        return True  # it runs on a timer, so it's meant to go on
    return any(
        isinstance(a, (ast.With, ast.AsyncWith)) and "timeout" in ast.unparse(a.items[0].context_expr)
        for a in loop.module.ancestors(node)
    )


def _asks_inside(facts: Facts, module: Module, function: ast.AST, depth: int) -> bool:
    """Does this function wait for a person, itself or through the project's other functions?"""
    for call in walk_here(function):
        if isinstance(call, ast.Call):
            if dotted(call.func).split(".")[-1] in _PERSON_WORDS:
                return True
            if depth and (own := facts.resolve(module, call.func)) and own[1] is not function:
                if _asks_inside(facts, *own, depth - 1):
                    return True
    return False


def _waits_long(step: ast.stmt) -> bool:
    """True when every round ends with a long wait, such as time.sleep(60) or time.sleep(interval)."""
    for item in step.body if isinstance(step, ast.Try) else [step]:
        call = unwrap(item.value) if isinstance(item, ast.Expr) else None
        if isinstance(call, ast.Call) and call.args and dotted(call.func) in ("time.sleep", "asyncio.sleep", "sleep"):
            for node in ast.walk(call.args[0]):
                if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and node.value >= 30:
                    return True
                if isinstance(node, (ast.Name, ast.Attribute)) and "interval" in dotted(node).lower():
                    return True
    return False


def _goes_on(node: ast.AST) -> bool:
    """True for a loop that has no end of its own."""
    if isinstance(node, ast.While):
        test = node.test
        if isinstance(test, ast.Constant):
            return bool(test.value)
        return any(_MODEL_DECIDES.search(name) for name in names_in(test))
    if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
        return dotted(node.iter.func) in ("itertools.count", "count")
    return False


def _always_leaves(steps: list[ast.stmt]) -> bool:
    """True when nothing can get past these steps, because one of them returns or breaks."""
    return any(
        isinstance(s, (ast.Return, ast.Break)) or isinstance(s, (ast.With, ast.AsyncWith)) and _always_leaves(s.body)
        for s in steps
    )


def _only_retries(loop: ast.AST) -> list[ast.ExceptHandler] | None:
    """What a loop does about errors, if it goes round only after one: the good way through leaves it."""
    for step in getattr(loop, "body", []):
        if isinstance(step, ast.Try) and _always_leaves([*step.body, *step.orelse]):
            return step.handlers
    return None


def _tries_itself_again(facts: Facts, module: Module, function: FunctionNode) -> ast.Call | None:
    """except Exception: return ask(question), with nothing that counts the tries."""
    names = [a.arg for a in [*function.args.posonlyargs, *function.args.args] if a.arg not in ("self", "cls")]
    for handler in (h for n in walk_here(function) if isinstance(n, ast.Try) for h in n.handlers):
        kinds = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type or ast.Name("Exception")]
        if not any(re.search(r"(^|\.)(Base)?Exception$|(API|OpenAI|Anthropic)Error$", dotted(kind)) for kind in kinds):
            continue  # waiting for a busy service can end well
        *before, last = handler.body
        calls = [step.value.value if isinstance(step.value, ast.Await) else step.value
                 for step in before if isinstance(step, ast.Expr)]
        if len(calls) < len(before) or not all(
            isinstance(c, ast.Call) and re.search(r"^print$|sleep$|^log\w*\.", dotted(c.func)) for c in calls
        ):
            continue  # it may change something first
        for call in walk_here(last):
            if isinstance(call, ast.Call) and (target := facts.resolve(module, call.func)) and target[1] is function:
                if not isinstance(last, (ast.If, ast.Try)) and not call.keywords and (
                    [dotted(a) for a in call.args] == names[:len(call.args)]
                ):
                    return call
    return None


def _runs_once(loop: ast.AST) -> bool:
    """True for a loop that always leaves in its first round."""
    return _always_leaves(getattr(loop, "body", [])) and not any(isinstance(n, ast.Continue) for n in walk_here(loop))


@rule("endless-loop", "costs", "The agent's loop has no limit on steps.")
def endless_loop(facts: Facts) -> Found:
    for loop in model_loops(facts):
        if not _goes_on(loop.node) or _runs_once(loop.node) or _has_limit(facts, loop):
            continue
        handlers = _only_retries(loop.node)
        if handlers is not None:
            if not all(any(isinstance(n, (ast.Return, ast.Break, ast.Raise)) for n in h.body) for h in handlers):
                yield (
                    loop.module, loop.node, "This loop tries again forever",
                    "When a request can never work, because the key is wrong or the model is gone, your program hangs "
                    "here and keeps sending it.",
                    "Use `for attempt in range(5):`, and raise the error after the last try. The OpenAI and Anthropic "
                    "packages already try again twice by themselves.",
                )
        else:
            yield (
                loop.module, loop.node, "This loop has no step limit",
                "It only ends when the model decides to stop. A confused model can go round all night"
                + ("." if _apis(facts, loop.module) == {"ollama"} else ", and you pay for every step."),
                "Replace it with `for step in range(20):` and add an `else:` after the loop that says "
                "the agent ran out of steps. Pick a number that suits the job.",
            )
    for module in facts.project.modules:
        for function in module.of(*FUNCTIONS):
            if function in facts.callers and (again := _tries_itself_again(facts, module, function)):
                yield (
                    module, again, "This function tries again forever",
                    "When a request can never work, because the key is wrong or the model is gone, it calls itself "
                    "again and again.",
                    "Use `for attempt in range(5):` around the request, and raise the error after the last try. The "
                    "OpenAI and Anthropic packages already try again twice by themselves.",
                )
        for node in module.of(ast.Call):
            for word in node.keywords:
                if word.arg in ("max_iterations", "max_turns", "max_steps", "recursion_limit") and (
                    isinstance(word.value, ast.Constant) and word.value.value is None
                    and dotted(node.func) not in ("dict", "Field", "field")
                ):
                    yield (
                        module, word.value, f"`{word.arg}=None` switches off the step limit",
                        "With no limit, a confused model can keep going, and you pay for every step.",
                        f"Set a number, such as `{word.arg}=20`.",
                        swap(module, word.value, "20"),
                    )


@rule("memory-wiped", "breaks", "The conversation is reset while it's still going on, or it can't be read back.")
def memory_wiped(facts: Facts) -> Found:
    for loop in model_loops(facts):
        over = loop.node.iter if not isinstance(loop.node, ast.While) else None
        counts = isinstance(over, ast.Call) and dotted(over.func).split(".")[-1] in ("range", "count")
        if over is not None and not counts:
            continue  # a fresh start for each item of a list is fine
        calls = [n for n in walk_here(loop.node) if isinstance(n, ast.Call) and n in facts.model_calls]
        if not calls:
            continue
        for item in loop.node.body:
            if not (isinstance(item, ast.Assign) and isinstance(item.value, ast.List) and item.value.elts):
                continue
            name = dotted(item.targets[0])
            sent = any(
                _is_or_extends(value, name)
                for c in calls if (value := _sent(facts, c)) is not None
            )
            last_call = max(c.lineno for c in calls)
            grown = any(
                isinstance(n, ast.Call) and dotted(n.func) in (f"{name}.append", f"{name}.extend")
                and n.lineno > last_call and _mentions_result(facts, loop.scope, n.args)
                for n in walk_here(loop.node)
            )
            if name and sent and grown and item.lineno < calls[0].lineno:
                yield (
                    loop.module, item, f"`{name}` starts over on every step",
                    "The model forgets what it just did, so it asks for the same tool again and again.",
                    f"Move `{name} = [...]` above the loop, so it is set once.",
                )


@rule("no-memory", "tip", "A chat forgets every question as soon as it's answered.")
def no_memory(facts: Facts) -> Found:
    for module in facts.project.modules:
        for loop in module.of(ast.While):
            nodes = walk_here(loop)
            if not any(isinstance(n, ast.Call) and dotted(n.func) == "input" for n in nodes):
                continue
            calls = [(module, n) for n in nodes if isinstance(n, ast.Call) and n in facts.model_calls]
            for node in nodes:
                target = facts.resolve(module, node.func) if isinstance(node, ast.Call) else None
                if target and target[1] in facts.callers:
                    calls += [(target[0], n) for n in walk_here(target[1]) if n in facts.model_calls]
            if len(calls) == 1 and _starts_fresh(facts, *calls[0], loop):
                yield (
                    module, loop, "This chat forgets what was said before",
                    "Every question goes to the model in a new list, so it can't look back: \"make it shorter\" means "
                    "nothing to it.",
                    "Make one list above the loop. Add each question and each answer to it, and send all of it.",
                )


def _starts_fresh(facts: Facts, module: Module, call: ast.Call, loop: ast.AST) -> bool:
    """Is a new list of plain messages sent, made after the question was asked?"""
    sent = _sent(facts, call)
    if isinstance(sent, ast.Name):
        scope = module.scope_of(call)
        values = assigned(scope, sent.id)
        grown = any(isinstance(n, ast.Attribute) and dotted(n.value) == sent.id for n in walk_here(scope))
        inside = values and (not isinstance(scope, ast.Module) or any(n is values[0] for n in walk_here(loop)))
        sent = values[0] if len(values) == 1 and inside and not grown else None
    if not isinstance(sent, ast.List) or keyword(call, "previous_response_id", "conversation", "tools"):
        return False
    for entry in sent.elts:
        items = dict_items(entry) if isinstance(entry, ast.Dict) else {}
        if const_str(items.get("role")) not in ("user", "system", "developer"):
            return False
        if any(_looks_back(module.scope_of(call), value) for value in items.values()):
            return False
    return True


_TEXT_WORK = {"input", "str", "strip", "lower", "format", "join", "replace", "dedent"}
_EARLIER = re.compile(r"memor|histor|context|previous|earlier|summary|transcript|conversation|chat_?log", re.I)


def _looks_back(scope: ast.AST, value: ast.AST, deep: bool = True) -> bool:
    """Could this text hold what was said before, because it has such a name or comes from somewhere else?"""
    for node in ast.walk(value):
        if isinstance(node, ast.Call) and dotted(node.func).split(".")[-1] not in _TEXT_WORK:
            return True
        if isinstance(node, (ast.Name, ast.Attribute)) and _EARLIER.search(dotted(node)):
            return True
        if deep and isinstance(node, ast.Name) and any(
            _looks_back(scope, v, False) for v in assigned(scope, node.id)
        ):
            return True
        if isinstance(node, ast.Name) and any(
            isinstance(n, ast.AugAssign) and dotted(n.target) == node.id for n in walk_here(scope)
        ):
            return True  # text that grows
    return False


# ---------------------------------------------------------------- answering tool calls

def _result_names(facts: Facts, scope: ast.AST) -> set[str]:
    """Names in a scope that hold tool results."""
    found: set[str] = set()
    for _ in range(2):
        for node in walk_here(scope):
            if isinstance(node, ast.Assign) and _holds_result(facts, node.value, found):
                found.update(t.id for t in node.targets if isinstance(t, ast.Name))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = node.func.value
                if node.func.attr in ("append", "extend") and isinstance(owner, ast.Name) and node.args:
                    if _direct_result(facts, node.args[0]):
                        found.add(owner.id)
    return found


def _direct_result(facts: Facts, node: ast.AST) -> bool:
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        node = node.elt
    return node in facts.answers


def _holds_result(facts: Facts, node: ast.AST, names: set[str]) -> bool:
    """True for a tool result, a list of them, or a message built around one."""
    if node in facts.answers or isinstance(node, ast.Name) and node.id in names:
        return True
    inside: list[ast.AST] = []
    if isinstance(node, (ast.List, ast.Tuple)):
        inside = list(node.elts)
    elif isinstance(node, ast.Dict):
        inside = [v for v in node.values if isinstance(v, (ast.Name, ast.List, ast.ListComp))]
    elif isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        inside = [node.elt]
    elif isinstance(node, ast.BinOp):
        inside = [node.left, node.right]
    elif isinstance(node, ast.Starred):
        inside = [node.value]
    elif isinstance(node, ast.Call) and dotted(node.func).split(".")[-1] in ("Content", "Part"):  # Gemini
        inside = [k.value for k in node.keywords]
    return any(_holds_result(facts, n, names) for n in inside)


def _mentions_result(facts: Facts, scope: ast.AST, nodes: list[ast.expr]) -> bool:
    names = _result_names(facts, scope)
    return any(_holds_result(facts, n, names) for n in nodes)


def _apis(facts: Facts, module: Module) -> set[str]:
    return {api for owner, api in facts.model_calls.values() if owner is module}


def _parallel_off(facts: Facts, module: Module) -> bool:
    for call, (owner, _) in facts.model_calls.items():
        if owner is module:
            value = keyword(call, "parallel_tool_calls")
            if isinstance(value, ast.Constant) and value.value is False:
                return True
    return any(n.value == "disable_parallel_tool_use" for n in module.of(ast.Constant))


@rule("only-first-tool", "breaks", "Only one of the tool calls in a reply gets an answer.")
def only_first_tool(facts: Facts) -> Found:
    for module in facts.project.modules:
        scopes = dict.fromkeys(module.scope_of(n) for n, owner in facts.answers.items() if owner is module)
        if not scopes or _parallel_off(facts, module):
            continue
        for scope in scopes:
            nodes = list(walk_here(scope))
            if not any(n in facts.answers for n in nodes) or not facts.calls_model(module, scope):
                continue
            picks: list[ast.expr] = []
            loops_over = False
            for node in nodes:
                iterable = node.iter if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)) else None
                if iterable is not None and names_in(iterable) & {
                    "tool_calls", "content", "output", "tool_uses", "function_calls", "parts",
                }:
                    in_next = isinstance(node, ast.comprehension) and _inside_next(module, node)
                    loops_over = loops_over or not in_next
                if isinstance(node, ast.Subscript) and isinstance(node.slice, (ast.Constant, ast.UnaryOp)):
                    if isinstance(node.slice, ast.UnaryOp) or isinstance(node.slice.value, int):
                        source = node.value
                        if isinstance(source, ast.Attribute) and source.attr in ("tool_calls", "function_calls") or (
                            isinstance(source, ast.Name) and source.id in ("tool_calls", "tool_uses", "function_calls")
                        ):
                            picks.append(node)
                        elif isinstance(source, ast.Attribute) and source.attr in ("content", "parts"):
                            if _used_as_tool(module, scope, node):
                                picks.append(node)
                elif isinstance(node, ast.Call) and dotted(node.func) == "next" and node.args:
                    if "tool_use" in ast.unparse(node.args[0]) or "tool_calls" in ast.unparse(node.args[0]):
                        picks.append(node)
            if picks and not loops_over:
                first = min(picks, key=lambda n: n.lineno)
                yield (
                    module, first, "Only one tool call gets an answer",
                    "The model can ask for several tools in one reply. " + (
                        "Here the others are never run, so it goes on without their results."
                        if _apis(facts, module) == {"ollama"} else
                        "The API needs an answer to each one, and refuses the next request with a 400 error if any is "
                        "missing."
                    ),
                    "Loop over every tool call in the reply, run each one, and send all the results back together.",
                )


def _inside_next(module: Module, node: ast.AST) -> bool:
    return any(isinstance(a, ast.Call) and dotted(a.func) == "next" for a in list(module.ancestors(node))[:2])


def _used_as_tool(module: Module, scope: ast.AST, pick: ast.AST) -> bool:
    parent = module.parents.get(pick)
    if isinstance(parent, ast.Attribute):
        return parent.attr in ("input", "name", "id", "function_call")
    if isinstance(parent, ast.Assign) and isinstance(parent.targets[0], ast.Name):
        name = parent.targets[0].id
        return any(
            isinstance(n, ast.Attribute) and n.attr in ("input", "function_call") and dotted(n.value) == name
            for n in walk_here(scope)
        )
    return False


@rule("reply-not-saved", "breaks", "Tool results are sent without the model's request before them.")
def reply_not_saved(facts: Facts) -> Found:
    for module in facts.project.modules:
        for scope in module.scopes:
            nodes = list(walk_here(scope))
            calls = [n for n in nodes if isinstance(n, ast.Call) and n in facts.model_calls]
            if not calls or any(
                keyword(c, "previous_response_id", "conversation", "thread") for c in calls
            ):
                continue
            result_names = _result_names(facts, scope)
            adds: dict[str, list[tuple[ast.AST, ast.expr]]] = {}
            for node in nodes:
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
                    if node.func.attr in ("append", "extend", "insert"):
                        adds.setdefault(dotted(node.func.value), []).append((node, node.args[-1]))
                elif isinstance(node, ast.AugAssign):
                    adds.setdefault(dotted(node.target), []).append((node, node.value))
                elif isinstance(node, ast.Assign) and dotted(node.targets[0]):
                    name = dotted(node.targets[0])
                    if name.split(".")[-1] in names_in(node.value):
                        adds.setdefault(name, []).append((node, node.value))
            for target, items in adds.items():
                sent = any(
                    _is_or_extends(value, target)
                    for c in calls if (value := _sent(facts, c)) is not None
                )
                answers = [i for i in items if _holds_result(facts, i[1], result_names)]
                others = [i for i in items if i not in answers]
                if not sent or not answers or _passed_on(facts, module, nodes, target):
                    continue
                if any(_could_be_reply(e) for _, value in others for e in _pieces(value, target)) or any(
                    _could_be_reply(e) for _, value in answers for e in _pieces(value, target)
                    if not _holds_result(facts, e, result_names)
                ):
                    continue
                yield (
                    module, answers[0][0], "The model's own message is never saved",
                    f"You add the tool result to `{target}`, but not the reply that asked for the tool. " + (
                        "So the model doesn't know why it's there, and may ask for the same tool again."
                        if _apis(facts, module) == {"ollama"} else
                        "The API refuses a result that has no request before it."
                    ),
                    f"Add the model's reply to `{target}` first, then the tool results.",
                )


def _sent(facts: Facts, call: ast.Call) -> ast.expr | None:
    """The conversation that an AI call sends."""
    if call.args and facts.model_calls[call][1] == "langchain":  # llm.invoke(messages)
        return call.args[0]
    return keyword(call, "messages", "input", "contents")


def _is_or_extends(value: ast.AST, target: str) -> bool:
    """True for messages, [system, *messages] and [system] + messages."""
    if isinstance(value, ast.List):
        return any(isinstance(e, ast.Starred) and dotted(e.value) == target for e in value.elts)
    if isinstance(value, ast.BinOp):
        return _is_or_extends(value.left, target) or _is_or_extends(value.right, target)
    return dotted(value) == target


def _pieces(value: ast.expr, target: str) -> list[ast.expr]:
    """What is added in messages + [reply, results], and in [*messages, reply, results]."""
    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
        return [*_pieces(value.left, target), *_pieces(value.right, target)]
    if isinstance(value, ast.List):
        return [e for e in value.elts if not isinstance(e, ast.Starred) or dotted(e.value) != target]
    return [] if dotted(value) == target else [value]


def _could_be_reply(value: ast.expr) -> bool:
    entries = value.elts if isinstance(value, ast.List) else [value]
    for entry in entries:
        if isinstance(entry, ast.Call) and dotted(entry.func).split(".")[-1] == "Content":  # Gemini
            if const_str(keyword(entry, "role")) in ("user", "tool"):
                continue
        if not isinstance(entry, ast.Dict):
            return True
        role = dict_items(entry).get("role")
        if role is None or const_str(role) not in ("user", "system", "developer", "tool"):
            return True
    return False


def _passed_on(facts: Facts, module: Module, nodes: list[ast.AST], target: str) -> bool:
    """The list goes to another function of the project, which may add to it."""
    return any(
        isinstance(n, ast.Call) and n not in facts.model_calls and facts.resolve(module, n.func)
        and any(dotted(a) == target for a in [*n.args, *(k.value for k in n.keywords)])
        for n in nodes
    )


@rule("rebuilt-call", "breaks", "Gemini's tool request is written out again, without its signature.")
def rebuilt_call(facts: Facts) -> Found:
    for module in facts.project.modules:
        if "gemini" not in _apis(facts, module):
            continue
        models = {plain(n.value) for n in module.of(ast.Constant) if isinstance(n.value, str)}
        if not any(re.match(r"gemini-[34]", m) for m in models) or "thought_signature" in facts.strings:
            continue
        if any(getattr(n, "attr", getattr(n, "arg", "")) == "thought_signature" for n in module.of(
            ast.Attribute, ast.keyword
        )):
            continue
        for call in module.of(ast.Call):
            if dotted(call.func).split(".")[-1] in ("from_function_call", "FunctionCall"):
                yield (
                    module, call, "Gemini's tool request is written out again by hand",
                    "Gemini 3 and 4 put a signature on it, and refuse the next request with a 400 error when it's "
                    "missing. A copy made from the name and the arguments doesn't have it.",
                    "Add the model's own message to the conversation instead: "
                    "`contents.append(response.candidates[0].content)`.",
                )
                break


@rule("missing-tool-id", "breaks", "A tool result doesn't say which call it answers.")
def missing_tool_id(facts: Facts) -> Found:
    for node, module in facts.result_dicts.items():
        apis = _apis(facts, module)
        items = dict_items(node)
        kind = const_str(items.get("type"))
        if kind == "tool_result":
            field, source, needed = "tool_use_id", "block.id", "anthropic" in apis
        elif kind == "function_call_output":
            field, source, needed = "call_id", "item.call_id", "responses" in apis
        else:
            field, source, needed = "tool_call_id", "tool_call.id", "chat" in apis and "ollama" not in module.imports
            if "langchain" in apis:
                source, needed = 'call["id"]', True
        if needed and field not in items and not has_spread(node) and not _filled_later(module, node, field):
            yield (
                module, node, f"This tool result has no `{field}`",
                "The API can't tell which tool call it answers, so it refuses the request.",
                f'Add `"{field}": {source}`, using the id from the call you are answering.',
            )


def _filled_later(module: Module, node: ast.Dict, field: str) -> bool:
    return any(
        isinstance(n, ast.Subscript) and const_str(n.slice) == field and isinstance(n.ctx, ast.Store)
        for n in walk_here(module.scope_of(node))
    )


_KINDS = {"dict": "a dict", "number": "a number", "bool": "True or False"}


def _kind(facts: Facts, module: Module, node: ast.AST, depth: int = 4) -> tuple[str, str] | None:
    """("dict", where it comes from) when a value is surely not text."""
    if isinstance(node, ast.Await):
        node = node.value
    if isinstance(node, ast.Dict):
        return "dict", ""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return "bool", ""
        if isinstance(node.value, (int, float)):
            return "number", ""
        return None
    if not depth:
        return None
    if isinstance(node, ast.Name):
        values = assigned(module.scope_of(node), node.id)
        if any(node.id in names_in(v) for v in values):
            return None  # converted somewhere, as in result = json.dumps(result)
        return next((kind for v in values if (kind := _kind(facts, module, v, depth - 1))), None)
    if isinstance(node, ast.Call):
        dispatch = facts.dispatch_called(module, node.func)
        if dispatch:
            for value in dispatch.handlers.values():
                if (target := facts.resolve(dispatch.module, value)) and (found := _returns(facts, *target, depth)):
                    return found
        elif target := facts.resolve(module, node.func):
            return _returns(facts, *target, depth)
        elif owner := facts.looked_up_on_self(module, node.func):
            for tool in facts.tools:
                if (method := facts.methods.get((owner, tool.name))) and (
                    found := _returns(facts, module, method, depth)
                ):
                    return found
    return None


def _returns(facts: Facts, module: Module, function: FunctionNode, depth: int) -> tuple[str, str] | None:
    if any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in walk_here(function)):
        return None
    for node in walk_here(function):
        if isinstance(node, ast.Return) and node.value is not None:
            if found := _kind(facts, module, node.value, depth - 1):
                return found[0], found[1] or function.name
    return None


@rule("result-not-text", "breaks", "A tool result is the wrong kind of value, such as a dict where only text will do.")
def result_not_text(facts: Facts) -> Found:
    apis = {api for _, api in facts.model_calls.values()}
    if not apis:
        return
    for node, module in facts.result_dicts.items():
        items = dict_items(node)
        value = items.get("content", items.get("output"))
        if value is None or "ollama" in module.imports or uses_langchain(module):  # these two turn it into text
            continue
        if found := _kind(facts, module, value):
            kind, function = found
            source = f"`{function}()` returns {_KINDS[kind]}" if function else f"This sends {_KINDS[kind]}"
            yield (
                module, value, "This tool result isn't text",
                f"{source}, and the API only takes text here, so it refuses the request.",
                f"Turn it into text first: `json.dumps({ast.unparse(value)[:40]})`.",
                wrap(module, value, "json.dumps(", ")", "json"),
            )
    for answer, module in facts.answers.items():  # Gemini is the other way round
        if isinstance(answer, ast.Call) and dotted(answer.func).split(".")[-1] in _GEMINI_ANSWERS:
            value = keyword(answer, "response")
            if value is not None and (shape := _shape(facts, module, value)) and "dict" not in shape:
                yield (
                    module, value, "This tool result isn't a dict",
                    f"It is {shape}, and Gemini's package only takes a dict here. It stops with an error.",
                    f'Put it in one: `response={{"result": {ast.unparse(value)[:40]}}}`.',
                    wrap(module, value, '{"result": ', "}"),
                )


_GEMINI_ANSWERS = ("from_function_response", "FunctionResponse")


# ---------------------------------------------------------------- tools and their code

def _splat_targets(facts: Facts) -> tuple[bool, set[str]]:
    """Whether tools are called as f(**block.input) through a dispatch, and which are called so by name."""
    through_dispatch, by_name = False, set()
    for module in facts.project.modules:
        for node in module.of(ast.Call):
            if node in facts.model_calls:
                continue
            for word in node.keywords:
                if word.arg is None and (is_tool_input(word.value) or _is_parsed_input(module, word.value)):
                    if isinstance(node.func, ast.Name) and node.func.id in facts.functions:
                        by_name.add(node.func.id)
                    elif facts.dispatch_called(module, node.func) or "globals" in names_in(node.func):
                        through_dispatch = True
    return through_dispatch, by_name


def _classes_with_tools(facts: Facts) -> list[tuple[Module, ast.ClassDef]]:
    """Classes whose tools are methods, called as getattr(self, call.function.name)(**args)."""
    found = {}
    for module in facts.project.modules:
        for node in module.of(ast.Call):
            for word in node.keywords:
                if word.arg is None and (is_tool_input(word.value) or _is_parsed_input(module, word.value)):
                    if owner := facts.looked_up_on_self(module, node.func):
                        found[owner] = module
    return [(module, owner) for owner, module in found.items()]


def _is_parsed_input(module: Module, node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and any(is_tool_input(v) for v in assigned(module.scope_of(node), node.id))


def _listed(names: list[str]) -> str:
    quoted = [f"`{n}`" for n in names]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " and " + quoted[-1]


@rule("tool-mismatch", "breaks", "A tool's definition and its Python function disagree on the arguments.")
def tool_mismatch(facts: Facts) -> Found:
    through_dispatch, by_name = _splat_targets(facts)
    classes = _classes_with_tools(facts)
    for tool in facts.tools:
        if tool.properties is None:
            continue
        if tool.takes_dict:
            yield from _keys_read(tool)
            continue
        found = facts.handler(tool)
        if found and isinstance(found[1], (ast.FunctionDef, ast.AsyncFunctionDef)):
            module, function, dispatch = found[0], found[1], found[2]
            if function.name in by_name or through_dispatch and dispatch:
                yield from _compare(tool, module, function)
                continue
        for module, owner in classes:
            if method := facts.methods.get((owner, tool.name)):
                yield from _compare(tool, module, method)
        yield from _branch_keys(facts, tool)


def _compare(tool: Tool, module: Module, function: ast.FunctionDef | ast.AsyncFunctionDef) -> Found:
    args = function.args
    positional = [*args.posonlyargs, *args.args]
    if positional and positional[0].arg in ("self", "cls"):
        positional = positional[1:]
    optional = {a.arg for a in positional[len(positional) - len(args.defaults):]} if args.defaults else set()
    optional |= {a.arg for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None}
    accepted = [a.arg for a in [*positional, *args.kwonlyargs]]
    if args.kwarg or args.vararg:
        return
    offered = list(tool.properties or {})
    extra = [n for n in offered if n not in accepted]
    lacking = [n for n in accepted if n not in offered and n not in optional]
    place = f"{module.name}, line {function.lineno}"
    if extra:
        wants = f"takes {_listed(accepted)}" if accepted else "takes no arguments"
        yield (
            tool.module, tool.where, f"Tool `{tool.name}` and its code disagree",
            f"The model is told to send {_listed(extra)}, but `{function.name}()` {wants} ({place}). "
            "Python raises a TypeError when the model uses it.",
            "Use the same names in both places. "
            f"For example, rename {_listed(extra)} in the tool to match the function.",
        )
    elif lacking:
        yield (
            tool.module, tool.where, f"The model is never told about {_listed(lacking)}",
            f"`{function.name}()` needs {_listed(lacking)} ({place}), but tool `{tool.name}` doesn't mention "
            f"{'it' if len(lacking) == 1 else 'them'}. Python raises a TypeError when the model uses it.",
            f"Add {_listed(lacking)} to the tool's properties, or give "
            f"{'it a default' if len(lacking) == 1 else 'them defaults'} in the function.",
        )
    elif tool.required is not None:
        maybe = [n for n in offered if n not in tool.required and n not in optional]
        if maybe:
            yield (
                tool.module, tool.where, f"The model may leave out {_listed(maybe)}",
                f"Tool `{tool.name}` doesn't list {_listed(maybe)} as required, but `{function.name}()` can't run "
                f"without {'it' if len(maybe) == 1 else 'them'} ({place}).",
                f"Add {_listed(maybe)} to `required` in the tool, or give "
                f"{'it a default' if len(maybe) == 1 else 'them defaults'} in the function.",
            )


def _keys_read(tool: Tool) -> Found:
    """Claude Agent SDK: args["filename"] in the function against the names in @tool(...)."""
    function, offered = tool.function, tool.properties or {}
    if function is None or not function.args.args:
        return
    given = function.args.args[-1].arg
    if any(isinstance(n, ast.Name) and n.id == given and isinstance(n.ctx, ast.Store) for n in walk_here(function)):
        return
    for item in walk_here(function):
        if isinstance(item, ast.Subscript) and isinstance(item.ctx, ast.Load) and dotted(item.value) == given:
            key = const_str(item.slice)
            if key is not None and key not in offered and not _guarded(tool.module, item):
                told = f"is told to send {_listed(list(offered))}" if offered else "is told to send nothing"
                yield (
                    tool.module, item, f"Tool `{tool.name}` never gets `{key}`",
                    f"Claude {told}, but this line reads `{key}`. Every call that gets here fails with a KeyError.",
                    "Use the same name in `@tool(...)` and here.",
                )
                return


def _branch_keys(facts: Facts, tool: Tool) -> Found:
    """if name == "read_file": ... args["filename"] ... against the tool's own names."""
    for module, body in facts.branches.get(tool.name, []):
        for item in (n for statement in body for n in [statement, *walk_here(statement)]):
            if isinstance(item, ast.Subscript) and isinstance(item.ctx, ast.Load) and is_tool_input(item.value):
                key = const_str(item.slice)
                if key is not None and key not in (tool.properties or {}) and key not in ("input", "arguments"):
                    offered = _listed(list(tool.properties)) if tool.properties else "nothing"
                    yield (
                        module, item, f"Tool `{tool.name}` never sends `{key}`",
                        f"The model is told to send {offered}, but this line reads `{key}`. "
                        "Python raises a KeyError when the model uses it.",
                        "Use the same name in the tool definition and here.",
                    )
                    return


_ANSWER = '`return {"content": [{"type": "text", "text": ...}]}`'


@rule("lost-answer", "breaks", "A tool's answer never reaches the model.")
def lost_answer(facts: Facts) -> Found:
    for tool in facts.tools:
        function = tool.function
        if not tool.takes_dict or function is None:
            continue
        if isinstance(function, ast.FunctionDef):
            yield (
                tool.module, function, f"Claude never gets the answer of `{tool.name}`",
                f"`{function.name}()` is a plain function. The Claude Agent SDK only takes async ones, "
                "so Claude gets an error in its place.",
                f"Write `async def {function.name}(...)`.",
            )
            continue
        nodes = walk_here(function)
        returns = [n for n in nodes if isinstance(n, ast.Return) and n.value is not None]
        if not returns and not any(isinstance(n, (ast.Raise, ast.Yield, ast.YieldFrom)) for n in nodes):
            yield (
                tool.module, function, f"Claude never gets an answer from `{tool.name}`",
                f"`{function.name}()` returns nothing. Claude gets an error in its place, even when the tool worked.",
                f"End the function with {_ANSWER}, and say there what happened.",
            )
        for node in returns:
            if (shape := _shape(facts, tool.module, node.value)) is None:
                continue
            gets = "an empty answer" if shape == "a dict without `content`" else "an error"
            yield (
                tool.module, node, f"Claude never gets the answer of `{tool.name}`",
                f"This returns {shape}. A Claude Agent SDK tool has to return a dict with `content`, "
                f"so Claude gets {gets} in its place.",
                f"Use {_ANSWER}, with your answer as the text.",
            )
            break


def _shape(facts: Facts, module: Module, node: ast.AST | None, depth: int = 3) -> str | None:
    """What a value is, when it's surely not a dict with "content"."""
    if isinstance(node, ast.Await):
        node = node.value
    if isinstance(node, ast.Dict):
        return None if has_spread(node) or None in map(const_str, node.keys) or "content" in dict_items(node) else (
            "a dict without `content`"
        )
    if isinstance(node, ast.JoinedStr) or const_str(node) is not None:
        return "text"
    if isinstance(node, (ast.List, ast.ListComp)):
        return "a list"
    if isinstance(node, ast.Constant) or isinstance(node, ast.BinOp) and not isinstance(node.op, ast.BitOr):
        return "a plain value"
    if isinstance(node, ast.Call) and dotted(node.func) in ("str", "json.dumps"):
        return "text"
    if isinstance(node, ast.Call) and depth and (target := facts.resolve(module, node.func)):
        inside = [n.value for n in walk_here(target[1]) if isinstance(n, ast.Return)]
        return _one({_shape(facts, target[0], value, depth - 1) for value in inside})
    if isinstance(node, ast.Call) and depth and (dispatch := facts.dispatch_called(module, node.func)):
        calls = [facts.resolve(dispatch.module, value) for value in dispatch.handlers.values()]
        return _one({
            _shape(facts, call[0], n.value, depth - 1) if call else None
            for call in calls for n in (walk_here(call[1]) if call else [ast.Return()]) if isinstance(n, ast.Return)
        })
    if isinstance(node, ast.Name) and depth:
        scope = module.scope_of(node)
        changed = any(  # answer["content"] = ..., answer.update(...)
            isinstance(n, (ast.Subscript, ast.Attribute)) and dotted(n.value) == node.id for n in walk_here(scope)
        )
        values = assigned(scope, node.id)
        return None if changed else _one({_shape(facts, module, value, depth - 1) for value in values})
    return None


def _one(shapes: set[str | None]) -> str | None:
    return shapes.pop() if len(shapes) == 1 else None


@rule("tool-without-code", "breaks", "A tool is offered to the model, but nothing runs it.")
def tool_without_code(facts: Facts) -> Found:
    if not facts.answers:
        return
    names = {t.name for t in facts.tools}
    for tool in facts.tools:
        if tool.function is not None or facts.strings.get(tool.name, 0) > sum(t.name == tool.name for t in facts.tools):
            continue
        beside = {t.name for t in facts.tools if t.module is tool.module}
        tables = [
            d for d in facts.dispatches if set(d.handlers) & beside or d.asked and d.module is tool.module
        ]
        if any(d.is_open for d in tables):
            continue
        if tables:
            table = tables[0]
            spare = [k for k in table.handlers if k not in names]
            close = difflib.get_close_matches(tool.name, spare, 1, 0.5) or (
                [k for k in spare if set(k.split("_")) == set(tool.name.split("_"))]
            )
            where = f"`{table.name}`" if table.name else "the table of functions"
            hint = f" It does have `{close[0]}`, which looks like the same tool." if close else ""
            fix = (
                f"Use one name in both places: `{tool.name}` or `{close[0]}`." if close
                else f"Add `{tool.name}` to {where}, or stop offering the tool."
            )
            yield (
                tool.module, tool.where, f"Nothing runs the tool `{tool.name}`",
                f"The model can ask for it, but {where} has no entry with that name.{hint}", fix,
            )
        elif tool.name not in facts.functions and not facts.finds_by_name and _others_handled(facts, tool):
            yield (
                tool.module, tool.where, f"Nothing runs the tool `{tool.name}`",
                "The model can ask for it, but no code here handles that name.",
                f"Write a function for `{tool.name}` and call it, or stop offering the tool.",
            )


def _others_handled(facts: Facts, tool: Tool) -> bool:
    """The same file answers tool calls and handles another of its tools by name, so this one was forgotten."""
    beside = [t for t in facts.tools if t.module is tool.module and t.name != tool.name]
    return tool.module in facts.answers.values() and any(
        t.name in facts.functions or t.name in facts.branches for t in beside
    )


@rule("tool-crash", "breaks", "One failing tool call ends the whole run.")
def tool_crash(facts: Facts) -> Found:
    for loop in model_loops(facts):
        if not any(n in facts.answers for n in walk_here(loop.scope)):
            continue
        for node in sorted(
            (n for n in walk_here(loop.node) if isinstance(n, ast.Call)), key=lambda n: (n.lineno, n.col_offset)
        ):
            if node in facts.model_calls or _guarded(loop.module, node):
                continue
            dispatch = facts.dispatch_called(loop.module, node.func)
            target = facts.resolve(loop.module, node.func)
            given = any(is_tool_input(a) for a in node.args) and target is not None
            if keyword(node, "tools", "messages") or target and target[1] in facts.callers and not given:
                continue  # this one asks the model
            splat = any(k.arg is None and is_tool_input(k.value) for k in node.keywords)
            invoked = _invokes_tool(loop.module, node)
            if not (dispatch or splat or given or invoked):
                continue
            workers = [target] if target else []
            if invoked:
                workers = [(t.module, t.function) for t in facts.tools if t.function]
            if dispatch:
                workers = [t for v in dispatch.handlers.values() if (t := facts.resolve(dispatch.module, v))]
            if workers and all(_may_catch(facts, *w) for w in workers):
                continue
            yield (
                loop.module, node, "One failing tool ends the whole run",
                "Tools fail: a file is missing, a site is down, the model sends a wrong value. "
                "Here that stops your program, and the work so far is lost.",
                "Wrap the tool call in `try` / `except Exception as error:` and send the error text back "
                "as the tool result. The model can then try something else.",
            )
            break


def _may_catch(facts: Facts, module: Module, function: ast.AST) -> bool:
    """True when this function catches errors, or hands the job to something that can't be read from here."""
    inputs = {a.arg for a in ast.walk(function) if isinstance(a, ast.arg)} - {"self"}
    for node in walk_here(function):
        if isinstance(node, ast.Try):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            passed = [a.id for a in node.args if isinstance(a, ast.Name) and a.id in inputs]
            own_part = dotted(node.func).startswith("self.") and len(passed) > 1  # self.tools.execute(name, arguments)
            if own_part and facts.resolve(module, node.func) is None:
                return True
    return False


def _invokes_tool(module: Module, call: ast.Call) -> bool:
    """LangChain: some_tool.invoke(call["args"])."""
    return uses_langchain(module) and isinstance(call.func, ast.Attribute) and (
        call.func.attr in ("invoke", "ainvoke") and any(is_tool_input(a) for a in call.args)
    )


def _guarded(module: Module, node: ast.AST) -> bool:
    child = node
    for parent in module.ancestors(node):
        if isinstance(parent, ast.Try) and child in parent.body:
            return True
        if isinstance(parent, FUNCTIONS):
            return False
        child = parent
    return False


# ---------------------------------------------------------------- reading replies

_STARTS_WITH_TEXT = re.compile(r"claude-(3|(opus|sonnet|haiku)-4)")


@rule("first-block-text", "breaks", "The code assumes the first part of a reply is text.")
def first_block_text(facts: Facts) -> Found:
    for module in facts.project.modules:
        for node in module.of(ast.Attribute):
            if not (node.attr == "text" and isinstance(node.value, ast.Subscript)):
                continue
            pick = node.value
            if not (isinstance(pick.slice, ast.Constant) and pick.slice.value == 0):
                continue
            if not (isinstance(pick.value, ast.Attribute) and pick.value.attr == "content"):
                continue
            source = facts.reply_source(module, pick.value.value)
            if not source or source[1] != "anthropic" or _guarded(module, node) or _type_checked(module, node):
                continue
            call = source[0]
            model = const_str(keyword(call, "model"))
            extras = keyword(call, "tools") or keyword(call, "thinking")
            if model and _STARTS_WITH_TEXT.search(model) and not extras:
                continue
            yield (
                module, node, "The first part of a reply isn't always text",
                "Current Claude models often start with a thinking part, or a tool call. "
                "`.content[0].text` then stops with an AttributeError.",
                'Join the text parts: `"".join(b.text for b in reply.content if b.type == "text")`.',
                swap(module, node, f'"".join(b.text for b in {ast.unparse(pick.value)} if b.type == "text")'),
            )


def _type_checked(module: Module, node: ast.AST) -> bool:
    return any(
        isinstance(a, (ast.If, ast.IfExp)) and names_in(a.test) & {"type", "hasattr", "isinstance"}
        for a in module.ancestors(node)
    )


@rule("missing-await", "breaks", "Something async is never awaited, so it never runs.")
def missing_await(facts: Facts) -> Found:
    for call, (module, _) in facts.model_calls.items():
        if dotted(call.func).endswith("stream") or not isinstance(module.scope_of(call), ast.AsyncFunctionDef):
            continue
        root = dotted(call.func).split(".")
        client = root[1] if root[0] in ("self", "cls") and len(root) > 1 else root[0]
        made = [
            n.value for n in module.of(ast.Assign)
            if dotted(n.targets[0]).split(".")[-1] == client
        ]
        if not made or not all(
            isinstance(v, ast.Call) and dotted(v.func).split(".")[-1].startswith("Async") for v in made
        ):
            continue
        parent = module.parents.get(call)
        awaited_later = isinstance(parent, ast.Assign) and any(
            isinstance(n, ast.Await) and names_in(n.value) & names_in(parent.targets[0])
            for n in walk_here(module.scope_of(call))
        )
        if isinstance(parent, ast.Attribute) or _never_awaited(module, call) or (
            isinstance(parent, ast.Assign) and not awaited_later
        ):
            yield (
                module, call, "This AI call is never awaited",
                f"`{client}` is an async client, so without `await` you get a coroutine, not a reply.",
                f"Write `await {dotted(call.func)}(...)`.",
                _with_await(module, call),
            )


    for module in facts.project.modules:
        for call in module.of(ast.Call):
            if (kind := _starts_agent(module, call)) and kind[0] == "async" and _never_awaited(module, call):
                func = dotted(call.func)
                in_async = isinstance(module.scope_of(call), ast.AsyncFunctionDef) or module.cells is not None
                yield (
                    module, call, "This AI call is never awaited",
                    f"`{func}` is async, so without `await` you get a coroutine, not an answer. The agent never runs.",
                    f"Write `await {func}(...)`." if in_async else f"Use `{kind[1]}(...)`, which waits for the answer.",
                    _with_await(module, call) if in_async else swap(module, call.func, kind[1]),
                )


        for call in module.of(ast.Call):
            if (function := _async_function(facts, module, call)) and _never_awaited(module, call):
                name, scope = function.name, module.scope_of(call)
                alone = isinstance(module.parents.get(call), ast.Expr)
                gets = "..." if call.args or call.keywords else ""
                wait = f"await {name}({gets})"
                if not isinstance(scope, ast.AsyncFunctionDef) and module.cells is None:
                    wait = f"asyncio.run({name}({gets}))"
                yield (
                    module, call, f"`{name}()` is never awaited",
                    "It's an async function, so " + (
                        "without `await` this line does nothing: the function never runs." if alone else
                        f"without `await` you get text like `<coroutine object {name}>`, not the answer. The function "
                        "never runs."
                    ),
                    f"Write `{wait}`.",
                    _with_await(module, call) if wait.startswith("await") else
                    wrap(module, call, "asyncio.run(", ")", "asyncio"),
                )


def _with_await(module: Module, call: ast.Call) -> Changes:
    """await ask(...), and (await ask(...)).content"""
    parent = module.parents.get(call)
    if not isinstance(module.scope_of(call), ast.AsyncFunctionDef):
        return ()
    if isinstance(parent, (ast.Attribute, ast.Subscript)) and parent.value is call:
        return wrap(module, call, "(await ", ")")
    return wrap(module, call, "await ")


def _async_function(facts: Facts, module: Module, call: ast.Call) -> ast.AsyncFunctionDef | None:
    """The project's own async function behind a call, if it's a tool or calls a model."""
    found = [facts.resolve(module, call.func)]
    if found == [None] and (dispatch := facts.dispatch_called(module, call.func)):
        found = [facts.resolve(dispatch.module, value) for value in dispatch.handlers.values()]
    if facts.async_tools is None:
        facts.async_tools = {f for _, _, f in facts.tool_functions() if isinstance(f, ast.AsyncFunctionDef)}
    first = None
    for target in found:
        function = target[1] if target else None
        if not isinstance(function, ast.AsyncFunctionDef) or function.decorator_list or (
            function not in facts.async_tools and function not in facts.callers
        ) or any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in walk_here(function)):
            return None
        first = first or function
    return first


def _starts_agent(module: Module, call: ast.Call) -> tuple[str, str] | None:
    """For a framework's call that runs an agent: "async" or "sync", and the name of its counterpart."""
    func = dotted(call.func)
    owner, _, name = func.rpartition(".")
    if name in ("run", "run_sync") and isinstance(call.func, ast.Attribute):
        is_runner = owner == "Runner" and "agents" in module.imports
        makers = [] if is_runner or "pydantic_ai" not in module.imports else made_by(module, call.func.value)
        if is_runner or makers and set(makers) == {"Agent"}:
            return ("async", f"{owner}.run_sync") if name == "run" else ("sync", f"{owner}.run")
    if name == "ainvoke" and uses_langchain(module):
        return "async", f"{owner}.invoke"
    return None


def _never_awaited(module: Module, call: ast.Call) -> bool:
    """Is the coroutine used as if it were the answer: run(...).output, print(run(...)), or r = run(...), r.output?"""
    parent = module.parents.get(call)
    if isinstance(parent, ast.Expr):
        return not isinstance(module.parents.get(parent), ast.Module) or module.cells is None
    if _takes_an_answer(parent):
        return True
    if not isinstance(parent, ast.Assign) or not isinstance(parent.targets[0], ast.Name):
        return False
    name, read = parent.targets[0].id, False
    others = [value for value in assigned(module.scope_of(call), name) if value is not call]
    if not all(any(isinstance(a, ast.ExceptHandler) for a in module.ancestors(value)) for value in others):
        return False
    for node in module.of(ast.Name):
        if node.id == name and isinstance(node.ctx, ast.Load) and module.scope_of(node) is module.scope_of(call):
            user = module.parents.get(node)
            if not _takes_an_answer(user):
                return False  # awaited, given to asyncio.run() and the like
            read = True
    return read


def _takes_an_answer(user: ast.AST | None) -> bool:
    if isinstance(user, ast.Attribute):
        return user.attr not in ("close", "send", "throw")
    if isinstance(user, ast.Call):
        return dotted(user.func) in ("print", "str", "json.dumps")
    if isinstance(user, ast.Dict):
        return "content" in dict_items(user) or "output" in dict_items(user)
    return isinstance(user, (ast.Subscript, ast.FormattedValue, ast.BinOp))


@rule("run-inside-async", "breaks", "Something that starts its own event loop is used where one is running already.")
def run_inside_async(facts: Facts) -> Found:
    for module in facts.project.modules:
        if "nest_asyncio" in module.imports or not (facts.agents or facts.model_calls):
            continue
        for call in module.of(ast.Call):
            func = dotted(call.func)
            kind = _starts_agent(module, call)
            instead = ""
            if func == "asyncio.run" and len(call.args) == 1:
                instead = "await " + ast.unparse(call.args[0])
            elif kind and kind[0] == "sync":
                instead = f"await {kind[1]}(...)"
            scope = module.scope_of(call)
            in_async, in_notebook = isinstance(scope, ast.AsyncFunctionDef), scope is module.tree and module.cells
            if not instead or not (in_async or in_notebook) or _guarded(module, call) or any(
                isinstance(parent, ast.Lambda) for parent in module.ancestors(call)
            ):
                continue
            place = f"`{getattr(scope, 'name', '')}()` is an async function" if in_async else "This is a notebook"
            yield (
                module, call, f"`{func}` can't be used here",
                f"{place}, so an event loop is running already. `{func}` wants to start its own, and Python stops with "
                "a RuntimeError.",
                f"Write `{instead if len(instead) < 60 else 'await ...'}` instead.",
            )


@rule("cut-off-reply", "tip", "The code never checks whether a reply was cut off.")
def cut_off_reply(facts: Facts) -> Found:
    if set(facts.strings) & {"max_tokens", "length", "incomplete", "max_output_tokens"}:
        return
    for loop in model_loops(facts):
        steps = isinstance(loop.node, ast.While) or isinstance(loop.node.iter, ast.Call)
        if not steps or not any(n in facts.answers for n in walk_here(loop.scope)):
            continue
        reads = {n.attr for n in walk_here(loop.node) if isinstance(n, ast.Attribute)}
        if "stop_reason" in reads or "finish_reason" in reads:
            word, value = ("stop_reason", "max_tokens") if "stop_reason" in reads else ("finish_reason", "length")
            yield (
                loop.module, loop.node, "A cut-off reply looks like a finished one",
                "When a reply hits the token limit, it stops mid-sentence. This loop treats that as done.",
                f'Check for `{word} == "{value}"` and raise the limit or tell the user.',
            )
            return


# ---------------------------------------------------------------- out of date

_SOON = 90  # days
# Other places that serve the same models. They set their own dates.
_ELSEWHERE = re.compile(r"Bedrock|[Vv]ertex|Azure|Foundry|Copilot")


def _served_elsewhere(module: Module) -> bool:
    if re.search(r"azure|bedrock|vertex|foundry", module.name.rpartition("/")[2], re.I):
        return True
    for call in module.of(ast.Call):
        address = const_str(keyword(call, "base_url", "api_base"))
        if address and not re.search(r"api\.(openai|anthropic)\.com|generativelanguage\.googleapis", address):
            return True
        if _ELSEWHERE.search(dotted(call.func)) or keyword(call, "azure_endpoint", "vertexai") is not None:
            return True
    return False


_MODEL_NAME = re.compile(r"(^|_)model(_name|_id)?$|^llm$", re.I)
_TAKES_MODEL_FIRST = re.compile(r"(Model|^init_chat_model)$")  # GenerativeModel("x"), OpenAIChatModel("x")
_REQUEST_FIELDS = {"messages", "input", "prompt", "max_tokens", "temperature", "api_key", "provider"}
# Code that only counts, compares or writes down, so the name of an old model does no harm there.
_NOT_A_REQUEST = re.compile(r"token|cost|price|pricing|encod|estimat|usage|track|record|capabilit|(^|[_ ])log", re.I)
_NOT_REQUESTS = re.compile(r"(tokens?|costs?|prices|pricing|usage|leaderboard|capabilities)\.py$")


def _asks_for(module: Module, node: ast.AST) -> bool:
    """Is this text the model that some code will use, as in model="x", self.model = "x" or {"model": "x"}?"""
    parent = module.parents.get(node)
    # os.getenv("MODEL", "x"), model or "x", "x" if cheap else "y"
    while isinstance(parent, (ast.BoolOp, ast.IfExp)) or isinstance(parent, ast.Call) and node in parent.args[1:2] and (
        dotted(parent.func).split(".")[-1] in ("get", "getenv")
    ):
        node, parent = parent, module.parents.get(parent)
    name = ""
    if isinstance(parent, ast.keyword):
        call = module.parents.get(parent)
        name = parent.arg or ""
        if isinstance(call, ast.Call) and (
            _NOT_A_REQUEST.search(dotted(call.func).split(".")[-1]) or keyword(call, "base_url", "api_base") is not None
        ):
            return False
    elif isinstance(parent, ast.Call) and parent.args[:1] == [node]:
        maker = dotted(parent.func).split(".")[-1]
        named = maker.endswith("Agent") and ":" in ast.unparse(node)  # Agent("openai:gpt-5")
        name = "model" if named or _TAKES_MODEL_FIRST.search(maker) else ""
    elif isinstance(parent, ast.Assign):
        name = dotted(parent.targets[0]).split(".")[-1]
    elif isinstance(parent, (ast.AnnAssign, ast.NamedExpr)):
        name = dotted(parent.target).split(".")[-1]
    elif isinstance(parent, ast.arguments):
        for argument, default in _defaults(parent):
            if default is node:
                name = argument.arg
    elif isinstance(parent, ast.Dict) and set(dict_items(parent)) & _REQUEST_FIELDS:
        name = next((k for k, v in dict_items(parent).items() if v is node), "")
    place = module.scope_of(node)
    if isinstance(parent, ast.arguments):
        place = module.parents.get(parent, place)
    owner = module.class_of(node)
    around = f"{name} {getattr(place, 'name', '')} {owner.name if owner else ''}"
    return bool(_MODEL_NAME.search(name)) and not _NOT_A_REQUEST.search(around)


def _defaults(spec: ast.arguments) -> list[tuple[ast.arg, ast.expr | None]]:
    plain_ones = [*spec.posonlyargs, *spec.args]
    with_default = plain_ones[len(plain_ones) - len(spec.defaults):]
    return [*zip(with_default, spec.defaults), *zip(spec.kwonlyargs, spec.kw_defaults)]


def _the_model(module: Module, call: ast.Call) -> str | None:
    """The model a call asks for, when it can only be one."""
    node = keyword(call, "model")
    if isinstance(node, ast.Name):
        scope = module.scope_of(call)
        values = assigned(scope, node.id)
        if isinstance(scope, FUNCTIONS):
            values = values + [d for a, d in _defaults(scope.args) if a.arg == node.id and d is not None]
            if not values and node.id in {a.arg for a in ast.walk(scope.args) if isinstance(a, ast.arg)}:
                return None
        values = values or assigned(module.tree, node.id)
        node = values[0] if len(values) == 1 else None
    return const_str(node)


_AI_PACKAGES = {
    "openai", "anthropic", "litellm", "google", "langchain", "langchain_openai", "langchain_anthropic",
    "langchain_google_genai", "langchain_ollama", "autogen_ext", "instructor", "dspy", *FRAMEWORKS,
}


_BESIDE = re.compile(r"(^|/)(tests?|examples?|docs|benchmarks?)/")  # looked at last


_Places = list[tuple[Module, ast.expr]]


def _endings(facts: Facts) -> Iterator[tuple[_Places, str, date, str, str]]:
    """Models with an end date, once per project, with every place that asks for them and words for the others."""
    if not facts.model_calls and not any(m.imports & _AI_PACKAGES for m in facts.project.modules):
        return
    places: dict[str, _Places] = {}
    for module in facts.project.modules:
        here = [n for n in module.of(ast.Constant) if isinstance(n.value, str) and plain(n.value) in ENDINGS]
        if here and not _NOT_REQUESTS.search(module.name) and not _served_elsewhere(module):
            for node in sorted(here, key=lambda n: (n.lineno, n.col_offset)):
                if _asks_for(module, node):
                    places.setdefault(node.value, []).append((module, node))
    for text, found in places.items():
        found.sort(key=lambda f: _BESIDE.search(f[0].name) is not None)
        shown = ["{} line {}".format(*m.place(n.lineno)) for m, n in found]
        others = [place for place in dict.fromkeys(shown) if place != shown[0]]
        also = ""
        if others:
            named = others if len(others) <= 5 else [*others[:4], f"{len(others) - 4} more places"]
            also = f" Also asked for in {_and(named)}."
        yield found, text, *ENDINGS[plain(text)], also


def _and(words: list[str]) -> str:
    return " and ".join([", ".join(words[:-1]), words[-1]] if len(words) > 1 else words)


def _day(day: date) -> str:
    return f"{day.day} {day:%B %Y}"


def _swap(facts: Facts, text: str, new: str) -> str:
    maker = text[: len(text) - len(plain(text))]
    if "realtime" in new:
        return (
            f"OpenAI suggests `{new}`. It doesn't work with `audio.speech`, only with the Realtime API: "
            "https://developers.openai.com/api/docs/guides/realtime"
        )
    fix = f"Use `{maker}{new}` or another current model. "
    if text.startswith("dall-e"):
        return fix + "It sends the picture itself, in `data[0].b64_json`, and not a link to it."
    if openai_refuses(new, "tools") and any(
        api == "chat" and keyword(call, "tools", "functions") for call, (_, api) in facts.model_calls.items()
    ):
        return fix + (
            "It only takes tools in the Responses API, so call `client.responses.create(...)`."
            if openai_refuses(new, "no reasoning") else
            "Where you give it tools, also add `reasoning_effort=\"none\"`, or it refuses the request."
        )
    return fix + "Then run your agent once, because a newer model can refuse old settings."


def _new_model(facts: Facts, places: _Places, text: str, new: str) -> Changes:
    """The new name, when nothing else has to change with it."""
    advice = _swap(facts, text, new)
    if "Then run your agent once" not in advice:
        return ()
    maker = text[: len(text) - len(plain(text))]
    changes = [
        words(module, node, text, f"{maker}{new}") for module, node in places
        if module.cells is None and not _ignored(module, node.lineno, "gone-model")
    ]
    return tuple(change for found in changes for change in found) if all(changes) else ()


@rule("gone-model", "breaks", "The code asks for a model that no longer exists.")
def gone_model(facts: Facts) -> Found:
    today = date.today()
    for places, text, day, new, also in _endings(facts):
        if day <= today:
            yield (
                *places[0], f"The model `{text}` is gone",
                f"It was switched off on {_day(day)}, so every request for it fails.{also}",
                _swap(facts, text, new),
                _new_model(facts, places, text, new),
            )


@rule("leaving-model", "risky", "The code asks for a model that is about to be switched off.")
def leaving_model(facts: Facts) -> Found:
    today = date.today()
    for places, text, day, new, also in _endings(facts):
        if 0 < (day - today).days <= _SOON:
            yield (
                *places[0], f"The model `{text}` stops working on {_day(day)}",
                f"From that day on, every request for it fails, and so does your agent.{also}",
                _swap(facts, text, new),
            )


@rule("old-setting", "breaks", "The model refuses a setting, or a setting it needs is missing.")
def old_setting(facts: Facts) -> Found:
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "langchain_anthropic" in module.imports else ():
            named = _the_model(module, call) if dotted(call.func).endswith("ChatAnthropic") else None
            if named is None or not refuses(named, "sampling"):
                continue
            for dial in call.keywords:
                value = dial.value.value if isinstance(dial.value, ast.Constant) else None
                if dial.arg in ("temperature", "top_p", "top_k") and value not in (None, 1):
                    yield (
                        module, dial, f"`{named}` doesn't take `{dial.arg}`",
                        "The first request stops with an error.",
                        f"Delete `{dial.arg}`. Say in the prompt how you want the answer instead.",
                        drop_argument(module, call, dial),
                    )
                    break
    for call, (module, api) in facts.model_calls.items():
        if api != "anthropic":
            continue
        dials = [k for k in call.keywords if k.arg in ("temperature", "top_p", "top_k")]
        if dials and not facts.project.pins_old("anthropic"):
            names = _listed([str(k.arg) for k in dials])
            yield (
                module, dials[0], f"Claude no longer takes {names}",
                "The current `anthropic` package stops with a TypeError when it gets "
                f"{'them' if len(dials) > 1 else 'it'}.",
                f"Delete {names} from this call. Say in the prompt how you want the answer instead.",
                tuple(c for dial in dials for c in drop_argument(module, call, dial)),
            )
        model = _the_model(module, call)
        if model is None:
            continue
        last = _last_message(module, call) if refuses(model, "started reply") else None
        if last is not None and const_str(dict_items(last).get("role")) == "assistant":
            yield (
                module, last, f"`{model}` doesn't finish a reply that you started",
                "The last message has to come from the user. Otherwise the request is refused with a 400 error.",
                "Delete this message, and say in the prompt how the answer should begin. For clean JSON, use "
                "`output_config` with a schema.",
            )
        thinking, choice = keyword(call, "thinking"), keyword(call, "tool_choice")
        kind = const_str(dict_items(thinking).get("type")) if isinstance(thinking, ast.Dict) else None
        if thinking is not None and kind == "enabled" and refuses(model, "budget"):
            yield (
                module, thinking, f"`{model}` doesn't take a thinking budget",
                "It decides for itself how long to think, and refuses the request with a 400 error.",
                'Use `thinking={"type": "adaptive"}`. To make it think more or less, set '
                '`output_config={"effort": "low"}`, or "medium" or "high".',
                swap(module, thinking, '{"type": "adaptive"}'),
            )
        elif thinking is not None and kind == "disabled" and refuses(model, "off"):
            sonnet = plain(model) == "claude-sonnet-5-5"  # it has a setting of its own for this
            yield (
                module, thinking, f"Thinking can't be turned off for `{model}`" + (" this way" if sonnet else ""),
                "It refuses the request with a 400 error.",
                'Use `thinking={"type": "between_tools"}`, which this model has for that.' if sonnet else
                'Delete `thinking` from this call. For less thinking, set `output_config={"effort": "low"}`.',
                swap(module, thinking, '{"type": "between_tools"}') if sonnet else
                tuple(c for k in call.keywords if k.arg == "thinking" for c in drop_argument(module, call, k)),
            )
        kind = const_str(dict_items(choice).get("type")) if isinstance(choice, ast.Dict) else None
        if choice is not None and kind in ("any", "tool") and refuses(model, "forced"):
            yield (
                module, choice, f"`{model}` can't be forced to use a tool",
                "It refuses the request with a 400 error.",
                "Delete `tool_choice`, and say in the prompt which tool to use and when.",
            )


def _last_message(module: Module, call: ast.Call) -> ast.Dict | None:
    """The last message, when the whole list is written out and nothing is added to it."""
    sent = keyword(call, "messages")
    if isinstance(sent, ast.Name):
        scope = module.scope_of(call)
        found = assigned(scope, sent.id)
        if len(found) != 1 or any(
            isinstance(n, (ast.Attribute, ast.Subscript, ast.Starred)) and dotted(n.value) == sent.id
            or isinstance(n, ast.AugAssign) and dotted(n.target) == sent.id
            for n in walk_here(scope)
        ):
            return None
        sent = found[0]
    last = sent.elts[-1] if isinstance(sent, ast.List) and sent.elts else None
    return last if isinstance(last, ast.Dict) else None


_OLD_OPENAI = {
    "ChatCompletion": "chat.completions.create", "Completion": "completions.create", "Embedding": "embeddings.create",
    "Image": "images.generate", "Audio": "audio.transcriptions.create", "Moderation": "moderations.create",
    "Edit": "chat.completions.create", "File": "files.create", "FineTune": "fine_tuning.jobs.create",
    "FineTuningJob": "fine_tuning.jobs.create", "Model": "models.list", "Engine": "models.list",
}


@rule("old-code", "breaks", "The code uses a command that doesn't exist, or no longer does.")
def old_code(facts: Facts) -> Found:
    for module in facts.project.modules:
        if "openai" in module.imports:
            yield from _old_openai(facts, module)
        for call in module.of(ast.Call):
            name = dotted(call.func)
            if name.endswith("completions.create") and keyword(call, "max_tokens_to_sample") is not None:
                if "anthropic" not in module.imports or facts.project.pins_old("anthropic"):
                    continue
                yield (
                    module, call, f"`{name}` was removed from the Anthropic package",
                    "It's the first way to call Claude, and the current package no longer has it.",
                    "Use `client.messages.create(model=..., max_tokens=..., messages=[...])`.",
                )


def _old_openai(facts: Facts, module: Module) -> Found:
    calls = [(c, dotted(c.func)) for c in module.of(ast.Call)]
    azure = any("AzureOpenAI" in (a.name, a.asname) for n in module.of(ast.ImportFrom) for a in n.names)
    for call, name in calls:
        if re.search(r"(?<!^self)\.beta\.(assistants|threads)\.", name) and not azure:
            yield (
                module, call, "OpenAI has switched off the Assistants API",
                "Assistants, threads and runs stopped working on 26 August 2026. Every request to them fails now.",
                "Use `client.responses.create(model=..., instructions=..., tools=..., input=...)`, and "
                "`client.conversations.create()` in place of a thread. OpenAI's guide: "
                "https://developers.openai.com/api/docs/assistants/migration",
            )
            break  # one is enough: they all go together
    if facts.project.pins_old("openai"):
        return
    old = False
    for call, name in calls:
        found = re.fullmatch(r"openai\.(\w+)\.\w+", name)
        if found and found[1] in _OLD_OPENAI:
            old = True
            yield (
                module, call, f"`{name}` was removed from the OpenAI package",
                "It's from before version 1.0. With the current package, this line stops with an error. Older "
                "tutorials, and AI models that learned from them, still use it.",
                f"Make a client with `client = openai.OpenAI()`, then call `client.{_OLD_OPENAI[found[1]]}(...)`. "
                + ("Read the answer with dots, not brackets: `reply.choices[0].message.content`."
                   if "Completion" in found[1] else "Read the answer with dots, not brackets."),
            )
    if old:
        return
    for node in module.of(ast.Attribute, ast.ImportFrom):
        name = node.module or "" if isinstance(node, ast.ImportFrom) else dotted(node)
        if name in ("openai.error", "openai.InvalidRequestError") and not _guarded(module, node):
            yield (
                module, node, f"`{name}` was removed from the OpenAI package",
                "This line only runs when a request fails, and then it fails too, so you never see what went wrong."
                if any(isinstance(p, ast.ExceptHandler) for p in module.ancestors(node))
                else "With the current package, this line stops your program with an error.",
                "The errors are in `openai` itself now: `openai.RateLimitError`, `openai.APIError`, and "
                "`openai.BadRequestError` for the old `InvalidRequestError`.",
            )
            return
    for node in module.of(ast.Assign):
        if any(dotted(t) == "openai.api_base" for t in node.targets) and _new_style(calls):
            yield (
                module, node, "`openai.api_base` does nothing any more",
                "The current package doesn't look at it. Your requests, and your key, go to OpenAI instead of the "
                "address you set here.",
                "Give the address to the client: `client = openai.OpenAI(base_url=...)`.",
            )
            return


def _new_style(calls: list[tuple[ast.Call, str]]) -> bool:
    """Does this file use the current OpenAI package, without giving it an address?"""
    clients = [c for c, name in calls if name.split(".")[-1] in ("OpenAI", "AsyncOpenAI")]
    if any(keyword(c, "base_url") or any(k.arg is None for k in c.keywords) for c in clients):
        return False
    return bool(clients) or any(name.startswith("openai.chat.completions.") for _, name in calls)


# ---------------------------------------------------------------- safety

_KEYS = [
    ("Anthropic", re.compile(r"\bsk-ant-[\w-]{16,}")),
    ("OpenRouter", re.compile(r"\bsk-or-[\w-]{16,}")),
    ("OpenAI", re.compile(r"\bsk-(?!ant-|or-)[\w-]{20,}")),
    ("Google", re.compile(r"\bAIza[\w-]{30,}")),
    ("Groq", re.compile(r"\bgsk_\w{20,}")),
    ("Hugging Face", re.compile(r"\bhf_\w{25,}")),
    ("GitHub", re.compile(r"\b(ghp|gho|ghs)_\w{30,}|\bgithub_pat_\w{30,}")),
    ("AWS", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
]
_PLACEHOLDER = re.compile(r"your|x{4,}|\.\.\.|<|>|placeholder|example|dummy|changeme|1234|abcd|\*{3,}", re.I)
_MADE_UP = re.compile(r"(^|_)(fake|dummy|mock|probe|sample|example)", re.I)


@rule("old-package", "tip", "The code uses a package that its maker no longer supports.")
def old_package(facts: Facts) -> Found:
    for module in facts.project.modules:
        for node in module.of(ast.Import, ast.ImportFrom):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [
                f"{node.module}.{a.name}" for a in node.names
            ]
            if any(f"{name}.".startswith("google.generativeai.") for name in names):
                yield (
                    module, node, "Google no longer supports `google-generativeai`",
                    "It still runs, but support ended on 30 November 2025, so new features and fixes don't reach it. "
                    "Older tutorials, and AI models that learned from them, still use it.",
                    "Install `google-genai`, write `from google import genai`, then `client = genai.Client()` and "
                    "`client.models.generate_content(model=..., contents=...)`. Google's guide: "
                    "https://ai.google.dev/gemini-api/docs/migrate",
                )
                return


@rule("key-in-code", "risky", "A secret key is written in the code.")
def key_in_code(facts: Facts) -> Found:
    for module in facts.project.modules:
        for node in module.of(ast.Constant):
            if not isinstance(node.value, str) or len(node.value) < 16:
                continue
            parent = module.parents.get(node)
            if isinstance(parent, ast.Assign) and _MADE_UP.search(dotted(parent.targets[0]).split(".")[-1]):
                continue
            for owner, pattern in _KEYS:
                match = pattern.search(node.value)
                if match and re.search(r"[0-9A-Z]", match[0][3:]) and not _PLACEHOLDER.search(node.value):
                    read = isinstance(parent, ast.Call) and dotted(parent.func).endswith(("getenv", "environ.get"))
                    yield (
                        module, node, f"Your {owner} key is written in the code",
                        "Anyone who sees this file can use it, and you pay. Bots search public code for keys "
                        "all the time.",
                        "Make a new key and delete this one. Keep the new one in an environment variable, and "
                        + ("put the name of that variable here, such as `OPENAI_API_KEY`." if read
                           else "read it with `os.environ`."),
                    )
                    break


_SHELL = {"os.system", "os.popen", "eval", "exec", "subprocess.getoutput"}
_SUBPROCESS = {f"subprocess.{name}" for name in ("run", "call", "check_output", "check_call", "Popen")}


def _allows_only_some(function: ast.AST, params: set[str]) -> bool:
    """True for a calculator that lets only digits and signs through, or a tool with a list of whole commands."""
    for node in walk_here(function):
        if isinstance(node, ast.Call) and node.args:
            name = dotted(node.func).split(".")[-1]
            every = name == "all" and isinstance(node.args[0], ast.GeneratorExp)
            if every and names_in(node.args[0].generators[0].iter) & params:  # type: ignore[attr-defined]
                return True
            if name == "fullmatch" and any(names_in(a) & params for a in node.args):
                return True
        elif isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.In, ast.NotIn, ast.LtE)):
            whole = dotted(node.left) in params or (
                isinstance(node.left, ast.Call) and dotted(node.left.func) == "set" and names_in(node.left) & params
            )
            if whole and re.search(r"allow|safe|permit|known", ast.unparse(node.comparators[0]), re.I):
                return True
    return False


@rule("runs-anything", "risky", "A tool lets the model run or delete anything.")
def runs_anything(facts: Facts) -> Found:
    for name, module, function in facts.tool_functions():
        params = {a.arg for a in [*function.args.args, *function.args.kwonlyargs]}
        calls = [n for n in walk_here(function) if isinstance(n, ast.Call)]
        if any(dotted(c.func).split(".")[-1] in ("input", "confirm", "ask") for c in calls):
            continue
        for call in calls:
            func = dotted(call.func)
            shell = keyword(call, "shell")
            shell_on = isinstance(shell, ast.Constant) and shell.value is True
            open_door = func in _SHELL or func in _SUBPROCESS and shell_on
            if open_door and call.args and names_in(call.args[0]) & params and not _allows_only_some(function, params):
                yield (
                    module, call, f"Tool `{name}` can run anything on your computer",
                    "Whatever the model writes gets run, and a web page or file it reads can talk it into "
                    "something harmful.",
                    "Ask before each run, or allow only a short list of commands. To give it full freedom, "
                    "run the agent in a container.",
                )
                break


_WEB = {f"requests.{verb}" for verb in ("get", "post", "put", "delete", "patch", "head", "request")}


@rule("tool-can-hang", "risky", "A tool can wait forever.")
def tool_can_hang(facts: Facts) -> Found:
    for name, module, function in facts.tool_functions():
        for call in walk_here(function):
            if not isinstance(call, ast.Call) or keyword(call, "timeout") or any(k.arg is None for k in call.keywords):
                continue
            func = dotted(call.func)
            limit = func in _WEB or func in _SUBPROCESS - {"subprocess.Popen"} or (
                func.endswith("urlopen") and len(call.args) < 3
            )
            if limit:
                yield (
                    module, call, f"Tool `{name}` can wait forever",
                    f"`{func}` has no time limit unless you set one. If the other side never answers, "
                    "your agent just sits there.",
                    "Add `timeout=30`, or whatever suits the job.",
                    () if func in _SUBPROCESS else add_argument(module, call, "timeout=30"),
                )
                break


_NO_SPACES = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff]")  # Thai to Chinese


def _words(text: str) -> int:
    """How many words, counting two characters as one in languages that don't put spaces between them."""
    return len(_NO_SPACES.sub("", text).split()) + (len(_NO_SPACES.findall(text)) + 1) // 2


def _must_describe(tool: Tool) -> bool:
    """A framework that refuses this tool without a description. That's a finding of its own."""
    kit = tool_kit(tool.module, tool.function) if tool.function else None
    return kit is not None and kit[0] in ("langchain", "crewai", "smolagents")


@rule("vague-tool", "tip", "A tool's description is missing or too short to help the model.")
def vague_tool(facts: Facts) -> Found:
    if not facts.tools:
        return
    for module in facts.project.modules:
        later = {  # my_tool.description = "..."
            dotted(target.value) for a in module.of(ast.Assign) for target in a.targets
            if isinstance(target, ast.Attribute) and target.attr in ("description", "__doc__")
        }
        vague = [
            t for t in facts.tools
            if t.module is module and t.description_known and _words(t.description or "") < 4
            and getattr(t.function, "name", "") not in later and (t.description or not _must_describe(t))
        ]
        if vague:
            called = list(dict.fromkeys(t.name for t in vague))
            names = _listed(called[:4]) + (f" and {len(called) - 4} more" if len(called) > 4 else "")
            many = len(called) > 1
            yield (
                module, vague[0].where, f"{names} {'need' if many else 'needs'} a better description",
                "The description is all the model has to go on. When it's vague, the model picks the wrong tool "
                "or sends the wrong values.",
                "Say what the tool does, when to use it, and what comes back. Two or three sentences is plenty.",
            )


# ---------------------------------------------------------------- running them

_IGNORE = re.compile(r"#\s*botcheckup:\s*ignore(?:\[([\w\s,-]+)\])?")


STOP_AT_A_MISTAKE = False  # the tests turn this on, so a check that stops halfway is noticed
_OLLAMA_ALLOWS = {"only-first-tool", "reply-not-saved"}  # the agent gets confused, but no request is refused


def run_rules(facts: Facts) -> dict[Finding, Changes]:
    """What is wrong, with the changes that `botcheckup --fix` would make."""
    found: dict[tuple[str, str, int], Finding] = {}
    order: dict[tuple[str, str, int], tuple[int, int]] = {}
    changes: dict[tuple[str, str, int], Changes] = {}
    for item in RULES.values():
        try:
            for module, node, title, why, fix, *extra in item.run(facts):
                line = getattr(node, "lineno", 1)
                if _ignored(module, line, item.name):
                    continue
                file, shown = module.place(line)
                key = (item.name, file, shown)
                if key not in found:
                    mild = item.name in _OLLAMA_ALLOWS and _apis(facts, module) == {"ollama"}
                    level = "risky" if mild else item.level
                    certain = extra[0] if extra else ()
                    changes[key] = certain if all(c.module.cells is None for c in certain) else ()
                    code = _code(module, item, line)
                    found[key] = Finding(item.name, level, file, shown, title, why, fix, code, bool(changes[key]))
                    known = module in facts.project.modules  # and not requirements.txt or .env
                    order[key] = (facts.project.modules.index(module) if known else len(facts.project.modules), line)
        except Exception:  # a mistake of mine in one check shouldn't take the others down
            if STOP_AT_A_MISTAKE:
                raise
            facts.unfinished.append(item.name)
    # File by file, the worst problems first.
    ordered = sorted(found, key=lambda k: (order[k][0], LEVELS.index(found[k].level), order[k][1]))
    return {found[k]: changes[k] for k in ordered}


def _code(module: Module, item: Rule, line: int) -> str:
    return "" if item.name == "key-in-code" else module.text(line)  # never repeat a key


def _ignored(module: Module, line: int, name: str) -> bool:
    match = _IGNORE.search(module.text(line))
    return match is not None and (match[1] is None or name in [n.strip() for n in match[1].split(",")])
