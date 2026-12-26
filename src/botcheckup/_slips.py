"""Checks for the first steps of a project: where the key comes from, how the list of messages grows, what a page
finds when it starts, and the braces in a prompt."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

from ._around import _above
from ._bots import _is_an_answer
from ._changes import Changes, line_above, line_below, rename_attribute, source_of, swap, wrap
from ._facts import FUNCTIONS, Facts, const_str, dict_items, dotted, keyword, opened_by, origin, walk_here
from ._functions import _own_calls, _used
from ._messages import _one_value
from ._project import Module
from ._rules import Found, _sent, more
from ._services import _PLACES

# ---------------------------------------------------------------- the key

_KEY_OF = {"OpenAI": ("OPENAI_API_KEY",), "Anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
           "Google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "Groq": ("GROQ_API_KEY",)}
_NEARLY = {
    "OpenAI": re.compile(r"(OPEN_?AI|OPEN_?API|CHATGPT|GPT)_?(SECRET)?_?(API)?_?(KEY|TOKEN|SECRET)", re.I),
    "Anthropic": re.compile(r"(ANTH?ROPIC|CLAUDE)(_?AI)?_?(SECRET)?_?(API)?_?(KEY|TOKEN|SECRET)", re.I),
    "Google": re.compile(r"(GOOGLE|GEMINI)(_?GEMINI|_?GENAI|_?AI|_?GENERATIVE_AI)?_?(API)?_?(KEY|TOKEN)", re.I),
    "Groq": re.compile(r"GROQ_?(SECRET)?_?(API)?_?(KEY|TOKEN|SECRET)", re.I),
}
_ENV_LINE = re.compile(r"^[ \t]*(?:export[ \t]+)?(\w+)[ \t]*=", re.M)


@more("wrong-argument")
def line_end_behind_the_key(facts: Facts) -> Found:
    """OpenAI(api_key=open("key.txt").read())"""
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            key = keyword(call, "api_key")
            if key is None or origin(module, call.func) not in ("openai.OpenAI", "openai.AsyncOpenAI"):
                continue
            value = _one_value(module, key)
            if value is None or not _whole_file(module, value):
                continue
            yield (
                module, value, "A line end behind the key makes every request fail",
                "Most editors put one at the end of a file, and you don't see it. This line takes it along with the "
                'key, and then OpenAI\'s package only says "Connection error."',
                f"Take it off: `{ast.unparse(value)}.strip()`.", wrap(module, value, "", ".strip()"),
            )


def _whole_file(module: Module, node: ast.expr) -> bool:
    """open("key.txt").read(), file.read() or Path("key.txt").read_text()"""
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.args:
        return False
    if node.func.attr == "read_text":
        return True
    file = opened_by(module, node.func.value)
    return node.func.attr in ("read", "readline") and isinstance(file, ast.Call) and (
        dotted(file.func).split(".")[-1] == "open"
    )


@more("hidden-error")
def key_to_itself(facts: Facts) -> Found:
    """os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")"""
    for module in facts.project.modules:
        for step in module.of(ast.Assign):
            place, value = step.targets[0], step.value
            if not isinstance(place, ast.Subscript) or origin(module, place.value) != "os.environ":
                continue
            name = const_str(place.slice)
            if not name or not isinstance(value, ast.Call) or len(value.args) != 1 or const_str(value.args[0]) != name:
                continue
            if origin(module, value.func) not in ("os.getenv", "os.environ.get") or value.keywords:
                continue
            if any(f"'{name}'" in ast.unparse(test.test) for test in module.of(ast.If, ast.Assert)):
                continue  # it looks whether there's a key first
            yield (
                module, step, 'Without a key, this line only says "str expected, not NoneType"',
                f"It reads `{name}` and puts it back under the same name, which changes nothing. When there's no key "
                "yet, Python stops here, and the message doesn't tell you what's missing.",
                "Delete this line. The AI package finds the key by itself, and says so when it can't.",
            )
            break


@more("late-key")
def key_under_another_name(facts: Facts) -> Found:
    """os.environ["OPENAI_KEY"] = ..., and OPENAI_KEY=... in .env, where OpenAI() looks for OPENAI_API_KEY"""
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            place = _PLACES.get(origin(module, call.func), "")
            if place not in _KEY_OF or call.args or any(k.arg != "timeout" and k.arg != "max_retries"
                                                        for k in call.keywords):
                continue
            right = _KEY_OF[place]
            if any(name in facts.strings for name in right) or any(f"{place}(" in s for s in facts.strings):
                continue
            wrong = next(((m, node, name) for m, node, name in _set_in_code(facts) if _nearly(place, name)), None)
            if wrong is not None:
                yield (
                    wrong[0], wrong[1], f"The key is called `{right[0]}`",
                    f"`{dotted(call.func)}()` only looks for that name, so it doesn't find `{wrong[2]}`. It stops with "
                    "an error that says there's no key.",
                    f'Write `os.environ["{right[0]}"]`.', swap(wrong[0], wrong[1], f'"{right[0]}"'),
                )
                return
            names = _names_in_env(facts, module)
            other = next((name for name in names if _nearly(place, name) and name not in facts.strings), None)
            if other is not None and not names & set(right):
                yield (
                    module, call, f"Your `.env` file calls the key `{other}`",
                    f"`{dotted(call.func)}()` only looks for `{right[0]}`. It stops with an error that says there's no "
                    "key.", f"Change the name in `.env` to `{right[0]}`.",
                )
                return


@more("late-key")
def name_that_is_not_in_env(facts: Facts) -> Found:
    """os.getenv("OPENAI_KEY"), and OPENAI_API_KEY=... in .env"""
    for module in facts.project.modules if _reads_env(facts) else ():
        for node in module.of(ast.Call, ast.Subscript):
            if isinstance(node, ast.Call):
                asked = node.args[0] if len(node.args) == 1 and origin(module, node.func) in (
                    "os.getenv", "os.environ.get"
                ) else None
            else:
                asked = node.slice if origin(module, node.value) == "os.environ" and (
                    isinstance(node.ctx, ast.Load)
                ) else None
            name = const_str(asked)
            if not name or not any(_nearly(place, name) or name in names for place, names in _KEY_OF.items()):
                continue
            names = _names_in_env(facts, module)
            if not names or name in names or any(name == set_ for _, _, set_ in _set_in_code(facts)):
                continue
            place = next(p for p in _KEY_OF if _nearly(p, name) or name in _KEY_OF[p])
            other = [n for n in sorted(names) if (_nearly(place, n) or n in _KEY_OF[place]) and n not in facts.strings]
            if len(other) == 1 and asked is not None:
                yield (
                    module, node, f"Your `.env` file calls this key `{other[0]}`",
                    f"There's no `{name}` in it, so the code gets no key and the AI service refuses every request.",
                    f"Use the same name in both places: `{other[0]}`.", swap(module, asked, f'"{other[0]}"'),
                )
                return


def _nearly(place: str, name: str) -> bool:
    return bool(_NEARLY[place].fullmatch(name)) and name not in _KEY_OF[place]


def _set_in_code(facts: Facts) -> Iterator[tuple[Module, ast.expr, str]]:
    for module in facts.project.modules:
        for step in module.of(ast.Assign):
            place = step.targets[0]
            if isinstance(place, ast.Subscript) and origin(module, place.value) == "os.environ":
                if name := const_str(place.slice):
                    yield module, place.slice, name


def _reads_env(facts: Facts) -> bool:
    return any("dotenv" in module.imports for module in facts.project.modules)


def _names_in_env(facts: Facts, module: Module) -> set[str]:
    """The names in the .env file near this one. What they're set to stays out of sight."""
    if not _reads_env(facts) or not module.name.endswith((".py", ".ipynb")):
        return set()
    for folder in _above(facts, module) if facts.project.folders else [Path(module.name).resolve().parent]:
        try:
            file = folder / ".env"
            if file.is_file() and file.stat().st_size < 100_000:
                return set(_ENV_LINE.findall(file.read_text(encoding="utf-8", errors="replace")))
        except OSError:
            return set()
    return set()


# ---------------------------------------------------------------- the list of messages

@more("wrong-message")
def list_in_a_list(facts: Facts) -> Found:
    """history.extend({"role": ...}), history += {"role": ...} and history.append([{"role": ...}])"""
    for module in facts.project.modules if facts.model_calls else ():
        sent = {dotted(s) for call, (m, _) in facts.model_calls.items() if m is module and (s := _sent(facts, call))}
        for node in module.of(ast.Call, ast.AugAssign):
            if isinstance(node, ast.AugAssign):
                if isinstance(node.op, ast.Add) and _is_message(node.value) and (name := dotted(node.target)):
                    message = source_of(module, node.value)
                    yield _only_words(module, node, name, swap(module, node, f"{name}.append({message})"))
                continue
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or len(node.args) != 1:
                continue
            name, given = dotted(node.func.value), node.args[0]
            if node.func.attr == "extend" and _is_message(given):
                yield _only_words(module, node, name, rename_attribute(module, node.func, "append"))
            elif node.func.attr == "append" and isinstance(given, ast.List) and name in sent and (
                given.elts and all(_is_message(e) for e in given.elts)
            ):
                one = len(given.elts) == 1
                yield (
                    module, node, f"This puts a list inside `{name}`",
                    "The service wants a list of messages. With another list in it, it refuses the request.",
                    f"Leave out the square brackets: `{name}.append({{...}})`." if one else
                    f"Add them one by one with `{name}.extend([...])`.",
                    swap(module, given, source_of(module, given.elts[0])) if one else
                    rename_attribute(module, node.func, "extend"),
                )


def _is_message(node: ast.AST) -> bool:
    return isinstance(node, ast.Dict) and {"role", "content"} <= set(dict_items(node))


def _only_words(
    module: Module, node: ast.AST, name: str, changes: Changes
) -> tuple[Module, ast.AST, str, str, str, Changes]:
    return (
        module, node, f"This adds the words `role` and `content` to `{name}`, and not the message",
        "Adding a dict to a list this way takes only its keys. Python doesn't complain, and then the AI service "
        "refuses the request.", f"Use `append` for one message: `{name}.append({{...}})`.", changes,
    )


@more("memory-wiped")
def sum_that_goes_nowhere(facts: Facts) -> Found:
    """history + [{"role": "user", "content": question}], on a line of its own"""
    for module in facts.project.modules if facts.model_calls else ():
        for step in module.of(ast.Expr):
            total = step.value
            if not isinstance(total, ast.BinOp) or not isinstance(total.op, ast.Add) or not (
                name := dotted(total.left)
            ) or not isinstance(total.right, ast.List) or module.parents.get(step) is module.tree and (
                module.name.endswith(".ipynb")  # a notebook shows the value of a last line
            ):
                continue
            yield (
                module, step, f"This line doesn't change `{name}`",
                "It makes a longer list and throws it away, so the model never gets this message.",
                f"Write `{name} += [...]`, or use `{name}.append(...)`.",
                swap(module, total, f"{source_of(module, total.left)} += {source_of(module, total.right)}"),
            )


# ---------------------------------------------------------------- print gives nothing back

@more("no-return")
def print_gives_nothing(facts: Facts) -> Found:
    """answer = print(ask("Hi")), and return print(answer)"""
    for module in facts.project.modules if facts.model_calls else ():
        for step in module.of(ast.Assign):
            shown, name = _printed(facts, module, step.value), dotted(step.targets[0])
            if shown is None or len(step.targets) > 1 or not isinstance(step.targets[0], ast.Name):
                continue
            if any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)
                   for n in walk_here(module.scope_of(step))):
                below = line_below(module, step, f"print({name})")
                yield (
                    module, step, f"`{name}` is `None` here",
                    "`print` shows the answer on the screen, and gives nothing back.",
                    f"Keep it first: `{name} = {_short(shown)}`, and then `print({name})`.",
                    (*swap(module, step.value, source_of(module, shown)), *below) if below else (),
                )
    done = set()
    for module, call, home, function in _own_calls(facts):
        ends = [n for n in walk_here(function) if isinstance(n, ast.Return) and n.value is not None]
        if function in done or len(ends) != 1 or not (use := _used(module, call)):
            continue
        shown = _printed(facts, home, ends[0].value)
        if shown is None:
            continue
        done.add(function)
        above = line_above(home, ends[0], f"print({source_of(home, shown)})") if isinstance(shown, ast.Name) else ()
        yield (
            home, ends[0], f"`{function.name}` gives back `None`",
            f"`print` shows the answer on the screen, and gives nothing back. So {use} is `None`.",
            f"Write `return {_short(shown)}`.",
            (*above, *swap(home, ends[0].value, source_of(home, shown))) if above and ends[0].value else (),
        )


def _printed(facts: Facts, module: Module, node: ast.AST | None) -> ast.expr | None:
    """The answer of a model in print(...)."""
    if not isinstance(node, ast.Call) or dotted(node.func) != "print" or len(node.args) != 1 or node.keywords:
        return None
    shown = node.args[0]
    target = facts.resolve(module, shown.func) if isinstance(shown, ast.Call) else None
    asks = target is not None and target[1] in facts.callers
    return shown if asks or _is_an_answer(facts, module, shown) else None


def _short(node: ast.AST) -> str:
    text = ast.unparse(node)
    return text if len(text) < 60 else "..."


# ---------------------------------------------------------------- pages

_OF_ITSELF = {"get", "keys", "values", "items", "pop", "popitem", "clear", "update", "setdefault", "to_dict"}


@more("too-early")
def nothing_in_the_session(facts: Facts) -> Found:
    """for m in st.session_state.messages, when nothing puts `messages` in there"""
    pages = [m for m in facts.project.modules if "streamlit" in m.imports]
    known: set[str] = set()
    for module in facts.project.modules if pages else ():
        for node in module.of(ast.Attribute, ast.Subscript, ast.Call, ast.Compare):
            if isinstance(node, ast.Call):
                known |= {word for k in node.keywords if k.arg in ("key", "group_key") and (word := const_str(k.value))}
            elif isinstance(node, ast.Compare):
                known |= {word for n in [node.left] if (word := const_str(n)) and "session_state" in ast.unparse(node)}
            elif not dotted(node).endswith("session_state") and dotted(node.value).endswith(
                "session_state"
            ):
                word = node.attr if isinstance(node, ast.Attribute) else const_str(node.slice)
                stored = not isinstance(node.ctx, ast.Load)
                if word is None and stored or word in ("update", "setdefault"):
                    return  # it may put anything in there
                if stored and word:
                    known.add(word)
            elif dotted(node).endswith("session_state") and not isinstance(
                module.parents.get(node), (ast.Attribute, ast.Subscript, ast.Compare)
            ):
                return  # given to something else, under another name
    for module in pages:
        if not _all_pages(facts, module):
            continue  # one of those may put it there
        for read in sorted(module.of(ast.Attribute, ast.Subscript), key=lambda n: (n.lineno, n.col_offset)):
            if not isinstance(read, (ast.Attribute, ast.Subscript)) or not isinstance(read.ctx, ast.Load):
                continue
            if origin(module, read.value) != "streamlit.session_state":
                continue
            name = read.attr if isinstance(read, ast.Attribute) else const_str(read.slice)
            if not name or name in known or name in _OF_ITSELF or name.startswith("_"):
                continue
            place = ast.unparse(read)
            is_list = any(
                isinstance(p := module.parents.get(n), ast.Attribute) and p.attr in ("append", "extend")
                for n in module.of(type(read)) if ast.unparse(n) == place
            )
            top = next((n for n in [read, *module.ancestors(read)] if module.parents.get(n) is module.tree), None)
            start = f'if "{name}" not in st.session_state:\n    {place} = []'
            yield (
                module, read, f"Nothing puts `{name}` in `st.session_state`",
                "The first time someone opens the page, it isn't there yet. Streamlit stops here with an error.",
                f'Put this above it: `if "{name}" not in st.session_state: {place} = {"[]" if is_list else "..."}`.',
                line_above(module, top, start) if is_list and isinstance(top, ast.stmt) else (),
            )
            return


def _all_pages(facts: Facts, module: Module) -> bool:
    """Were the files beside this one read too, and for pages/chat.py also the ones above it?"""
    if not facts.project.folders:
        return True
    read = {Path(m.name).resolve() for m in facts.project.modules}
    read |= {Path(name).resolve() for name, _ in facts.project.unreadable}
    here = Path(module.name).resolve().parent
    return all(file in read for folder in (here, here.parent) for file in folder.glob("*.py"))


@more("wrong-argument")
def gradio_gives_two(facts: Facts) -> Found:
    """gr.ChatInterface(reply), where reply(message) takes one thing"""
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "gradio" in module.imports else ():
            given = call.args[0] if call.args else keyword(call, "fn")
            if origin(module, call.func) != "gradio.ChatInterface" or given is None:
                continue
            target = facts.resolve(module, given)
            home, function = target if target else (module, given)
            if not isinstance(function, (*FUNCTIONS, ast.Lambda)):
                continue
            spec = function.args
            names = [a.arg for a in [*spec.posonlyargs, *spec.args]]
            if spec.vararg or len(names) != 1 or names[0] in ("self", "cls"):
                continue
            called = f"`{function.name}`" if isinstance(function, FUNCTIONS) else "this function"
            written = f"def {function.name}" if isinstance(function, FUNCTIONS) else "lambda"
            yield (
                home, function, f"Gradio gives {called} two things, and it takes one",
                "A chat gets the new message, and also what was said before. Python stops with a TypeError as soon as "
                "someone writes something.",
                f"Write `{written}({names[0]}, history)`." if isinstance(function, FUNCTIONS) else
                f"Write `{written} {names[0]}, history: ...`.",
            )


# ---------------------------------------------------------------- Discord hides the text

@more("chat-app-limit")
def discord_hides_the_text(facts: Facts) -> Found:
    """discord.Client(intents=discord.Intents.default()), and a bot that reads message.content"""
    if any("message_content" in {k.arg for k in c.keywords} for m in facts.project.modules for c in m.of(ast.Call)):
        return
    if any(n.attr == "message_content" for m in facts.project.modules for n in m.of(ast.Attribute)):
        return
    for module in facts.project.modules if facts.model_calls or facts.agents else ():
        if not module.imports & {"discord", "nextcord", "disnake"} or not _reads_what_people_write(module):
            continue
        for call in module.of(ast.Call):
            if not re.fullmatch(r"(discord|nextcord|disnake)\.Intents\.default", origin(module, call.func)):
                continue
            step = module.parents.get(call)
            name = dotted(step.targets[0]) if isinstance(step, ast.Assign) else ""
            yield (
                module, call, "Discord hides what people write from this bot",
                "A bot has to ask for the text of messages. Without that, the text is empty, except in private "
                "messages and when someone mentions the bot.",
                (f"Add a line below this one: `{name}.message_content = True`." if name else
                 "Give it a name, `intents = discord.Intents.default()`, and add `intents.message_content = True` "
                 "below it.")
                + " Then switch on \"Message Content Intent\" for your bot at "
                "https://discord.com/developers/applications.",
                line_below(module, step, f"{name}.message_content = True") if name and step is not None else (),
            )
            return


def _reads_what_people_write(module: Module) -> bool:
    prefix = [k.value for c in module.of(ast.Call) for k in c.keywords if k.arg == "command_prefix"]
    for function in module.of(*FUNCTIONS):
        assert isinstance(function, FUNCTIONS)
        text = ast.unparse(function)
        if function.name == "on_message" and function.args.args:
            message = function.args.args[-1].arg
            if f"{message}.content" in text and not re.search(r"mention|DMChannel|\.guild", text):
                return True
        if prefix and "mention" not in ast.unparse(prefix[0]) and any(
            re.fullmatch(r"\w+\.command", dotted(d.func if isinstance(d, ast.Call) else d))
            for d in function.decorator_list
        ):
            return True
    return False


# ---------------------------------------------------------------- braces in an f-string

_A_FORM = re.compile(r"(.?[<>=^])?[-+ ]?z?#?0?\d*[,_]?(\.\d+)?[a-zA-Z%]?")


@more("broken-prompt")
def braces_in_an_f_string(facts: Facts) -> Found:
    """f'Answer like {"name": "Ann"}: {text}'"""
    for module in facts.project.modules if facts.model_calls or facts.agents or facts.web_requests else ():
        for text in module.of(ast.JoinedStr):
            for part in text.values:
                if not isinstance(part, ast.FormattedValue) or not isinstance(part.value, ast.Constant):
                    continue
                form = part.format_spec
                if not isinstance(part.value.value, str) or not isinstance(form, ast.JoinedStr):
                    continue
                if _A_FORM.fullmatch("".join(const_str(p) or "0" for p in form.values)):
                    continue
                yield (
                    module, text, "The braces in this prompt confuse Python",
                    "In a text with an `f` in front, everything between `{` and `}` is code. The ones that belong to "
                    "your example aren't, so Python stops here with a ValueError.",
                    'Write the braces that should stay twice, like this: `{{"name": "Sam"}}`.',
                )
                break
