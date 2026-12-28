"""Checks for how the client of an AI package is set up, where the newest package no longer takes the old way."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from ._changes import Changes, move_up
from ._facts import FUNCTIONS, Facts, const_str, dotted, keyword, origin
from ._kits import _has_a_plan_b
from ._project import Module
from ._rules import Found, more, rule

_MAKERS = {"Anthropic": "anthropic", "AsyncAnthropic": "anthropic", "OpenAI": "openai", "AsyncOpenAI": "openai"}


@more("old-code")
def httpx_settings(facts: Facts) -> Found:
    """Anthropic(timeout=httpx.Timeout(60)): these packages use httpx2 now, and refuse what comes from httpx."""
    old = {"anthropic": facts.project.pins_old("anthropic"), "openai": facts.project.pins_old("openai", before=3)}
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "httpx" in module.imports else ():
            package = _MAKERS.get(dotted(call.func).split(".")[-1], "")
            if call in facts.model_calls and facts.model_calls[call][1] == "anthropic":
                package = "anthropic"
            if package not in module.imports or old[package]:
                continue
            for setting in call.keywords:
                value = setting.value
                # OpenAI's package still takes an httpx client, and a timeout for one request
                if setting.arg != "timeout" and (setting.arg != "http_client" or package == "openai"):
                    continue
                if not isinstance(value, ast.Call) or not origin(module, value.func).startswith("httpx."):
                    continue
                name = origin(module, value.func)
                stops = "The newest `httpx2`" if package == "openai" else "Python"
                fix = f"`import httpx2` and `{name.replace('httpx', 'httpx2')}(...)`."
                yield (
                    module, setting, f"The `{package}` package doesn't take `{name}` any more",
                    f"It uses `httpx2` now, a newer copy of `httpx`. {stops} stops with a TypeError.",
                    f"Write {fix}" if setting.arg == "http_client"
                    else f"Give the seconds as a number, such as `timeout=60`, or write {fix}",
                )


@more("old-code")
def gone_names(facts: Facts) -> Found:
    """from anthropic import HUMAN_PROMPT, and client.beta.vector_stores."""
    old_claude = facts.project.pins_old("anthropic")
    old_openai = facts.project.pins_old("openai", before=2)
    for module in facts.project.modules:
        for node in module.of(ast.ImportFrom) if not old_claude else ():
            gone = {alias.name for alias in node.names} & {"HUMAN_PROMPT", "AI_PROMPT"}
            if node.module == "anthropic" and gone and not _has_a_plan_b(module, node):
                yield (
                    module, node, f"`{max(gone)}` is no longer in the Anthropic package",
                    "It belongs to the first way to call Claude. With the current package, this import stops with "
                    "an error.",
                    'Give the text as a message: `messages=[{"role": "user", "content": question}]`.',
                )
        for call in module.of(ast.Call) if "openai" in module.imports and not old_openai else ():
            name = dotted(call.func)
            if ".beta.vector_stores." in name and not _has_a_plan_b(module, call):
                yield (
                    module, call, "`vector_stores` is no longer in `beta`",
                    "With the current OpenAI package, Python stops here with an AttributeError.",
                    f"Write `{name.replace('.beta.', '.')}(...)`.",
                )
                break


@more("old-code")
def mistral_moved(facts: Facts) -> Found:
    """from mistralai import Mistral, which every example from before 2026 has"""
    for module in facts.project.modules if not facts.project.pins_old("mistralai", before=2) else ():
        for node in module.of(ast.ImportFrom):
            taken = {alias.name for alias in node.names}
            if node.level or node.module is None or _has_a_plan_b(module, node):
                continue
            if node.module == "mistralai" and taken <= {"Mistral", "models", "UserMessage", "SystemMessage"}:
                yield (
                    module, node, f"`{min(taken)}` has moved in the Mistral package",
                    "It moved in version 2, so older examples have it in the old place. With the current package, this "
                    "import stops with an ImportError.",
                    f"Write `from mistralai.client import {', '.join(sorted(taken))}`. With a version below 2, it's "
                    "right as it is."
                    if taken <= {"Mistral", "models"} else
                    "Write `from mistralai.client import Mistral`, and give each message as a dict: "
                    '`{"role": "user", "content": question}`.',
                )
            elif node.module.startswith("mistralai.") and taken & {"MistralClient", "ChatMessage"} or (
                node.module.startswith("mistralai.models.")
            ):
                if facts.project.pins_old("mistralai"):
                    continue
                yield (
                    module, node, f"`{max(taken)}` is no longer in the Mistral package",
                    "It belongs to the first way to call Mistral. With the current package, this import stops with an "
                    "error.",
                    "Write `from mistralai.client import Mistral`, `client = Mistral(api_key=...)`, and "
                    '`client.chat.complete(model=..., messages=[{"role": "user", "content": question}])`.',
                )
                break


# These look for the key as soon as they're made.
_WANTS_A_KEY = re.compile(
    r"^(openai\.(Async)?OpenAI|anthropic\.(Async)?Anthropic|google\.genai\.Client|langchain_openai\.ChatOpenAI"
    r"|langchain_anthropic\.ChatAnthropic|langchain_google_genai\.ChatGoogleGenerativeAI"
    r"|langchain\.chat_models\.init_chat_model|pydantic_ai\.Agent|smolagents\.OpenAI(Server)?Model)$"
)
_A_SECRET = re.compile(r"KEY|TOKEN|SECRET")


@rule("late-key", "breaks", "The key is loaded after the code that needs it, or it has another name.")
def late_key(facts: Facts) -> Found:
    """client = OpenAI(), and then load_dotenv()."""
    files = {module.name.replace("\\", "/").removesuffix(".py"): module for module in facts.project.modules}
    for module in facts.project.modules:
        loads = _loads_keys(module)
        if not loads:
            continue
        needs = min(_needs_keys(module), key=lambda call: call.lineno, default=None)
        if needs and needs.lineno < loads and not _loaded_by_import(files, module, needs.lineno):
            where = "in a later cell" if module.cells else f"on line {loads}"
            yield (
                module, needs, "The key isn't loaded yet here",
                f"`load_dotenv()` gets it from your `.env` file, and that only happens {where}. If the key is nowhere "
                "else, this line doesn't find it.",
                "Move `load_dotenv()` up, to right below the imports.", _load_it_first(module, needs, loads),
            )
        for line, other in _imports(files, module):
            if line >= loads or _loads_keys(other) is not None or _loaded_by_import(files, module, line):
                continue
            asked = [call for call in _needs_keys(other) if not _only_when_started(other, call)]
            needed = min(asked, key=lambda call: call.lineno, default=None)
            if needed and not _loaded_by_import(files, other, needed.lineno):
                yield (
                    other, needed, "The key isn't loaded yet here",
                    f"`{Path(module.name).name}` imports this file before it calls `load_dotenv()`, so this line runs "
                    "first. If the key is only in your `.env` file, it doesn't find it.",
                    "Put `from dotenv import load_dotenv` and `load_dotenv()` at the top of this file.",
                )


def _load_it_first(module: Module, needs: ast.Call, line: int) -> Changes:
    """Move `load_dotenv()` above the step that needs the key."""
    steps = [n for n in module.tree.body if n.lineno == line and isinstance(n, ast.Expr)]
    above = [n for n in module.tree.body if needs in ast.walk(n)]
    known = [n.lineno for n in module.tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) and any(
        "dotenv" in a.name for a in n.names)]
    if not steps or not above or not known or min(known) > above[0].lineno:
        return ()
    return move_up(module, steps[0], above[0])


def _loads_keys(module: Module) -> int | None:
    """The line where the file first loads its keys. 0 when that depends, and None when it never does."""
    if "dotenv" not in module.imports:
        return None
    lines = []
    for call in module.of(ast.Call):
        if dotted(call.func).split(".")[-1] not in ("load_dotenv", "dotenv_values"):
            continue
        scope = module.scope_of(call)
        if isinstance(scope, FUNCTIONS):  # it counts from where that function is called
            lines += [
                c.lineno for c in module.of(ast.Call)
                if dotted(c.func) == scope.name and not isinstance(module.scope_of(c), FUNCTIONS)
            ] or [0]
        else:
            lines.append(call.lineno)
    return min(lines) if lines else None


def _only_when_started(module: Module, node: ast.AST) -> bool:
    """Is this under if __name__ == "__main__", which an import doesn't run?"""
    return any(isinstance(a, ast.If) and "__name__" in ast.unparse(a.test) for a in module.ancestors(node))


def _needs_keys(module: Module) -> list[ast.Call]:
    """What looks for a key when the file starts."""
    found = []
    for call in module.of(ast.Call) if not module.imports & {"litellm", "crewai"} else ():  # these load it themselves
        if isinstance(module.scope_of(call), FUNCTIONS) or keyword(call, "base_url", "vertexai", "provider"):
            continue
        if any(isinstance(a, (ast.Lambda, ast.Try)) for a in module.ancestors(call)):
            continue
        name, first = origin(module, call.func), (const_str(call.args[0]) if call.args else None) or ""
        if name in ("os.getenv", "os.environ.get"):
            if len(call.args) == 1 and _A_SECRET.search(first):
                found.append(call)
        elif _WANTS_A_KEY.match(name) and keyword(call, "api_key", "google_api_key") is None:
            if None not in {k.arg for k in call.keywords} and (name != "pydantic_ai.Agent" or ":" in first):
                found.append(call)
    return found


def _imports(files: dict[str, Module], module: Module) -> list[tuple[int, Module]]:
    """The project's own files that this one imports when it starts."""
    folder = module.name.replace("\\", "/").rpartition("/")[0]
    named = []
    for node in module.of(ast.Import, ast.ImportFrom):
        if isinstance(module.scope_of(node), FUNCTIONS):
            continue
        if isinstance(node, ast.Import):
            named += [(node.lineno, alias.name) for alias in node.names]
        elif node.level <= 1 and node.module:
            named.append((node.lineno, node.module))
    start = f"{folder}/" if folder else ""
    found = [(line, files.get(start + name.replace(".", "/"))) for line, name in named]
    return [(line, other) for line, other in found if other is not None and other is not module]


def _loaded_by_import(files: dict[str, Module], module: Module, before: int, depth: int = 3) -> bool:
    """Did another file of the project load the keys by then?"""
    return any(
        line < before and (
            _loads_keys(other) is not None or depth > 0 and _loaded_by_import(files, other, 10**9, depth - 1)
        )
        for line, other in _imports(files, module)
    )
