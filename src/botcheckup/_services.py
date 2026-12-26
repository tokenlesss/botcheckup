"""Checks for the place that answers: a model it doesn't have, a wrong address, and what Ollama does its own way."""

from __future__ import annotations

import ast
import re

from ._changes import swap
from ._facts import Facts, assigned, const_str, dotted, keyword, origin, walk_here
from ._project import Module
from ._rules import Found, _the_model, more, rule

_OPEN = r"llama|mistral|mixtral|qwen|deepseek|grok|gemma"
# The class that makes a client, whose models it reaches, and names that this place surely doesn't have
_PLACES = {
    "openai.OpenAI": "OpenAI", "openai.AsyncOpenAI": "OpenAI", "anthropic.Anthropic": "Anthropic",
    "anthropic.AsyncAnthropic": "Anthropic", "google.genai.Client": "Google", "groq.Groq": "Groq",
    "groq.AsyncGroq": "Groq", "ollama.Client": "Ollama", "ollama.AsyncClient": "Ollama",
}
_NOT_THERE = {
    "OpenAI": re.compile(rf"(claude|gemini|{_OPEN})[-\d.:]"),
    "Anthropic": re.compile(rf"(gpt|gemini|{_OPEN})[-\d.:]|o\d(-|$)"),
    "Google": re.compile(rf"(gpt|claude|{_OPEN.replace('|gemma', '')})[-\d.:]|o\d(-|$)"),
    "Groq": re.compile(r"(gpt-(?!oss)|claude-|gemini-|o\d(-|$))"),
    "Ollama": re.compile(r"(gpt-(?!oss)|claude-|o\d(-|$))[^:]*$"),
}
_LOCAL = re.compile(r"https?://[^/]+:11434")


def _maker(module: Module, call: ast.Call) -> ast.Call | None:
    """OpenAI(...) for client.responses.create(...), when it's in the same file and there's only one."""
    root: ast.AST = call.func
    while isinstance(root, ast.Attribute) and dotted(root) not in ("self.client", "self._client"):
        root = root.value
    if isinstance(root, ast.Call):
        return root
    name = dotted(root)
    if name.startswith("self."):
        values = [a.value for a in module.of(ast.Assign) if name in [dotted(t) for t in a.targets]]
    else:
        values = assigned(module.scope_of(call), name) or assigned(module.tree, name)
    return values[0] if len(values) == 1 and isinstance(values[0], ast.Call) else None


def _place(module: Module, call: ast.Call) -> str | None:
    """Who answers this call?"""
    if origin(module, call.func) in ("ollama.chat", "ollama.generate"):
        return "Ollama"
    made = _maker(module, call)
    if made is None or any(k.arg is None for k in made.keywords) or keyword(made, "http_client", "vertexai"):
        return None
    if keyword(made, "api_base", "url", "endpoint"):  # misspelled, and meant to be the address
        return None
    place = _PLACES.get(origin(module, made.func))
    address = keyword(made, "base_url", "http_options", "host")
    if address is not None and place != "Ollama":
        return "Ollama" if _LOCAL.match(const_str(address) or "") else None
    return place


@rule("other-model", "breaks", "The code asks an AI service for a model of another one.")
def other_model(facts: Facts) -> Found:
    texts = " ".join(n.value for m in facts.project.modules for n in m.of(ast.Constant) if isinstance(n.value, str))
    if "BASE_URL" in texts or "OLLAMA_HOST" in texts:
        return
    done = set()
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            if keyword(call, "model") is None or not (place := _place(module, call)):
                continue
            model = _the_model(module, call)
            if not model or not _NOT_THERE[place].match(model) or (module, model) in done:
                continue
            done.add((module, model))
            if place == "Ollama":
                why = "Ollama runs open models on your own computer, and this one isn't among them."
                fix = "Use the name of a model that `ollama list` shows."
            elif place == "Groq":
                why = "Groq runs open models, and this one isn't among them."
                fix = "Pick one from https://console.groq.com/docs/models."
            else:
                why = f"This client only talks to {place}, and that has its own models."
                here = {"OpenAI": "gpt-6-luna", "Anthropic": "claude-sonnet-5-6"}.get(place, "gemini-3.6-flash")
                fix = f"Pick one of theirs, such as `{here}`, or {_client_for(model)}."
            yield (
                module, keyword(call, "model") or call, f"{place} doesn't have `{model}`",
                f"{why} The call stops with an error that says the model isn't found.", fix,
            )


def _client_for(model: str) -> str:
    if model.startswith("claude"):
        return "use `anthropic.Anthropic()` with `client.messages.create(...)` for Claude"
    if model.startswith("gemini"):
        return "use `genai.Client()` with `client.models.generate_content(...)` for Gemini"
    if re.match(r"gpt|o\d", model):
        return "use `openai.OpenAI()` with `client.responses.create(...)` for this one"
    return "give the client the `base_url` of a service that has this one"


@more("wrong-argument")
def address_of_ollama(facts: Facts) -> Found:
    """OpenAI(base_url="http://localhost:11434")"""
    texts = " ".join(n.value for m in facts.project.modules for n in m.of(ast.Constant) if isinstance(n.value, str))
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            if origin(module, call.func) not in ("openai.OpenAI", "openai.AsyncOpenAI"):
                continue
            address = const_str(keyword(call, "base_url")) or ""
            if not _LOCAL.match(address) or any(k.arg is None for k in call.keywords):
                continue
            if re.fullmatch(r"https?://[^/]+/?", address):
                yield (
                    module, call, "The address of Ollama lacks `/v1`",
                    "Ollama answers the `openai` package at an address that ends in `/v1`. Without it, every call "
                    "stops with \"404 page not found\".",
                    f"Write `base_url=\"{address.rstrip('/')}/v1\"`.",
                    tuple(c for k in call.keywords if k.arg == "base_url"
                          for c in swap(module, k.value, f'"{address.rstrip("/")}/v1"')),
                )
            elif not keyword(call, "api_key") and "OPENAI_API_KEY" not in texts and "dotenv" not in module.imports:
                yield (
                    module, call, "This client still wants a key",
                    "Ollama doesn't need one, but the `openai` package stops with an error when it can't find any.",
                    "Add `api_key=\"ollama\"`. Any word will do.",
                )


@more("wrong-reply")
def chat_or_generate(facts: Facts) -> Found:
    """ollama.generate(...)["message"] and ollama.chat(...)["response"]"""
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "ollama" in module.imports else ():
            way = dotted(call.func).split(".")[-1]
            if way not in ("chat", "generate") or keyword(call, "stream") or _place(module, call) != "Ollama":
                continue
            wrong, right = ("response", "message.content") if way == "chat" else ("message", "response")
            for use in _uses(module, call):
                name = use.attr if isinstance(use, ast.Attribute) else const_str(use.slice)
                if name == wrong:
                    yield (
                        module, use, f"The answer of `ollama.{way}` isn't in `{wrong}`",
                        "`ollama.chat` puts it in `message`, and `ollama.generate` in `response`. This line stops with "
                        "an error.", f"Write `{dotted(use.value).replace('.()', '') or 'reply'}.{right}`.",
                    )
                    break


def _uses(module: Module, call: ast.expr) -> list[ast.Attribute | ast.Subscript]:
    """What the code takes from a reply: reply.message and reply["message"]."""
    parent = module.parents.get(call)
    if isinstance(parent, (ast.Attribute, ast.Subscript)):
        return [parent]
    if not isinstance(parent, ast.Assign) or not isinstance(parent.targets[0], ast.Name):
        return []
    scope, name = module.scope_of(call), parent.targets[0].id
    if len(assigned(scope, name)) != 1:
        return []
    return [n for n in walk_here(scope) if isinstance(n, (ast.Attribute, ast.Subscript)) and dotted(n.value) == name]


# ---------------------------------------------------------------- a long text

_READS = re.compile(r"(^|\.)(read|read_text|extract_text|get_text|getvalue|load_data|page_content|to_string)$")


@rule("long-text", "breaks", "A long text doesn't fit in what Ollama reads at once.")
def long_text(facts: Facts) -> Found:
    words = [n for m in facts.project.modules for n in m.of(ast.Constant) if isinstance(n.value, str)]
    if any("num_ctx" in str(n.value) or "OLLAMA_CONTEXT_LENGTH" in str(n.value) for n in words):
        return
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            way = dotted(call.func).split(".")[-1]
            if way not in ("chat", "generate", "create") or _place(module, call) != "Ollama":
                continue
            sent = keyword(call, "messages", "prompt", "input")
            if any(k.arg in (None, "options") for k in call.keywords) or sent is None or not _long(module, sent):
                continue
            fix = "Add `options={\"num_ctx\": 16384}`, or more for a longer text. That takes more memory."
            if way == "create":
                fix = "Start Ollama with more room: `OLLAMA_CONTEXT_LENGTH=16384 ollama serve`. That takes more memory."
            yield (
                module, call, "Ollama may not read all of this text",
                "Without a setting, most computers get 4,096 tokens: about 3,000 words, for the question and the "
                "answer together. With a longer text the call is refused, and older versions leave out a part without "
                "telling you.", fix,
            )
            break


def _long(module: Module, node: ast.AST, depth: int = 4) -> bool:
    """Is the text of a whole file in here?"""
    for item in ast.walk(node):
        if isinstance(item, ast.Subscript) and isinstance(item.slice, ast.Slice):
            return False  # text[:4000]
    for item in ast.walk(node):
        if isinstance(item, ast.Call) and not item.args and _READS.search(dotted(item.func) or ast.unparse(item.func)):
            return True
        if isinstance(item, ast.Name) and depth and isinstance(item.ctx, ast.Load):
            scope = module.scope_of(item)
            values = assigned(scope, item.id) or assigned(module.tree, item.id)
            if len(values) == 1 and _long(module, values[0], depth - 1):
                return True
    return False


_NOT_OPENAI = re.compile(rf"(claude|gemini|{_OPEN})[-\d.:]")


@more("other-model")
def counts_for_another(facts: Facts) -> Found:
    """tiktoken.encoding_for_model("claude-opus-5-6")"""
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "tiktoken" in module.imports else ():
            named = call.args[0] if call.args else keyword(call, "model_name")
            if dotted(call.func).split(".")[-1] != "encoding_for_model" or named is None:
                continue
            if any(isinstance(parent, ast.Try) for parent in module.ancestors(call)):
                continue
            values = [named]
            if isinstance(named, ast.Name):
                values = assigned(module.scope_of(call), named.id) or assigned(module.tree, named.id)
            model = const_str(values[0]) if len(values) == 1 else None
            if model and _NOT_OPENAI.match(model):
                yield (
                    module, call, f"`tiktoken` can't count for `{model}`",
                    "It only knows OpenAI's models. Python stops here with a KeyError.",
                    "Ask Claude's own counter: `client.messages.count_tokens(model=..., messages=...).input_tokens`."
                    if model.startswith("claude") else
                    "Ask Gemini's own counter: `client.models.count_tokens(model=..., contents=text).total_tokens`."
                    if model.startswith("gemini") else
                    "Read the numbers that come with each reply. For a rough guess before that, count one token for "
                    "every four letters.",
                )
            elif model and model.startswith("gpt-6"):
                yield (
                    module, call, f"`tiktoken` doesn't know `{model}` yet",
                    "Its version 0.14 stops here with a KeyError.",
                    'Use `tiktoken.get_encoding("o200k_base")` for a good guess. The exact number is in `reply.usage`.',
                )
