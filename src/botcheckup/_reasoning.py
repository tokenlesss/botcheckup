"""Checks for what OpenAI's reasoning models refuse. Most code in older tutorials runs into one of these."""

from __future__ import annotations

import ast

from ._changes import Changes, add_argument, drop_argument, rename_argument
from ._facts import Facts, const_str, dict_items, dotted, keyword, origin
from ._mixups import _is_the_real_package
from ._models import openai_refuses
from ._project import Module
from ._rules import Found, _guarded, _served_elsewhere, _the_model, more


@more("old-setting")
def openai_settings(facts: Facts) -> Found:
    for call, (module, api) in facts.model_calls.items():
        if api not in ("chat", "responses") or not _is_the_real_package(module, call, api) or _served_elsewhere(module):
            continue
        model = _the_model(module, call)
        if model is None or None in {k.arg for k in call.keywords} or _guarded(module, call):
            continue
        yield from _refused(module, call, api, model)
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "langchain_openai" in module.imports else []:
            model = _the_model(module, call) if origin(module, call.func) == "langchain_openai.ChatOpenAI" else None
            if model and model.startswith("gpt-6") and not _served_elsewhere(module):  # it handles the earlier ones
                yield from _sampling(module, call, "chat", model)


def _refused(module: Module, call: ast.Call, api: str, model: str) -> Found:
    limit, tools = keyword(call, "max_tokens"), keyword(call, "tools", "functions")
    if api == "chat" and limit is not None and openai_refuses(model, "max_tokens") and not _is_nothing(limit):
        yield (
            module, limit, f"`{model}` doesn't take `max_tokens`",
            "It refuses the request with a 400 error. The setting has another name for models that reason.",
            f"Write `max_completion_tokens={ast.unparse(limit)}`. It also counts what the model thinks, so give it "
            "room.",
            _more_room(module, call),
        )
    effort = _effort(call)
    if api == "chat" and tools is not None and openai_refuses(model, "tools") and not _is_nothing(tools) and (
        effort not in ("none", "unclear")
    ):
        always = openai_refuses(model, "no reasoning")
        yield (
            module, call, f"`{model}` doesn't take tools in Chat Completions" + ("" if always else " while it reasons"),
            "It refuses the request with a 400 error" + (
                ". For this model, OpenAI only offers tools in the newer Responses API." if always else
                ", because it reasons unless you say otherwise."
            ),
            "Use `client.responses.create(...)` for this model, or pick `gpt-6-luna` with `reasoning_effort=\"none\"`."
            if always else
            "Add `reasoning_effort=\"none\"` to this call. Or move to `client.responses.create(...)`, where it can do "
            "both.",
            () if always or _effort(call) else add_argument(module, call, 'reasoning_effort="none"'),
        )
    yield from _sampling(module, call, api, model)


def _more_room(module: Module, call: ast.Call) -> Changes:
    return tuple(
        c for k in call.keywords if k.arg == "max_tokens" for c in rename_argument(module, k, "max_completion_tokens")
    )


def _sampling(module: Module, call: ast.Call, api: str, model: str) -> Found:
    if not openai_refuses(model, "sampling") or _effort(call) in ("none", "unclear"):
        return
    for dial in call.keywords:
        if dial.arg in ("temperature", "top_p") and not _is_nothing(dial.value) and not (
            isinstance(dial.value, ast.Constant) and dial.value.value == 1
        ):
            off = 'reasoning={"effort": "none"}' if api == "responses" else 'reasoning_effort="none"'
            yield (
                module, dial, f"`{model}` doesn't take `{dial.arg}`" + (
                    "" if openai_refuses(model, "no reasoning") else " while it reasons"
                ),
                "It refuses the request with a 400 error.",
                f"Delete `{dial.arg}`. Say in the prompt how you want the answer instead." + (
                    "" if openai_refuses(model, "no reasoning") else f" Or turn reasoning off with `{off}`."
                ),
                drop_argument(module, call, dial),
            )
            return


def _effort(call: ast.Call) -> str | None:
    """How much the model is told to reason: None when nothing is said, "unclear" when it can't be read."""
    said = keyword(call, "reasoning_effort")
    if said is None and isinstance(settings := keyword(call, "reasoning"), ast.Dict):
        said = dict_items(settings).get("effort")
    elif said is None and settings is not None:
        return "unclear"
    if said is None:
        return "unclear" if keyword(call, "extra_body", "model_kwargs") is not None else None
    return const_str(said) or "unclear"


def _is_nothing(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None or dotted(node).split(".")[-1] in (
        "NOT_GIVEN", "not_given", "omit"
    )
