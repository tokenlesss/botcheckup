"""Checks for code that calls OpenAI or Claude with a plain web request, and not with their package."""

from __future__ import annotations

import ast
import re

from ._changes import rename_argument
from ._facts import Facts, assigned, const_str, dict_items, dotted, has_spread, keyword, names_in
from ._project import Module
from ._rules import Found, rule


@rule("bare-request", "breaks", "A web request to an AI service lacks something the service needs.")
def bare_request(facts: Facts) -> Found:
    for call, (module, service) in facts.web_requests.items():
        yield from _what_is_sent(module, call, service)
        if keyword(call, "auth") is None and dotted(call.func).split(".")[0] in ("requests", "httpx"):
            yield from _headers(module, call, service)


def _what_is_sent(module: Module, call: ast.Call, service: str) -> Found:
    form, body = keyword(call, "data"), _the_dict(module, call, "json", "data")
    if form is not None and body is not None and keyword(call, "json") is None:
        yield (
            module, call, "This request isn't sent as JSON",
            "`data=` sends a dict the way a form on a web page does. The service can't read that, and refuses the "
            "request.",
            "Write `json=` in place of `data=`.",
            tuple(c for k in call.keywords if k.arg == "data" for c in rename_argument(module, k, "json")),
        )
    if body is not None and service == "Claude" and "messages" in body and "max_tokens" not in body:
        yield (
            module, keyword(call, "json", "data") or call, "Claude needs `max_tokens`",
            "It wants to know how long the answer may get. Without it, the request is refused with a 400 error.",
            'Add `"max_tokens": 4000` next to `"model"`.',
        )


def _headers(module: Module, call: ast.Call, service: str) -> Found:
    if keyword(call, "headers") is None:
        if len(call.args) < 3 and not any(k.arg is None for k in call.keywords):
            yield (
                module, call, "This request has no key",
                f"{'OpenAI' if service == 'OpenAI' else 'Claude'} doesn't know who's asking, and refuses it with a 401 "
                "error.",
                "Add " + _RIGHT_HEADERS[service] + ".",
            )
        return
    headers = _the_dict(module, call, "headers")
    if headers is None:
        return
    given = {name.lower(): value for name, value in headers.items()}
    if service == "Claude" and "anthropic-version" not in given:
        yield (
            module, keyword(call, "headers") or call, "Claude needs to know which version of its API you mean",
            "Without the header `anthropic-version`, the request is refused with a 400 error.",
            'Add `"anthropic-version": "2026-10-21"` to the headers.',
        )
    elif not {"authorization", "x-api-key"} & set(given) or service == "OpenAI" and "authorization" not in given:
        yield (
            module, call, "This request has no key",
            f"{service} doesn't know who's asking, and refuses it with a 401 error.",
            "Use " + _RIGHT_HEADERS[service] + ".",
        )
    elif "authorization" in given and _is_only_a_key(module, call, given["authorization"]):
        key = ast.unparse(given["authorization"]).replace('"', "'")
        yield (
            module, given["authorization"], "The word `Bearer` is missing in front of the key",
            f"{service} doesn't see a key without it, and refuses the request with a 401 error.",
            f'Write `"Authorization": f"Bearer {{{key}}}"`.' if "'sk-" not in key else
            'Write `"Authorization": f"Bearer {key}"`, and read the key from your `.env` file.',
        )


_RIGHT_HEADERS = {
    "OpenAI": '`headers={"Authorization": f"Bearer {key}"}`',
    "Claude": '`headers={"x-api-key": key, "anthropic-version": "2026-10-21"}`',
}


def _the_dict(module: Module, call: ast.Call, *names: str) -> dict[str, ast.expr] | None:
    """What a setting holds, when all of it is written in one dict that nothing changes later."""
    value = keyword(call, *names)
    if isinstance(value, ast.Name):
        scope = module.scope_of(call)
        place = scope if assigned(scope, value.id) else module.tree
        found, name = assigned(place, value.id), value.id
        if len(found) != 1 or name in {dotted(n.value) for n in module.of(ast.Subscript, ast.Attribute)}:
            return None
        value = found[0]
    if not isinstance(value, ast.Dict) or has_spread(value) or any(const_str(k) is None for k in value.keys):
        return None
    return dict_items(value)


def _is_only_a_key(module: Module, call: ast.Call, value: ast.expr) -> bool:
    """os.environ["OPENAI_API_KEY"], or a name that is set to it."""
    if isinstance(value, ast.Name):
        found = assigned(module.scope_of(call), value.id) or assigned(module.tree, value.id)
        return len(found) == 1 and not isinstance(found[0], ast.Name) and _is_only_a_key(module, call, found[0])
    if text := const_str(value):
        return bool(re.match(r"sk-|your|<", text, re.I))
    return bool({"environ", "getenv"} & names_in(value)) and isinstance(value, (ast.Subscript, ast.Call)) and (
        "Bearer" not in ast.unparse(value)
    )
