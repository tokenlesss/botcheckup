"""Checks for small slips of the keyboard: a command, a setting, a class or a model with one letter too few."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from difflib import get_close_matches

from ._changes import Changes, rename_argument, rename_attribute, swap, words, wrap
from ._facts import Facts, _is_parameter, assigned, dotted, keyword, origin
from ._kits import _has_a_plan_b
from ._mixups import _LACKS, _REFUSED, _asks_what_it_is, _is_the_real_package, _kind, _reads
from ._models import ENDINGS
from ._project import Module
from ._rules import Found, _the_model, more, rule
from ._services import _PLACES, _place

_Names = dict[str, str]


# ---------------------------------------------------------------- the commands and settings that are there

_OPENAI = {
    "": "admin audio batches beta chat close completions containers content_provenance_checks conversations copy "
        "custom_auth decisions embeddings evals files fine_tuning images is_closed live models moderations realtime "
        "responses safety skills uploads vector_stores videos webhooks with_options api_key admin_api_key "
        "organization project base_url timeout max_retries default_headers default_query auth_headers user_agent "
        "platform_headers websocket_base_url webhook_secret workload_identity get post put patch delete request "
        "get_api_list qs",
    "chat": "completions",
    "chat.completions": "create delete list messages parse retrieve stream update",
    "responses": "cancel compact connect create delete input_items input_tokens parse retrieve stream",
    "images": "create_variation edit generate",
    "audio": "speech transcriptions translations voice_consents voices",
    "audio.speech": "create",
    "audio.transcriptions": "create",
    "audio.translations": "create",
    "embeddings": "create",
    "moderations": "create",
    "models": "delete list retrieve",
    "files": "content create delete list retrieve retrieve_content wait_for_processing",
    "vector_stores": "create delete file_batches files list retrieve search update",
}
_CLAUDE = {
    "": "agents beta close copy count_tokens credentials custom_auth files is_closed messages middleware models "
        "open_telemetry organization skills user_profiles with_middleware with_options api_key auth_token base_url "
        "timeout max_retries default_headers default_query auth_headers user_agent platform_headers webhook_key get "
        "post put patch delete request get_api_list qs",
    "messages": "batches count_tokens create parse stream",
    "beta.messages": "batches count_tokens create parse stream thread tool_runner",
    "models": "list retrieve",
}
_GEMINI = {
    "": "aclose agents aio auth_tokens batches caches chats close credentials decisions environments "
        "file_search_stores files interactions is_default_api_version live models operations triggers tunings "
        "vertexai voices webhooks",
    "models": "compute_tokens count_tokens delete edit_image embed_content generate_content generate_content_stream "
              "generate_images generate_videos get list recontext_image segment_image update upscale_image vertexai",
    "chats": "create",
    "files": "delete download get list register_files upload vertexai",
}
_GROQ = {
    "": "audio batches chat close copy embeddings files is_closed models with_options api_key base_url timeout "
        "max_retries default_headers default_query auth_headers user_agent platform_headers get post put patch delete "
        "request get_api_list qs",
    "chat": "completions",
    "chat.completions": "create",
    "audio": "speech transcriptions translations",
    "models": "delete list retrieve",
}
_COMMANDS = {"OpenAI": _OPENAI, "Anthropic": _CLAUDE, "Google": _GEMINI, "Groq": _GROQ}
_ALWAYS = "with_raw_response with_streaming_response"
_PACKAGE = {"OpenAI": "openai", "Anthropic": "anthropic", "Google": "google-genai", "Groq": "groq"}

# What people write for another command, or for a command of another service
_INSTEAD: dict[tuple[str, str], _Names] = {
    ("OpenAI", ""): {
        "completion": "chat.completions", "ChatCompletion": "chat.completions", "Completion": "chat.completions",
        "messages": "chat.completions", "message": "chat.completions", "embedding": "embeddings",
        "image": "images", "generate_content": "responses.create",
    },
    ("OpenAI", "chat"): {"create": "completions.create", "completion": "completions"},
    ("Groq", ""): {"completion": "chat.completions", "completions": "chat.completions", "messages": "chat.completions",
                   "responses": "chat.completions"},
    ("Groq", "chat"): {"create": "completions.create", "completion": "completions"},
    ("Anthropic", ""): {"chat": "messages", "completions": "messages", "completion": "messages",
                        "responses": "messages", "message": "messages", "create": "messages.create"},
    ("Google", ""): {"chat": "chats", "generate_content": "models.generate_content", "messages": "models",
                     "responses": "models", "completions": "models", "GenerativeModel": "models"},
}
_ONE_CALL = {
    "OpenAI": "client.chat.completions.create(model=..., messages=...)",
    "Groq": "client.chat.completions.create(model=..., messages=...)",
    "Anthropic": "client.messages.create(model=..., max_tokens=..., messages=...)",
    "Google": "client.models.generate_content(model=..., contents=...)",
}

_ANY_CALL = "extra_headers extra_query extra_body timeout"
_SETTINGS = {
    "chat": "messages model audio frequency_penalty function_call functions logit_bias logprobs max_completion_tokens "
            "max_tokens metadata modalities moderation n parallel_tool_calls prediction presence_penalty "
            "prompt_cache_key prompt_cache_options prompt_cache_retention reasoning_effort response_format "
            "safety_identifier seed service_tier stop store stream stream_options temperature tool_choice tools "
            "top_logprobs top_p user verbosity web_search_options "
            # Groq's own
            "citation_options compound_custom disable_tool_validation documents exclude_domains include_domains "
            f"include_reasoning reasoning_format search_settings {_ANY_CALL}",
    "responses": "access_programs background background_options context_management conversation image include input "
                 "instructions max_output_tokens max_tool_calls metadata model moderation parallel_tool_calls "
                 "previous_response_id prompt prompt_cache_key prompt_cache_options prompt_cache_retention reasoning "
                 "safety_identifier service_tier storage_routing store stream stream_options temperature text "
                 "tool_choice tools top_logprobs top_p truncation user parse_as response_id starting_after "
                 f"text_format verbosity {_ANY_CALL}",
    "anthropic": "max_tokens messages model cache_control container diagnostics inference_geo metadata output_config "
                 "service_tier speed stop_sequences stream system thinking tool_choice tools user_profile_id "
                 "workspace_id temperature top_p top_k betas billing_policy compaction context_management "
                 "fallback_credit_token fallbacks max_iterations mcp_servers output_format resumption "
                 f"run_tools_eagerly server_timeout_minutes thread {_ANY_CALL}",
    "gemini": "model contents config message",
    "ollama": "model messages tools stream think logprobs top_logprobs format options keep_alive prompt suffix system "
              "template context raw images width height steps",
}
_FOR_THE_CLIENT = "api_key base_url timeout max_retries default_headers default_query http_client " \
                  "_strict_response_validation"
_CLIENTS = {
    "OpenAI": f"{_FOR_THE_CLIENT} admin_api_key workload_identity organization project webhook_secret provider "
              "data_residency websocket_base_url on_retry on_call_finished _enforce_credentials",
    "Anthropic": f"{_FOR_THE_CLIENT} auth_token credentials config profile webhook_key open_telemetry middleware "
                 "_token_cache",
    "Google": "enterprise vertexai api_key credentials project location debug_config http_options",
    "Groq": _FOR_THE_CLIENT,
}
_FOR_THE_CLIENT_TOO = {
    "key": "api_key", "token": "api_key", "secret_key": "api_key", "openai_api_key": "api_key",
    "anthropic_api_key": "api_key", "groq_api_key": "api_key", "google_api_key": "api_key", "gemini_api_key": "api_key",
    "api_base": "base_url", "url": "base_url", "endpoint": "base_url", "host": "base_url",
}
_IN_THE_CALL = {"model", "temperature", "max_tokens", "messages", "system", "tools", "stream", "top_p"}

# The parts of a reply
_IN_A_REPLY = {
    "chat reply": "choices created id metadata model moderation object service_tier system_fingerprint usage",
    "chat choice": "finish_reason index logprobs message",
    "chat message": "annotations audio content function_call refusal role tool_calls parsed reasoning "
                    "reasoning_content reasoning_details images",
    "chat call": "function id type custom index",
    "chat function": "arguments name parsed_arguments",
    "chat usage": "completion_tokens completion_tokens_details prompt_tokens prompt_tokens_details total_tokens cost",
    "chat chunk": "choices created id model moderation obfuscation object service_tier system_fingerprint usage",
    "chat piece": "delta finish_reason index logprobs",
    "chat delta": "audio content function_call refusal role tool_calls reasoning reasoning_content",
    "responses reply": "background completed_at conversation created_at error id image incomplete_details instructions "
                       "max_output_tokens max_tool_calls metadata model moderation object output output_text "
                       "output_parsed parallel_tool_calls previous_response_id prompt reasoning safety_identifier "
                       "service_tier status temperature text tool_choice tool_usage tools top_logprobs top_p "
                       "truncation usage user",
    "responses usage": "input_tokens input_tokens_details output_tokens output_tokens_details total_tokens",
    "anthropic reply": "container content context_management diagnostics id model role stop_details stop_reason "
                       "stop_sequence type usage parsed_output",
    "anthropic usage": "cache_creation cache_creation_input_tokens cache_read_input_tokens inference_geo input_tokens "
                       "iterations output_tokens output_tokens_details server_tool_use service_tier speed",
    "gemini reply": "automatic_function_calling_history candidates code_execution_result create_time executable_code "
                    "function_calls initial_prompt_token_count model_status model_version parsed parts "
                    "prompt_feedback response_id sdk_http_response text usage_metadata",
    "gemini usage": "cache_tokens_details cached_content_token_count candidates_token_count candidates_tokens_details "
                    "initial_prompt_token_count prompt_token_count prompt_tokens_details service_tier "
                    "thoughts_token_count tool_use_prompt_token_count tool_use_prompt_tokens_details "
                    "total_token_count traffic_type",
    "ollama reply": "created_at done done_reason eval_count eval_duration load_duration logprobs message model "
                    "prompt_eval_count prompt_eval_duration total_duration",
    "ollama message": "content images role thinking tool_calls tool_name",
}
_EVERY_REPLY = "to_dict to_json to_json_dict to_param dict json copy get get_final_message model_dump " \
               "model_dump_json model_copy model_extra model_fields model_fields_set model_validate _request_id"


def _meant(word: str, known: str, others: _Names | None = None) -> str | None:
    """The name that this one was surely meant to be. None when it's a right name, or nothing like one."""
    names = known.split()
    if word in names or word.startswith("_"):
        return None
    if others and word in others:
        return others[word]
    plain = {name.replace("_", ""): name for name in names}
    if (same := plain.get(word.lower().replace("_", ""))) is not None:
        return same
    close = get_close_matches(word, names, 1, 0.84) if len(word) > 3 else []
    return close[0] if close else None


# ---------------------------------------------------------------- commands

@rule("typo", "breaks", "A command, a setting, a class or a model is misspelled.")
def misspelled_command(facts: Facts) -> Found:
    """client.chat.completion.create(...), and client.messages.create(...) with OpenAI's client"""
    for module in facts.project.modules:
        own = {n.attr for n in module.of(ast.Attribute) if isinstance(n.ctx, ast.Store)}
        told: set[str] = set()
        for call in module.of(ast.Call):
            place, steps = _steps(module, call)
            if not place or _has_a_plan_b(module, call):
                continue
            wrong = _first_wrong(place, steps)
            if wrong is None or wrong[0].attr in own or dotted(wrong[0]) in told:
                continue
            node, path, right = wrong
            old = place == "Anthropic" and node.attr == "completions"
            if old and facts.project.pins_old("anthropic"):
                continue
            told.add(dotted(node))
            asked, better = dotted(call.func), ".".join(filter(None, [dotted(node.value), right]))
            whole = better + asked[len(dotted(node)):]
            certain = _right(place, [*filter(None, path.split(".")), *whole[len(dotted(node.value)) + 1:].split(".")]
                             if path else whole[len(dotted(node.value)) + 1:].split("."))
            foreign = node.attr in ("chat", "responses", "completions", "messages") and (
                place == "Anthropic" or place == "Google" and not certain
            ) or place in ("OpenAI", "Groq") and node.attr == "messages"
            yield (
                module, node,
                f"{_WHOSE[place]} client has no `{node.attr}`" if foreign or "." in right else
                f"`{node.attr}` should be `{right}`",
                f"The `{_PACKAGE[place]}` package has no `{dotted(node)}`"
                + (" any more, only in its old versions" if old else ". Another AI service has it" if foreign else "")
                + ". Python stops here with an AttributeError.",
                f"Write `{whole}(...)`." if certain and not foreign else
                f"Write `{_ONE_CALL[place].replace('client', dotted(node.value) or 'client', 1)}`."
                if not path else f"Look at the commands of `{dotted(node.value)}` in the package's guide.",
                rename_attribute(module, node, right) if certain and not foreign else (),
            )


_WHOSE = {"OpenAI": "OpenAI's", "Anthropic": "Claude's", "Google": "Gemini's", "Groq": "Groq's"}


def _steps(module: Module, call: ast.Call) -> tuple[str, list[ast.Attribute]]:
    """Whose client this call goes to, and the steps of client.chat.completions.create behind it."""
    steps: list[ast.Attribute] = []
    node: ast.AST = call.func
    while isinstance(node, ast.Attribute):
        steps.insert(0, node)
        node = node.value
        if place := _client(module, node):
            return place, steps
    return "", []


def _client(module: Module, node: ast.AST) -> str:
    """Whose client is this? "" when that isn't sure."""
    if isinstance(node, ast.Name) and _is_parameter(module, node):
        return ""
    name = dotted(node)
    if isinstance(node, ast.Call):
        values: list[ast.expr] = [node]
    elif name.startswith("self."):
        values = [a.value for a in module.of(ast.Assign) if name in [dotted(t) for t in a.targets]]
    elif isinstance(node, ast.Name):
        values = assigned(module.scope_of(node), name) or assigned(module.tree, name)
        if len(values) != len([n for n in module.of(ast.Name) if n.id == name and isinstance(n.ctx, ast.Store)]):
            return ""
    else:
        return ""
    places = {_PLACES.get(origin(module, v.func), "") if isinstance(v, ast.Call) else "" for v in values}
    place = places.pop() if len(places) == 1 else ""
    return place if place in _COMMANDS else ""


def _first_wrong(place: str, steps: list[ast.Attribute]) -> tuple[ast.Attribute, str, str] | None:
    """The first step that the client doesn't have, the path up to there, and what it should be."""
    path = ""
    for step in steps:
        if step.attr == "aio" and not path:
            continue
        known = _COMMANDS[place].get(path)
        if known is None:
            return None
        if step.attr not in known.split():
            right = _meant(step.attr, f"{known} {_ALWAYS}", _INSTEAD.get((place, path)))
            return (step, path, right) if right else None
        path = f"{path}.{step.attr}".lstrip(".")
    return None


def _right(place: str, steps: list[str]) -> bool:
    """Is this a whole command of this client?"""
    path = ""
    for step in steps:
        known = _COMMANDS[place].get(path)
        if known is None or step not in known.split():
            return False
        path = f"{path}.{step}".lstrip(".")
    return path not in _COMMANDS[place]


# ---------------------------------------------------------------- settings

@more("typo")
def misspelled_setting(facts: Facts) -> Found:
    """client.chat.completions.create(model=..., message=[...])"""
    for call, (module, api) in facts.model_calls.items():
        if api not in _SETTINGS or not _is_the_real_package(module, call, api) or _has_a_plan_b(module, call):
            continue
        given = {k.arg for k in call.keywords}
        for setting in call.keywords:
            if setting.arg is None or setting.arg in _REFUSED[api]:
                continue
            right = _meant(setting.arg, _SETTINGS[api])
            if right and right not in given:
                yield _about_a_setting(module, setting, dotted(call.func), right)


@more("typo")
def setting_of_the_client(facts: Facts) -> Found:
    """OpenAI(apikey=...), and OpenAI(os.environ["OPENAI_API_KEY"])"""
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            place = _PLACES.get(origin(module, call.func), "")
            if place not in _CLIENTS:
                continue
            name, given = dotted(call.func), {k.arg for k in call.keywords}
            if len(call.args) == 1 and "api_key" not in given and not (
                isinstance(call.args[0], ast.Starred) or ast.unparse(call.args[0]) == "..."
            ):
                yield (
                    module, call, f"`{name}` wants a name in front of the key",
                    "It doesn't go by the order of what you give it. Python stops here with a TypeError.",
                    f"Write `{name}(api_key=...)`.", wrap(module, call.args[0], "api_key="),
                )
            for setting in call.keywords:
                if setting.arg is None or setting.arg in _CLIENTS[place].split():
                    continue
                if setting.arg in _IN_THE_CALL:
                    yield (
                        module, setting, f"`{name}` doesn't take `{setting.arg}`",
                        "The client only holds your key and the address. Python stops here with a TypeError.",
                        f"Give it with each question: `{_ONE_CALL[place].split('(')[0]}({setting.arg}=...)`.",
                    )
                    continue
                right = _meant(setting.arg, _CLIENTS[place], _FOR_THE_CLIENT_TOO)
                if right and right not in given:
                    yield _about_a_setting(module, setting, name, right)


def _about_a_setting(
    module: Module, setting: ast.keyword, name: str, right: str
) -> tuple[Module, ast.AST, str, str, str, Changes]:
    return (
        module, setting, f"`{setting.arg}` should be `{right}`",
        f"`{name}` has no setting with that name. Python stops here with a TypeError.",
        f"Write `{right}=...`.", rename_argument(module, setting, right),
    )


# ---------------------------------------------------------------- parts of a reply

@more("typo")
def misspelled_part(facts: Facts) -> Found:
    """reply.choice[0].message.content"""
    told: set[tuple[Module, str, str]] = set()
    for module, node in _reads(facts, ast.Attribute):
        assert isinstance(node, ast.Attribute)
        if not isinstance(node.ctx, ast.Load):
            continue
        kind = _kind(facts, module, node.value)
        if kind not in _IN_A_REPLY or node.attr in _LACKS.get(kind, {}) or (module, kind, node.attr) in told:
            continue
        right = _meant(node.attr, f"{_IN_A_REPLY[kind]} {_EVERY_REPLY}")
        if right and not _asks_what_it_is(module, node.value) and not _has_a_plan_b(module, node):
            told.add((module, kind, node.attr))
            yield (
                module, node, f"`{node.attr}` should be `{right}`",
                f"This part of the reply has no `{node.attr}`. Python stops here with an AttributeError.",
                f"Write `{ast.unparse(node.value)}.{right}`.", rename_attribute(module, node, right),
            )


# ---------------------------------------------------------------- imports and classes

_CLASSES = {
    "openai": "OpenAI AsyncOpenAI AzureOpenAI AsyncAzureOpenAI",
    "anthropic": "Anthropic AsyncAnthropic AnthropicBedrock AnthropicVertex",
    "groq": "Groq AsyncGroq",
    "google.genai": "Client",
}
_LOWER = {"openai", "anthropic", "groq", "ollama", "litellm", "streamlit", "gradio", "discord", "dotenv", "langchain"}


@more("typo")
def capitals(facts: Facts) -> Found:
    """import OpenAI, from openai import OpenAi, and openai.openai()"""
    for module in facts.project.modules:
        for plain in module.of(ast.Import):
            for alias in plain.names:
                right = alias.name.lower()
                if alias.name == right or right not in _LOWER or _is_there(facts, alias.name) or (
                    _has_a_plan_b(module, plain)
                ):
                    continue
                made = _CLASSES.get(right, "").split()
                runs = [n for n in module.of(ast.Call) if dotted(n.func) == alias.name]
                as_class = f"from {right} import {alias.name}" if alias.name in made and runs else ""
                better = as_class or f"import {right}"
                alone = len(plain.names) == 1 and not alias.asname
                yield (
                    module, plain, f"There's no package `{alias.name}`",
                    "Python is strict about capitals, and the name of this package has none. This line stops with a "
                    "ModuleNotFoundError.", f"Write `{better}`.",
                    swap(module, plain, better) if alone and as_class else
                    (*swap(module, plain, better), *_renamed(module, alias.name, right)) if alone else (),
                )
        for named in module.of(ast.ImportFrom):
            package = named.module or ""
            top, _, rest = package.partition(".")
            if top != top.lower() and top.lower() in _LOWER and not named.level and not _is_there(facts, top) and (
                not _has_a_plan_b(module, named)
            ):
                right = f"{top.lower()}.{rest}" if rest else top.lower()
                yield (
                    module, named, f"There's no package `{top}`",
                    "Python is strict about capitals, and the name of this package has none. This line stops with a "
                    "ModuleNotFoundError.", f"Write `from {right} import ...`.",
                    words(module, named, f"from {package} ", f"from {right} "),
                )
            for alias in named.names if package in _CLASSES and not named.level else ():
                names = _CLASSES[package].split()
                right = {name.lower(): name for name in names}.get(alias.name.lower(), "")
                if not right or alias.name == right or _has_a_plan_b(module, named):
                    continue
                known = alias.asname or alias.name
                whole = alias.name == package and any(
                    isinstance(n.value, ast.Name) and n.value.id == known for n in module.of(ast.Attribute)
                )
                alone = len(named.names) == 1
                if whole:  # from openai import openai; openai.OpenAI()
                    better = f"import {package}" + (f" as {alias.asname}" if alias.asname else "")
                    changes = swap(module, named, better) if alone else ()
                else:
                    better = f"from {package} import {right}"
                    changes = (*swap(module, alias, right), *_renamed(module, alias.name, right))
                    changes = changes if not alias.asname else ()
                yield (
                    module, named, f"`{package}` has no `{alias.name}`",
                    "Python is strict about capitals. This line stops with an ImportError."
                    if not whole else "It's the package itself. This line stops with an ImportError.",
                    f"Write `{better}`.", changes,
                )
        for node in module.of(ast.Attribute):
            package = origin(module, node.value) if isinstance(node.value, ast.Name) else ""
            if package not in _CLASSES or package == "google.genai" or not isinstance(node.ctx, ast.Load):
                continue
            right = {name.lower(): name for name in _CLASSES[package].split()}.get(node.attr.lower(), "")
            if right and node.attr != right and isinstance(module.parents.get(node), (ast.Call, ast.Attribute)):
                yield (
                    module, node, f"`{node.attr}` should be `{right}`",
                    "Python is strict about capitals. This line stops with an AttributeError.",
                    f"Write `{ast.unparse(node.value)}.{right}`.", rename_attribute(module, node, right),
                )


def _is_there(facts: Facts, name: str) -> bool:
    """Is there a file or folder of the project with this name?"""
    return any(re.search(rf"(^|/){re.escape(name)}(\.py$|/)", m.name) for m in facts.project.modules)


def _renamed(module: Module, old: str, new: str) -> Changes:
    return tuple(change for n in module.of(ast.Name) if n.id == old for change in swap(module, n, new))


@more("typo")
def brackets_forgotten(facts: Facts) -> Found:
    """client = OpenAI, and client = openai()"""
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            package = origin(module, call.func) if isinstance(call.func, ast.Name) else ""
            if package not in _CLASSES or _is_parameter(module, call.func):
                continue
            name = f"{ast.unparse(call.func)}.{_CLASSES[package].split()[0]}"
            yield (
                module, call, f"`{ast.unparse(call.func)}` is the package, and not its client",
                "Python can't run a package with brackets. It stops here with a TypeError.",
                f"Write `{name}(...)`.", swap(module, call.func, name),
            )
        for value, name in _classes_used_as_clients(module):
            written = ast.unparse(value)
            yield (
                module, value, f"`{written}` lacks its brackets",
                f"Without `()` this is the plan for a client, and not a client that works. `{name}` stops with an "
                "AttributeError.",
                f"Write `{written}()`.", wrap(module, value, "", "()"),
            )


def _classes_used_as_clients(module: Module) -> Iterator[tuple[ast.expr, str]]:
    for value in module.of(ast.Name, ast.Attribute):
        assert isinstance(value, (ast.Name, ast.Attribute))
        place = _PLACES.get(origin(module, value), "") if isinstance(value.ctx, ast.Load) else ""
        if place not in _COMMANDS:
            continue
        starts, parent = {word for word in _COMMANDS[place][""].split() if word in _COMMANDS[place]}, \
            module.parents.get(value)
        if isinstance(parent, ast.Attribute) and parent.attr in starts:  # OpenAI.chat.completions.create(...)
            yield value, dotted(parent)
        elif isinstance(parent, ast.Assign) and parent.value is value and len(parent.targets) == 1:
            name = dotted(parent.targets[0])
            if not name or any(dotted(c.func) == name for c in module.of(ast.Call)):
                continue  # made later on: Client = OpenAI; client = Client()
            use = next((
                n for n in module.of(ast.Attribute) if n.attr in starts and dotted(n.value) == name
            ), None)
            if use is not None and len([
                a for a in module.of(ast.Assign) if name in [dotted(t) for t in a.targets]
            ]) == 1:
                yield value, dotted(use)


# ---------------------------------------------------------------- names of models

@more("typo")
def misspelled_model(facts: Facts) -> Found:
    """model="claude-sonnet-5.6", and model="gpt6-luna\""""
    done = set()
    for module in facts.project.modules:
        for call in module.of(ast.Call):
            if keyword(call, "model") is None or not (place := _place(module, call)):
                continue
            model = _the_model(module, call)
            right = _right_model(place, model) if model else None
            right = ENDINGS.get(right or "", ("", right))[1]  # or what came after it
            if not right or (module, model) in done:
                continue
            done.add((module, model))
            given = keyword(call, "model")
            assert given is not None
            yield (
                module, given, f"There's no model called `{model}`",
                f"{place} wants the name letter by letter. Every request stops with an error that says the model isn't "
                "found.",
                f'Write `model="{right}"`.',
                swap(module, given, f'"{right}"') if isinstance(given, ast.Constant) else (),
            )


def _right_model(place: str, model: str) -> str | None:
    """claude-sonnet-5-6 for "claude-sonnet-5.6" and "claude-5.6-sonnet", or None when nothing is surely wrong."""
    tidy = re.sub(r"[\s_]+", "-", model.strip().lower())
    if place == "Anthropic":
        tidy = tidy.removeprefix("anthropic/")
        if match := re.fullmatch(r"claude-?(opus|sonnet|haiku|fable)-?(\d)[.-](\d)", tidy):
            tidy = f"claude-{match[1]}-{match[2]}-{match[3]}"
        elif match := re.fullmatch(r"claude-?([4-9])(?:[.-](\d))?-?(opus|sonnet|haiku|fable)", tidy):
            tidy = "-".join(filter(None, ("claude", match[3], match[1], match[2] or "0" * (match[1] == "4"))))
        else:
            return None
    elif place == "OpenAI":
        tidy = re.sub(r"^gpt-?(\d)", r"gpt-\1", tidy.removeprefix("openai/"))
        if not re.fullmatch(r"gpt-\d[\w.-]*", tidy) or tidy == model.lower():
            return None
    elif place == "Google":
        tidy = re.sub(r"^gemini-?(\d)-(\d)(?=-|$)", r"gemini-\1.\2", tidy.removeprefix("google/"))
        tidy = re.sub(r"^gemini(\d)", r"gemini-\1", tidy)
        if not re.fullmatch(r"gemini-\d[\w.-]*", tidy) or tidy == model.lower():
            return None
    else:
        return None
    return tidy if tidy != model else None
