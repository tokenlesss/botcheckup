"""Models that are gone or going, and settings that newer Claude and OpenAI models refuse.

From the makers' own pages, read on 24 December 2026. A date is the day the model stops working.
- https://developers.openai.com/api/docs/deprecations
- https://platform.claude.com/docs/en/about-claude/model-deprecations
- https://ai.google.dev/gemini-api/docs/deprecations (a page last changed on 22 October 2026)
- https://developers.openai.com/api/docs/models/gpt-6-luna and .../guides/latest-model, for tools and sampling
"""

from __future__ import annotations

import re
from datetime import date

# A model to use instead, the date, and the models that stop on it. The new one is what the maker suggests or, where that
# one is gone too, what it suggests for similar models. Undated names are listed when the maker lists them too, or when
# no dated version of them is left.
_ENDINGS: list[tuple[str, str, str]] = [
    ("gpt-6-luna", "2027-01-14", "gpt-4o gpt-4o-2024-08-06 gpt-4o-2024-11-20 gpt-4o-mini gpt-4o-mini-2024-07-18"),
    ("gpt-6-luna", "2027-01-14", "gpt-4.1 gpt-4.1-2025-04-14 gpt-4.1-mini gpt-4.1-mini-2025-04-14"),
    ("gpt-6.2-sol", "2027-04-01", "gpt-5.1 gpt-5.1-2025-11-13"),
    ("gpt-6-luna", "2027-04-01", "gpt-5.4-nano gpt-5.4-nano-2026-03-17"),
    ("gpt-6.2-sol", "2026-12-11", "gpt-5 gpt-5-2025-08-07 o3 o3-2025-04-16"),
    ("gpt-6.1-terra", "2026-12-11", "gpt-5-mini gpt-5-mini-2025-08-07"),
    ("gpt-6-luna", "2026-12-11", "gpt-5-nano gpt-5-nano-2025-08-07"),
    ("gpt-5.6-terra", "2026-10-23", "gpt-3.5-turbo gpt-3.5-turbo-0125 o4-mini o4-mini-2025-04-16"),
    ("gpt-5.6-sol", "2026-10-23", "gpt-4 gpt-4-0613 gpt-4-turbo gpt-4-turbo-2024-04-09 gpt-4-1106-preview"),
    ("gpt-5.6-sol", "2026-10-23", "gpt-4o-2024-05-13 o1 o1-2024-12-17 o3-mini o3-mini-2025-01-31"),
    ("gpt-5.6-luna", "2026-10-23", "gpt-4.1-nano gpt-4.1-nano-2025-04-14"),
    ("gpt-5.6-terra", "2026-09-28", "gpt-3.5-turbo-instruct gpt-3.5-turbo-1106"),
    ("gpt-5.6-sol", "2026-07-23", "gpt-5-chat-latest gpt-5.1-chat-latest"),
    ("gpt-5.6-sol", "2026-03-26", "gpt-4-0314 gpt-4-0125-preview gpt-4-turbo-preview"),
    ("gpt-5.6-sol", "2026-02-17", "chatgpt-4o-latest"),
    ("gpt-5.6-terra", "2025-10-27", "o1-mini"),
    ("gpt-5.6-sol", "2025-07-28", "o1-preview"),
    ("gpt-5.6-sol", "2025-07-14", "gpt-4.5-preview"),
    ("gpt-5.6-sol", "2025-06-06", "gpt-4-32k gpt-4-32k-0613 gpt-4-32k-0314"),
    ("gpt-5.6-terra", "2024-09-13", "gpt-3.5-turbo-0613 gpt-3.5-turbo-16k-0613 gpt-3.5-turbo-0301"),
    ("gpt-5.6-terra", "2024-01-04", "text-davinci-003 text-davinci-002"),
    ("gpt-image-2.6-flare", "2027-02-10", "gpt-image-2 gpt-image-2-2026-04-21"),
    ("gpt-image-2.6-flare", "2026-12-01", "gpt-image-1-mini gpt-image-1.5 gpt-image-1.5-2025-12-16 chatgpt-image-latest"),
    ("gpt-image-2.6-flare", "2026-10-23", "gpt-image-1"),
    ("gpt-image-2.6-flare", "2026-05-12", "dall-e-2 dall-e-3"),
    ("gpt-transcribe", "2027-02-26", "whisper-1 gpt-4o-transcribe gpt-4o-mini-transcribe"),
    ("gpt-transcribe", "2027-02-26", "gpt-4o-mini-transcribe-2025-12-15"),
    ("gpt-transcribe", "2027-01-20", "gpt-4o-mini-transcribe-2025-03-20"),
    ("gpt-realtime-2.1-mini", "2027-01-06", "tts-1 tts-1-hd gpt-4o-mini-tts gpt-4o-mini-tts-2025-12-15"),
    ("claude-opus-5-6", "2027-01-22", "claude-opus-4-5 claude-opus-4-5-20251101"),
    ("claude-sonnet-5-6", "2026-11-30", "claude-sonnet-4-5 claude-sonnet-4-5-20250929"),
    ("claude-opus-5-6", "2026-08-05", "claude-opus-4-1 claude-opus-4-1-20250805"),
    ("claude-sonnet-5-6", "2026-06-15", "claude-sonnet-4-0 claude-sonnet-4-20250514"),
    ("claude-opus-5-6", "2026-06-15", "claude-opus-4-0 claude-opus-4-20250514"),
    ("claude-haiku-5-5", "2026-04-20", "claude-3-haiku-20240307"),
    ("claude-sonnet-5-6", "2026-02-19", "claude-3-7-sonnet-20250219 claude-3-7-sonnet-latest"),
    ("claude-haiku-5-5", "2026-02-19", "claude-3-5-haiku-20241022 claude-3-5-haiku-latest"),
    ("claude-opus-5-6", "2026-01-05", "claude-3-opus-20240229 claude-3-opus-latest"),
    ("claude-sonnet-5-6", "2025-10-28", "claude-3-5-sonnet-20241022 claude-3-5-sonnet-20240620 claude-3-5-sonnet-latest"),
    ("claude-sonnet-5-6", "2025-07-21", "claude-3-sonnet-20240229 claude-2.1 claude-2.0"),
    ("gemini-3.5-flash-lite", "2027-05-07", "gemini-3.1-flash-lite"),
    ("gemini-3.6-flash", "2026-06-01", "gemini-2.0-flash gemini-2.0-flash-001"),
    ("gemini-3.5-flash-lite", "2026-06-01", "gemini-2.0-flash-lite gemini-2.0-flash-lite-001"),
    ("gemini-3.1-pro-preview", "2026-03-09", "gemini-3-pro-preview"),
    ("gemini-3.5-flash-lite", "2026-05-25", "gemini-3.1-flash-lite-preview"),
    ("gemini-3.1-pro-preview", "2025-12-02", "gemini-2.5-pro-preview-03-25 gemini-2.5-pro-preview-05-06"),
    ("gemini-3.1-pro-preview", "2025-12-02", "gemini-2.5-pro-preview-06-05"),
    ("gemini-3.6-flash", "2026-02-17", "gemini-2.5-flash-preview-09-25"),
    ("gemini-3.6-flash", "2025-11-18", "gemini-2.5-flash-preview-05-20"),
]
ENDINGS = {name: (date.fromisoformat(day), new) for new, day, names in _ENDINGS for name in names.split()}

# Names without a date, as in the makers' lists. The end of the pattern keeps later models out.
_CHOOSES_ITSELF = re.compile(r"^claude-(fable-5(-[12])?|mythos-5(-[12])?|opus-(4-[78]|5(-[56])?)|sonnet-5(-[56])?|haiku-5-5)$")
_REFUSES = {
    "sampling": _CHOOSES_ITSELF,
    "budget": _CHOOSES_ITSELF,
    "off": re.compile(r"^claude-(fable-5(-[12])?|mythos-5(-[12])?|(opus|sonnet)-5-[56])$"),
    "started reply": re.compile(r"^claude-((fable|mythos)-5(-[12])?|opus-(4-[678]|5(-[56])?)|sonnet-(4-6|5(-[56])?)|haiku-5-5)$"),
    "forced": re.compile(r"^claude-(fable-5-[12]|mythos-5-[12]|(opus|sonnet)-5-[56])$"),
    "adaptive": re.compile(r"^claude-(haiku|sonnet|opus)-4-5(-\d{8})?$"),
    "effort": re.compile(r"^claude-(haiku|sonnet)-4-5(-\d{8})?$"),
    "off with much effort": re.compile(r"^claude-(opus-5|haiku-5-5)$"),
}


# OpenAI's models that reason. Those before GPT-5.4 take tools in Chat Completions either way.
_OPENAI = {
    "max_tokens": re.compile(r"^(o[134]|gpt-[56])(?!.*chat)"),  # they want max_completion_tokens
    "sampling": re.compile(r"^(o[134]|gpt-5(-(mini|nano|pro))?(-\d{4}-.*)?$|gpt-5\.[56]|gpt-6)"),  # they reason unless told not to
    "tools": re.compile(r"^(gpt-5\.6|gpt-6)"),  # the same, and then no tools in Chat Completions
    "no reasoning": re.compile(r"^(o[134]|gpt-6-astra|gpt-6\.1-sol|gpt-6\.[23])"),  # reasoning can't be turned off
}


# The most a model writes in one answer, from the page of each model in December 2026.
_LONGEST = [
    (16_384, re.compile(r"^gpt-4o(-mini)?(-\d{4}-\d\d-\d\d)?$")),
    (32_768, re.compile(r"^gpt-4\.1(-mini)?(-\d{4}-\d\d-\d\d)?$")),
    (64_000, re.compile(r"^claude-(haiku|sonnet|opus)-4-5(-\d{8})?$")),
    (128_000, re.compile(r"^claude-(fable-5(-[12])?|mythos-5(-[12])?|opus-(4-[678]|5(-[56])?)|sonnet-(4-6|5(-[56])?)|haiku-5-5)$")),
    (128_000, re.compile(r"^gpt-(5\.6-(luna|terra|sol)|6-luna|6\.1-terra|6\.[12]-sol|6\.3-astra)$")),
]


def longest_answer(model: str) -> int | None:
    """The most tokens this model writes in one answer, when that's known."""
    return next((most for most, names in _LONGEST if names.match(plain(model))), None)


def openai_refuses(model: str, what: str) -> bool:
    """Does this OpenAI model refuse "max_tokens", "sampling" settings or "tools", or an effort of "none"?"""
    return bool(_OPENAI[what].match(plain(model)))


def plain(model: str) -> str:
    """The maker's own name for a model: LiteLLM, Pydantic AI and others put the maker in front."""
    return re.sub(r"^(openai|openai-chat|openai-responses|anthropic|gemini|google|google-gla|models)[/:]", "", model)


def refuses(model: str, what: str) -> bool:
    """Does this Claude model refuse a thinking "budget", thinking "off", a "forced" tool, "sampling" settings, a
    "started reply", "adaptive" thinking, an "effort", or thinking "off with much effort"?"""
    return bool(_REFUSES[what].match(plain(model)))
