"""Checks for files that the model never gets to read: it only gets a name, raw bytes or a part of a table."""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterator

from ._data import _is_table
from ._facts import Facts, assigned, const_str, dotted, keyword, unwrap
from ._letters import _mode, _opens, _short
from ._project import Module
from ._rules import Found, more, rule

_READERS = {
    "pdf": (
        "A PDF", "`pip install pypdf`, then `text = \"\\n\".join(p.extract_text() for p in PdfReader({}).pages)`.",
    ),
    "docx": (
        "A Word file",
        "`pip install python-docx`, then `text = \"\\n\".join(p.text for p in Document({}).paragraphs)`.",
    ),
    "xlsx": (
        "An Excel file", "`pip install pandas openpyxl`, then `text = pd.read_excel({}).to_csv(index=False)`.",
    ),
    "pptx": (
        "A PowerPoint file",
        "`pip install python-pptx`, open it with `Presentation({})`, and collect the text of its slides.",
    ),
}
_TASK = re.compile(r"\b(summar|read\b|analy[sz]e|translate|explain|review|proofread|what does|what('s| is) in)", re.I)
_A_FILE = re.compile(r"[\w ./\\:~-]+\.(txt|md|csv|pdf|docx|xlsx|json|html|log|py)$", re.I)
_OPENS = re.compile(r"\bopen\(|read_|\.read|[Ll]oad|upload|files\.create")
_A_PAGE = re.compile(r"(^|_)(url|link|website|web_?page|site)$", re.I)
_FETCHES = re.compile(
    r"\b(requests|httpx|aiohttp|urllib|urlopen|playwright|selenium|trafilatura|newspaper|firecrawl|crawl4ai|yt_dlp"
    r"|tavily\w*|base_url|url_context|web_search\w*|google_search\w*|browser\w*|YouTubeTranscriptApi|WebBaseLoader)\b",
    re.I,
)


@rule("unread-file", "breaks", "The model gets a file's name, raw bytes or half a table, and not what's in the file.")
def unread_file(facts: Facts) -> Found:
    """open("invoice.pdf").read()"""
    for module in facts.project.modules if facts.model_calls else ():
        for call in module.of(ast.Call):
            if not isinstance(call.func, ast.Attribute) or call.func.attr not in ("read", "read_text"):
                continue
            if call.func.attr == "read":
                opens = _opens(module, call.func.value)
                if opens is None or "b" in _mode(opens):
                    continue
                name = _written_name(module, opens.args[0])
            else:
                made = unwrap(call.func.value)
                if isinstance(made, ast.Name):
                    values = assigned(module.scope_of(made), made.id)
                    made = values[0] if len(values) == 1 else made
                if not isinstance(made, ast.Call) or not dotted(made.func).endswith("Path") or not made.args:
                    continue
                name = _written_name(module, made.args[0])
            kind = name.rsplit(".", 1)[-1].lower() if "." in name else ""
            if kind in _READERS:
                what, how = _READERS[kind]
                yield (
                    module, call, f"{what} can't be read as text",
                    "Inside, it's packed data. Python stops here with a UnicodeDecodeError, or the model gets signs "
                    "that mean nothing.",
                    f"Take the text out of it: {how.format(json.dumps(name, ensure_ascii=False))}",
                )


def _written_name(module: Module, node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        made = assigned(module.scope_of(node), node.id) or assigned(module.tree, node.id)
        node = made[0] if len(made) == 1 else node
    return const_str(node) or ""


@more("unread-file")
def bytes_and_tables(facts: Facts) -> Found:
    """f"What is in this? {open("budget.xlsx", "rb").read()}", or f"Which month was best? {table}\""""
    for module, prompt in _prompts(facts):
        for place in (v.value for v in prompt.values if isinstance(v, ast.FormattedValue) and v.format_spec is None):
            node = unwrap(place)
            shown = _short(place)
            if isinstance(node, ast.Name):
                made = assigned(module.scope_of(node), node.id)
                node = made[0] if len(made) == 1 else node
            way = node.func.attr if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) else ""
            if way in ("read", "read_bytes") and isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                opens = _opens(module, node.func.value) if way == "read" else None
                if way == "read" and (opens is None or "b" not in _mode(opens)):
                    continue
                yield (
                    module, prompt, "The model gets the raw bytes of a file",
                    f"`{shown}` holds bytes, so the prompt says `b'...'` with codes such as `\\x00` in it.",
                    "Read a text file with `open(path, encoding=\"utf-8\")`. Take the text out of a PDF with `pypdf`, "
                    "out of a Word file with `python-docx`, and out of an Excel file with `pandas`.",
                )
            elif "pandas" in module.imports and _is_table(facts, module, module.scope_of(prompt), place):
                if any("display." in (const_str(n) or "") for n in module.of(ast.Constant)):
                    continue
                yield (
                    module, prompt, "The model sees only a part of this table",
                    "In a text, a pandas table with more than 60 rows shows the first and the last 5. `...` stands for "
                    "the rest, so the model has to guess.",
                    f"Put `{{{shown}.to_csv(index=False)}}` in the prompt. For a big table, work out the numbers with "
                    "pandas first.",
                )


@more("unread-file")
def only_the_name(facts: Facts) -> Found:
    """f"Summarise the file {path}", when nothing opens it"""
    for module, prompt in _prompts(facts):
        words = "".join(const_str(v) or "" for v in prompt.values)
        places = [unwrap(v.value) for v in prompt.values if isinstance(v, ast.FormattedValue)]
        if len(places) != 1 or not isinstance(places[0], ast.Name) or not _TASK.search(words):
            continue
        name = places[0].id
        made = assigned(module.scope_of(prompt), name)
        if len(made) != 1 or facts.tools or facts.agents:
            continue
        value = const_str(made[0]) or ""
        asked = isinstance(made[0], ast.Call) and dotted(made[0].func) == "input"
        everything = "\n".join(module.lines)
        page = value.startswith(("http://", "https://")) or asked and _A_PAGE.search(name)
        if any(keyword(c, "tools", "extra_body", "web_search_options") for c in facts.model_calls):
            continue
        if page and not _FETCHES.search(everything) and not re.search(r"search|sonar|compound", everything):
            yield (
                module, prompt, "The model only gets the address of the page",
                "A model can't open a web page by itself. It makes something up from the words in the address.",
                f"Get the page first: `page = requests.get({name}, timeout=20).text`. Take the text out of it with "
                "`BeautifulSoup(page, \"html.parser\").get_text()`, and put that in the prompt.",
            )
        elif _A_FILE.fullmatch(value) and not _OPENS.search(everything):
            yield (
                module, prompt, "The model only gets the name of the file",
                "A model can't open files on your computer. It makes something up from the name.",
                f"Read it first: `text = open({name}, encoding=\"utf-8\").read()`, and put `{{text}}` in the prompt.",
            )


def _prompts(facts: Facts) -> Iterator[tuple[Module, ast.JoinedStr]]:
    """Every f-string that goes to a model, also through a function of your own."""
    seen: set[ast.AST] = set()
    for module in facts.project.modules if facts.model_calls else ():
        for call in module.of(ast.Call):
            if call not in facts.model_calls:
                target = facts.resolve(module, call.func)
                if target is None or target[1] not in facts.callers:
                    continue
            for given in [*call.args, *(k.value for k in call.keywords)]:
                parts = list(ast.walk(given))
                for name in [p for p in parts if isinstance(p, ast.Name)]:
                    made = assigned(module.scope_of(call), name.id)
                    parts += [n for m in made if len(made) == 1 for n in ast.walk(m)]
                for part in parts:
                    if isinstance(part, ast.JoinedStr) and part not in seen:
                        seen.add(part)
                        yield module, part
