"""The files around the code: a .env file that Git takes along, and a requirements.txt with the wrong packages."""

from __future__ import annotations

import ast
import fnmatch
import re
import sys
from collections.abc import Iterator
from datetime import date
from pathlib import Path

from ._changes import Change, Changes
from ._facts import Facts
from ._models import ENDINGS, plain
from ._project import Module
from ._rules import _SOON, Found, _day, _swap, more, rule

# The package to install for each import that a beginner's agent is likely to have.
_PACKAGES = {
    "openai": "openai", "anthropic": "anthropic", "google.genai": "google-genai", "ollama": "ollama",
    "litellm": "litellm", "dotenv": "python-dotenv", "agents": "openai-agents", "claude_agent_sdk": "claude-agent-sdk",
    "pydantic_ai": "pydantic-ai", "crewai": "crewai", "smolagents": "smolagents", "google.adk": "google-adk",
    "langchain": "langchain", "langgraph": "langgraph", "langchain_openai": "langchain-openai",
    "langchain_anthropic": "langchain-anthropic", "langchain_google_genai": "langchain-google-genai",
    "langchain_community": "langchain-community", "langchain_ollama": "langchain-ollama", "mcp": "mcp",
    "streamlit": "streamlit", "gradio": "gradio", "flask": "flask", "fastapi": "fastapi", "discord": "discord.py",
    "telegram": "python-telegram-bot", "slack_bolt": "slack-bolt", "chromadb": "chromadb", "tiktoken": "tiktoken",
    # Many packages bring these along.
    "requests": "requests", "pandas": "pandas", "bs4": "beautifulsoup4", "docx": "python-docx", "fitz": "pymupdf",
    "pypdf": "pypdf", "yaml": "pyyaml", "PIL": "pillow", "sklearn": "scikit-learn", "httpx": "httpx", "numpy": "numpy",
    "pydantic": "pydantic", "rich": "rich",
}
_COMMON = {
    "requests", "pandas", "beautifulsoup4", "python-docx", "pymupdf", "pypdf", "pyyaml", "pillow", "scikit-learn",
    "httpx", "numpy", "pydantic", "rich",
}
# Which packages bring them along. Asked from PyPI in December 2026, with `uv pip compile` for each one.
_COMES_WITH = {
    "openai": "crewai crewai-tools instructor langchain-openai litellm llama-index openai-agents pydantic-ai",
    "anthropic": "langchain-anthropic pydantic-ai",
    "google-genai": "google-adk langchain-google-genai pydantic-ai",
    "ollama": "langchain-ollama",
    "python-dotenv": (
        "dotenv chromadb crewai crewai-tools fastmcp google-adk langchain-community litellm pydantic-ai smolagents"
    ),
    "crewai": "crewai-tools",
    "langgraph": "langchain",
    "mcp": "claude-agent-sdk crewai crewai-tools fastmcp openai-agents pydantic-ai",
    "flask": "flask-cors",
    "fastapi": "google-adk gradio",
    "tiktoken": "langchain-openai litellm llama-index openai-whisper pydantic-ai tavily-python",
    "requests": (
        "chromadb cohere crewai crewai-tools elevenlabs google-adk google-genai google-generativeai instructor "
        "langchain langchain-anthropic langchain-community langchain-core langchain-google-genai langchain-ollama "
        "langchain-openai langgraph litellm llama-index openai-agents openai-whisper pydantic-ai pygithub "
        "pytelegrambotapi smolagents streamlit tavily-python tiktoken twilio wikipedia yfinance"
    ),
    "pandas": "gradio streamlit yfinance",
    "beautifulsoup4": "crewai-tools wikipedia yfinance",
    "python-docx": "crewai-tools",
    "pymupdf": "crewai-tools",
    "pyyaml": (
        "chromadb cohere crewai crewai-tools fastmcp google-adk gradio langchain langchain-anthropic "
        "langchain-community langchain-core langchain-google-genai langchain-ollama langchain-openai langgraph "
        "litellm llama-index pydantic-ai pymupdf sentence-transformers smolagents"
    ),
    "pillow": "gradio llama-index matplotlib smolagents streamlit",
    "scikit-learn": "sentence-transformers",
    "httpx": (
        "chromadb cohere crewai crewai-tools elevenlabs google-adk gradio groq instructor langchain "
        "langchain-anthropic langchain-community langchain-core langchain-google-genai langchain-ollama "
        "langchain-openai langgraph litellm llama-index notion-client ollama pinecone python-telegram-bot "
        "supabase tavily-python"
    ),
    "numpy": (
        "chromadb crewai crewai-tools faiss-cpu gradio langchain-community llama-index matplotlib openai-whisper "
        "pandas pymupdf scikit-learn sentence-transformers streamlit yfinance"
    ),
    "pydantic": (
        "anthropic chromadb claude-agent-sdk cohere crewai crewai-tools elevenlabs fastapi fastmcp google-adk "
        "google-genai google-generativeai gradio groq instructor langchain langchain-anthropic "
        "langchain-community langchain-core langchain-google-genai langchain-ollama langchain-openai langgraph "
        "litellm llama-index mcp mistralai ollama openai openai-agents pydantic-ai pydantic-ai-slim "
        "sentence-transformers supabase typer"
    ),
    "rich": (
        "chromadb crewai crewai-tools fastmcp gradio instructor pydantic-ai sentence-transformers smolagents "
        "typer"
    ),
}
_KNOWN = set((  # asked about, so what they bring along is in the list above
    "aiohttp anthropic beautifulsoup4 boto3 chromadb claude-agent-sdk click cohere colorama crewai crewai-tools "
    "ddgs discord-py duckduckgo-search elevenlabs faiss-cpu fastapi fastmcp feedparser flask flask-cors "
    "google-adk google-genai google-generativeai gradio groq gunicorn httpx instructor jinja2 langchain "
    "langchain-anthropic langchain-community langchain-core langchain-google-genai langchain-ollama "
    "langchain-openai langgraph litellm llama-index lxml matplotlib mcp mistralai notion-client numpy ollama "
    "openai openai-agents openai-whisper openpyxl pandas pillow pinecone playwright prompt-toolkit "
    "psycopg2-binary pydantic pydantic-ai pydantic-ai-slim pygithub pymupdf pypdf pypdf2 pytelegrambotapi pytest "
    "python-dateutil python-docx python-dotenv python-multipart python-telegram-bot pyttsx3 pytz pyyaml redis "
    "requests rich schedule scikit-learn selenium sentence-transformers slack-bolt smolagents speechrecognition "
    "sqlalchemy streamlit supabase tabulate tavily-python tenacity tiktoken tqdm twilio typer uvicorn websockets "
    "wikipedia yfinance "
).split())
# pip finds nothing under these names (December 2026), and then it installs nothing at all.
_PYTHONS_OWN = set((
    "os sys json re random math sqlite3 subprocess threading collections itertools smtplib base64 tkinter urllib "
    "shutil string textwrap traceback platform tempfile glob copy abc zoneinfo getpass webbrowser socket queue "
    "concurrent pickle decimal xml inspect operator"
).split())
_NOT_THERE = {
    "cv2": "opencv-python", "yaml": "pyyaml", "dateutil": "python-dateutil", "speech-recognition": "SpeechRecognition",
    "anthropic-sdk": "anthropic", "googlesearch": "googlesearch-python", "sklearn": "scikit-learn", "pil": "pillow",
}
# These are there, but made by somebody else: the name in the list, what the code imports, and what that needs.
_SOMEBODY_ELSES = {
    "telegram": ("telegram", "python-telegram-bot"), "docx": ("docx", "python-docx"), "fitz": ("fitz", "pymupdf"),
    "agents": ("agents", "openai-agents"), "whisper": ("whisper", "openai-whisper"), "github": ("github", "PyGithub"),
    "tavily": ("tavily", "tavily-python"), "genai": ("google.genai", "google-genai"),
    "slack": ("slack_bolt", "slack-bolt"), "claude": ("anthropic", "anthropic"),
}


# ---------------------------------------------------------------- requirements.txt

@rule("wrong-package-list", "breaks", "Your `requirements.txt` lacks a package, or asks for one that isn't it.")
def wrong_package_list(facts: Facts) -> Found:
    """`import openai`, and a requirements.txt without `openai`"""
    lists: dict[Path, dict[str, tuple[Module, ast.AST]]] = {}
    for module in facts.project.modules if facts.project.folders else ():
        if module.cells is None and (file := _its_list(facts, module)) is not None:
            imported = lists.setdefault(file, {})
            for name, node in _imports(module):
                imported.setdefault(name, (module, node))
    if not facts.model_calls and not facts.agents and not facts.tools:
        return
    for file, imported in lists.items():
        try:
            page = _page(facts, file)
        except OSError:
            continue
        lines = page.lines
        asked = {_plain(m[1]): number for number, line in enumerate(lines, 1) if (m := _NAME.match(line))}
        for name, number in asked.items():
            yield from _wrong_name(page, name, number, imported, set(asked))
        if any(_ELSE.match(line) for line in lines):
            continue  # it takes in another list, or a package from a folder or an address
        missing = {
            package: imported[name] for name, package in _PACKAGES.items()
            if name in imported and not _is_covered(_plain(package), set(asked), lines) and not _here(facts, name)
            and not any(_SOMEBODY_ELSES.get(a, ("",))[0] == name or _NOT_THERE.get(a) == package for a in asked)
        }
        if missing and asked:
            module, node = min(missing.values(), key=lambda place: (place[0].name, getattr(place[1], "lineno", 0)))
            *some, last = [f"`{package}`" for package in missing]
            names = f"{', '.join(some)} and {last}" if some else last
            yield (
                module, node, f"`{page.name}` lacks {names}",
                "Your code imports it, and on your computer it's installed. Whoever installs your project from that "
                "list doesn't get it, and neither does a server: there, the program stops with a ModuleNotFoundError.",
                f"Add {names} to `{page.name}`" + (", each on a line of its own." if some else "."),
                _at_the_end(page, list(missing)),
            )


# The name of a package that may well bring openai, mcp or python-dotenv along.
_ABOUT_AI = re.compile(r"agent|llm|bot|mcp|lang|llama|gpt|chat|rag\b|ai\b")
# They use httpx2 now, but older versions of them brought httpx along.
_BROUGHT_HTTPX = re.compile(r"\s*(openai|anthropic|mcp|mistralai)\b.*(==|<|~=)", re.I)
_NAME = re.compile(r"\ufeff?\s*([A-Za-z0-9][\w.-]*)\s*(\[[^\]]*\])?\s*([=<>!~;#@,]|$)")
_ELSE = re.compile(
    r"\s*(-r|-e|--requirement|--editable|-c|\.|/|git\+|https?:|file:)|.*\.(whl|zip|tar\.gz)\b|.*@\s*\w+[:+]"
)


def _plain(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _page(facts: Facts, file: Path) -> Module:
    """A file that isn't Python, as something that a finding can point at."""
    text = facts.project.read(file) if facts.project.has(file) else ""
    return Module(_shown(facts, file), ast.Module([], []), re.split("\r\n|\r|\n", text), page=file)


def _is_plain(page: Module) -> bool:
    """Can it be written back as it was? Not when it's in UTF-16, or in something I can't read."""
    if page.page is None:
        return False
    try:
        if page.page.exists():
            page.page.read_bytes().decode()
    except (OSError, UnicodeDecodeError):
        return False
    return True


def _at_the_end(page: Module, lines: list[str]) -> Changes:
    last = page.lines[-1].encode()
    place = (len(page.lines), len(last))
    text = ("\n" if last else "") + "\n".join(lines) + "\n"
    return (Change(page, place, place, text),) if _is_plain(page) else ()


def _on_this_line(page: Module, number: int, name: str, asked: set[str]) -> Changes:
    """Another package in this line of requirements.txt, or no line at all when there is one for it."""
    line = page.lines[number - 1]
    if not _is_plain(page):
        return ()
    if not name or _plain(name) in asked:
        return (Change(page, (number, 0), (number + 1, 0), ""),) if number < len(page.lines) else (
            Change(page, (number, 0), (number, len(line.encode())), ""),
        )
    asks = line.lstrip("\ufeff \t")
    start = len(line.encode()) - len(asks.encode())
    end = start + len(re.split(r"\s*[;#]|\s+$", asks)[0].encode())
    return (Change(page, (number, start), (number, end), name),)


def _wrong_name(
    page: Module, name: str, number: int, imported: dict[str, tuple[Module, ast.AST]], asked: set[str]
) -> Found:
    spot = ast.Pass(lineno=number, col_offset=0)
    if name in _PYTHONS_OWN and name in sys.stdlib_module_names:
        yield (
            page, spot, f"`{name}` comes with Python",
            "pip looks for a package with that name, finds none, and stops before it installs anything.",
            "Delete this line. What Python brings along doesn't belong in the list.",
            _on_this_line(page, number, "", asked),
        )
    elif name in _NOT_THERE:
        yield (
            page, spot, f"The package isn't called `{name}`",
            "That's its name in the code. pip can't install anything under it, and stops before it installs the rest.",
            _instead(_NOT_THERE[name], asked), _on_this_line(page, number, _NOT_THERE[name], asked),
        )
    elif name in _SOMEBODY_ELSES and _SOMEBODY_ELSES[name][0] in imported:
        yield (
            page, spot, f"`{name}` is a package by somebody else",
            "It has the name you use in the code, but it's another program, so your import stops with an error or gets "
            "something unexpected.",
            _instead(_SOMEBODY_ELSES[name][1], asked), _on_this_line(page, number, _SOMEBODY_ELSES[name][1], asked),
        )


def _instead(package: str, asked: set[str]) -> str:
    if _plain(package) in asked:
        return f"Delete this line, because `{package}` is in the list too."
    return f"Write `{package}`."


def _is_covered(package: str, asked: set[str], lines: list[str]) -> bool:
    """Is it in the list, or does another package bring it along?"""
    family = {package, f"{package}-slim", f"{package}-headless"}
    if asked & family or asked & set(_COMES_WITH.get(package, "").split()):
        return True
    if package == "httpx" and any(_BROUGHT_HTTPX.match(line) for line in lines):
        return True
    unknown = asked - _KNOWN - _PYTHONS_OWN - {*_NOT_THERE, *_SOMEBODY_ELSES}
    return package in _COMMON and bool(unknown) or any(_ABOUT_AI.search(name) for name in unknown)


def _imports(module: Module) -> Iterator[tuple[str, ast.AST]]:
    """What the file always imports: openai, google.genai"""
    for node in module.tree.body:
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
        else:
            continue
        for name in names:
            parts = name.split(".")
            yield parts[0], node
            if len(parts) > 1:
                yield ".".join(parts[:2]), node


def _here(facts: Facts, name: str) -> bool:
    """Is this a file or folder of the project itself?"""
    return any(name in re.split(r"[/\\]", m.name.removesuffix(".py")) for m in facts.project.modules)


def _its_list(facts: Facts, module: Module) -> Path | None:
    """The requirements.txt nearest to this file, when that's how the project says what it needs."""
    if re.search(r"(^|[/\\])(examples?|docs|scripts|benchmarks?)[/\\]", module.name):
        return None
    for folder in _above(facts, module):
        if any((folder / other).exists() for other in ("pyproject.toml", "setup.py", "Pipfile", "environment.yml")):
            return None
        if (folder / "requirements.txt").is_file():
            return folder / "requirements.txt"
    return None


def _above(facts: Facts, module: Module) -> list[Path]:
    """The folder of a file and the ones above it, up to the top of the project."""
    here = Path(module.name).resolve().parent
    above = [here, *list(here.parents)[:6]]
    tops = {folder.resolve() for folder in facts.project.folders}
    last = max((i for i, f in enumerate(above) if f in tops or (f / ".git").exists()), default=0)
    return above[:last + 1]


def _shown(facts: Facts, file: Path) -> str:
    try:
        return file.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return file.as_posix()


# ---------------------------------------------------------------- the model in a file with settings

_SETTINGS = re.compile(
    r"\.env(\.\w+)?|[\w.-]*(config|settings?|agents?|models?|llm)[\w.-]*\.(json|ya?ml|toml|ini|cfg)", re.I
)
_A_MODEL = re.compile(
    r"""(?<![\w.-])([\w.-]*(?:model|llm|engine)[\w.-]*)["']?\s*[:=]\s*["']?([\w.:/-]+)""", re.I
)
_ELSEWHERE = re.compile(r"azure|bedrock|vertex|openrouter|copilot", re.I)
_PRIVATE = re.compile(r"key|(?<!max_)token|secret|password", re.I)


@more("gone-model")
def gone_in_the_settings(facts: Facts) -> Found:
    """OPENAI_MODEL=gpt-4-32k in .env, or "model": "claude-3-opus-latest" in config.json"""
    yield from _models_in_settings(facts, gone=True)


@more("leaving-model")
def leaving_in_the_settings(facts: Facts) -> Found:
    yield from _models_in_settings(facts, gone=False)


def _models_in_settings(facts: Facts, gone: bool) -> Found:
    folders = {Path(m.name).resolve().parent for m in facts.project.modules} if facts.project.folders else set()
    if not folders or any(_ELSEWHERE.search(name) for m in facts.project.modules for name in m.imports):
        return
    today = date.today()
    for file in sorted(f for folder in folders for f in folder.iterdir() if _SETTINGS.fullmatch(f.name)):
        try:
            if not file.is_file() or file.stat().st_size > 100_000:
                continue
            page = _page(facts, file)
        except OSError:
            continue
        text = "\n".join(page.lines)
        if _ELSEWHERE.search(text) or not file.name.startswith(".env") and not _is_read(facts, file.name):
            continue
        for match in _A_MODEL.finditer(text):
            day, new = ENDINGS.get(plain(match[2]), (None, ""))
            if day is None or (day <= today) != gone or (day - today).days > _SOON:
                continue
            if file.name.startswith(".env") and not _is_read(facts, match[1]):
                continue
            number = text.count("\n", 0, match.start(2)) + 1
            # Only this piece of the line is ever shown, because there may be a key next to it.
            shown = Module(page.name, ast.Module([], []), [""] * (number - 1) + [f"{match[1]}: {match[2]}"], page=file)
            start = len(text[text.rfind("\n", 0, match.start(2)) + 1:match.start(2)].encode())
            maker = match[2][:-len(plain(match[2]))]
            place = Change(shown, (number, start), (number, start + len(match[2])), maker + new)
            yield (
                shown, ast.Pass(lineno=number, col_offset=0),
                f"The model `{match[2]}` is gone" if gone else f"The model `{match[2]}` stops working on {_day(day)}",
                f"It was switched off on {_day(day)}, so every request for it fails." if gone else
                "From that day on, every request for it fails, and so does your agent.",
                _swap(facts, match[2], new),
                (place,) if gone and _is_plain(page) and not _PRIVATE.search(text) and (
                    "Then run your agent once" in _swap(facts, match[2], new)
                ) else (),
            )


def _is_read(facts: Facts, name: str) -> bool:
    """Does the code name this file, or this name from .env?"""
    return name in facts.strings or any(
        isinstance(n.target, ast.Name) and n.target.id.lower() == name.lower()
        for m in facts.project.modules if "pydantic_settings" in m.imports for n in m.of(ast.AnnAssign)
    )


# ---------------------------------------------------------------- .env

_A_KEY = re.compile(r"^\s*(export\s+)?\w*(KEY|TOKEN|SECRET|PASSWORD)\w*\s*=\s*['\"]?[^\s'\"#]{8,}", re.M | re.I)


@rule("keys-in-git", "risky", "Your keys are about to end up on GitHub, or they are there already.")
def keys_in_git(facts: Facts) -> Found:
    """A .env file with keys, and no line for it in .gitignore"""
    seen: set[Path] = set()
    for module in facts.project.modules if facts.project.folders else ():
        folders = _above(facts, module)
        if not (folders[-1] / ".git").exists():
            continue
        for folder in folders:
            file = folder / ".env"
            if file in seen or not file.is_file():
                continue
            seen.add(file)
            try:
                text = file.read_text(encoding="utf-8", errors="replace")
                if not _A_KEY.search(text) or "botcheckup: ignore[keys-in-git]" in text:
                    continue
                kept, left_out = _in_git(folders[-1], file), _left_out(facts, folders[-1], file)
                ways = [place / ".gitignore" for place in folders[folders.index(folder):]]
                ignore = _page(facts, next(filter(facts.project.has, ways), ways[-1]))
            except OSError:
                continue
            page = Module(_shown(facts, file), ast.Module([], []), [])  # without its lines, so no key is ever shown
            whole = ast.Pass(lineno=0, col_offset=0)
            if kept:
                yield (
                    page, whole, "This file with your keys is in Git",
                    "Whoever can see the project can use them, and you pay. Deleting the file isn't enough, because "
                    "Git keeps the older versions. Bots search GitHub for keys all the time.",
                    f"Run `git rm --cached {file.name}`, and put a line with `.env` in `.gitignore`. If you have "
                    "pushed it already, make new keys too.",
                )
            elif not left_out:
                there = ignore.page and facts.project.has(ignore.page)
                yield (
                    page, whole, "Git doesn't know that this file is private",
                    "It holds your keys, and the next `git add .` takes it along. Once it's on GitHub, whoever finds "
                    "them can use them, and you pay. Bots search for keys all the time.",
                    f"Put a line with `.env` in `{ignore.name}`." + ("" if there else " Make that file first."),
                    _at_the_end(ignore, [".env"]),
                )


def _in_git(top: Path, file: Path) -> bool:
    """Is it in the list of files that Git keeps? Before each name, the list says how long it is."""
    index = top / ".git" / "index"
    name = file.relative_to(top).as_posix().encode()
    return index.is_file() and len(name).to_bytes(2, "big") + name + b"\0" in index.read_bytes()


def _left_out(facts: Facts, top: Path, file: Path) -> bool:
    """Does Git ignore this file?"""
    folders = [folder for folder in file.parents if folder == top or top in folder.parents]
    places = [folder / ".gitignore" for folder in reversed(folders)]
    home = Path.home()
    names = (".config/git/ignore", ".gitignore_global", ".gitignore")
    everywhere = [*(home / name for name in names), top / ".git/info/exclude"]
    ignored = False
    for place in [*everywhere, *places]:
        if not facts.project.has(place):
            continue
        for line in facts.project.read(place).splitlines():
            pattern = line.strip()
            keep = pattern.startswith("!")
            pattern = pattern.lstrip("!").rstrip("/")
            name = file.relative_to(place.parent).as_posix() if place in places else file.name
            if pattern and not pattern.startswith("#") and (
                fnmatch.fnmatch(file.name, pattern.removeprefix("**/")) if "/" not in pattern.removeprefix("**/") else
                fnmatch.fnmatch(name, pattern.lstrip("/"))
            ):
                ignored = not keep
    return ignored
