"""The files around the code: .env and requirements.txt."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from botcheckup import Finding, check, check_source
from botcheckup._cli import main

CALL = "from openai import OpenAI\nclient = OpenAI()\nprint(client.responses.create(model='gpt-6-luna', input='Hi').output_text)\n"
KEYS = "OPENAI_API_KEY='sk-not-a-real-one'\n"


def of(rule: str, folder: Path) -> list[Finding]:
    return [f for f in check(folder).findings if f.rule == rule]


# ---- requirements.txt

@pytest.mark.parametrize("code, asked, titles", [
    ("import requests\n", "openai\n", ["`requirements.txt` lacks `requests`"]),
    ("from bs4 import BeautifulSoup\nimport yaml\n", "openai>=2\n",
     ["`requirements.txt` lacks `beautifulsoup4` and `pyyaml`"]),
    ("from dotenv import load_dotenv\n", "openai\n", ["`requirements.txt` lacks `python-dotenv`"]),
    ("from dotenv import load_dotenv\n", "openai\npython_dotenv==1.1.0  # for the key\n", []),
    ("from dotenv import load_dotenv\n", "OpenAI[voice_helpers]>=2; python_version > '3.9'\ndotenv\n", []),
    ("import pydantic\n", "openai\n", []),  # openai brings it along
    ("import httpx\n", "openai\n", ["`requirements.txt` lacks `httpx`"]),  # it uses httpx2 now
    ("import httpx\n", "openai==1.99.0\n", []),
    ("import httpx\n", "openai\nollama\n", []),
    ("import pandas\n", "openai\nstreamlit\n", []),
    ("import requests\n", "openai\nsome-package-i-dont-know\n", []),  # it may bring it along
    ("from dotenv import load_dotenv\n", "openai\nmy-agent-kit\n", []),
    ("from dotenv import load_dotenv\n", "openai\nstreamlit-option-menu\n", ["`requirements.txt` lacks `python-dotenv`"]),
    ("import requests\n", "-r more.txt\nopenai\n", []),
    ("import requests\n", "openai\ngit+https://github.com/someone/something\n", []),
    ("try:\n    import requests\nexcept ImportError:\n    requests = None\n", "openai\n", []),
    ("def page():\n    import requests\n", "openai\n", []),
    ("import something_else\n", "openai\n", []),
    ("import requests\n", "# nothing in here yet\n", []),
    ("import json\n", "openai\njson\n", ["`json` comes with Python"]),
    ("import cv2\n", "openai\ncv2\n", ["The package isn't called `cv2`"]),
    ("import telegram\n", "openai\ntelegram\n", ["`telegram` is a package by somebody else"]),
    ("from telegram import Update\n", "openai\npython-telegram-bot\n", []),
    ("from google import genai\n", "openai\ngenai\n", ["`genai` is a package by somebody else"]),
    ("from google import genai\n", "openai\ngoogle-genai\n", []),
    ("from agents import Agent\n", "openai-agents\n", []),
])
def test_requirements(tmp_path: Path, code: str, asked: str, titles: list[str]) -> None:
    (tmp_path / "app.py").write_text(code + CALL, encoding="utf-8")
    (tmp_path / "requirements.txt").write_text(asked, encoding="utf-8")
    found = of("wrong-package-list", tmp_path)
    assert [f.title.replace(tmp_path.resolve().as_posix() + "/", "") for f in found] == titles


def test_a_file_of_ones_own_isnt_a_package(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("import requests\nimport github\n" + CALL, encoding="utf-8")
    (tmp_path / "requests.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "github").mkdir()
    (tmp_path / "github" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("openai\n", encoding="utf-8")
    assert of("wrong-package-list", tmp_path) == []


def test_another_file_says_what_it_needs(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("import requests\n" + CALL, encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("openai\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    assert of("wrong-package-list", tmp_path) == []


def test_the_nearest_list_counts(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    for name, asked in (("bot", "openai\nrequests\n"), ("web", "openai\n")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "app.py").write_text("import requests\n" + CALL, encoding="utf-8")
        (tmp_path / name / "requirements.txt").write_text(asked, encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("openai\n", encoding="utf-8")
    assert [Path(f.file).parent.name for f in of("wrong-package-list", tmp_path)] == ["web"]


def test_the_place_is_the_line_in_the_list(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("import json\n" + CALL, encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("openai\n\njson\n", encoding="utf-8")
    [found] = of("wrong-package-list", tmp_path)
    assert (Path(found.file).name, found.line, found.code) == ("requirements.txt", 3, "json")


# ---- .env

def project(folder: Path, ignored: str | None = None, keys: str = KEYS) -> None:
    (folder / ".git").mkdir()
    (folder / "app.py").write_text(CALL, encoding="utf-8")
    (folder / ".env").write_text(keys, encoding="utf-8")
    if ignored is not None:
        (folder / ".gitignore").write_text(ignored, encoding="utf-8")


@pytest.fixture(autouse=True)
def nothing_at_home(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """The computer that runs the tests may leave out .env files everywhere."""
    home = str(tmp_path_factory.mktemp("home"))
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)


@pytest.mark.parametrize("ignored, found", [
    (None, True), ("", True), ("__pycache__/\n*.log\n", True), ("# .env\n", True), (".env\n!.env\n", True),
    (".env.local\n", True), ("venv/\nenv/\n", True), ("sub/.env\n", True),
    (".env\n", False), ("/.env\n", False), ("*.env\n", False), (".env*\n!.env.example\n", False), ("**/.env\n", False),
    (".env  \n", False), (".*\n", False),
])
def test_a_file_with_keys_that_git_takes_along(tmp_path: Path, ignored: str | None, found: bool) -> None:
    project(tmp_path, ignored)
    assert [f.title for f in of("keys-in-git", tmp_path)] == ["Git doesn't know that this file is private"] * found


@pytest.mark.parametrize("keys", [
    "", "DEBUG=true\nPORT=8000\n", "OPENAI_API_KEY=\n", "OPENAI_API_KEY=''\n", "# OPENAI_API_KEY=sk-not-a-real-one\n",
])
def test_no_keys_in_there(tmp_path: Path, keys: str) -> None:
    project(tmp_path, keys=keys)
    assert of("keys-in-git", tmp_path) == []


def test_left_in_git_on_purpose(tmp_path: Path) -> None:
    project(tmp_path, keys=KEYS + "# botcheckup: ignore[keys-in-git]\n")
    assert of("keys-in-git", tmp_path) == []


def test_without_git_it_stays_here(tmp_path: Path) -> None:
    project(tmp_path)
    (tmp_path / ".git").rmdir()
    assert of("keys-in-git", tmp_path) == []


def test_ignored_everywhere(tmp_path: Path) -> None:
    project(tmp_path)
    (Path.home() / ".gitignore_global").write_text(".env\n", encoding="utf-8")
    assert of("keys-in-git", tmp_path) == []


def test_ignored_in_the_folder_above(tmp_path: Path) -> None:
    (tmp_path / "bot").mkdir()
    project(tmp_path / "bot")
    (tmp_path / "bot" / ".git").rename(tmp_path / ".git")
    assert len(of("keys-in-git", tmp_path)) == 1
    (tmp_path / ".gitignore").write_text(".env\n", encoding="utf-8")
    assert of("keys-in-git", tmp_path) == of("keys-in-git", tmp_path / "bot") == []


@pytest.mark.parametrize("folder", [".", "bot"])
def test_git_has_it_already(tmp_path: Path, folder: str) -> None:
    place = tmp_path / folder
    place.mkdir(exist_ok=True)
    try:
        subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("needs git")
    (place / "app.py").write_text(CALL, encoding="utf-8")
    (place / ".env").write_text(KEYS, encoding="utf-8")
    (tmp_path / ".gitignore").write_text(".env\n", encoding="utf-8")
    assert of("keys-in-git", tmp_path) == []
    subprocess.run(["git", "-C", str(place), "add", "-f", ".env"], check=True, capture_output=True)
    [found] = of("keys-in-git", tmp_path)
    assert found.title == "This file with your keys is in Git" and "git rm --cached" in found.fix


def test_the_keys_are_never_shown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    project(tmp_path)
    for more in ([], ["--for-agent"], ["--json"], ["--diff"]):
        main([str(tmp_path), *more])
    out = capsys.readouterr().out
    assert "keys-in-git" in out and "not-a-real-one" not in out


def test_code_in_memory_has_no_files_around_it() -> None:
    assert {f.rule for f in check_source("import requests\n" + CALL).findings}.isdisjoint({"keys-in-git", "wrong-package-list"})


# ---- what --fix makes of them

@pytest.mark.parametrize("code, before, after", [
    ("import requests\n", "openai\n", "openai\nrequests\n"),
    ("import requests, telegram\n", "openai", "openai\npython-telegram-bot\nrequests\n"),
    ("import requests\n", "openai\r\npandas\r\n", "openai\r\npandas\r\nrequests\r\n"),
    ("import json\n", "json\nopenai\n", "openai\n"),
    ("import json\n", "openai\njson", "openai\n"),
    ("import json\nimport requests\n", "openai\njson\nre\n", "openai\nrequests\n"),
    ("import telegram\n", "openai\n  telegram==0.0.1  # the bot\n", "openai\n  python-telegram-bot  # the bot\n"),
    ("import telegram\n", "telegram ; python_version > '3.9'\nopenai\n",
     "python-telegram-bot ; python_version > '3.9'\nopenai\n"),
    ("import telegram\n", "openai\ntelegram\npython-telegram-bot\n", "openai\npython-telegram-bot\n"),
    ("import cv2\n", "\ufeffcv2\nopenai\n", "\ufeffopencv-python\nopenai\n"),
    ("import requests\n", "\ufeffopenai\n", "\ufeffopenai\nrequests\n"),
    ("import requests\n", "# für später\nopenai", "# für später\nopenai\nrequests\n"),
])
def test_the_list_after_a_fix(tmp_path: Path, code: str, before: str, after: str) -> None:
    (tmp_path / "app.py").write_text(code + CALL, encoding="utf-8")
    (tmp_path / "requirements.txt").write_bytes(before.encode())
    main(["--diff", str(tmp_path)])
    assert (tmp_path / "requirements.txt").read_bytes() == before.encode()
    main(["--fix", str(tmp_path)])
    assert (tmp_path / "requirements.txt").read_bytes().decode() == after
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == code + CALL
    assert of("wrong-package-list", tmp_path) == []


@pytest.mark.parametrize("coding", ["utf-16", "cp1252"])
def test_a_list_in_another_encoding_is_read_and_left_alone(tmp_path: Path, coding: str) -> None:
    (tmp_path / "app.py").write_text("import requests\n" + CALL, encoding="utf-8")
    (tmp_path / "requirements.txt").write_bytes("# für später\nopenai\n".encode(coding))
    [found] = of("wrong-package-list", tmp_path)
    assert "lacks `requests`" in found.title and not found.fixable


@pytest.mark.parametrize("before, after", [
    (None, ".env\n"), ("", ".env\n"), ("venv/\n", "venv/\n.env\n"), ("venv/", "venv/\n.env\n"),
    ("venv/\r\n", "venv/\r\n.env\r\n"),
])
def test_git_leaves_the_keys_out_after_a_fix(tmp_path: Path, before: str | None, after: str) -> None:
    project(tmp_path)
    if before is not None:
        (tmp_path / ".gitignore").write_bytes(before.encode())
    main(["--diff", str(tmp_path)])
    assert (tmp_path / ".gitignore").exists() == (before is not None)
    main(["--fix", str(tmp_path)])
    assert (tmp_path / ".gitignore").read_bytes() == after.encode()
    assert (tmp_path / ".env").read_text(encoding="utf-8") == KEYS
    assert of("keys-in-git", tmp_path) == []


def test_the_nearest_gitignore_gets_the_line(tmp_path: Path) -> None:
    (tmp_path / "bot").mkdir()
    project(tmp_path / "bot")
    (tmp_path / "bot" / ".git").rename(tmp_path / ".git")
    (tmp_path / ".gitignore").write_text("venv/\n", encoding="utf-8")
    main(["--fix", str(tmp_path)])
    assert (tmp_path / ".gitignore").read_text(encoding="utf-8") == "venv/\n.env\n"
    assert not (tmp_path / "bot" / ".gitignore").exists()


def test_the_changes_say_what_they_are_for(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    project(tmp_path)
    (tmp_path / "app.py").write_text("import requests\n" + CALL, encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("openai\n", encoding="utf-8")
    main(["--fix", str(tmp_path)])
    out = capsys.readouterr().out
    assert "requirements.txt: fixed" in out and "lacks `requests`" in out and "+requests" in out
    assert ".gitignore: fixed" in out and "Git doesn't know that this file is private" in out and "+.env" in out
    assert "not-a-real-one" not in out
