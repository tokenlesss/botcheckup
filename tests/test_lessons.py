"""`botcheckup explain`: the code before must be caught, and the code after must come out clean."""

from __future__ import annotations

import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from botcheckup import check, check_source
from botcheckup._cli import main
from botcheckup._lessons import LESSONS, Lesson, page
from botcheckup._rules import RULES


def test_every_check_has_a_lesson() -> None:
    assert set(LESSONS) == set(RULES)


@pytest.mark.usefixtures("today")
@pytest.mark.parametrize("name", LESSONS)
def test_before_is_caught_and_after_is_clean(name: str, tmp_path: Path) -> None:
    lesson = LESSONS[name]
    before, after = (_found(lesson, code, file, tmp_path) for code, file in zip((lesson.before, lesson.after), lesson.files))
    assert name in before and name not in after
    assert before - {name} <= {"cut-off-reply"} and after <= {"cut-off-reply"}  # that one is only a tip


def _found(lesson: Lesson, code: str, file: str, folder: Path) -> set[str]:
    if not lesson.beside:
        return {f.rule for f in check_source(lesson.whole(code), file).findings}
    (folder / ".git").mkdir(exist_ok=True)
    (folder / ".env").write_text("OPENAI_API_KEY=not-a-real-one\n", encoding="utf-8")
    (folder / ".gitignore").write_text(".env\n", encoding="utf-8")
    (folder / lesson.other).write_text(lesson.beside, encoding="utf-8")
    (folder / file).write_text(textwrap.dedent(code), encoding="utf-8")
    return {f.rule for f in check(folder).findings}


@pytest.mark.parametrize("name", [name for name in LESSONS if not LESSONS[name].beside])
def test_the_code_is_python(name: str) -> None:
    lesson = LESSONS[name]
    for code in (lesson.before, lesson.after):
        compile(lesson.whole(code), name, "exec")


def test_the_page_is_up_to_date() -> None:
    file = Path(__file__).parent.parent / "docs" / "mistakes.md"
    assert file.read_text(encoding="utf-8") == page(), "run: python -m botcheckup._lessons > docs/mistakes.md"


def test_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["explain", "tool-crash"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("tool-crash (breaks)") and out.index("Before:") < out.index("except Exception as error:")
    assert main(["explain"]) == 0
    assert "vague-tool" in capsys.readouterr().out
    assert main(["explain", "nonsense"]) == 2
    out, err = capsys.readouterr()
    assert "no check called 'nonsense'" in err and "mean" not in err and not out
    assert main(["explain", "Tool_mismach"]) == 2
    assert "Did you mean `botcheckup explain tool-mismatch`?" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="there it's another error")
@pytest.mark.parametrize("way", [["explain"], ["--rules"], [str(Path(__file__).parents[1] / "examples")]])
def test_somebody_stops_reading(way: list[str]) -> None:
    """Such as `botcheckup | head -1`."""
    start = [sys.executable, "-u", "-m", "botcheckup", *way]
    with subprocess.Popen(start, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as command:
        assert command.stdout and command.stderr
        assert command.stdout.readline()
        command.stdout.close()
        assert command.stderr.read() == ""


def test_the_readme_lists_every_rule_under_its_level() -> None:
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    title = {"breaks": "These break your agent", "costs": "These cost money", "risky": "These are risky", "tip": "These are tips"}
    for level, words in title.items():
        part = readme.split(f"### {words}\n")[1].split("\n##")[0]
        assert set(re.findall(r"^\| `([a-z-]+)` \|", part, re.M)) == {r.name for r in RULES.values() if r.level == level}
    assert f"It knows {len(RULES)} kinds of mistakes." in readme
