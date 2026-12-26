from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

import botcheckup
from botcheckup import _rules, _usage
from botcheckup._cli import main
from botcheckup._rules import RULES

EXAMPLES = Path(__file__).parent.parent / "examples"


def test_the_sick_example() -> None:
    report = botcheckup.check(EXAMPLES / "sick_agent.py")
    assert {f.rule for f in report.findings} == {
        "tool-mismatch", "vague-tool", "runs-anything", "tool-can-hang", "endless-loop", "cut-off-reply",
        "only-first-tool", "tool-crash", "reply-not-saved", "first-block-text",
    }
    assert not report.healthy


def test_the_healthy_example() -> None:
    report = botcheckup.check(EXAMPLES / "healthy_agent.py")
    assert report.findings == [] and report.healthy
    assert (report.loops, report.tools) == (1, 2)


def test_tools_and_loop_in_different_files(tmp_path: Path) -> None:
    source = (EXAMPLES / "sick_agent.py").read_text()
    cut = source.index("messages = [")
    (tmp_path / "tools.py").write_text(source[:cut])
    (tmp_path / "main.py").write_text("from tools import *\n" + source[cut:])
    rules = {f.rule for f in botcheckup.check(tmp_path).findings}
    assert {"tool-mismatch", "tool-crash", "reply-not-saved"} <= rules


def test_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(EXAMPLES / "sick_agent.py")]) == 1
    out = capsys.readouterr().out
    assert "This loop has no step limit" in out and "botcheckup --for-agent" in out
    assert main([str(EXAMPLES / "healthy_agent.py")]) == 0
    assert "Nothing wrong that I can see" in capsys.readouterr().out


def test_next_to_the_code_on_github(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "a,b.py").write_text("from openai import OpenAI\nclient = OpenAI()\nwhile True:\n"
                                     "    print(client.responses.create(model='dall-e-2', input='100%').output_text)\n")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".env").write_text("OPENAI_API_KEY=not-a-real-one\n")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    assert main(["--github"]) == 1
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("::")]
    assert len(lines) == len(botcheckup.check(".").findings) >= 3
    assert any(line.startswith("::error file=a%2Cb.py,line=4,title=") for line in lines)
    assert any(line.startswith("::warning file=.env,title=Git doesn't know that this file is private::It holds") for line in lines)
    assert all(line.count("%0AFix: ") == line.count("%0AMore: botcheckup explain ") == 1 for line in lines)


def test_nothing_to_show_on_github(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "app.py").write_text("print('hi')\n")
    main(["--github", str(tmp_path)])
    assert "::" not in capsys.readouterr().out


def test_json_and_agent_output(capsys: pytest.CaptureFixture[str]) -> None:
    main(["--json", str(EXAMPLES / "sick_agent.py")])
    data = json.loads(capsys.readouterr().out)
    assert data["healthy"] is False and data["loops"] == 1
    assert set(data["findings"][0]) == {"rule", "level", "file", "line", "title", "why", "fix", "code", "fixable"}
    main(["--for-agent", str(EXAMPLES / "sick_agent.py")])
    text = capsys.readouterr().out
    assert text.startswith("# Fix these problems") and "`tool-mismatch`" in text


def test_rules_option(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--rules"]) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in RULES)


def test_missing_path(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["no_such_file.py"]) == 2
    assert "no_such_file.py" in capsys.readouterr().err


def test_no_agent_is_not_called_healthy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "a.py").write_text("print('hi')\n")
    assert main([str(tmp_path)]) == 0
    assert "No agent found" in capsys.readouterr().out
    assert not botcheckup.check(tmp_path).healthy


def test_a_file_that_cannot_be_read_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "broken.py").write_text("while True\n    pass\n")
    assert main([str(tmp_path)]) == 2
    out = capsys.readouterr().out
    assert "Could not read" in out and "fix that first" in out and "No agent found" not in out
    (tmp_path / "fine.py").write_text("print('hi')\n")
    assert main([str(tmp_path)]) == 2
    assert "No agent found" in capsys.readouterr().out


def test_a_folder_without_python_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "test_agent.py").write_text("print('hi')\n")
    for way in ([], ["--for-agent"]):
        assert main([str(tmp_path), *way]) == 2
        assert "Go to the folder of your project first" in capsys.readouterr().out


def test_code_is_never_run(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    (tmp_path / "a.py").write_text(f"open({str(marker)!r}, 'w').write('x')\n")
    botcheckup.check(tmp_path)
    assert not marker.exists()


def test_environments_and_tests_are_skipped(tmp_path: Path) -> None:
    for folder in ("venv", ".venv", "tests", "odd_env"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "a.py").write_text("agent = X(max_turns=None)\n")
    (tmp_path / "odd_env" / "pyvenv.cfg").write_text("")
    assert botcheckup.check(tmp_path).findings == []


def test_ignore_comment() -> None:
    line = "agent = X(max_turns=None)"
    assert botcheckup.check_source(line).findings
    assert not botcheckup.check_source(line + "  # botcheckup: ignore").findings
    assert not botcheckup.check_source(line + "  # botcheckup: ignore[endless-loop]").findings
    assert botcheckup.check_source(line + "  # botcheckup: ignore[tool-crash]").findings


def test_notebook(tmp_path: Path) -> None:
    cells = [
        {"cell_type": "markdown", "source": ["# hi"]},
        {"cell_type": "code", "source": ["!pip install anthropic\n", "%time\n", "x = 1"]},
        {"cell_type": "code", "source": "y = 2\nagent = X(max_turns=None)"},
    ]
    (tmp_path / "n.ipynb").write_text(json.dumps({"cells": cells}))
    found = botcheckup.check(tmp_path).findings
    assert len(found) == 1 and found[0].file.endswith("n.ipynb cell 3") and found[0].line == 2


def test_usage_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    for name in ("CI", "DO_NOT_TRACK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    main([str(EXAMPLES / "sick_agent.py")])
    assert not (tmp_path / "botcheckup").exists()  # off until someone says yes
    monkeypatch.setattr(_usage, "_someone_is_there", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert main(["usage", "on"]) == 0
    main(["--json", str(EXAMPLES / "sick_agent.py")])
    main([str(EXAMPLES / "healthy_agent.py")])
    capsys.readouterr()
    assert main(["usage"]) == 0
    shown = capsys.readouterr().out
    counts = json.loads(shown[shown.index("{"):shown.rindex("}") + 1])["counts"]
    assert (counts["checkups"], counts["json"], counts["clean"], counts["tool-mismatch"]) == (2, 1, 1, 1)
    assert "sick_agent" not in shown
    assert main(["usage", "off"]) == 0 and not (tmp_path / "botcheckup" / "usage").exists()


def test_every_rule_can_be_counted() -> None:
    names = {name: words for name, words in _usage.COUNTS.items() if name in RULES}
    assert names == {rule.name: f"checkups that found: {rule.summary}" for rule in RULES.values()}


def test_a_check_that_stops_halfway_leaves_the_others_alone(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def broken(facts: object) -> list[object]:
        raise KeyError("piece")

    monkeypatch.setattr(_rules, "STOP_AT_A_MISTAKE", False)
    monkeypatch.setitem(RULES, "wrong-reply", replace(RULES["wrong-reply"], run=broken))
    source = 'import openai\nopenai.ChatCompletion.create(model="m", messages=[])\n'
    report = botcheckup.check_source(source)
    assert report.unfinished == report.to_dict()["unfinished"] == ["wrong-reply"]
    assert "old-code" in [f.rule for f in report.findings] and not report.healthy
    for text in (report.to_text(), report.to_agent()):
        assert "made a mistake of its own, and couldn't finish: wrong-reply" in text
    (tmp_path / "fine.py").write_text("import openai\nopenai.OpenAI().responses.create(model='gpt-6-luna', input='Hi')")
    assert main([str(tmp_path)]) == 2
    assert "Nothing else wrong that I can see" in capsys.readouterr().out
