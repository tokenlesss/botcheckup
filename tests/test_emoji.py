"""Answers that go into a file: the first emoji stops them on Windows."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from botcheckup import check_source
from botcheckup._repair import repair

ASK = '''import csv, json
from pathlib import Path
from openai import OpenAI

client = OpenAI()
history = []
question = "Hi!"
reply = client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": question}])
answer = reply.choices[0].message.content
'''


def lines(code: str) -> list[int]:
    return [f.line - ASK.count("\n") for f in check_source(ASK + code).findings if f.rule == "emoji-crash"]


@pytest.mark.parametrize("code", [
    'with open("a.txt", "w") as f:\n    f.write(answer)\n',
    'with open("a.txt", "a") as f:\n    f.write(f"You: {question}\\nBot: {answer}\\n")\n',
    'with open("a.txt", mode="w") as f:\n    f.write(question + "\\n" + answer)\n',
    'with open("a.txt", "w") as f:\n    print(question, answer, file=f)\n',
    'f = open("a.txt", "w")\nf.write(answer)\nf.close()\n',
    'open("a.txt", "w").write(answer)\n',
    'Path("a.txt").write_text(answer)\n',
    'with Path("a.txt").open("w") as f:\n    f.write(answer.strip())\n',
    'folder = Path("out")\nwith (folder / "a.txt").open("w") as f:\n    f.write(answer)\n',
    'with open("a.csv", "w", newline="") as f:\n    writer = csv.writer(f)\n    writer.writerow([question, answer])\n',
    'with open("a.json", "w") as f:\n    json.dump({"q": question, "a": answer}, f, ensure_ascii=False)\n',
    'with open("a.json", "w") as f:\n    f.write(json.dumps([answer], ensure_ascii=False))\n',
    'history.append({"role": "assistant", "content": answer})\nwith open("a.json", "w") as f:\n'
    '    json.dump(history, f, ensure_ascii=False, indent=2)\n',
    'parts = []\nparts.append(answer)\nwith open("a.txt", "w") as f:\n    f.write("\\n".join(parts))\n',
])
def test_an_answer_in_a_file(code: str) -> None:
    assert len(lines(code)) == 1
    assert "emoji-crash" not in {f.rule for f in check_source(ASK + code.replace('"w"', '"w", encoding="utf-8"').replace(
        '"a")', '"a", encoding="utf-8")').replace("write_text(answer", 'write_text(answer, encoding="utf-8"')).findings}


@pytest.mark.parametrize("code", [
    'with open("a.json", "w") as f:\n    json.dump({"a": answer}, f)\n',  # writes an emoji as \\ud83d
    'with open("a.json", "w") as f:\n    f.write(json.dumps([answer]))\n',
    'with open("a.txt", "wb") as f:\n    f.write(answer.encode())\n',
    'with open("a.txt", "w") as f:\n    f.write("done")\n',
    'with open("a.txt", "w") as f:\n    f.write(str(len(answer)))\n',
    'with open("a.txt", "w", -1, "utf-8") as f:\n    f.write(answer)\n',
    'Path("a.txt").write_text(answer, "utf-8")\n',
    'import sys\nsys.stdout.write(answer)\nprint(answer)\nprint(answer, file=sys.stderr)\n',
    'from codecs import open\nwith open("a.txt", "w") as f:\n    f.write(answer)\n',
    'mode = input()\nwith open("a.txt", mode) as f:\n    f.write(answer)\n',
    'with store.open("w") as f:\n    f.write(answer)\n',
    'options = {}\nwith open("a.txt", "w", **options) as f:\n    f.write(answer)\n',
])
def test_these_are_fine(code: str) -> None:
    assert lines(code) == []


def test_a_tool_that_writes_what_the_model_says(tmp_path: Path) -> None:
    code = '''from langchain.tools import tool

@tool
def write_file(path: str, content: str) -> str:
    """Write a text to a file in the project's folder, such as notes.txt."""
    with open(path, "w") as f:
        f.write(content)
    return "Saved."

@tool
def read_file(path: str) -> str:
    """Read a file in the project's folder, such as notes.txt."""
    with open(path) as f:
        return f.read()
'''
    found = [f for f in check_source(code).findings if f.rule == "emoji-crash"]
    assert [(f.line, f.title) for f in found] == [(6, "An emoji from the model stops this on Windows")]
    assert "emoji-crash" not in {f.rule for f in check_source(code.replace("@tool\n", "")).findings}
    program = tmp_path / "agent.py"
    program.write_text(code)
    repair([str(tmp_path)], write=True)
    after = program.read_text(encoding="utf-8")
    assert 'open(path, "w", encoding="utf-8")' in after and 'open(path, encoding="utf-8")' in after


def test_two_files_with_one_name_and_only_one_is_wrong() -> None:
    code = ('with open("a.txt", "w", encoding="utf-8") as f:\n    f.write(answer)\n'
            'with open("b.txt", "w") as f:\n    f.write("done")\n')
    assert lines(code) == []
    assert lines(code.replace('"done"', "answer")) == [3]


def test_the_fix_changes_every_place_that_opens_the_file(tmp_path: Path) -> None:
    program = tmp_path / "agent.py"
    program.write_text(ASK + 'with open("a.txt", "w") as f:\n    f.write(answer)\nprint(open("a.txt").read())\nopen("b.txt")\n')
    repair([str(tmp_path)], write=True)
    after = program.read_text(encoding="utf-8")
    assert 'open("a.txt", "w", encoding="utf-8")' in after and 'print(open("a.txt", encoding="utf-8").read())' in after
    assert after.endswith('open("b.txt")\n')


def test_a_path_is_only_changed_when_nothing_reads_it_the_old_way(tmp_path: Path) -> None:
    program = tmp_path / "agent.py"
    program.write_text(ASK + 'Path("a.txt").write_text(answer)\n')
    repair([str(tmp_path)], write=True)
    assert program.read_text(encoding="utf-8").endswith('Path("a.txt").write_text(answer, encoding="utf-8")\n')
    program.write_text(ASK + 'Path("a.txt").write_text(answer)\nprint(Path("a.txt").read_text())\n')
    repair([str(tmp_path)], write=True)
    assert "utf-8" not in program.read_text(encoding="utf-8")


def test_what_an_old_windows_does_with_an_emoji() -> None:
    with pytest.raises(UnicodeEncodeError):
        io.TextIOWrapper(io.BytesIO(), encoding="cp1252").write("Hi 🙂")
