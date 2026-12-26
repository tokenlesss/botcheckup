"""Tools that work with a database, files or tables. The database parts are run here too, because Python has SQLite."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

import pytest

from botcheckup import check_source
from botcheckup._lessons import LESSONS

AGENT = """import json, os, shutil, sqlite3
from pathlib import Path
from openai import OpenAI

client = OpenAI()
%s

TOOLS = [{"type": "function", "name": "%s", "description": "Do this for the shop, and say how it went.",
          "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}]
"""


def of(name: str, source: str) -> list[Any]:
    return [f for f in check_source(source).findings if f.rule == name]


def tool(code: str) -> str:
    return AGENT % (code, code.rpartition("def ")[2].partition("(")[0])


# ---- a database that was opened in another thread

OPEN = "import sqlite3\ndb = sqlite3.connect('chat.db')\ncursor = db.cursor()\n"
SAVE = "    db.execute('INSERT INTO chat VALUES (?)', (text,))\n    db.commit()\n    return 'Saved'\n"
FLASK = "from flask import Flask\napp = Flask(__name__)\n" + OPEN + "@app.route('/ask')\ndef ask(text):\n" + SAVE
GRADIO = "import gradio as gr\n" + OPEN + "def chat(text, history):\n" + SAVE + "gr.ChatInterface(chat).launch()\n"
CACHED = "import sqlite3\nimport streamlit as st\n@st.cache_resource\ndef database():\n    return sqlite3.connect('chat.db'%s)\n"


@pytest.mark.parametrize("source, stops", [
    (FLASK, True),
    (FLASK.replace("db.execute", "cursor.execute"), True),
    (FLASK.replace("'chat.db'", "':memory:'"), True),
    (FLASK.replace("'chat.db'", "'chat.db', check_same_thread=False"), False),
    (FLASK.replace("def ask(text):\n", "def ask(text):\n    db = sqlite3.connect('chat.db')\n"), False),
    (FLASK.replace("def ask(text)", "def ask(text, db)"), False),
    (FLASK.replace("def ask", "async def ask"), False),
    (FLASK.replace("sqlite3", "psycopg2"), False),
    (FLASK.replace("flask", "fastapi").replace("Flask", "FastAPI").replace("route", "get"), True),
    (FLASK.replace("from flask import Flask", "from fastmcp import FastMCP").replace("Flask", "FastMCP").replace("route", "tool"), True),
    (FLASK.replace("cursor = db", "with sqlite3.connect('chat.db') as db:\n    db.execute('CREATE TABLE chat (text)')\ncursor = db"), True),
    (FLASK.replace("cursor = db", "db = connect_to('chat.db')\ncursor = db"), False),
    (GRADIO, True),
    (GRADIO.replace("gr.ChatInterface(chat).launch()", "chat('Hi', [])"), False),
    (CACHED % "", True),
    (CACHED % ", check_same_thread=False", False),
    (CACHED.replace("@st.cache_resource\n", "") % "", False),
    ("import sqlite3\nimport streamlit as st\nst.session_state.db = sqlite3.connect('chat.db')\n", True),
])
def test_another_thread(source: str, stops: bool) -> None:
    found = of("wrong-thread", source)
    assert bool(found) is stops
    if ":memory:" in source:
        assert found[0].fix == "Write `sqlite3.connect(':memory:', check_same_thread=False)`."


def test_sqlite_only_listens_to_one_thread() -> None:
    said = []

    def use(db: sqlite3.Connection) -> None:
        try:
            db.execute("SELECT 1")
        except sqlite3.ProgrammingError as error:
            said.append(str(error))

    for free in (False, True):
        db = sqlite3.connect(":memory:", check_same_thread=not free)
        other = threading.Thread(target=use, args=(db,))
        other.start()
        other.join()
        db.close()
        assert len(said) == 1


# ---- a change that is never saved

ADD = """def add_note(text):
    db = sqlite3.connect('notes.db')
    db.execute('INSERT INTO notes VALUES (?)', (text,))
    db.close()
    return 'Saved'
"""
GLOBAL = "db = sqlite3.connect('notes.db')\ndef add_note(text):\n    db.execute('INSERT INTO notes VALUES (?)', (text,))\n"


@pytest.mark.parametrize("code, lost", [
    (ADD, True),
    (ADD.replace("    db.execute(", "    cursor = db.cursor()\n    cursor.execute("), True),
    (ADD.replace("    db.close()", "    db.commit()\n    db.close()"), False),
    (ADD.replace("    db.execute", "    with db:\n        db.execute"), False),
    (ADD.replace("INSERT INTO notes VALUES (?)", "SELECT * FROM notes WHERE text = ?"), False),
    (ADD.replace("INSERT INTO notes VALUES (?)", "DELETE FROM notes WHERE text = ?"), True),
    (ADD.replace("'notes.db'", "'notes.db', isolation_level=None"), False),
    (ADD.replace("'notes.db'", "tempfile.mktemp()"), False),
    (ADD.replace("    db.close()", "    finish(db)"), False),
    (ADD.replace("    db.close()\n    return 'Saved'", "    return db"), False),
    (GLOBAL, True),
    (GLOBAL + "def main():\n    add_note('Hi')\n    db.commit()\n", False),
])
def test_a_change_that_is_never_saved(code: str, lost: bool) -> None:
    assert bool(of("not-saved", "import sqlite3\n" + code)) is lost


@pytest.mark.parametrize("name", ["not-saved", "wrong-thread"])
def test_what_is_left_in_the_database(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with sqlite3.connect("notes.db") as db:
        db.execute("CREATE TABLE notes (text)")
    for code, saved in ((LESSONS[name].before, 0), (LESSONS[name].after, 1)):
        names: dict[str, Any] = {"sqlite3": sqlite3, "tool": lambda function: function}
        exec(LESSONS["not-saved"].whole(code), names)

        def use(add: Any = names["add_note"]) -> None:
            with contextlib.suppress(sqlite3.ProgrammingError):
                add("Buy milk")

        if name == "wrong-thread":
            other = threading.Thread(target=use)
            other.start()
            other.join()
        else:
            use()
        assert db.execute("SELECT count(*) FROM notes").fetchone()[0] == saved
    db.close()


# ---- too much freedom

SQL = "def run_sql(text):\n    db = sqlite3.connect('shop.db')\n    return db.execute(text).fetchall()\n"
FIND = "def find(text):\n    db = sqlite3.connect('shop.db')\n    return db.execute(f\"SELECT * FROM shop WHERE name = '{text}'\").fetchall()\n"
DELETE = "def delete_file(text):\n    os.remove(text)\n    return 'Deleted'\n"


@pytest.mark.parametrize("code, title", [
    (SQL, "Tool `run_sql` can delete your whole database"),
    (SQL.replace("sqlite3", "psycopg2"), "Tool `run_sql` can delete your whole database"),
    (SQL.replace("'shop.db'", "'file:shop.db?mode=ro', uri=True"), None),
    (SQL.replace("    db =", "    if not text.lower().startswith('select'):\n        return 'No'\n    db ="), None),
    (SQL.replace("    db =", "    if input(text) != 'y':\n        return 'No'\n    db ="), None),
    (SQL.replace("db.execute(text)", "db.execute('SELECT * FROM shop WHERE name = ?', (text,))"), None),
    (FIND, "An apostrophe breaks this command"),
    (FIND.replace("'{text}'", "{text!r}"), None),
    (FIND.replace("'{text}'", "{len(text)}"), None),
    (DELETE, "Tool `delete_file` can delete any file on your computer"),
    (DELETE.replace("os.remove(text)", "Path(text).unlink()"), "Tool `delete_file` can delete any file on your computer"),
    (DELETE.replace("os.remove", "shutil.rmtree"), "Tool `delete_file` can delete any folder on your computer"),
    (DELETE.replace("    os", "    if not confirm(text):\n        return 'No'\n    os"), None),
    (DELETE.replace("    os", "    if not Path(text).resolve().is_relative_to(FOLDER):\n        return 'No'\n    os"), None),
    (DELETE.replace("os.remove(text)", "os.remove('old.txt')"), None),
])
def test_what_a_tool_may_do(code: str, title: str | None) -> None:
    found = of("runs-anything", tool(code.replace("db = psycopg2", "import psycopg2\n    db = psycopg2")))
    assert [f.title for f in found] == ([title] if title else [])


@pytest.mark.parametrize("before, after", [
    ("f\"SELECT * FROM shop WHERE name = '{text}'\"", '"SELECT * FROM shop WHERE name = ?", (text,)'),
    ("f\"SELECT * FROM shop WHERE name LIKE '%{text}%' LIMIT 5\"",
     '"SELECT * FROM shop WHERE name LIKE ? LIMIT 5", (f"%{text}%",)'),
])
def test_an_apostrophe(before: str, after: str) -> None:
    code = "def find(text):\n    db = sqlite3.connect('shop.db')\n    return db.execute(%s).fetchall()\n"
    found = of("runs-anything", tool(code % before))
    assert found[0].fix == f"Write `db.execute({after})`."
    assert not of("runs-anything", tool(code % after))
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE shop (name)")
    db.execute("INSERT INTO shop VALUES (\"O'Brien\")")
    with pytest.raises(sqlite3.OperationalError):
        eval(f"db.execute({before})", {"db": db, "text": "O'Brien"})
    assert len(eval(f"db.execute({after})", {"db": db, "text": "O'Brien"}).fetchall()) == 1
    db.close()


# ---- a table that's cut off

TABLE = "def sales(text):\n    import pandas as pd\n    table = pd.read_csv('sales.csv')\n    return %s\n"


@pytest.mark.parametrize("value, part", [
    ("table", True),
    ("str(table)", True),
    ("f'Here it is: {table}'", True),
    ("table[table.month == text]", True),
    ("str(table.sort_values('month'))", True),
    ("table[table.month == text].to_csv(index=False)", False),
    ("table.to_string()", False),
    ("str(table.head(3))", False),
    ("str(table.month.sum())", False),
    ("str(table['total'].max())", False),
    ("str(len(table))", False),
])
def test_a_part_of_a_table(value: str, part: bool) -> None:
    assert bool(of("lost-answer", tool(TABLE % value))) is part


def test_what_pandas_shows() -> None:
    pd = pytest.importorskip("pandas")
    table = pd.DataFrame({"text": [f"{n} " + "word " * 20 for n in range(100)]})
    assert len(str(table).splitlines()) == 14 and "..." in str(table)
    assert len(table.to_csv(index=False).splitlines()) == 101
    json.dumps(table.to_csv(index=False))
