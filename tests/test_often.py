"""The errors that people ask about most, and what only works the first time. Each with healthy code that looks like it."""

from __future__ import annotations

from pathlib import Path

import pytest

from botcheckup import check, check_source
from botcheckup._project import Project
from botcheckup._repair import mend, repair

HEAD = '''import asyncio
import os
import sqlite3
from pathlib import Path
from openai import AsyncOpenAI, OpenAI

client = OpenAI()

def ask(prompt):
    return client.responses.create(model="gpt-6-luna", input=prompt).output_text or ""

'''


def of(rule: str, code: str) -> list[str]:
    return [f.title for f in check_source(code).findings if f.rule == rule]


# ---------------------------------------------------------------- the second run

@pytest.mark.parametrize("code, found", [
    ('os.mkdir("answers")\n', "folder"),
    ('os.makedirs("out/answers")\n', "folder"),
    ('Path("answers").mkdir()\n', "folder"),
    ('folder = Path("answers")\nfolder.mkdir(parents=True)\n', "folder"),
    ('def main():\n    os.mkdir("answers")\n    print(ask("Hi"))\nmain()\n', "folder"),
    ('os.makedirs("answers", exist_ok=True)\n', ""),
    ('Path("answers").mkdir(exist_ok=True)\n', ""),
    ('if not os.path.exists("answers"):\n    os.mkdir("answers")\n', ""),
    ('try:\n    os.mkdir("answers")\nexcept FileExistsError:\n    pass\n', ""),
    ('from contextlib import suppress\nwith suppress(FileExistsError):\n    os.mkdir("answers")\n', ""),
    ('import shutil\nshutil.rmtree("answers", ignore_errors=True)\nos.mkdir("answers")\n', ""),
    ('import time\nos.mkdir(f"answers-{time.time()}")\n', ""),
    ('def prepare():\n    os.mkdir("answers")\nif input("New? ") == "yes":\n    prepare()\n', ""),
    ('def prepare():\n    os.mkdir("answers")\n', ""),  # nothing here says when it runs
    ('db = sqlite3.connect("a.db")\ndb.execute("CREATE TABLE a (b TEXT)")\n', "table"),
    ('NAME = "a.db"\ndb = sqlite3.connect(NAME)\nc = db.cursor()\nc.execute("""\n  create table a (b TEXT)""")\n', "table"),
    ('db = sqlite3.connect("a.db")\ndb.execute("CREATE TABLE IF NOT EXISTS a (b TEXT)")\n', ""),
    ('db = sqlite3.connect(":memory:")\ndb.execute("CREATE TABLE a (b TEXT)")\n', ""),
    ('db = sqlite3.connect("a.db")\ndb.execute("DROP TABLE IF EXISTS a")\ndb.execute("CREATE TABLE a (b TEXT)")\n', ""),
    ('db = sqlite3.connect(os.environ["DB"])\ndb.execute("CREATE TABLE a (b TEXT)")\n', ""),
    ('db = sqlite3.connect("a.db")\ntry:\n    db.execute("CREATE TABLE a (b TEXT)")\nexcept sqlite3.OperationalError:\n'
     '    pass\n', ""),
])
def test_what_is_there_already(code: str, found: str) -> None:
    titles = of("second-run", HEAD + code + 'print(ask("Hi"))\n')
    assert [found in title for title in titles] == ([True] if found else [])


@pytest.mark.parametrize("made, call, found", [
    ('chromadb.PersistentClient(path="db")', 'db.create_collection("docs")', True),
    ('chromadb.PersistentClient(path="db")', 'db.create_collection(name="docs")', True),
    ('chromadb.PersistentClient(path="db")', 'db.get_or_create_collection("docs")', False),
    ('chromadb.PersistentClient(path="db")', 'db.create_collection("docs", get_or_create=True)', False),
    ("chromadb.Client()", 'db.create_collection("docs")', False),
    ("chromadb.EphemeralClient()", 'db.create_collection("docs")', False),
])
def test_a_collection_that_is_there(made: str, call: str, found: bool) -> None:
    code = f"import chromadb\n{HEAD}db = {made}\ndocs = {call}\nprint(ask(docs.count()))\n"
    assert of("second-run", code) == (["The second time, this collection is there already"] if found else [])


def test_a_script_that_is_made_to_run_once(tmp_path: Path) -> None:
    code = HEAD + 'db = sqlite3.connect("a.db")\ndb.execute("CREATE TABLE a (b TEXT)")\nprint(ask("Hi"))\n'
    for name, found in (("create_db.py", 0), ("setup.py", 0), ("agent.py", 1)):
        folder = tmp_path / name[:-3]
        folder.mkdir()
        (folder / name).write_text(code, encoding="utf-8")
        assert len([f for f in check(str(folder)).findings if f.rule == "second-run"]) == found, name


ASYNC = '''ai = AsyncOpenAI()

async def answer(q):
    r = await ai.responses.create(model="gpt-6-luna", input=q)
    return r.output_text

'''


@pytest.mark.parametrize("code, found", [
    ('for q in ["a", "b"]:\n    print(asyncio.run(answer(q)))\n', True),
    ('while True:\n    print(asyncio.run(answer(input("> "))))\n', True),
    ('def chat():\n    for q in ["a", "b"]:\n        print(asyncio.run(answer(q)))\nchat()\n', True),
    ('def one(q):\n    return asyncio.run(answer(q))\nfor q in ["a", "b"]:\n    print(one(q))\n', True),
    ('async def twice(q):\n    return await answer(q) + await answer(q)\nfor q in ["a", "b"]:\n'
     '    print(asyncio.run(twice(q)))\n', True),
    ('print(asyncio.run(answer("a")))\n', False),
    ('async def main():\n    for q in ["a", "b"]:\n        print(await answer(q))\nasyncio.run(main())\n', False),
    ('async def new(q):\n    async with AsyncOpenAI() as own:\n'
     '        return await own.responses.create(model="gpt-6-luna", input=q)\nfor q in "ab":\n    asyncio.run(new(q))\n', False),
    ('import nest_asyncio\nnest_asyncio.apply()\nfor q in ["a", "b"]:\n    print(asyncio.run(answer(q)))\n', False),
])
def test_the_second_event_loop(code: str, found: bool) -> None:
    titles = of("second-run", HEAD + ASYNC + code)
    assert titles == (["The second `asyncio.run` finds a closed connection"] if found else [])


# ---------------------------------------------------------------- requirements.txt

@pytest.mark.parametrize("wants, code, title", [
    ("openai==1.40.0\n", "from openai import OpenAI", "`openai` 1.40.0 doesn't work with today's `httpx`"),
    ("openai==1.55.3\n", "from openai import OpenAI", None),
    ("openai==1.40.0\nhttpx==0.27.2\n", "from openai import OpenAI", None),
    ("openai==1.40.0\nhttpx<0.28\n", "from openai import OpenAI", None),
    ("openai==1.40.0\nollama==0.3.3\n", "from openai import OpenAI", None),  # that one holds httpx back
    ("openai>=1.40.0\n", "from openai import OpenAI", None),
    ("openai\n", "from openai import OpenAI", None),
    ("openai==0.28.1\n", "from openai import OpenAI", "The code needs a newer `openai` than 0.28.1"),
    ("openai==0.28.1\n", "import openai", None),
])
def test_versions_that_dont_fit(tmp_path: Path, wants: str, code: str, title: str | None) -> None:
    ask = 'client = OpenAI()\nclient.responses.create(model="gpt-6-luna", input="Hi")\n'
    if code == "import openai":
        ask = 'openai.ChatCompletion.create(model="gpt-6-luna", messages=[{"role": "user", "content": "Hi"}])\n'
    (tmp_path / "agent.py").write_text(f"{code}\n{ask}", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text(wants, encoding="utf-8")
    report = check(str(tmp_path))
    assert [f.title for f in report.findings if f.rule == "wrong-package-list"] == ([title] if title else [])


# ---------------------------------------------------------------- LangChain, LangGraph and Chroma

GRAPH = '''from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-6-luna")

def chat(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"])]}

graph = StateGraph(MessagesState)
graph.add_node("chat", chat)
graph.add_edge(START, "chat")
question = {"messages": [("user", "Hi")]}
'''


@pytest.mark.parametrize("code, found", [
    ("app = graph.compile(checkpointer=InMemorySaver())\nprint(app.invoke(question))\n", True),
    ("memory = InMemorySaver()\napp = graph.compile(checkpointer=memory)\nfor step in app.stream(question):\n    print(step)\n", True),
    ("app = graph.compile()\nprint(app.invoke(question))\n", False),
    ("app = graph.compile(checkpointer=None)\nprint(app.invoke(question))\n", False),
    ('app = graph.compile(checkpointer=InMemorySaver())\nprint(app.invoke(question, {"configurable": {"thread_id": "1"}}))\n', False),
    ('app = graph.compile(checkpointer=InMemorySaver())\nprint(app.invoke(question, config=settings))\n', False),
    ('app = graph.compile(checkpointer=InMemorySaver()).with_config({"configurable": {"thread_id": "1"}})\n'
     "print(app.invoke(question))\n", False),
])
def test_which_conversation(code: str, found: bool) -> None:
    titles = of("wrong-argument", GRAPH + code)
    assert titles == (["The memory doesn't know which conversation this is"] if found else [])


RAG = '''from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

model = OpenAIEmbeddings(model="text-embedding-3-small")
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
text = open("book.txt", encoding="utf-8").read()
'''


@pytest.mark.parametrize("code, title", [
    ('store = FAISS.load_local("index", model)', "LangChain only opens this index when you say it's yours"),
    ('store = FAISS.load_local("index", model, allow_dangerous_deserialization=True)', None),
    ("docs = splitter.split_documents(text)", "`split_documents` wants documents, and gets a text"),
    ('docs = splitter.split_documents(Path("book.txt").read_text())', "`split_documents` wants documents, and gets a text"),
    ("docs = splitter.create_documents([text])\nstore = Chroma.from_documents(docs, model)", None),
    ("store = Chroma.from_documents(splitter.split_text(text), model)", "`from_documents` wants documents, and gets texts"),
    ("parts = splitter.split_text(text)\nstore = Chroma.from_texts(parts, model)", None),
    ("from langchain_text_splitters import MarkdownHeaderTextSplitter\nheads = MarkdownHeaderTextSplitter([('#', 'title')])\n"
     "docs = splitter.split_documents(heads.split_text(text))", None),
    ("docs = splitter.create_documents([text])\nstore = Chroma.from_texts(docs, model)",
     "`from_texts` wants texts, and gets documents"),
    ("docs = loader.load()\nparts = splitter.split_documents(docs)\nstore = FAISS.from_documents(parts, model)", None),
])
def test_texts_and_documents(code: str, title: str | None) -> None:
    assert of("wrong-argument", RAG + code + "\n") == ([title] if title else [])


PROMPT = '''from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-6-luna")
'''


@pytest.mark.parametrize("prompt, call, found", [
    ('ChatPromptTemplate.from_template("{context} {question}")', '(prompt | llm).invoke({"question": "Why?"})', True),
    ('ChatPromptTemplate.from_messages([("system", "Use {context}"), ("human", "{question}")])',
     'chain.invoke({"question": "Why?"})', True),
    ('ChatPromptTemplate.from_template("{context} {question}")', 'chain.invoke({"question": "Why?", "context": "x"})', False),
    ('ChatPromptTemplate.from_template("{context} {question}")', 'chain.invoke({"question": "Why?", **more})', False),
    ('ChatPromptTemplate.from_template("Answer {{like this}}: {question}")', 'chain.invoke({"question": "Why?"})', False),
    ('ChatPromptTemplate.from_template("{context} {question}").partial(context="x")',
     'chain.invoke({"question": "Why?"})', False),
    ('ChatPromptTemplate.from_messages([("system", "Hi"), MessagesPlaceholder("history")])', "chain.invoke({})", False),
    ('ChatPromptTemplate.from_template("Hello")', "chain.invoke({})", False),
])
def test_a_place_that_stays_empty(prompt: str, call: str, found: bool) -> None:
    titles = of("broken-prompt", f"{PROMPT}prompt = {prompt}\nchain = prompt | llm\nprint({call}.text)\n")
    assert titles == (["The prompt has a place for `context`, and nothing goes there"] if found else [])


@pytest.mark.parametrize("add, found", [
    ("docs.add(documents=texts)", True),
    ('docs.add(documents=["a"], metadatas=[{"n": 1}])', True),
    ('docs.add(documents=texts, ids=["1"])', False),
    ("docs.add(**everything)", False),
    ("seen = set()\nseen.add(texts)", False),
])
def test_texts_without_names(add: str, found: bool) -> None:
    code = f'import chromadb\n{HEAD}docs = chromadb.Client().create_collection("docs")\ntexts = ["a"]\n{add}\nprint(ask("Hi"))\n'
    assert of("wrong-argument", code) == (["Chroma wants a name for every text"] if found else [])


# ---------------------------------------------------------------- what comes back, and what goes in

@pytest.mark.parametrize("made, use, found", [
    ('client.audio.transcriptions.create(model="gpt-transcribe", file=f)', '"Sum up: " + t', True),
    ('client.audio.transcriptions.create(model="gpt-transcribe", file=f)', '"Sum up: " + t.text', False),
    ('client.audio.transcriptions.create(model="gpt-transcribe", file=f, response_format="text")', '"Sum up: " + t', False),
    ('whisper.load_model("base").transcribe("talk.mp3")', '"Sum up: " + t', True),
    ('whisper.load_model("base").transcribe("talk.mp3")', '"Sum up: " + t["text"]', False),
])
def test_a_transcript(made: str, use: str, found: bool) -> None:
    code = f'import whisper\n{HEAD}f = open("talk.mp3", "rb")\nt = {made}\nprint(ask({use}))\n'
    assert of("wrong-reply", code) == (["`t` holds more than text"] if found else [])


@pytest.mark.parametrize("sent, found", [
    ('[{"role": "user", "content": "Hi"}]', True), ('message=[{"role": "user", "parts": [{"text": "Hi"}]}]', True),
    ('"Hi"', False), ('["Describe this", picture]', False),
])
def test_a_list_for_geminis_chat(sent: str, found: bool) -> None:
    code = 'from google import genai\nchat = genai.Client().chats.create(model="gemini-3-flash")\npicture = 1\n'
    titles = of("wrong-message", f"{code}print(chat.send_message({sent}).text)\n")
    assert ("Gemini's chat wants only what you say now" in titles) is found


def test_a_class_for_the_form_of_a_reply() -> None:
    code = ("from openai import OpenAI\nfrom pydantic import BaseModel\nclass Recipe(BaseModel):\n    name: str\n"
            'client = OpenAI()\nr = client.responses.create(model="gpt-6-luna", input="Cake", response_format=Recipe)\n')
    assert "text_format=Recipe" in next(f.fix for f in check_source(code).findings if f.rule == "wrong-argument")


# ---------------------------------------------------------------- servers and bots

@pytest.mark.parametrize("line, start, found", [
    ('print("adding")', "mcp.run()", True),
    ('print("adding")', 'mcp.run(transport="stdio")', True),
    ('print("adding", file=sys.stderr)', "mcp.run()", False),
    ('print("adding")', 'mcp.run(transport="streamable-http")', False),
    ("pass", "mcp.run()", False),
])
def test_a_print_in_an_mcp_server(line: str, start: str, found: bool) -> None:
    code = ("import sys\nfrom mcp.server.mcpserver import MCPServer\nmcp = MCPServer('notes')\n\n@mcp.tool()\n"
            f'def add(a: int, b: int) -> int:\n    """Add two whole numbers."""\n    {line}\n    return a + b\n\n{start}\n')
    titles = of("refused-tool", code)
    assert titles == (["This `print` gets in between the server and the app"] if found else [])


TELEGRAM = '''import asyncio
from telegram.ext import Application, MessageHandler, filters
from openai import AsyncOpenAI
ai = AsyncOpenAI()

async def answer(update, context):
    r = await ai.responses.create(model="gpt-6-luna", input=update.message.text)
    await update.message.reply_text(r.output_text[:4000])

'''


@pytest.mark.parametrize("word, start, found", [("async def", "asyncio.run(main())", True), ("def", "main()", False)])
def test_telegram_starts_its_own_loop(word: str, start: str, found: bool) -> None:
    code = (f'{TELEGRAM}{word} main():\n    app = Application.builder().token("T").build()\n'
            f"    app.add_handler(MessageHandler(filters.TEXT, answer))\n    app.run_polling()\n\n{start}\n")
    assert of("run-inside-async", code) == (["`run_polling` can't be used here"] if found else [])


@pytest.mark.parametrize("last, way, found", [
    ("pass", "@bot.event", True),
    ("await bot.process_commands(message)", "@bot.event", False),
    ("pass", "@bot.listen()", False),
])
def test_commands_that_never_run(last: str, way: str, found: bool) -> None:
    code = f'''import discord
from discord.ext import commands
from openai import AsyncOpenAI
ai = AsyncOpenAI()
intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)

{way}
async def on_message(message):
    print(message.content)
    {last}

@bot.command()
async def ask(ctx, *, question):
    r = await ai.responses.create(model="gpt-6-luna", input=question)
    await ctx.send(r.output_text[:2000])

bot.run("token")
'''
    assert of("chat-app-limit", code) == (["The command `ask` never runs"] if found else [])


def fixed(source: str) -> str:
    project = Project()
    project.add_source("agent.py", source)
    return mend(project, {"agent.py": source}).after.get("agent.py", source)


@pytest.mark.parametrize("before, after", [
    (f'{HEAD}os.mkdir("answers")\nprint(ask("Hi"))\n', 'os.makedirs("answers", exist_ok=True)'),
    (f'{HEAD}Path("answers").mkdir(parents=True)\nprint(ask("Hi"))\n', 'Path("answers").mkdir(parents=True, exist_ok=True)'),
    (f'{HEAD}db = sqlite3.connect("a.db")\ndb.execute("create table a (b TEXT)")\nprint(ask("Hi"))\n',
     '"create table IF NOT EXISTS a (b TEXT)"'),
    (f'import chromadb\n{HEAD}db = chromadb.PersistentClient(path="db")\ndocs = db.create_collection("docs")\nprint(ask("Hi"))\n',
     'db.get_or_create_collection("docs")'),
    (f'import chromadb\n{HEAD}docs = chromadb.Client().create_collection("docs")\ntexts = ["a"]\ndocs.add(documents=texts)\n'
     'print(ask("Hi"))\n', "docs.add(documents=texts, ids=[str(i) for i in range(len(texts))])"),
    (f"{GRAPH}app = graph.compile(checkpointer=InMemorySaver())\nprint(app.invoke(question))\n",
     'app.invoke(question, {"configurable": {"thread_id": "1"}})'),
    (f"{RAG}docs = splitter.split_documents(text)\nstore = Chroma.from_documents(docs, model)\n", "splitter.create_documents([text])"),
    (f"{RAG}store = Chroma.from_documents(splitter.split_text(text), model)\n", "Chroma.from_texts(splitter.split_text(text), model)"),
    (f'{HEAD}t = client.audio.transcriptions.create(model="gpt-transcribe", file=open("a.mp3", "rb"))\nprint(ask("Sum up: " + t))\n',
     '"Sum up: " + t.text'),
    ('from mcp.server.mcpserver import MCPServer\nmcp = MCPServer("notes")\n\n@mcp.tool()\ndef add(a: int, b: int) -> int:\n'
     '    """Add two whole numbers."""\n    print("adding")\n    return a + b\n\nmcp.run()\n', 'print("adding", file=sys.stderr)'),
])
def test_the_certain_ones_are_fixed(before: str, after: str) -> None:
    result = fixed(before)
    assert after in result
    assert "sys.stderr" not in result or "import sys\n" in result


def test_a_fix_in_the_list_of_packages(tmp_path: Path) -> None:
    (tmp_path / "agent.py").write_text(HEAD + 'print(ask("Hi"))\n', encoding="utf-8")
    for old, new in (("openai==1.40.0\n", "openai==1.40.0\nhttpx<0.28\n"), ("openai==0.28.1\n", "openai>=1.55.3\n")):
        (tmp_path / "requirements.txt").write_text(old, encoding="utf-8")
        repair([str(tmp_path)], write=True)
        assert (tmp_path / "requirements.txt").read_text(encoding="utf-8") == new
