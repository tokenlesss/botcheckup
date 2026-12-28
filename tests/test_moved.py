"""Lines from older tutorials, which stop with the packages of today."""

from __future__ import annotations

from pathlib import Path

import pytest

from botcheckup import check, check_source
from botcheckup._moved import _ONLY_STOPS, GONE
from botcheckup._project import Project
from botcheckup._repair import mend

ASK = '''from openai import OpenAI
client = OpenAI()

def ask(prompt):
    return client.responses.create(model="gpt-6-luna", input=prompt).output_text

print(ask("Hi"))
'''


def of(rule: str, code: str) -> list[str]:
    return [f.title for f in check_source(code).findings if f.rule == rule]


def fixed(source: str) -> str:
    project = Project()
    project.add_source("agent.py", source)
    return mend(project, {"agent.py": source}).after.get("agent.py", source)


def line_for(name: str) -> str:
    """A line of code that uses this name."""
    parts = name.split(".")
    if name in ("agno.storage", "agno.playground", "openai.embeddings_utils"):
        return f"from {name} import something\n"
    if name == "moviepy.editor":
        return "from moviepy.editor import VideoFileClip\n"
    if len(parts) > 2 and parts[-2][0].isupper():
        return f"from {'.'.join(parts[:-2])} import {parts[-2]}\n{parts[-2]}.{parts[-1]}(1)\n"
    if parts[0] in ("streamlit", "dspy", "gradio", "pinecone", "weaviate"):
        return f"import {parts[0]} as x\nx.{parts[1]}(1)\n"
    return f"from {'.'.join(parts[:-1])} import {parts[-1]}\n" + (f"{parts[-1]}(1)\n" if name in _ONLY_STOPS else "")


@pytest.mark.parametrize("name", GONE)
def test_every_name_that_is_gone(name: str) -> None:
    found = of("old-code", line_for(name))
    assert len(found) == 1 and name.split(".")[-1] in found[0]


@pytest.mark.parametrize("code", [
    "try:\n    from smolagents import InferenceClientModel\nexcept ImportError:\n    from smolagents import HfApiModel\n",
    "import weaviate\n\n\ndef find(client: weaviate.WeaviateClient | weaviate.Client):\n"
    "    return isinstance(client, weaviate.Client)\n",
    'import streamlit as st\nif hasattr(st, "rerun"):\n    st.rerun()\nelse:\n    st.experimental_rerun()\n',
    "import streamlit as st\nst.rerun()\nst.cache_data\n",
    "from elevenlabs.client import ElevenLabs\nfrom elevenlabs import play, save\n",
    "from llama_index.core import VectorStoreIndex, Settings\nfrom llama_index.llms.openai import OpenAI\n",
    "from llama_index.embeddings.huggingface import HuggingFaceEmbedding\n",
    "from pypdf import PdfReader, PdfWriter\n",
    "from telegram.ext import Application, MessageHandler, filters\n",
    "from pinecone import Pinecone\npc = Pinecone(api_key=input())\n",
    "from .llama_index import VectorStoreIndex\n",
])
def test_lines_that_work(code: str) -> None:
    assert of("old-code", code) == []


@pytest.mark.parametrize("pins, found", [
    ("smolagents\n", True), ("smolagents>=1.0\n", True), ("smolagents==1.9.2\n", False), ("smolagents<1.20\n", False),
    ("smolagents~=1.10\n", False), ("smolagents==1.26.2\n", True), ("", True),
])
def test_a_project_that_stays_with_an_older_version(tmp_path: Path, pins: str, found: bool) -> None:
    (tmp_path / "requirements.txt").write_text(pins)
    (tmp_path / "agent.py").write_text("from smolagents import CodeAgent, HfApiModel\n")
    assert [f.title for f in check(str(tmp_path)).findings if f.rule == "old-code"] == (
        ["`HfApiModel` is no longer in `smolagents`"] if found else [])


def test_a_new_name_is_put_in_everywhere() -> None:
    code = ("from smolagents import CodeAgent, HfApiModel\n\nagent = CodeAgent(tools=[], model=HfApiModel())\n"
            'print(agent.run("Hi"))\n')
    assert fixed(code) == code.replace("HfApiModel", "InferenceClientModel")
    page = "import streamlit as st\n\nif st.button(\"Again\"):\n    st.experimental_rerun()\nst.experimental_rerun()\n"
    assert fixed(page) == page.replace("experimental_rerun", "rerun")


@pytest.mark.parametrize("line, title, new", [
    ("from llama_index import VectorStoreIndex, SimpleDirectoryReader", "`VectorStoreIndex` has moved in LlamaIndex",
     "from llama_index.core import VectorStoreIndex, SimpleDirectoryReader"),
    ("from llama_index.node_parser import SentenceSplitter", "`llama_index.node_parser` has moved in LlamaIndex",
     "from llama_index.core.node_parser import SentenceSplitter"),
    ("from llama_index import VectorStoreIndex, ServiceContext", "`VectorStoreIndex` has moved in LlamaIndex", None),
    ("from llama_index.llms import OpenAI", "`OpenAI` has moved in LlamaIndex", None),
    ("from llama_index.embeddings import HuggingFaceEmbedding", "`HuggingFaceEmbedding` has moved in LlamaIndex", None),
])
def test_llama_index(line: str, title: str, new: str | None) -> None:
    code = line + "\n"
    assert of("old-code", code) == [title]
    assert fixed(code) == (new or line) + "\n"


@pytest.mark.parametrize("line, told", [
    ("from llama_index.llms import OpenAI", "`pip install llama-index-llms-openai`"),
    ("from llama_index.llms import ChatMessage, LlamaCPP", "`from llama_index.llms.llama_cpp import LlamaCPP`"),
    ("from llama_index.vector_stores import PGVectorStore", "`pip install llama-index-vector-stores-postgres`"),
    ("from llama_index.llms import SomethingRare", "llamahub.ai"),
    ("from llama_index.llms import ChatMessage, MessageRole",
     "`from llama_index.core.llms import ChatMessage, MessageRole`"),
])
def test_which_package_of_llama_index(line: str, told: str) -> None:
    [found] = check_source(line + "\n").findings
    assert told in found.fix


def test_a_program_that_knows_both_versions() -> None:
    code = "import weaviate\n\n\ndef connect%s():\n    return weaviate.Client('http://localhost:8080')\n"
    assert of("old-code", code % "") == ["`Client` no longer works"]
    assert of("old-code", code % "_v3") == of("old-code", code % "_legacy") == []


def test_code_of_llama_index_itself(tmp_path: Path) -> None:
    (tmp_path / "llama_index" / "llms").mkdir(parents=True)
    (tmp_path / "llama_index" / "__init__.py").write_text("")
    (tmp_path / "llama_index" / "llms" / "base.py").write_text("from llama_index.schema import Document\n")
    assert check(str(tmp_path)).findings == []
    (tmp_path / "mine" / "llama_index").mkdir(parents=True)
    (tmp_path / "llama_index" / "__init__.py").unlink()
    (tmp_path / "mine" / "__init__.py").write_text("")
    (tmp_path / "mine" / "llama_index" / "__init__.py").write_text("")
    assert len(check(str(tmp_path)).findings) == 1


def test_llama_index_of_before(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("llama-index==0.9.48\n")
    (tmp_path / "agent.py").write_text("from llama_index import VectorStoreIndex\n")
    assert check(str(tmp_path)).findings == []


@pytest.mark.parametrize("line, found", [
    ("from mistralai import Mistral", "`Mistral` has moved in the Mistral package"),
    ("from mistralai.client import MistralClient", "`MistralClient` is no longer in the Mistral package"),
    ("from mistralai.models.chat_completion import ChatMessage", "`ChatMessage` is no longer in the Mistral package"),
    ("from mistralai.client import Mistral", None),
])
def test_mistral(line: str, found: str | None, tmp_path: Path) -> None:
    assert of("old-code", line + "\n") == ([found] if found else [])
    (tmp_path / "requirements.txt").write_text("mistralai<1\n")
    (tmp_path / "agent.py").write_text(line + "\n")
    assert check(str(tmp_path)).findings == []


# ---------------------------------------------------------------- Gradio

CHAT = ASK + '''
import gradio as gr

def chat(message, history):
    messages = []
{loop}
    messages.append({{"role": "user", "content": message}})
    return client.responses.create(model="gpt-6-luna", input=messages).output_text

gr.ChatInterface(chat{more}).launch()
'''
PAIRS = '''    for question, answer in history:
        messages.append({"role": "user", "content": question})
        messages.append({"role": "assistant", "content": answer})'''
DICTS = '    messages += [{"role": m["role"], "content": m["content"]} for m in history]'


@pytest.mark.parametrize("loop, more, wrong, old", [
    (PAIRS, "", ['`question, answer` get the words "role" and "content" here'], []),
    (DICTS, "", [], []),
    (DICTS, ', type="messages"', [], ["Gradio doesn't take `type` here any more"]),
    (DICTS, ', title="Chat", retry_btn=None', [], ["Gradio doesn't take `retry_btn` here any more"]),
    (PAIRS, ', type="tuples"', [], ["Gradio doesn't take `type` here any more"]),
])
def test_a_gradio_chat(loop: str, more: str, wrong: list[str], old: list[str], tmp_path: Path) -> None:
    code = CHAT.format(loop=loop, more=more)
    assert of("wrong-message", code) == wrong
    assert of("old-code", code) == old
    if 'type="messages"' in more:
        assert fixed(code) == CHAT.format(loop=loop, more="")
    (tmp_path / "requirements.txt").write_text("gradio==5.49.1\nopenai\n")
    (tmp_path / "app.py").write_text(code)
    assert [f for f in check(str(tmp_path)).findings if f.rule in ("wrong-message", "old-code")] == []


BOX = ASK + '''
import gradio as gr

def respond(message, history):
    {add}
    return "", history

with gr.Blocks() as page:
    chatbot = gr.Chatbot()
    box = gr.Textbox()
    box.submit(respond, [box, chatbot], [box, chatbot])
page.launch()
'''


@pytest.mark.parametrize("add, found", [
    ("history.append((message, ask(message)))", True),
    ("history.append([message, ask(message)])", True),
    ('history += [{"role": "user", "content": message}, {"role": "assistant", "content": ask(message)}]', False),
    ('history.append({"role": "assistant", "content": ask(message)})', False),
])
def test_a_page_with_a_chatbot(add: str, found: bool) -> None:
    code = BOX.format(add=add)
    assert of("wrong-message", code) == (["Gradio doesn't take a chat in pairs any more"] if found else [])


def test_submit_is_not_only_for_threads() -> None:
    """box.submit(respond, ...) isn't pool.submit(respond, ...)."""
    code = BOX.format(add="history = history + [ask(message)]")
    assert of("lost-work", code) == []
    pool = "from concurrent.futures import ThreadPoolExecutor\nwith ThreadPoolExecutor() as p:\n    p.submit(ask, 'a')\n"
    assert of("lost-work", ASK + pool) == ["Nobody picks up these answers"]


@pytest.mark.parametrize("line, title", [
    ("from duckduckgo_search import DDGS", ["`duckduckgo_search` is called `ddgs` now"]),
    ("import PyPDF2", ["`PyPDF2` is called `pypdf` now"]),
    ("from PyPDF2 import PdfFileReader", []),  # another check says that this stops
    ("from ddgs import DDGS", []),
])
def test_a_package_with_a_new_name(line: str, title: list[str]) -> None:
    assert of("old-package", line + "\n") == title
