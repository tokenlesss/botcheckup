"""Tries the lines of older tutorials, and the new ones that botcheckup gives, with the real packages.

It only looks at the packages that are there: uv run --with smolagents --with streamlit pytest tests/test_moved_run.py
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os

import pytest

from botcheckup._moved import _LEFT_OUT, _ONLY_STOPS, GONE

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


def version(package: str) -> tuple[int, ...]:
    try:
        found = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        pytest.skip(f"{package} isn't here")
    return tuple(int(n) for n in found.split(".")[:3] if n.isdigit())


@pytest.mark.parametrize("name", GONE)
def test_the_old_name_stops(name: str) -> None:
    gone = GONE[name]
    if version(gone.package) < tuple(int(n) for n in gone.since.split(".")):
        pytest.skip(f"this {gone.package} is older")
    parts = name.split(".")
    thing = importlib.import_module(parts[0])
    with pytest.raises(Exception) as error:  # noqa: PT011 (each package has its own)
        for at, part in enumerate(parts[1:], 2):
            try:
                thing = getattr(thing, part)
            except AttributeError:
                thing = importlib.import_module(".".join(parts[:at]))
        if name in _ONLY_STOPS:
            (thing.from_defaults if name.endswith("ServiceContext") else thing)("x")
    assert not isinstance(error.value, KeyboardInterrupt)


@pytest.mark.parametrize("package, line", [
    ("elevenlabs", "from elevenlabs.client import ElevenLabs; c = ElevenLabs(api_key='x'); c.text_to_speech.convert; "
                   "c.voices.ivc.create"),
    ("smolagents", "from smolagents import InferenceClientModel"),
    ("crewai", "from crewai.tools import BaseTool, tool"),
    ("huggingface-hub", "from huggingface_hub import InferenceClient, hf_hub_download; InferenceClient().chat_completion"),
    ("pinecone", "from pinecone import Pinecone; Pinecone(api_key='x').Index"),
    ("weaviate-client", "import weaviate; weaviate.connect_to_local; weaviate.connect_to_weaviate_cloud"),
    ("ddgs", "from ddgs import DDGS; DDGS().text"),
    ("pypdf", "from pypdf import PdfReader, PdfWriter; PdfReader.pages; PdfWriter().append"),
    ("dspy", "import dspy; dspy.configure(lm=dspy.LM('openai/gpt-6-luna'))"),
    ("agno", "from agno.db.sqlite import SqliteDb; from agno.agent import Agent; Agent(db=SqliteDb(db_file='x.db'))"),
    ("agno", "from agno.os import AgentOS"),
    ("moviepy", "from moviepy import VideoFileClip; VideoFileClip.subclipped"),
    ("youtube-transcript-api", "from youtube_transcript_api import YouTubeTranscriptApi as Y; Y().fetch; Y().list"),
    ("deepgram-sdk", "from deepgram import DeepgramClient; DeepgramClient(api_key='x').listen.v1.media.transcribe_file"),
    ("python-telegram-bot", "from telegram.ext import Application, MessageHandler, filters; Application.builder().token"),
    ("python-telegram-bot", "from telegram.constants import ParseMode"),
    ("streamlit", "import streamlit as st; st.columns, st.expander, st.container, st.rerun, st.cache_data, "
                  "st.cache_resource, st.query_params"),
    ("llama-index-core", "from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings, "
                         "load_index_from_storage, Document, SummaryIndex, PromptTemplate, GPTVectorStoreIndex"),
    ("llama-index-core", "from llama_index.core.agent import ReActAgent; from llama_index.core.llms import MockLLM; "
                         "ReActAgent(tools=[], llm=MockLLM()).run"),
    ("llama-index-core", "from llama_index.core.agent.workflow import FunctionAgent"),
    ("mistralai", "from mistralai.client import Mistral, models; Mistral(api_key='x').chat.complete"),
])
def test_the_new_line_works(package: str, line: str) -> None:
    version(package)
    exec(line, {})  # noqa: S102


@pytest.mark.parametrize("maker, setting", [(m, s) for m, settings in _LEFT_OUT.items() for s in settings])
def test_a_setting_that_gradio_refuses(maker: str, setting: str) -> None:
    if version("gradio") < (6,):
        pytest.skip("this Gradio is older")
    gradio = importlib.import_module("gradio")
    name = maker.split(".")[-1]
    given = {"ChatInterface": [lambda m, h: m], "Interface": [lambda m: m, "text", "text"]}.get(name, [])
    with pytest.raises(TypeError, match=setting):
        getattr(gradio, name)(*given, **{setting: "messages"})
