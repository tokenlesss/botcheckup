"""Checks for lines from older tutorials: names that a package doesn't have any more, and where to find them now.

Every line here was tried with the packages of December 2026: the old name stops with an error, and the new one works.
tests/test_moved_run.py does that again for the packages it finds.
"""

from __future__ import annotations

import ast
import re
from typing import NamedTuple

from ._changes import Changes, drop_argument, rename_attribute, source_of, swap
from ._facts import FUNCTIONS, Facts, const_str, dotted, keyword, origin, walk_here
from ._kits import _has_a_plan_b
from ._project import Module
from ._rules import Found, more


class Gone(NamedTuple):
    package: str
    since: str  # with an older version than this one, the old name may still work
    fix: str
    name: str = ""  # the new name, when it only has another one


_CLIENT = "`client = ElevenLabs()`, and `client.text_to_speech.convert(text=..., voice_id=..., model_id=...)`."
_ELEVEN = Gone("elevenlabs", "1", "Write `from elevenlabs.client import ElevenLabs`, " + _CLIENT)
_DSPY = Gone(
    "dspy", "2.6",
    'Write `lm = dspy.LM("openai/...")`, with the maker in front of the model, and `dspy.configure(lm=lm)`.',
)
_LLAMA_AGENT = Gone(
    "llama-index-core", "0.14",
    "Write `from llama_index.core.agent.workflow import FunctionAgent`, `agent = FunctionAgent(tools=[...], llm=llm)`, "
    "and `answer = await agent.run(question)`.",
)

GONE = {
    "elevenlabs.generate": _ELEVEN,
    "elevenlabs.set_api_key": Gone(
        "elevenlabs", "1", "Write `from elevenlabs.client import ElevenLabs`. It takes the key: `client = ElevenLabs("
        "api_key=...)`.",
    ),
    "elevenlabs.clone": _ELEVEN._replace(
        fix="Write `from elevenlabs.client import ElevenLabs`. A client has `client.voices.ivc.create(...)` for this."),
    "smolagents.HfApiModel": Gone(
        "smolagents", "1.26", "It's called `InferenceClientModel` now.", "InferenceClientModel"),
    "smolagents.ManagedAgent": Gone(
        "smolagents", "1.26", "Give the agent itself a `name` and a `description`, and hand it over: "
        "`managed_agents=[agent]`."),
    "crewai_tools.BaseTool": Gone("crewai-tools", "1", "Write `from crewai.tools import BaseTool`."),
    "crewai_tools.tool": Gone("crewai-tools", "1", "Write `from crewai.tools import tool`."),
    "huggingface_hub.InferenceApi": Gone(
        "huggingface-hub", "1", "Write `from huggingface_hub import InferenceClient`, and "
        "`InferenceClient().chat_completion(messages=[...], model=...)`."),
    "huggingface_hub.cached_download": Gone(
        "huggingface-hub", "0.26", "Use `hf_hub_download(repo_id=..., filename=...)`."),
    "pinecone.init": Gone(
        "pinecone", "3", "Write `from pinecone import Pinecone`, `pc = Pinecone(api_key=...)`, and `pc.Index(...)`."),
    "weaviate.Client": Gone(
        "weaviate-client", "4", "Write `client = weaviate.connect_to_local()`, or `weaviate.connect_to_weaviate_cloud("
        "...)`. Searches are written in another way too, so look at Weaviate's guide for its version 4."),
    "duckduckgo_search.ddg": Gone(
        "duckduckgo-search", "8", "The package is called `ddgs` now. Install it, write `from ddgs import DDGS`, and "
        "`DDGS().text(question)`."),
    "PyPDF2.PdfFileReader": Gone(
        "PyPDF2", "3", "Install `pypdf`, which is what the package is called now. Write `from pypdf import PdfReader`, "
        "and `for page in PdfReader(path).pages:` with `page.extract_text()`."),
    "PyPDF2.PdfFileWriter": Gone("PyPDF2", "3", "Install `pypdf`, and write `from pypdf import PdfWriter`."),
    "PyPDF2.PdfFileMerger": Gone(
        "PyPDF2", "3", "Install `pypdf`, and write `from pypdf import PdfWriter`. It has `append(...)` too."),
    "pypdf.PdfMerger": Gone("pypdf", "5", "`PdfWriter` can do this now, with the same `append(...)`.", "PdfWriter"),
    "dspy.OpenAI": _DSPY,
    "dspy.Claude": _DSPY,
    "dspy.OllamaLocal": _DSPY,
    "agno.storage": Gone(
        "agno", "2", "Write `from agno.db.sqlite import SqliteDb`, and `Agent(db=SqliteDb(db_file=\"agent.db\"))`. "
        "For Postgres, it's `PostgresDb` from `agno.db.postgres`."),
    "agno.playground": Gone("agno", "2", "Use `AgentOS`: `from agno.os import AgentOS`."),
    "moviepy.editor": Gone(
        "moviepy", "2", "Take the same names from `moviepy` itself: `from moviepy import VideoFileClip`. Some "
        "commands have other names too, such as `subclipped` for `subclip`."),
    "youtube_transcript_api.YouTubeTranscriptApi.get_transcript": Gone(
        "youtube-transcript-api", "1.2",
        "Write `YouTubeTranscriptApi().fetch(video_id)`. Each part has `part.text` now, in place of `part[\"text\"]`."),
    "youtube_transcript_api.YouTubeTranscriptApi.list_transcripts": Gone(
        "youtube-transcript-api", "1.2", "Write `YouTubeTranscriptApi().list(video_id)`."),
    "openai.embeddings_utils": Gone(
        "openai", "1", "Ask for a vector with `client.embeddings.create(...)`, and compare two of them with "
        "`np.dot(a, b)`."),
    "deepgram.PrerecordedOptions": Gone(
        "deepgram-sdk", "5", "Give the settings to the command itself: "
        '`client.listen.v1.media.transcribe_file(request=audio, model="nova-3")`.'),
    "telegram.ext.Filters": Gone(
        "python-telegram-bot", "20",
        "It's `filters` now: `from telegram.ext import Application, MessageHandler, filters`. A bot starts with "
        "`app = Application.builder().token(...).build()` and `app.run_polling()`, and every function that answers is "
        "an `async def`."),
    "telegram.ParseMode": Gone("python-telegram-bot", "20", "Write `from telegram.constants import ParseMode`."),
    "gradio.inputs": Gone("gradio", "4", "Leave out `inputs`: `gr.Textbox()` does it."),
    "gradio.outputs": Gone("gradio", "4", "Leave out `outputs`: `gr.Textbox()` does it."),
    "llama_index.core.ServiceContext": Gone(
        "llama-index-core", "0.11", "Write `from llama_index.core import Settings`, and `Settings.llm = ...`."),
    "llama_index.core.LLMPredictor": Gone(
        "llama-index-core", "0.11", "Write `from llama_index.core import Settings`, and `Settings.llm = ...`."),
    "llama_index.core.agent.FunctionCallingAgent": _LLAMA_AGENT,
    "llama_index.core.agent.FunctionCallingAgentWorker": _LLAMA_AGENT,
    "llama_index.core.agent.AgentRunner": _LLAMA_AGENT,
    "llama_index.core.agent.ReActAgent.from_tools": _LLAMA_AGENT._replace(
        fix="Write `agent = ReActAgent(tools=[...], llm=llm)`, and `answer = await agent.run(question)`."),
    **{f"streamlit.{old}": Gone("streamlit", "1.50", f"It's called `st.{new}` now.", new) for old, new in {
        "beta_columns": "columns", "beta_expander": "expander", "beta_container": "container",
        "experimental_rerun": "rerun", "experimental_memo": "cache_data", "experimental_singleton": "cache_resource",
    }.items()},
    "streamlit.cache": Gone(
        "streamlit", "1.50",
        "Write `@st.cache_data` for an answer or a table, and `@st.cache_resource` for a client or a model."),
    "streamlit.experimental_get_query_params": Gone(
        "streamlit", "1.50", 'Use `st.query_params`, which works like a dict: `st.query_params["page"]`.'),
    "streamlit.experimental_set_query_params": Gone(
        "streamlit", "1.50", 'Use `st.query_params`, which works like a dict: `st.query_params["page"] = "2"`.'),
}


_ONLY_STOPS = {  # the name is still there
    "weaviate.Client", "llama_index.core.ServiceContext", "PyPDF2.PdfFileReader", "PyPDF2.PdfFileWriter",
    "PyPDF2.PdfFileMerger",
}


@more("old-code")
def name_that_moved(facts: Facts) -> Found:
    """from smolagents import HfApiModel, and st.experimental_rerun()"""
    own = {package for package in {name.split(".")[0] for name in GONE} if facts.project.is_own(package)}
    for module in facts.project.modules:
        told = set()
        for node in module.of(ast.ImportFrom, ast.Import, ast.Attribute):
            for name in _names_of(module, node):
                gone = GONE.get(name)
                if gone is None or name in told or name.split(".")[0] in own or _has_a_plan_b(module, node):
                    continue
                if facts.project.pins_below(gone.package, gone.since) or _is_asked_about(module, node):
                    continue
                if name in _ONLY_STOPS and not any(
                    origin(module, call.func) in (name, f"{name}.from_defaults") for call in module.of(ast.Call)
                ):
                    continue  # isinstance(client, weaviate.Client) works
                told.add(name)
                short = name.removeprefix("llama_index.core.").split(".", 1)[-1]
                yield (
                    module, node, f"`{short}` no longer works" if name in _ONLY_STOPS else
                    f"`{short}` is no longer in `{name.split('.')[0]}`",
                    "Older tutorials still use it, and AI models that learned from them do too. With the current "
                    + ("package, it only stops with an error." if name in _ONLY_STOPS else
                       "package, Python stops here with an error."),
                    gone.fix, _renamed(module, node, name, gone.name) if gone.name else (),
                )


def _names_of(module: Module, node: ast.AST) -> list[str]:
    if isinstance(node, ast.ImportFrom):
        if node.level or not node.module:
            return []
        parts = node.module.split(".")
        return [".".join(parts[:i]) for i in range(2, len(parts) + 1)] + [f"{node.module}.{a.name}" for a in node.names]
    if isinstance(node, ast.Import):
        return [a.name for a in node.names if "." in a.name]
    name = origin(module, node)
    return [name] if name else []


def _is_asked_about(module: Module, node: ast.AST) -> bool:
    """if hasattr(st, "rerun"): ... else: st.experimental_rerun(), and def connect_v3(): weaviate.Client(...)"""
    scope = module.scope_of(node)
    if isinstance(scope, FUNCTIONS) and re.search(r"v\d|legacy|(^|_)old(_|$)", scope.name.lower()):
        return True
    return any(
        isinstance(outer, (ast.If, ast.IfExp)) and any(word in ast.unparse(outer.test) for word in (
            "hasattr", "version", "TYPE_CHECKING", "getattr"))
        for outer in module.ancestors(node)
    )


def _renamed(module: Module, node: ast.AST, old: str, new: str) -> Changes:
    if isinstance(node, ast.Attribute):
        uses = [n for n in module.of(ast.Attribute) if origin(module, n) == old]
        return tuple(change for use in uses for change in rename_attribute(module, use, new))
    short = old.split(".")[-1]
    alias = next((a for a in getattr(node, "names", []) if a.name == short and not a.asname), None)
    if alias is None or any(a.name == new for a in getattr(node, "names", [])):
        return ()
    uses = [n for n in module.of(ast.Name) if n.id == short]
    return (*swap(module, alias, new), *(change for use in uses for change in swap(module, use, new)))


# ---------------------------------------------------------------- LlamaIndex

_STILL_THERE = {  # in llama_index.core
    "VectorStoreIndex", "SimpleDirectoryReader", "StorageContext", "load_index_from_storage", "Document", "Settings",
    "SummaryIndex", "PromptTemplate", "GPTVectorStoreIndex", "PropertyGraphIndex", "KnowledgeGraphIndex",
}
_SPLIT_UP = (
    "LlamaIndex was split up into parts in 2024, and older tutorials still have the old place. This import stops "
    "with an ImportError."
)
_OWN_PACKAGES = {"llms", "embeddings", "vector_stores", "readers"}
_STILL_IN_CORE = {
    "LLM", "CustomLLM", "MockLLM", "ChatMessage", "MessageRole", "ChatResponse", "CompletionResponse",
    "CompletionResponseGen", "LLMMetadata", "BaseEmbedding", "MockEmbedding", "resolve_embed_model",
    "SimpleVectorStore", "MetadataFilters", "MetadataFilter", "ExactMatchFilter", "VectorStoreQuery",
    "SimpleDirectoryReader", "StringIterableReader",
}
_MAKERS = {
    "OpenAI": "openai", "Anthropic": "anthropic", "Ollama": "ollama", "Gemini": "gemini", "AzureOpenAI": "azure_openai",
    "HuggingFaceLLM": "huggingface", "LlamaCPP": "llama_cpp", "Groq": "groq", "Replicate": "replicate",
    "LiteLLM": "litellm", "MistralAI": "mistralai", "LangChainLLM": "langchain", "Bedrock": "bedrock",
    "OpenAIEmbedding": "openai", "HuggingFaceEmbedding": "huggingface", "OllamaEmbedding": "ollama",
    "CohereEmbedding": "cohere", "GeminiEmbedding": "gemini", "AzureOpenAIEmbedding": "azure_openai",
    "LangchainEmbedding": "langchain", "ChromaVectorStore": "chroma", "PineconeVectorStore": "pinecone",
    "FaissVectorStore": "faiss", "QdrantVectorStore": "qdrant", "WeaviateVectorStore": "weaviate",
    "PGVectorStore": "postgres", "MilvusVectorStore": "milvus", "RedisVectorStore": "redis",
}
_IN_CORE = {
    "node_parser", "tools", "memory", "query_engine", "schema", "prompts", "retrievers", "postprocessor", "evaluation",
    "ingestion", "storage", "response_synthesizers", "callbacks", "indices", "chat_engine", "text_splitter",
}


@more("old-code")
def llama_index_in_parts(facts: Facts) -> Found:
    """from llama_index import VectorStoreIndex"""
    if facts.project.pins_below("llama-index", "0.10") or facts.project.is_own("llama_index"):
        return
    for module in facts.project.modules:
        for node in module.of(ast.ImportFrom):
            parts = (node.module or "").split(".")
            if node.level or parts[0] != "llama_index" or len(parts) > 2 or _has_a_plan_b(module, node):
                continue
            taken = [a.name for a in node.names]
            if len(parts) == 1 and not {"core", *_OWN_PACKAGES, "agent", "tools"} & set(taken):
                new = f"from llama_index.core import {', '.join(n for n in taken if n in _STILL_THERE) or '...'}"
                whole = set(taken) <= _STILL_THERE
                yield (
                    module, node, f"`{taken[0]}` has moved in LlamaIndex",
                    _SPLIT_UP,
                    f"Write `{new}`." if whole or "ServiceContext" not in taken else
                    f"Write `{new}`. In place of `ServiceContext`, use `Settings` from there: `Settings.llm = ...`.",
                    _into_core(module, node) if whole else (),
                )
            elif len(parts) == 2 and parts[1] in _OWN_PACKAGES and not set(taken) <= _STILL_IN_CORE:
                kind, name = parts[1], next(n for n in taken if n not in _STILL_IN_CORE)
                if not name[:1].isupper():
                    continue  # from llama_index.llms import openai
                maker = _MAKERS.get(name)
                package = f"llama-index-{kind}-{maker}".replace("_", "-")
                yield (
                    module, node, f"`{name}` has moved in LlamaIndex",
                    "Every AI service has a package of its own now, and older tutorials still have the old place. This "
                    "import stops with an ImportError.",
                    f"Write `from llama_index.{kind}.{maker} import {name}`, after `pip install {package}`."
                    if maker else
                    f"Look for `{name}` on llamahub.ai, which says what to install and what to import.",
                )
            elif len(parts) == 2 and parts[1] in _IN_CORE | _OWN_PACKAGES:
                yield (
                    module, node, f"`{node.module}` has moved in LlamaIndex",
                    _SPLIT_UP,
                    f"Write `from llama_index.core.{parts[1]} import {', '.join(taken)}`.", _into_core(module, node),
                )


def _into_core(module: Module, node: ast.ImportFrom) -> Changes:
    written = source_of(module, node)
    return swap(module, node, written.replace("llama_index", "llama_index.core", 1))


# ---------------------------------------------------------------- Gradio

_LEFT_OUT = {  # settings that Gradio 6 doesn't take any more, and what to do
    "gradio.ChatInterface": {
        "type": 'Delete it. A chat always works with `{"role": ..., "content": ...}` now.',
        "retry_btn": "Delete it. The button is part of every chat now.",
        "undo_btn": "Delete it. The button is part of every chat now.",
        "clear_btn": "Delete it. The button is part of every chat now.",
        "theme": "Give it to `launch`: `demo.launch(theme=...)`.",
        "css": "Give it to `launch`: `demo.launch(css=...)`.",
    },
    "gradio.Chatbot": {
        "type": 'Delete it. A chat always works with `{"role": ..., "content": ...}` now.',
        "bubble_full_width": "Delete it.", "show_copy_button": 'Write `buttons=["copy"]`.',
    },
    "gradio.Interface": {"allow_flagging": 'It\'s called `flagging_mode` now, with the same words, such as `"never"`.'},
    "gradio.Textbox": {"show_copy_button": 'Write `buttons=["copy"]`.'},
    "gradio.Audio": {"source": 'It takes a list now: `sources=["microphone"]`.'},
    "gradio.Image": {"source": 'It takes a list now: `sources=["webcam"]`.', "tool": "Delete it."},
}


@more("old-code")
def settings_of_older_gradio(facts: Facts) -> Found:
    """gr.ChatInterface(chat, type="messages")"""
    if facts.project.pins_below("gradio", "6"):
        return
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "gradio" in module.imports else ():
            settings = _LEFT_OUT.get(origin(module, call.func), {})
            for setting in call.keywords:
                if (fix := settings.get(setting.arg or "")) is None or _is_asked_about(module, call):
                    continue
                if setting.arg == "type" and const_str(setting.value) == "tuples":
                    fix = (
                        'Delete it, and keep the chat as a list of dicts: `{"role": "user", "content": message}`. It '
                        "doesn't take pairs any more."
                    )
                sure = fix.startswith("Delete it.") and setting.arg != "tool"
                yield (
                    module, setting, f"Gradio doesn't take `{setting.arg}` here any more",
                    "It was there in an older version. Since Gradio 6, Python stops here with a TypeError.",
                    fix, drop_argument(module, call, setting) if sure else (),
                )
                break


@more("wrong-message")
def pairs_of_a_gradio_chat(facts: Facts) -> Found:
    """for question, answer in history:, in a function for gr.ChatInterface"""
    if facts.project.pins_below("gradio", "6"):
        return
    for module in facts.project.modules:
        for call in module.of(ast.Call) if "gradio" in module.imports else ():
            if origin(module, call.func) != "gradio.ChatInterface" or _is_older(call):
                continue
            given = call.args[0] if call.args else keyword(call, "fn")
            target = facts.resolve(module, given) if given is not None else None
            if target is None or len(target[1].args.args) < 2:
                continue
            history = [a.arg for a in target[1].args.args if a.arg != "self"][1:2]
            for loop in walk_here(target[1]):
                if not isinstance(loop, (ast.For, ast.comprehension)) or dotted(loop.iter) not in history:
                    continue
                if not isinstance(loop.target, ast.Tuple) or len(loop.target.elts) != 2:
                    continue
                pair = ast.unparse(loop.target).strip("()")
                yield (
                    target[0], loop.target, f"`{pair}` get the words \"role\" and \"content\" here",
                    "Older versions of Gradio kept a chat in pairs. Now each message is a dict, and Python hands out "
                    "the names in it, without an error. So the model never sees what was said before.",
                    'Add the messages as they are: `messages += [{"role": m["role"], "content": m["content"]} for m in '
                    f"{history[0]}]`.",
                )
                break


def _is_older(call: ast.Call) -> bool:
    return const_str(keyword(call, "type")) == "tuples"


@more("wrong-message")
def pairs_for_a_chatbot(facts: Facts) -> Found:
    """history.append((message, answer)), for gr.Chatbot()"""
    if facts.project.pins_below("gradio", "6"):
        return
    for module in facts.project.modules:
        if "gradio" not in module.imports or not any(
            origin(module, c.func) == "gradio.Chatbot" and not _is_older(c) for c in module.of(ast.Call)
        ):
            continue
        for call in module.of(ast.Call):
            func = call.func
            if not isinstance(func, ast.Attribute) or func.attr != "append" or len(call.args) != 1:
                continue
            pair, name = call.args[0], dotted(func.value)
            scope = module.scope_of(call)
            if not isinstance(pair, (ast.Tuple, ast.List)) or len(pair.elts) != 2 or not isinstance(scope, FUNCTIONS):
                continue
            if name not in {a.arg for a in scope.args.args} or not any(
                name in {n.id for n in ast.walk(end.value) if isinstance(n, ast.Name)}
                for end in walk_here(scope) if isinstance(end, (ast.Return, ast.Yield)) and end.value is not None
            ):
                continue
            first, second = (ast.unparse(e) for e in pair.elts)
            yield (
                module, call, "Gradio doesn't take a chat in pairs any more",
                "Each message is a dict now. The page shows an error in place of the answer: \"Data incompatible with "
                'messages format".',
                f'Add two messages: `{name} += [{{"role": "user", "content": {first}}}, '
                f'{{"role": "assistant", "content": {second}}}]`.',
            )
            break


# ---------------------------------------------------------------- packages with another name

_RENAMED = {
    "duckduckgo_search": ("duckduckgo_search", "ddgs", "from ddgs import DDGS"),
    "PyPDF2": ("PyPDF2", "pypdf", "from pypdf import PdfReader"),
}


@more("old-package")
def package_with_another_name(facts: Facts) -> Found:
    """from duckduckgo_search import DDGS"""
    for module in facts.project.modules:
        for node in module.of(ast.ImportFrom, ast.Import):
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            for name in names:
                if name not in _RENAMED or getattr(node, "level", None) or _has_a_plan_b(module, node):
                    continue
                if any(n in GONE for n in _names_of(module, node)):
                    continue  # that says it already
                old, new, line = _RENAMED[name]
                yield (
                    module, node, f"`{old}` is called `{new}` now",
                    "The old package still installs, but it gets no more updates from its maker.",
                    f"Install `{new}`, and write `{line}`.",
                )
                return
