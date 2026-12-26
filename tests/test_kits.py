"""Code from old tutorials for LangChain and Pydantic AI, and the results of agents made with a kit."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pytest
from kit_cases import CASES, CHATS, Case

from botcheckup import check, check_source
from botcheckup._report import Finding

LLM = "from langchain_openai import ChatOpenAI\nllm = ChatOpenAI(model='gpt-6-luna')\n"
AGENT = "from langchain.agents import create_agent\nagent = create_agent('openai:gpt-6-luna', tools=[])\n"
PYDANTIC = "from pydantic_ai import Agent\nagent = Agent('openai:gpt-6-luna')\n"
OPENAI = "from agents import Agent, Runner\nagent = Agent(name='helper', model='gpt-6-luna')\n"


def found(source: str, name: str) -> list[Finding]:
    return [f for f in check_source(dedent(source)).findings if f.rule == name]


# ---- old-code: LangChain

@pytest.mark.parametrize("line, title, fix", [
    ("from langchain.chat_models import ChatOpenAI", "`ChatOpenAI` is no longer in `langchain.chat_models`",
     "`from langchain_openai import ChatOpenAI`"),
    ("from langchain import OpenAI", "`OpenAI` is no longer in `langchain`", "langchain_classic"),
    ("from langchain.llms import OpenAI", "`OpenAI` is no longer in `langchain.llms`", "`from langchain_openai import OpenAI`"),
    ("from langchain.embeddings.openai import OpenAIEmbeddings",
     "`OpenAIEmbeddings` is no longer in `langchain.embeddings.openai`", "`from langchain_openai import OpenAIEmbeddings`"),
    ("from langchain.prompts import PromptTemplate, ChatPromptTemplate", "`PromptTemplate` is no longer in `langchain.prompts`",
     "`from langchain_core.prompts import PromptTemplate, ChatPromptTemplate`"),
    ("from langchain.schema import HumanMessage", "`HumanMessage` is no longer in `langchain.schema`",
     "`from langchain_core.messages import HumanMessage`"),
    ("from langchain.docstore.document import Document", "`Document` is no longer in `langchain.docstore.document`",
     "`from langchain_core.documents import Document`"),
    ("from langchain.text_splitter import RecursiveCharacterTextSplitter",
     "`RecursiveCharacterTextSplitter` is no longer in `langchain.text_splitter`",
     "`from langchain_text_splitters import RecursiveCharacterTextSplitter`"),
    ("from langchain.vectorstores import FAISS", "`FAISS` is no longer in `langchain.vectorstores`",
     "`from langchain_community.vectorstores import FAISS`"),
    ("from langchain.vectorstores import Chroma", "`Chroma` is no longer in `langchain.vectorstores`",
     "`from langchain_chroma import Chroma`"),
    ("from langchain.memory import ConversationBufferMemory", "`ConversationBufferMemory` is no longer in `langchain.memory`",
     "`from langchain_classic.memory import ConversationBufferMemory`"),
    ("from langchain.chains.question_answering import load_qa_chain",
     "`load_qa_chain` is no longer in `langchain.chains.question_answering`",
     "`from langchain_classic.chains.question_answering import load_qa_chain`"),
    ("from langchain.tools import DuckDuckGoSearchRun", "`DuckDuckGoSearchRun` is no longer in `langchain.tools`",
     "`from langchain_community.tools import DuckDuckGoSearchRun`"),
    ("from langchain.agents import AgentExecutor, create_react_agent", "`AgentExecutor` is no longer in `langchain.agents`",
     "`from langchain.agents import create_agent`"),
])
def test_langchain_moved_most_of_itself(line: str, title: str, fix: str) -> None:
    [finding] = found(line, "old-code")
    assert finding.title == title
    assert fix in finding.fix


def test_one_finding_a_file_names_every_import() -> None:
    [finding] = found("""
        from langchain.agents import initialize_agent, AgentType, Tool
        from langchain.chat_models import ChatOpenAI
        from langchain.schema import HumanMessage, SystemMessage
    """, "old-code")
    assert finding.line == 2
    assert finding.fix == (
        "An agent is one line now: `from langchain.agents import create_agent`, then `agent = create_agent(model, "
        "tools=[...])`. It runs the loop for you. Write `from langchain_core.tools import Tool`, `from langchain_openai "
        "import ChatOpenAI` and `from langchain_core.messages import HumanMessage, SystemMessage` instead, and install "
        "what's missing."
    )


@pytest.mark.parametrize("source", [
    "from langchain.agents import create_agent, AgentState",
    "from langchain.agents.middleware import SummarizationMiddleware",
    "from langchain.agents.structured_output import ToolStrategy",
    "from langchain.chat_models import init_chat_model",
    "from langchain.tools import tool, BaseTool, ToolRuntime",
    "from langchain.messages import HumanMessage",
    "from langchain.embeddings import init_embeddings",
    "from langchain import agents",
    "from langchain.agents._transformer import SubagentTransformer",
    "from langchain_openai import ChatOpenAI",
    "from langchain_classic.memory import ConversationBufferMemory",
    "try:\n    from langchain.schema import Document\nexcept ImportError:\n    from langchain_core.documents import Document",
    "try:\n    from langchain_core.documents import Document\nexcept ImportError:\n    from langchain.schema import Document",
    "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from langchain.schema import Document",
    "from .langchain.schema import Document",
])
def test_imports_that_work(source: str) -> None:
    assert not found(source, "old-code")


@pytest.mark.parametrize("pin, quiet", [
    ("langchain==0.3.27", True), ("langchain<1", True), ("langchain>=0.1,<0.4", True), ("langchain>=1.0", False),
    ("langchain", False), ("langchain-core==0.3", False),
])
def test_an_older_langchain_is_left_alone(tmp_path: Path, pin: str, quiet: bool) -> None:
    (tmp_path / "requirements.txt").write_text(pin + "\n", encoding="utf-8")
    (tmp_path / "agent.py").write_text("from langchain.chat_models import ChatOpenAI\n", encoding="utf-8")
    findings = [f for f in check(tmp_path).findings if f.rule == "old-code"]
    assert bool(findings) != quiet


# ---- old-code: Pydantic AI

@pytest.mark.parametrize("source, title", [
    ("from pydantic_ai import Agent\nagent = Agent('openai:gpt-6-luna', result_type=str)", "`result_type` was removed from Pydantic AI"),
    (PYDANTIC + "agent.run_sync('hi', result_type=int)", "`result_type` was removed from Pydantic AI"),
    ("from pydantic_ai.models.openai import OpenAIModel", "`OpenAIModel` was removed from Pydantic AI"),
    ("from pydantic_ai.models.gemini import GeminiModel", "`GeminiModel` was removed from Pydantic AI"),
])
def test_old_pydantic_ai(source: str, title: str) -> None:
    assert [f.title for f in found(source, "old-code")] == [title]


@pytest.mark.parametrize("pin, titles", [
    ("pydantic-ai==0.4.2", []),
    ("pydantic-ai-slim[openai]>=1.0,<2", ["`result_type` was removed from Pydantic AI"]),
    ("pydantic_ai>=2", ["`OpenAIModel` was removed from Pydantic AI", "`result_type` was removed from Pydantic AI"]),
])
def test_what_an_older_pydantic_ai_still_has(tmp_path: Path, pin: str, titles: list[str]) -> None:
    (tmp_path / "requirements.txt").write_text(pin + "\n", encoding="utf-8")
    (tmp_path / "agent.py").write_text(
        "from pydantic_ai import Agent\nfrom pydantic_ai.models.openai import OpenAIModel\n"
        "agent = Agent(OpenAIModel('gpt-6-luna'), result_type=str)\n", encoding="utf-8",
    )
    assert [f.title for f in check(tmp_path).findings if f.rule == "old-code"] == titles


@pytest.mark.parametrize("source", [
    "from pydantic_ai import Agent\nagent = Agent('openai:gpt-6-luna', output_type=str)",
    "from pydantic_ai.models.openai import OpenAIChatModel",
    "from mine import Agent\nagent = Agent('x', result_type=str)",
])
def test_new_pydantic_ai(source: str) -> None:
    assert not found(source, "old-code")


# ---- wrong-reply: the result of an agent

@pytest.mark.parametrize("source, title, fix", [
    (PYDANTIC + "result = agent.run_sync('hi')\nprint(result.data)", "The result has no `data`", "Use `result.output`."),
    (PYDANTIC + "print(agent.run_sync('hi').final_output)", "The result has no `final_output`", "Use `result.output`."),
    (PYDANTIC + "async def main():\n    r = await agent.run('hi')\n    print(r.content)", "The result has no `content`", "Use `r.output`."),
    (OPENAI + "result = Runner.run_sync(agent, 'hi')\nprint(result.output)", "The result has no `output`", "Use `result.final_output`."),
    (OPENAI + "async def main():\n    result = await Runner.run(agent, 'hi')\n    return result.text", "The result has no `text`",
     "Use `result.final_output`."),
])
def test_the_result_has_another_name(source: str, title: str, fix: str) -> None:
    [finding] = found(source, "wrong-reply")
    assert (finding.title, finding.fix) == (title, fix)


@pytest.mark.parametrize("source", [
    PYDANTIC + "result = agent.run_sync('hi')\nprint(result.output)",
    PYDANTIC + "result = agent.run_sync('hi')\nresult.data = 1",
    PYDANTIC + "result = agent.run_sync('hi') if ready else load()\nresult = load()\nprint(result.data)",
    PYDANTIC + "result = subprocess.run(['ls'])\nprint(result.output)",
    OPENAI + "result = Runner.run_sync(agent, 'hi')\nprint(result.final_output)",
    OPENAI + "result = Runner.run_sync(agent, 'hi')\ntry:\n    print(result.output)\nexcept AttributeError:\n    pass",
    "from mine import Agent\nagent = Agent('x')\nresult = agent.run_sync('hi')\nprint(result.data)",
])
def test_results_that_are_fine(source: str) -> None:
    assert not found(source, "wrong-reply")


# ---- wrong-argument and tool-without-code: LangChain

@pytest.mark.parametrize("source", [
    AGENT + "agent.invoke({'input': 'hi'})",
    AGENT + "result = agent.invoke({'question': 'hi', 'chat_history': []})",
    AGENT + "for step in agent.stream({'input': 'hi'}):\n    print(step)",
])
def test_a_question_that_never_reaches_the_agent(source: str) -> None:
    assert [f.title for f in found(source, "wrong-argument")] == ["The question never reaches the agent"]


@pytest.mark.parametrize("source", [
    AGENT + "agent.invoke({'messages': [{'role': 'user', 'content': 'hi'}]})",
    AGENT + "agent.invoke({'messages': [], 'question': 'hi'})",
    AGENT + "agent.invoke(state)",
    "from langchain.agents import create_agent\nagent = create_agent('openai:gpt-6-luna', state_schema=Mine)\nagent.invoke({'question': 'hi'})",
    LLM + "chain = prompt | llm\nchain.invoke({'input': 'hi'})",
])
def test_input_that_arrives(source: str) -> None:
    assert not found(source, "wrong-argument")


def test_tools_that_are_thrown_away() -> None:
    [finding] = found(LLM + "llm.bind_tools([add])\nllm.invoke('What is 2 + 2?')", "tool-without-code")
    assert finding.title == "The model never gets these tools"
    assert finding.fix == "Write `llm_with_tools = llm.bind_tools([add])`, and use that one from here on."
    assert not found(LLM + "llm = llm.bind_tools([add])\nfor call in llm.invoke('hi').tool_calls:\n    run(call)", "tool-without-code")


# ---- the same mistakes that test_kits_run.py runs with the real frameworks

@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_the_mistake_is_caught_and_the_fix_is_clean(case: Case) -> None:
    assert case.rule in {f.rule for f in check_source(case.before).findings}
    assert [f for f in check_source(case.after).findings if f.level != "tip"] == []


@pytest.mark.parametrize("kit, before, after", CHATS, ids=[chat[0] for chat in CHATS])
def test_a_chat_that_forgets(kit: str, before: str, after: str) -> None:
    assert {f.rule for f in check_source(before).findings} == {"no-memory"}
    assert check_source(after).findings == []


@pytest.mark.parametrize("source", [
    "from crewai.tools import tool\n@tool('Add')\ndef add(a: int) -> int:\n    \"\"\"Add one to a number and return it.\"\"\"\n    return a + 1",
    "from langchain.tools import tool\n@tool(description='Find a city by its name.')\ndef find(city: str) -> str:\n    return city",
    "from langchain.tools import tool\n@tool(args_schema=Find)\ndef find(city: str) -> str:\n    return city",
    "from mine import tool\n@tool\ndef find(city: str) -> str:\n    return city",
    "from strands import tool\n@tool\ndef add(a: int) -> int:\n    \"\"\"Add one to a number and return it.\"\"\"\n    return a + 1\nadd(2)",
    PYDANTIC + "@agent.tool\ndef roll(ctx, sides: int) -> int:\n    \"\"\"Roll a die with this many sides.\"\"\"\n    return sides",
    PYDANTIC + "@agent.tool\ndef roll(ctx: Ctx, sides: int) -> int:\n    \"\"\"Roll a die with this many sides.\"\"\"\n    return sides",
    OPENAI + "helper = make_tool(find)\nAgent(name='A', tools=[helper])",
])
def test_tools_that_the_framework_takes(source: str) -> None:
    assert not found(source, "refused-tool")


def test_one_finding_for_a_tool_without_a_description() -> None:
    source = "from langchain.tools import tool\n@tool\ndef find(city: str) -> str:\n    return city"
    assert {f.rule for f in check_source(source).findings} == {"refused-tool"}


@pytest.mark.parametrize("body, caught", [
    ("print(f'Sunny in {city}')", True),
    ("print(f'Sunny in {city}')\n    return None", False),
    ("print('Looking')\n    return city", False),
    ("save(city)", False),
    ("print('Saved')", False),
    ("print(city)\n    yield city", False),
])
def test_a_tool_that_only_prints(body: str, caught: bool) -> None:
    source = f"from agents import function_tool\n@function_tool\ndef find(city: str) -> str:\n    \"\"\"Find the weather in a city.\"\"\"\n    {body}"
    assert bool(found(source, "lost-answer")) is caught


def test_the_claude_agent_sdk_needs_async_for() -> None:
    ask = "from claude_agent_sdk import query\nasync def main():\n    FOR message in query(prompt='Hi'):\n        print(message)\n"
    assert found(ask.replace("FOR", "for"), "missing-await")
    assert not found(ask.replace("FOR", "async for"), "missing-await")


@pytest.mark.parametrize("use", [
    "asyncio.run(session)", "await_all([session])", "print(asyncio.run(asyncio.wait_for(session, 5)))", "todo = session",
])
def test_a_session_that_is_made_later_is_fine(use: str) -> None:
    assert not found(
        "import asyncio\nfrom google.adk.sessions import InMemorySessionService\nsessions = InMemorySessionService()\n"
        f"session = sessions.create_session(app_name='app', user_id='me')\n{use}\n", "missing-await",
    )


# ---- MCP

OLD_SERVER = "from mcp.server.fastmcp import FastMCP\nmcp = FastMCP('weather', port=8000)\n"


def test_the_fix_for_an_old_mcp_server_names_its_settings() -> None:
    (finding,) = found(OLD_SERVER, "old-code")
    assert "`port` then goes to `run()`" in finding.fix and 'pip install "mcp<2"' in finding.fix


@pytest.mark.parametrize("pin", ["mcp<2", "mcp[cli]>=1.2,<2", "mcp==1.9.4", "mcp~=1.9"])
def test_a_project_that_stays_with_the_old_mcp(tmp_path: Path, pin: str) -> None:
    (tmp_path / "server.py").write_text(OLD_SERVER)
    (tmp_path / "requirements.txt").write_text("mcp>=1.2\n")
    assert [f.rule for f in check(tmp_path).findings] == ["old-code"]
    (tmp_path / "requirements.txt").write_text(pin + "\n")
    assert not check(tmp_path).findings


@pytest.mark.parametrize("source", [
    "try:\n    from mcp.server import MCPServer\nexcept ImportError:\n    from mcp.server.fastmcp import FastMCP as MCPServer\n",
    "def connect(new):\n    if new:\n        from mcp.client.streamable_http import streamable_http_client as connect\n"
    "    else:\n        from mcp.client.streamable_http import streamablehttp_client as connect\n",
    "from fastmcp import FastMCP\nmcp = FastMCP('weather', port=8000)\n@mcp.tool\ndef get_weather(city: str) -> str:\n"
    "    \"\"\"Get the weather in a city right now, such as Sunny, 21 degrees.\"\"\"\n    return 'Sunny'\n",
    "from mcp.server import MCPServer, Context\nmcp = MCPServer('x')\n@mcp.resource('notes://{day}/{+path}')\n"
    "def note(day: str, path: str, ctx: Context, short: bool = False) -> str:\n    return day\n",
    "from mcp import ClientSession\nasync def show(session: ClientSession):\n    for tool in (await session.list_tools()).tools:\n"
    "        print(getattr(tool, 'inputSchema', None) or tool.input_schema)\n",
    "from dataclasses import dataclass\nimport mcp\n@dataclass\nclass Mine:\n    inputSchema: dict\nprint(Mine({}).inputSchema)\n",
])
def test_mcp_code_that_is_fine(source: str) -> None:
    assert not check_source(source).findings


def test_a_repeated_problem_is_explained_once(tmp_path: Path) -> None:
    for name in ("one.py", "two.py"):
        (tmp_path / name).write_text(OLD_SERVER)
    report = check(tmp_path)
    assert report.to_text().count("version 2 of the") == 1
    assert "The same as line 1 of" in " ".join(report.to_text().split())
    assert report.to_agent().count("- Where: ") == 2 and report.to_agent().count("- Fix: ") == 1
