"""Mistakes with frameworks, each with the code before and after the fix.

test_kits.py looks whether botcheckup finds the one before and leaves the one after alone. test_kits_run.py runs both
with the real framework, so it notices when a framework changes.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    kit: str  # the package it needs
    rule: str
    before: str
    after: str
    error: str = ""  # what the code before stops with
    proof: str = ""  # or else what's only true after the fix. `last` is what the AI service got last.

    @property
    def name(self) -> str:
        return f"{self.kit}-{self.rule}-{self.before.strip().splitlines()[-1].strip()[:40]}"


LANGCHAIN = """
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-5.4-mini")
"""
ASK = '{"messages": [{"role": "user", "content": "Hi"}]}'
ADD = '''
@tool
def add(a: int, b: int) -> int:
    """Add two whole numbers and give back the sum."""
    return a + b
'''
AGENT = LANGCHAIN + ADD + "agent = create_agent(llm, tools=[add])\n"
PYDANTIC = """
from pydantic_ai import Agent, RunContext

agent = Agent("openai-chat:gpt-5.4-mini")
"""
OPENAI = """
from agents import Agent, Runner, function_tool
"""
WEATHER = '''
def get_weather(city: str) -> str:
    """Get the weather in a city right now, such as "Sunny, 21 degrees"."""
    return "Sunny, 21 degrees"
'''
CREW = """
from crewai import Agent, Crew, Task
from crewai.tools import tool

writer = Agent(role="Writer", goal="Write a post", backstory="You like short words.", llm="openai/gpt-5.4-mini")
"""
GRAPH = LANGCHAIN.replace("from langchain.agents import create_agent\nfrom langchain.tools import tool\n", "") + """
from typing import Annotated, TypedDict
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages

class State(TypedDict):
    PLAN

def bot(state):
    return {"messages": [llm.invoke(state["messages"])]}

graph = StateGraph(State)
graph.add_node("bot", bot)
graph.add_edge(START, "bot")
"""
STEPS = """
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph

llm = ChatOpenAI(model="gpt-5.4-mini")

def chat(state: MessagesState):
    return BACK

graph = StateGraph(MessagesState)
graph.add_node("chat", chat)
graph.add_edge(FIRST)
app = graph.compile()
end = app.invoke({"messages": [("user", "Hi")]})
"""
RUN = "print((await Runner.run(agent, 'Hi')).final_output)"
SERVER = """
import asyncio
import sys
from pathlib import Path
from agents import Agent, Runner
from agents.mcp import MCPServerStdio

PYTHON = sys.executable
Path("server.py").write_text("from mcp.server.mcpserver import MCPServer\\nMCPServer('empty').run()\\n", encoding="utf-8")
server = MCPServerStdio(params={'command': PYTHON, 'args': ['server.py']}, client_session_timeout_seconds=60)
agent = Agent(name="Files", instructions="Help.", mcp_servers=[server])

async def main():
    RUN

asyncio.run(main())
"""
PROMPT = """
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-5.4-mini")
prompt = ChatPromptTemplate.from_template("Use this: {context}. Question: {question}")
"""
SPLITTER = """
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

llm = ChatOpenAI(model="gpt-5.4-mini")
text = "Cats sleep a lot. " * 9
splitter = RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=0)
"""
CHROMA = """
import chromadb
from openai import OpenAI

print(OpenAI().chat.completions.create(model="gpt-5.4-mini", messages=[{"role": "user", "content": "Hi"}]))
"""
SMOL = """
from smolagents import CodeAgent, OpenAIModel, tool

model = OpenAIModel(model_id="gpt-5.4-mini")
"""
ADK = """
import asyncio
from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
"""
ADK_RUNNER = ADK + """
agent = Agent(name="helper", model="gemini-3.6-flash")
sessions = InMemorySessionService()
runner = Runner(agent=agent, app_name="app", session_service=sessions)
"""
SESSION = "asyncio.run(sessions.create_session(app_name='app', user_id='me', session_id='1'))\n"
HELLO = "types.Content(role='user', parts=[types.Part(text='Hi')])"

CASES = [
    # LangChain
    Case(
        "langchain", "refused-tool",
        LANGCHAIN + "@tool\ndef find(city: str) -> str:\n    return city",
        LANGCHAIN + '@tool\ndef find(city: str) -> str:\n    """Find a city by its name and give back its code."""\n    return city',
        error="must have a docstring",
    ),
    Case(
        "langchain", "refused-tool",
        LANGCHAIN + "def find(city: str) -> str:\n    return city\n\nagent = create_agent(llm, tools=[find])",
        LANGCHAIN + WEATHER + "agent = create_agent(llm, tools=[get_weather])",
        error="must have a docstring",
    ),
    Case("langchain", "refused-tool", LANGCHAIN + ADD + "print(add(2, 3))", LANGCHAIN + ADD + "print(add.invoke({'a': 2, 'b': 3}))",
         error="not callable"),
    Case("langchain", "wrong-argument", LANGCHAIN + "agent = create_agent(llm, tools=[], prompt='Be kind.')",
         LANGCHAIN + "agent = create_agent(llm, tools=[], system_prompt='Be kind.')", error="unexpected keyword argument 'prompt'"),
    Case("langchain", "wrong-argument", AGENT + "agent.invoke({'input': 'Hi'})", AGENT + f"agent.invoke({ASK})", error="messages"),
    Case("langchain", "old-code", AGENT + "agent.run('Hi')", AGENT + f"agent.invoke({ASK})", error="no attribute 'run'"),
    Case("langchain", "old-code", LANGCHAIN + "llm('Hi')", LANGCHAIN + "llm.invoke('Hi').content", error="not callable"),
    Case("langchain", "old-code", LANGCHAIN + "llm.predict('Hi')", LANGCHAIN + "llm.invoke('Hi').content", error="no attribute 'predict'"),
    Case("langchain", "old-code", "from langchain.chat_models import ChatOpenAI", "from langchain_openai import ChatOpenAI",
         error="cannot import name 'ChatOpenAI'"),
    Case("langchain", "old-code", "from langchain.prompts import PromptTemplate", "from langchain_core.prompts import PromptTemplate",
         error="No module named 'langchain.prompts'"),
    Case("langchain", "old-code", "from langchain.agents import AgentExecutor", "from langchain.agents import create_agent",
         error="cannot import name 'AgentExecutor'"),
    Case("langchain", "wrong-reply", AGENT + f"result = agent.invoke({ASK})\nprint(result['output'])",
         AGENT + f"result = agent.invoke({ASK})\nprint(result['messages'][-1].content)", error="output"),
    Case("langchain", "wrong-reply", AGENT + f"result = agent.invoke({ASK})\nprint(result.content)",
         AGENT + f"result = agent.invoke({ASK})\nprint(result['messages'][-1].content)", error="no attribute 'content'"),
    Case("langchain", "wrong-reply", LANGCHAIN + "reply = llm.invoke('Hi')\nprint(reply['content'])",
         LANGCHAIN + "reply = llm.invoke('Hi')\nprint(reply.content)", error="not subscriptable"),
    Case("langchain", "wrong-reply", LANGCHAIN + "words = llm.invoke('Hi').split()",
         LANGCHAIN + "words = llm.invoke('Hi').content.split()", error="no attribute 'split'"),
    Case("langchain", "wrong-reply", LANGCHAIN + "print(llm.invoke('Hi').choices[0].message.content)",
         LANGCHAIN + "print(llm.invoke('Hi').content)", error="no attribute 'choices'"),
    Case("langchain", "tool-without-code", LANGCHAIN + ADD + "llm.bind_tools([add])\nllm.invoke('What is 2 + 3?')",
         AGENT + f"agent.invoke({ASK})", proof="last['tools']"),
    Case("langchain", "tool-without-code", LANGCHAIN + ADD + "reply = llm.bind_tools([add]).invoke('What is 2 + 3?').content",
         AGENT + f"reply = agent.invoke({ASK})['messages'][-1].content", proof="reply"),
    # Pydantic AI
    Case("pydantic_ai", "old-code", PYDANTIC + "agent = Agent('openai-chat:gpt-5.4-mini', result_type=str)",
         PYDANTIC + "agent = Agent('openai-chat:gpt-5.4-mini', output_type=str)", error="unexpected keyword argument 'result_type'"),
    Case("pydantic_ai", "old-code", "from pydantic_ai.models.openai import OpenAIModel",
         "from pydantic_ai.models.openai import OpenAIChatModel", error="OpenAIModel"),
    Case("pydantic_ai", "old-code", PYDANTIC + "agent.invoke('Hi')", PYDANTIC + "agent.run_sync('Hi')", error="no attribute 'invoke'"),
    Case("pydantic_ai", "wrong-argument", PYDANTIC + "agent = Agent('openai-chat:gpt-5.4-mini', prompt='Be kind.')",
         PYDANTIC + "agent = Agent('openai-chat:gpt-5.4-mini', instructions='Be kind.')", error="unexpected keyword argument 'prompt'"),
    Case("pydantic_ai", "wrong-reply", PYDANTIC + "print(agent.run_sync('Hi').data)", PYDANTIC + "print(agent.run_sync('Hi').output)",
         error="no attribute 'data'"),
    Case(
        "pydantic_ai", "refused-tool",
        PYDANTIC + '@agent.tool\ndef roll() -> int:\n    """Roll a die and give back the number."""\n    return 4\n\nagent.run_sync("Roll")',
        PYDANTIC + '@agent.tool_plain\ndef roll() -> int:\n    """Roll a die and give back the number."""\n    return 4\n\nagent.run_sync("Roll")',
        error="roll",
    ),
    Case(
        "pydantic_ai", "refused-tool",
        PYDANTIC + "@agent.tool" + WEATHER + "agent.run_sync('Hi')", PYDANTIC + "@agent.tool_plain" + WEATHER + "agent.run_sync('Hi')",
        error="must be annotated with RunContext",
    ),
    Case(
        "pydantic_ai", "refused-tool",
        PYDANTIC + "@agent.tool_plain\ndef name(ctx: RunContext[str]) -> str:\n    return ctx.deps",
        PYDANTIC + "@agent.tool\ndef name(ctx: RunContext[str]) -> str:\n    return ctx.deps", error="can only be used with tools that take context",
    ),
    # OpenAI Agents SDK
    Case("agents", "refused-tool", OPENAI + WEATHER + "agent = Agent(name='A', tools=[get_weather])\nRunner.run_sync(agent, 'Hi')",
         OPENAI + "@function_tool" + WEATHER + "agent = Agent(name='A', tools=[get_weather])\nRunner.run_sync(agent, 'Hi')", error="tool"),
    Case("agents", "refused-tool", OPENAI + "@function_tool" + WEATHER + "print(get_weather('Oslo'))",
         OPENAI + WEATHER + "print(get_weather('Oslo'))", error="not callable"),
    Case("agents", "wrong-argument", OPENAI + "agent = Agent(name='A', system_prompt='Be kind.')",
         OPENAI + "agent = Agent(name='A', instructions='Be kind.')", error="unexpected keyword argument 'system_prompt'"),
    Case("agents", "wrong-argument", OPENAI + "agent = Agent(instructions='Be kind.')", OPENAI + "agent = Agent(name='A', instructions='Be kind.')",
         error="'name'"),
    Case("agents", "old-code", OPENAI + "agent = Agent(name='A')\nagent.run('Hi')", OPENAI + "agent = Agent(name='A')\nRunner.run_sync(agent, 'Hi')",
         error="no attribute 'run'"),
    Case("agents", "wrong-reply", OPENAI + "print(Runner.run_sync(Agent(name='A'), 'Hi').output)",
         OPENAI + "print(Runner.run_sync(Agent(name='A'), 'Hi').final_output)", error="no attribute 'output'"),
    Case(
        "agents", "lost-answer",
        OPENAI + "@function_tool" + WEATHER.replace("return ", "print(city, ").replace('degrees"\n', 'degrees")\n')
        + "Runner.run_sync(Agent(name='A', tools=[get_weather]), 'Hi')",
        OPENAI + "@function_tool" + WEATHER + "Runner.run_sync(Agent(name='A', tools=[get_weather]), 'Hi')",
        proof="'Sunny' in last['messages'][-1]['content']",
    ),
    # CrewAI
    Case("crewai", "refused-tool", CREW + WEATHER + "Agent(role='a', goal='b', backstory='c', llm='openai/gpt-5.4-mini', tools=[get_weather])",
         CREW + "@tool('Weather')" + WEATHER + "Agent(role='a', goal='b', backstory='c', llm='openai/gpt-5.4-mini', tools=[get_weather])",
         error="BaseTool"),
    Case("crewai", "refused-tool", CREW + "@tool('Find')\ndef find(city: str) -> str:\n    return city",
         CREW + "@tool('Find')" + WEATHER, error="must have a docstring"),
    Case("crewai", "refused-tool", CREW + "@tool('Weather')" + WEATHER + "get_weather('Oslo')", CREW + WEATHER + "get_weather('Oslo')",
         error="not callable"),
    Case("crewai", "wrong-argument", CREW + "task = Task(description='Write a post', agent=writer)",
         CREW + "task = Task(description='Write a post', expected_output='Three lines', agent=writer)", error="expected_output"),
    Case("crewai", "wrong-argument", CREW + "Agent(role='Writer', goal='Write', llm='openai/gpt-5.4-mini')",
         CREW + "Agent(role='Writer', goal='Write', backstory='You write.', llm='openai/gpt-5.4-mini')", error="backstory"),
    Case("crewai", "old-code", CREW + "crew = Crew(agents=[writer], tasks=[])\ncrew.run()", CREW + "crew = Crew(agents=[writer], tasks=[])\ncrew.kickoff",
         error="no attribute 'run'"),
    # smolagents
    Case("smolagents", "refused-tool", SMOL + WEATHER + "CodeAgent(tools=[get_weather], model=model)",
         SMOL + '@tool\ndef get_weather(city: str) -> str:\n    """Get the weather in a city right now.\n\n    Args:\n        city: The city.\n    """\n'
         "    return 'Sunny'\n\nCodeAgent(tools=[get_weather], model=model)", error="BaseTool"),
    Case("smolagents", "refused-tool", SMOL + '@tool\ndef find(city) -> str:\n    """Find a city by name.\n\n    Args:\n        city: The city.\n    """\n    return city',
         SMOL + '@tool\ndef find(city: str) -> str:\n    """Find a city by name.\n\n    Args:\n        city: The city.\n    """\n    return city',
         error="missing a type hint"),
    Case("smolagents", "refused-tool", SMOL + '@tool\ndef find(city: str):\n    """Find a city by name.\n\n    Args:\n        city: The city.\n    """\n    return city',
         SMOL + '@tool\ndef find(city: str) -> str:\n    """Find a city by name.\n\n    Args:\n        city: The city.\n    """\n    return city',
         error="return type"),
    Case("smolagents", "refused-tool", SMOL + '@tool\ndef find(city: str) -> str:\n    """Find a city by its name."""\n    return city',
         SMOL + '@tool\ndef find(city: str) -> str:\n    """Find a city by name.\n\n    Args:\n        city: The city.\n    """\n    return city',
         error="no description for the argument"),
    # Google's agent kit
    Case("google.adk", "wrong-argument", ADK + "Agent(name='Weather Helper', model='gemini-3.6-flash')",
         ADK + "Agent(name='weather_helper', model='gemini-3.6-flash')", error="valid Python identifier"),
    Case("google.adk", "wrong-argument", ADK + "Agent(name='helper', model='gemini-3.6-flash', instructions='Be kind.')",
         ADK + "Agent(name='helper', model='gemini-3.6-flash', instruction='Be kind.')", error="instructions"),
    Case("google.adk", "wrong-argument", ADK_RUNNER + SESSION + "list(runner.run(user_id='me', session_id='1', new_message='Hi'))",
         ADK_RUNNER + SESSION + f"list(runner.run(user_id='me', session_id='1', new_message={HELLO}))", error="no attribute 'role'"),
    Case("google.adk", "missing-await", ADK_RUNNER + "sessions.create_session(app_name='app', user_id='me', session_id='1')\n"
         f"list(runner.run(user_id='me', session_id='1', new_message={HELLO}))",
         ADK_RUNNER + SESSION + f"list(runner.run(user_id='me', session_id='1', new_message={HELLO}))", error="Session not found"),
    Case("google.adk", "missing-await", ADK_RUNNER + "session = sessions.create_session(app_name='app', user_id='me')\nprint(session.id)",
         ADK_RUNNER + "session = asyncio.run(sessions.create_session(app_name='app', user_id='me'))\nprint(session.id)",
         error="no attribute 'id'"),
    Case("google.adk", "wrong-argument", ADK + "Agent(name='weather agent', model='gemini-2.0-flash')",
         ADK + "Agent(name='weather_agent', model='gemini-3.6-flash')", error="valid Python identifier"),
    # Replies that come in pieces
    Case("langchain", "missing-await", LANGCHAIN + "async def main():\n    for piece in llm.astream('Hi'):\n        print(piece.content)\n\n"
         "import asyncio\nasyncio.run(main())",
         LANGCHAIN + "for piece in llm.stream('Hi'):\n    print(piece.content)", error="not iterable"),
    Case("google.adk", "missing-await", ADK_RUNNER + SESSION
         + f"for event in runner.run_async(user_id='me', session_id='1', new_message={HELLO}):\n    print(event)",
         ADK_RUNNER + SESSION + f"async def main():\n    async for event in runner.run_async(user_id='me', session_id='1', "
         f"new_message={HELLO}):\n        print(event)\n\nasyncio.run(main())", error="not iterable"),
]

MCP = "from mcp.server import MCPServer\nmcp = MCPServer('notes')\n"
# A tool with a database. Most frameworks run it in another thread.
NOTE = """
def add_note(text: str) -> str:
    \"\"\"Save a short note, such as "Buy milk", for later.\"\"\"
    try:
        OPEN
            db.execute("INSERT INTO notes VALUES (?)", (text,))
            db.commit()
        said.append("Saved")
    except sqlite3.ProgrammingError as error:
        said.append(str(error))
    return said[-1]
"""
SHOP = "import sqlite3\nsaid = []\nwith sqlite3.connect('notes.db') as db:\n    db.execute('CREATE TABLE IF NOT EXISTS notes (text)')\n"
OUTSIDE = SHOP + "db = sqlite3.connect('notes.db')\n"


def note(decorator: str, inside: bool = False) -> str:
    return decorator + NOTE.replace("OPEN", "with sqlite3.connect('notes.db') as db:" if inside else "if True:")


def threads(kit: str, start: str, decorator: str, end: str) -> Case:
    return Case(kit, "wrong-thread", start + OUTSIDE + note(decorator) + end, start + SHOP + note(decorator, True) + end,
                proof="set(said) == {'Saved'}")


CASES += [
    threads("langchain", LANGCHAIN, "@tool", f"create_agent(llm, tools=[add_note]).invoke({ASK})"),
    threads("agents", OPENAI, "@function_tool", "Runner.run_sync(Agent(name='A', tools=[add_note]), 'Hi')"),
    threads("pydantic_ai", PYDANTIC, "@agent.tool_plain", "agent.run_sync('Hi')"),
    threads("mcp", MCP, "@mcp.tool()", "import asyncio\nasyncio.run(mcp.call_tool('add_note', {'text': 'Buy milk'}))"),
]
WEATHER = '''
@mcp.tool()
def get_weather(city: str) -> str:
    """Get the weather in a city right now, such as "Sunny, 21 degrees"."""
    return "Sunny"
'''
CASES += [
    Case("mcp", "old-code", "from mcp.server.fastmcp import FastMCP\nmcp = FastMCP('weather')\n" + WEATHER, MCP + WEATHER,
         error="mcp.server.fastmcp"),
    Case("mcp", "old-code", "from mcp.server import FastMCP\nmcp = FastMCP('weather')\n" + WEATHER, MCP + WEATHER, error="FastMCP"),
    Case("mcp", "old-code", "from mcp.client.streamable_http import streamablehttp_client",
         "from mcp.client.streamable_http import streamable_http_client", error="streamablehttp_client"),
    Case("mcp", "old-code", "from mcp.shared.exceptions import McpError", "from mcp import MCPError", error="McpError"),
    Case("mcp", "old-code", "from mcp.server import Server\nserver = Server('weather')\n@server.list_tools()\nasync def tools():\n    return []",
         MCP + WEATHER, error="no attribute 'list_tools'"),
    Case("mcp", "old-code", MCP + WEATHER + "import asyncio\nprint([tool.inputSchema for tool in asyncio.run(mcp.list_tools())])",
         MCP + WEATHER + "import asyncio\nprint([tool.input_schema for tool in asyncio.run(mcp.list_tools())])", error="inputSchema"),
    Case("mcp", "refused-tool", MCP + WEATHER.replace("tool()", "tool"), MCP + WEATHER, error="Did you forget to call it"),
    Case("mcp", "wrong-argument", MCP.replace("'notes'", "'notes', port=8000"), MCP + "if False:\n    mcp.run(transport='streamable-http', port=8000)",
         error="unexpected keyword argument 'port'"),
    Case("mcp", "wrong-argument", MCP + "@mcp.resource('notes://{id}')\ndef note(name: str) -> str:\n    return name",
         MCP + "@mcp.resource('notes://{name}')\ndef note(name: str) -> str:\n    return name", error="Mismatch between URI parameters"),
    Case("mcp", "wrong-argument", MCP + "@mcp.resource('notes://all')\ndef notes(day: str) -> str:\n    return day",
         MCP + "@mcp.resource('notes://all/{day}')\ndef notes(day: str) -> str:\n    return day", error="declares parameters"),
    Case("langgraph", "wrong-argument", GRAPH.replace("PLAN", "messages: Annotated[list, add_messages]") + "graph.invoke(" + ASK + ")",
         GRAPH.replace("PLAN", "messages: Annotated[list, add_messages]") + "app = graph.compile()\napp.invoke(" + ASK + ")",
         error="no attribute 'invoke'"),
    Case("langgraph", "memory-wiped", GRAPH.replace("PLAN", "messages: list") + "end = graph.compile().invoke(" + ASK + ")",
         GRAPH.replace("PLAN", "messages: Annotated[list, add_messages]") + "end = graph.compile().invoke(" + ASK + ")",
         proof="len(end['messages']) == 2"),
    # the errors that people ask about most
    Case("langchain", "wrong-argument",
         f"{AGENT}from langgraph.checkpoint.memory import InMemorySaver\n"
         f"helper = create_agent(llm, tools=[add], checkpointer=InMemorySaver())\nend = helper.invoke({ASK})\n",
         f"{AGENT}from langgraph.checkpoint.memory import InMemorySaver\n"
         "helper = create_agent(llm, tools=[add], checkpointer=InMemorySaver())\n"
         f'end = helper.invoke({ASK}, {{"configurable": {{"thread_id": "1"}}}})\n',
         error="Checkpointer requires"),
    Case("langchain", "broken-prompt",
         f"{PROMPT}chain = prompt | llm\nprint(chain.invoke({{'question': 'Why?'}}).text)\n",
         f"{PROMPT}chain = prompt | llm\nprint(chain.invoke({{'question': 'Why?', 'context': 'Cats sleep.'}}).text)\n",
         error="missing variables {'context'}"),
    Case("langchain_text_splitters", "wrong-argument",
         f"{SPLITTER}docs = splitter.split_documents(text)\nprint(llm.invoke(docs[0].page_content).text)\n",
         f"{SPLITTER}docs = splitter.create_documents([text])\nprint(llm.invoke(docs[0].page_content).text)\n",
         error="'str' object has no attribute 'page_content'"),
    Case("langchain", "wrong-argument", STEPS.replace("BACK", "'Hello'").replace("FIRST", "START, 'chat'"),
         STEPS.replace("BACK", "{'messages': [llm.invoke(state['messages'])]}").replace("FIRST", "START, 'chat'"),
         error="InvalidUpdateError"),
    Case("langchain", "wrong-argument", STEPS.replace("BACK", "llm.invoke(state['messages'])").replace("FIRST", "START, 'chat'"),
         STEPS.replace("BACK", "{'messages': llm.invoke(state['messages'])}").replace("FIRST", "START, 'chat'"),
         proof="len(end['messages']) == 2"),
    Case("langchain", "wrong-argument",
         STEPS.replace("BACK", "{'messages': [llm.invoke(state['messages'])]}").replace("FIRST", "'chat', END"),
         STEPS.replace("BACK", "{'messages': [llm.invoke(state['messages'])]}").replace("FIRST", "START, 'chat'"),
         error="Graph must have an entrypoint"),
    Case("langchain", "wrong-argument",
         STEPS.replace("BACK", "{'messages': [llm.invoke(state['messages'])]}").replace("FIRST", "START, 'chatbot'"),
         STEPS.replace("BACK", "{'messages': [llm.invoke(state['messages'])]}").replace("FIRST", "START, 'chat'"),
         error="unknown node `chatbot`"),
    Case("agents", "too-early", SERVER.replace("RUN", RUN), SERVER.replace("RUN", f"async with server:\n        {RUN}"),
         error="Server not initialized"),
    Case("agents", "wrong-argument",
         SERVER.replace("RUN", f"async with server:\n        {RUN}").replace("PYTHON, 'args': ['server.py']", "'python server.py'"),
         SERVER.replace("RUN", f"async with server:\n        {RUN}"), error="FileNotFoundError"),
    Case("chromadb", "second-run",
         CHROMA + "for turn in range(2):\n    db = chromadb.PersistentClient(path='db')\n    docs = db.create_collection('docs')\n",
         CHROMA + "for turn in range(2):\n    db = chromadb.PersistentClient(path='db')\n"
         "    docs = db.get_or_create_collection('docs')\n", error="already exists"),
    Case("chromadb", "wrong-argument",
         CHROMA + "docs = chromadb.Client().get_or_create_collection('docs')\ndocs.add(documents=['a'], embeddings=[[1.0, 0.0]])\n",
         CHROMA + "docs = chromadb.Client().get_or_create_collection('docs')\n"
         "docs.add(documents=['a'], embeddings=[[1.0, 0.0]], ids=['1'])\n", error="'ids'"),
]

# Chats that forget, and that remember after the fix.
CHATS = [
    (
        "langchain",
        "from langchain.agents import create_agent\nagent = create_agent('openai:gpt-5.4-mini', tools=[])\n"
        "while True:\n    question = input('You: ')\n"
        "    result = agent.invoke({'messages': [{'role': 'user', 'content': question}]})\n    print(result['messages'][-1].content)\n",
        "from langchain.agents import create_agent\nfrom langgraph.checkpoint.memory import InMemorySaver\n"
        "agent = create_agent('openai:gpt-5.4-mini', tools=[], checkpointer=InMemorySaver())\n"
        "while True:\n    question = input('You: ')\n"
        "    result = agent.invoke({'messages': [{'role': 'user', 'content': question}]}, config={'configurable': {'thread_id': '1'}})\n"
        "    print(result['messages'][-1].content)\n",
    ),
    (
        "pydantic_ai",
        PYDANTIC + "while True:\n    result = agent.run_sync(input('You: '))\n    print(result.output)\n",
        PYDANTIC + "history = []\nwhile True:\n    result = agent.run_sync(input('You: '), message_history=history)\n"
        "    history = result.all_messages()\n    print(result.output)\n",
    ),
    (
        "agents",
        OPENAI + "agent = Agent(name='A')\nwhile True:\n    question = input('You: ')\n"
        "    print(Runner.run_sync(agent, question).final_output)\n",
        OPENAI + "from agents import SQLiteSession\nagent = Agent(name='A')\nsession = SQLiteSession('chat')\n"
        "while True:\n    question = input('You: ')\n    print(Runner.run_sync(agent, question, session=session).final_output)\n",
    ),
]
