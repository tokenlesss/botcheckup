"""Addresses, MCP servers, forms and graphs: what holds the parts together. Each with healthy code that looks like it."""

from __future__ import annotations

import pytest

from botcheckup import check_source
from botcheckup._project import Project
from botcheckup._repair import mend


def of(rule: str, code: str) -> list[str]:
    return [f.title for f in check_source(code).findings if f.rule == rule]


def fixed(source: str) -> str:
    project = Project()
    project.add_source("agent.py", source)
    return mend(project, {"agent.py": source}).after.get("agent.py", source)


# ---------------------------------------------------------------- addresses and names of models

@pytest.mark.parametrize("maker, address, better", [
    ("OpenAI", "https://openrouter.ai/api/v1/chat/completions", "https://openrouter.ai/api/v1"),
    ("OpenAI", "https://api.openai.com/v1/responses", "https://api.openai.com/v1"),
    ("Anthropic", "https://api.anthropic.com/v1/messages", "https://api.anthropic.com"),
    ("Anthropic", "https://api.anthropic.com/v1", "https://api.anthropic.com"),
    ("OpenAI", "https://openrouter.ai/api/v1", None),
    ("OpenAI", "https://api.groq.com/openai/v1", None),
    ("Anthropic", "https://api.anthropic.com", None),
])
def test_an_address_with_too_much(maker: str, address: str, better: str | None) -> None:
    code = f'from {maker.lower()} import {maker}\nclient = {maker}(base_url="{address}")\nprint(client.models.list())\n'
    assert of("wrong-argument", code) == (["This address goes too far"] if better else [])
    if better:
        assert f'base_url="{better}")' in fixed(code)


@pytest.mark.parametrize("model, more, found", [
    ("llama3.2", "", True), ("qwen3:4b", ', api_base="http://localhost:11434"', True), ("mistral", "", True),
    ("ollama/llama3.2", "", False), ("gpt-6-luna", "", False), ("claude-sonnet-5-6", "", False),
    ("llama3.2", ', custom_llm_provider="ollama"', False), ("mistral-large-latest", "", False),
])
def test_who_runs_this_model(model: str, more: str, found: bool) -> None:
    ask = f'completion(model="{model}", messages=[{{"role": "user", "content": "Hi"}}]{more})'
    titles = of("other-model", f"from litellm import completion\nprint({ask})\n")
    assert titles == ([f"LiteLLM can't tell who runs `{model}`"] if found else [])


@pytest.mark.parametrize("address, model, found", [
    ("https://openrouter.ai/api/v1", "gpt-6-luna", True),
    ("https://openrouter.ai/api/v1", "openai/gpt-6-luna", False),
    ("https://openrouter.ai/api/v1", "openrouter/auto", False),
    ("https://api.together.xyz/v1", "some-model", False),
])
def test_the_makers_name_at_openrouter(address: str, model: str, found: bool) -> None:
    code = (f'from openai import OpenAI\nclient = OpenAI(base_url="{address}", api_key="x")\n'
            f'client.chat.completions.create(model="{model}", messages=[{{"role": "user", "content": "Hi"}}])\n')
    assert of("other-model", code) == ([f"`{model}` lacks its maker's name"] if found else [])


# ---------------------------------------------------------------- MCP servers

AGENT = '''import asyncio
from agents import Agent, Runner
from agents.mcp import MCPServerStdio
server = MCPServerStdio(params={"command": "npx", "args": ["-y", "some-server"]})
agent = Agent(name="Files", instructions="Help.", mcp_servers=[server])
async def main():
    RUN
asyncio.run(main())
'''


@pytest.mark.parametrize("run, found", [
    ('print((await Runner.run(agent, "Hi")).final_output)', True),
    ('async with server:\n        print((await Runner.run(agent, "Hi")).final_output)', False),
    ('async with watched(server) as server:\n        print((await Runner.run(agent, "Hi")).final_output)', False),
    ("print(agent.name)", False),
    ('await server.connect()\n    print((await Runner.run(agent, "Hi")).final_output)', False),
])
def test_a_server_that_isnt_started(run: str, found: bool) -> None:
    assert of("too-early", AGENT.replace("RUN", run)) == (["This MCP server is never started"] if found else [])


def test_a_server_that_is_made_and_started_in_one_line() -> None:
    code = AGENT.replace("server = MCP", "_ = MCP").replace("agent = Agent", "maker = Agent").replace("mcp_servers=[server]", "")
    run = ('async with MCPServerStdio(params={"command": "npx"}) as server:\n        '
           'await Runner.run(Agent(name="A", mcp_servers=[server]), "Hi")')
    assert of("too-early", code.replace("RUN", run)) == []


@pytest.mark.parametrize("made, after", [
    ('StdioServerParameters(command="python server.py")', 'StdioServerParameters(command="python", args=["server.py"])'),
    ('StdioServerParameters(command="uv run server.py", args=[])', ""),
    ('MCPServerStdio(params={"command": "npx -y some-server"})', 'params={"command": "npx", "args": ["-y", "some-server"]}'),
    ('StdioServerParameters(command="python", args=["server.py"])', None),
    ('StdioServerParameters(command="C:/Program Files/node.exe", args=["server.js"])', None),
])
def test_a_command_in_one_piece(made: str, after: str | None) -> None:
    code = f"from mcp import StdioServerParameters\nfrom agents.mcp import MCPServerStdio\nserver = {made}\nprint(server)\n"
    assert of("wrong-argument", code) == ([] if after is None else ["The command and its arguments are in one text"])
    assert (after or "") in fixed(code)


# ---------------------------------------------------------------- forms

@pytest.mark.parametrize("fields, form, title", [
    ("name: str", "Page", None),
    ("name: str\n    facts: dict[str, str]", "Page", "OpenAI doesn't take the dict in `Page`"),
    ("name: str", "list[Page]", "The form has to be a class, and not a list"),
    ("name: str\n    facts: list[str]", "Page", None),
])
def test_a_form_that_cant_be_used(fields: str, form: str, title: str | None) -> None:
    code = (f"from openai import OpenAI\nfrom pydantic import BaseModel\nclass Page(BaseModel):\n    {fields}\n"
            f'r = OpenAI().responses.parse(model="gpt-6-luna", input="Hi", text_format={form})\nprint(r.output_parsed)\n')
    assert of("wrong-argument", code) == ([title] if title else [])


# ---------------------------------------------------------------- graphs

GRAPH = '''from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph

llm = ChatOpenAI(model="gpt-6-luna")

def chat(state: MessagesState):
    BACK

graph = StateGraph(MessagesState)
graph.add_node("chat", chat)
EDGES
app = graph.compile()
print(app.invoke({"messages": [("user", "Hi")]}))
'''
GOOD, START = 'return {"messages": [llm.invoke(state["messages"])]}', 'graph.add_edge(START, "chat")'


@pytest.mark.parametrize("back, edges, title", [
    (GOOD, START, None),
    ('return llm.invoke(state["messages"])', START, "The node `chat` has to give back a dict"),
    ('reply = llm.invoke(state["messages"])\n    return reply', START, "The node `chat` has to give back a dict"),
    ('return "Hello"', START, "The node `chat` has to give back a dict"),
    ('return chain.invoke(state["messages"])', START, None),  # it may well give back a dict
    (GOOD, 'graph.add_edge("chat", END)', "This graph has no start"),
    (GOOD, 'graph.set_entry_point("chat")', None),
    (GOOD, 'graph.add_conditional_edges(START, choose)', None),
    (GOOD, 'graph.add_edge(START, "chatbot")', "There's no node `chatbot` in this graph"),
    (GOOD, f'@graph.add_node\ndef tools(state):\n    return {{}}\n{START}\ngraph.add_edge("chat", "tools")', None),
    (GOOD, "# Add edges...", None),
    (GOOD, f'more(graph)\n{START}\ngraph.add_edge("chat", "tools")', None),  # more() may add that node
    (GOOD, f'for n in names:\n    graph.add_node(n, chat)\n{START}\ngraph.add_edge("chat", "tools")', None),
    (GOOD, f'{START}\ngraph.add_node(tools)\ngraph.add_edge("chat", "tools")', None),
])
def test_the_steps_of_a_graph(back: str, edges: str, title: str | None) -> None:
    code = GRAPH.replace("BACK", back).replace("EDGES", edges)
    assert of("wrong-argument", code) == ([title] if title else [])


def test_the_graph_is_fixed() -> None:
    code = GRAPH.replace("EDGES", 'graph.add_edge(START, "chatbot")').replace("BACK", 'return llm.invoke(state["messages"])')
    after = fixed(code)
    assert 'graph.add_edge(START, "chat")' in after and 'return {"messages": llm.invoke(state["messages"])}' in after


# ---------------------------------------------------------------- pieces, and the conversation of a page

@pytest.mark.parametrize("body, found", [
    ("for piece in stream:\n        return piece.choices[0].delta.content", True),
    ("for piece in stream:\n        yield piece.choices[0].delta.content", False),
    ("text = ''\n    for piece in stream:\n        text += piece.choices[0].delta.content or ''\n    return text", False),
])
def test_only_the_first_piece(body: str, found: bool) -> None:
    code = ("from openai import OpenAI\nclient = OpenAI()\ndef ask(q):\n"
            '    stream = client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": q}], '
            f'stream=True)\n    {body}\nprint(ask("Hi"))\n')
    assert ("This gives back only the first piece" in of("python-slip", code)) is found


@pytest.mark.parametrize("kept", ["st.session_state.messages", 'st.session_state["messages"]'])
def test_the_conversation_of_a_streamlit_page(kept: str) -> None:
    code = f'''import streamlit as st
from google import genai
client = genai.Client()
if "messages" not in st.session_state:
    {kept} = []
if q := st.chat_input("Ask"):
    {kept}.append({{"role": "user", "parts": [{{"text": q}}]}})
    r = client.models.generate_content(model="gemini-3-flash", contents={kept})
    {kept}.append({{"role": "ROLE", "parts": [{{"text": r.text}}]}})
    st.write(r.text)
'''
    assert of("wrong-message", code.replace("ROLE", "model")) == []
    assert of("wrong-message", code.replace("ROLE", "assistant")) == ["Gemini doesn't know the role `assistant`"]
