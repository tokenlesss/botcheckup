"""Messages that an AI service refuses: text where a list is needed, roles it doesn't know, text in the wrong place."""

from __future__ import annotations

import pytest
from message_cases import CASES, START

from botcheckup import check_source

OLLAMA = "import ollama\nquestion = input()\n"
LANGCHAIN = "from langchain_openai import ChatOpenAI\nllm = ChatOpenAI(model='gpt-6-luna')\n"


def titles(source: str) -> list[str]:
    return [f.title for f in check_source(source).findings if f.rule == "wrong-message"]


@pytest.mark.parametrize("api, before, after, _", CASES)
def test_messages_before_and_after(api: str, before: str, after: str, _: str) -> None:
    assert len(titles(START[api] + before)) == 1
    assert titles(START[api] + after) == []


@pytest.mark.parametrize("source, title", [
    (OLLAMA + "ollama.chat(model='qwen3.5', messages=question)", "`messages` is only text here"),
    (OLLAMA + "ollama.chat(model='qwen3.5', messages=[{'role': 'ai', 'content': question}])", "Ollama doesn't know the role `ai`"),
    (OLLAMA + "ollama.chat(model='qwen3.5', messages=[{'role': 'user', 'text': question}])", "goes in `content`, not in `text`"),
    (LANGCHAIN + "llm.invoke([{'role': 'bot', 'content': 'Hi'}])", "LangChain doesn't know the role `bot`"),
    (LANGCHAIN + "llm.invoke([('bot', 'Hi')])", "LangChain doesn't know the role `bot`"),
    (LANGCHAIN + "llm.invoke({'role': 'user', 'content': 'Hi'})", "one message, and not a list"),
    ("from langchain.agents import create_agent\nagent = create_agent('openai:gpt-6-luna', tools=[])\n"
     "agent.invoke({'messages': [{'role': 'model', 'content': 'Hi'}]})", "LangChain doesn't know the role `model`"),
    (START["openai"].replace("model='gpt-6-luna', messages=messages", "model='gpt-6-luna', messages=[messages]") + "ask('Hi')",
     "This message is only text"),
    (START["openai"].replace("ask(messages)", "ask(messages: str)"), "`messages` is only text here"),
])
def test_other_places(source: str, title: str) -> None:
    (found,) = titles(source)
    assert title in found


@pytest.mark.parametrize("source", [
    START["openai"] + "ask([{'role': 'developer', 'content': 'Hi'}])",
    START["openai"] + "messages = [{'role': 'bot', 'content': 'Hi'}]\nmessages = convert(messages)\n"
    "client.chat.completions.create(model='gpt-6-luna', messages=messages)",
    START["openai"] + "log = []\nlog.append({'role': 'bot', 'content': 'Hi'})\nclient.chat.completions.create(model='gpt-6-luna', "
    "messages=[{'role': 'user' if m['role'] != 'bot' else 'assistant', 'content': m['content']} for m in log])",
    START["openai"] + "def show(messages):\n    messages.append({'role': 'bot', 'content': 'Hi'})\n",  # another list
    START["openai"] + "client.chat.completions.create(model='gpt-6-luna', messages=[{**message, 'role': 'bot'}])",
    START["anthropic"] + "messages = [{'role': 'user', 'content': 'Hi'}, {'role': 'system', 'content': 'Be short.'}]\n"
    "client.messages.create(model='claude-sonnet-5-6', max_tokens=4000, messages=messages)",  # new models take that
    START["gemini"] + "client.models.generate_content(model='gemini-3.6-flash', contents=[question, 'Be short.'])",
    START["gemini"] + "client.models.generate_content(model='gemini-3.6-flash', contents={'role': 'user', 'parts': [{'text': 'Hi'}]})",
    LANGCHAIN + "llm.invoke(['Hi'])\nllm.invoke('Hi')\nllm.invoke([('human', 'Hi'), ('ai', 'Hello')])",
    "import litellm\nlitellm.completion(model='gpt-6-luna', messages=[{'role': 'bot', 'content': 'Hi'}])",
])
def test_these_are_fine(source: str) -> None:
    assert titles(source) == []


def test_text_for_gemini_needs_its_name() -> None:
    source = START["gemini"] + "types.Part.from_text(question)"
    (finding,) = check_source(source).findings
    assert finding.rule == "wrong-argument"
    assert "`types.Part.from_text(text=question)`" in finding.fix
    assert not check_source(source.replace("(question)", "(text=question)")).findings
    assert not check_source(source.replace("google.genai", "vertexai.generative_models")).findings
