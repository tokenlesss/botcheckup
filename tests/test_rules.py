"""Every rule gets code it must catch and code it must leave alone."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent, indent

import pytest

from botcheckup import check, check_source
from botcheckup._models import ENDINGS, refuses
from botcheckup._rules import RULES

ANTHROPIC = """
import anthropic
client = anthropic.Anthropic()
TOOLS = [{"name": "read_file", "description": "Read a text file and return all of it.",
          "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}]
def read_file(path):
    return open(path).read()
HANDLERS = {"read_file": read_file}
"""
OPENAI = """
import json
from openai import OpenAI
client = OpenAI()
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city now.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
"""
CALL = 'reply = client.messages.create(model="claude-opus-5-6", max_tokens=9, tools=TOOLS, messages=messages)'
CHAT = 'reply = client.chat.completions.create(model="gpt-5.2", messages=messages, tools=tools)'


def rules(source: str) -> set[str]:
    return {f.rule for f in check_source(source).findings}


def loop(body: str, head: str = "for step in range(20):", start: str = ANTHROPIC) -> str:
    return start + "messages = [{'role': 'user', 'content': 'hi'}]\n" + head + "\n" + indent(dedent(body), "    ")


GOOD_STEP = f"""
{CALL}
messages.append({{"role": "assistant", "content": reply.content}})
if reply.stop_reason != "tool_use":
    break
results = []
for block in reply.content:
    if block.type == "tool_use":
        try:
            content = HANDLERS[block.name](**block.input)
        except Exception as error:
            content = str(error)
        results.append({{"type": "tool_result", "tool_use_id": block.id, "content": content}})
messages.append({{"role": "user", "content": results}})
"""
GOOD_CHAT = f"""
{CHAT}
message = reply.choices[0].message
messages.append(message)
if not message.tool_calls:
    break
for call in message.tool_calls:
    try:
        content = json.dumps(get_weather(**json.loads(call.function.arguments)))
    except Exception as error:
        content = str(error)
    messages.append({{"role": "tool", "tool_call_id": call.id, "content": content}})
"""
WEATHER = "def get_weather(city):\n    return {'temp': 20}\n"


def test_good_loops_are_left_alone() -> None:
    assert rules(loop(GOOD_STEP)) <= {"cut-off-reply"}
    assert rules(loop(GOOD_CHAT, start=OPENAI + WEATHER)) == set()


# ---- endless-loop

@pytest.mark.parametrize("head", ["while True:", "while 1:", "while reply.stop_reason == 'tool_use':",
                                  "import itertools\nfor step in itertools.count():"])
def test_endless_loop(head: str) -> None:
    assert "endless-loop" in rules(loop(GOOD_STEP, head))


@pytest.mark.parametrize("extra", [
    "steps += 1\nif steps >= 20:\n    break",
    "steps += 1\nif steps == 20:\n    raise RuntimeError('too long')",
    "if time.time() - start > 60:\n    break",
    "if len(messages) > 50:\n    break",
    "if over_budget():\n    break",
    "messages.append({'role': 'user', 'content': input('> ')})",
])
def test_a_loop_with_a_limit_is_fine(extra: str) -> None:
    assert "endless-loop" not in rules(loop(GOOD_STEP + extra, "while True:"))


def test_an_empty_check_is_not_a_limit() -> None:
    assert "endless-loop" in rules(loop(GOOD_STEP + "if len(results) < 1:\n    break", "while True:"))


def test_a_chat_outside_the_agent_loop_does_not_hide_it() -> None:
    inner = indent(GOOD_STEP, "    ")
    source = loop(f"messages.append({{'role': 'user', 'content': input()}})\nwhile True:{inner}", "while True:")
    found = [f for f in check_source(source).findings if f.rule == "endless-loop"]
    assert len(found) == 1


def test_a_retry_that_gives_up_is_fine() -> None:
    body = f"""
    try:
        {CALL}
        break
    except Exception as error:
        delay *= 2
        if not worth_retrying(error):
            raise
    """
    assert "endless-loop" not in rules(loop(body, "while True:"))


def test_the_loop_is_found_when_the_call_is_in_a_function() -> None:
    source = ANTHROPIC + dedent(f"""
    def ask(messages):
        {CALL}
        return reply
    def run(messages):
        while True:
            reply = ask(messages)
            if reply.stop_reason != "tool_use":
                return reply
    """)
    assert "endless-loop" in rules(source)


def test_a_loop_without_a_model_is_none_of_our_business() -> None:
    assert rules("while True:\n    work()\n") == set()


def test_limit_switched_off() -> None:
    assert "endless-loop" in rules("agent = AgentExecutor(agent=a, tools=t, max_iterations=None)")
    assert "endless-loop" not in rules("agent = AgentExecutor(agent=a, tools=t, max_iterations=10)")


# ---- memory-wiped

def test_memory_wiped() -> None:
    assert "memory-wiped" in rules(loop("messages = [{'role': 'user', 'content': 'hi'}]" + GOOD_STEP))
    assert "memory-wiped" not in rules(loop(GOOD_STEP))


# ---- only-first-tool

@pytest.mark.parametrize("pick", [
    "block = reply.content[0]", "block = reply.content[-1]",
    "block = next(b for b in reply.content if b.type == 'tool_use')",
])
def test_only_first_tool(pick: str) -> None:
    body = f"""
    {CALL}
    messages.append({{"role": "assistant", "content": reply.content}})
    {pick}
    result = {{"type": "tool_result", "tool_use_id": block.id, "content": read_file(block.input["path"])}}
    messages.append({{"role": "user", "content": [result]}})
    """
    assert "only-first-tool" in rules(loop(body))
    assert "only-first-tool" not in rules(loop(body.replace("tools=TOOLS", (
        'tools=TOOLS, tool_choice={"type": "auto", "disable_parallel_tool_use": True}'))))


def test_only_first_tool_openai() -> None:
    body = f"""
    {CHAT}
    message = reply.choices[0].message
    messages.append(message)
    call = message.tool_calls[0]
    messages.append({{"role": "tool", "tool_call_id": call.id, "content": "sunny"}})
    """
    assert "only-first-tool" in rules(loop(body, start=OPENAI))
    off = body.replace("tools=tools", "tools=tools, parallel_tool_calls=False")
    assert "only-first-tool" not in rules(loop(off, start=OPENAI))


def test_reading_one_tool_call_for_its_data_is_fine() -> None:
    call = CHAT.replace("tools=tools", "tools=tools, tool_choice='required'")
    source = OPENAI + f"messages = []\n{call}\ndata = json.loads(reply.choices[0].message.tool_calls[0].function.arguments)"
    assert rules(source) == set()
    assert rules(source.replace(", tool_choice='required'", "")) == {"no-tool-calls"}


# ---- reply-not-saved

def test_reply_not_saved() -> None:
    saved = 'messages.append({"role": "assistant", "content": reply.content})'
    assert "reply-not-saved" in rules(loop(GOOD_STEP.replace(saved, "")))
    assert "reply-not-saved" in rules(loop(GOOD_CHAT.replace("messages.append(message)", ""), start=OPENAI + WEATHER))


@pytest.mark.parametrize("saved", [
    "messages += [{'role': 'assistant', 'content': reply.content}]",
    "messages = messages + [{'role': 'assistant', 'content': reply.content}]",
    "messages.extend([reply])",
    "remember(messages, reply)",
])
def test_other_ways_to_save_the_reply(saved: str) -> None:
    step = GOOD_STEP.replace('messages.append({"role": "assistant", "content": reply.content})', saved)
    start = ANTHROPIC + "def remember(messages, reply):\n    messages.append(reply)\n"
    assert "reply-not-saved" not in rules(loop(step, start=start))


def test_a_follow_up_with_its_own_message_list_is_fine() -> None:
    source = ANTHROPIC + dedent("""
    results = []
    for block in first.content:
        results.append({"type": "tool_result", "tool_use_id": block.id, "content": "ok"})
    second = client.messages.create(model="claude-opus-5-6", max_tokens=9, tools=TOOLS, messages=[
        *earlier, {"role": "assistant", "content": first.content}, {"role": "user", "content": results}])
    """)
    assert "reply-not-saved" not in rules(source)


# ---- missing-tool-id

def test_missing_tool_id() -> None:
    assert "missing-tool-id" in rules(loop(GOOD_STEP.replace('"tool_use_id": block.id, ', "")))
    assert "missing-tool-id" in rules(loop(GOOD_CHAT.replace('"tool_call_id": call.id, ', ""), start=OPENAI + WEATHER))


def test_ollama_needs_no_tool_id() -> None:
    source = loop(GOOD_CHAT.replace('"tool_call_id": call.id, ', ""), start="import ollama\n" + OPENAI + WEATHER)
    assert "missing-tool-id" not in rules(source)


# ---- result-not-text

def test_result_not_text() -> None:
    bad = GOOD_CHAT.replace("json.dumps(get_weather(**json.loads(call.function.arguments)))", "get_weather('Paris')")
    bad = bad.replace("content = str(error)", "content = {'error': 1}")
    found = [f for f in check_source(loop(bad, start=OPENAI + WEATHER)).findings if f.rule == "result-not-text"]
    assert len(found) == 1 and "get_weather()" in found[0].why


def test_result_not_text_through_a_table() -> None:
    start = ANTHROPIC.replace("return open(path).read()", "return {'text': open(path).read()}")
    step = GOOD_STEP.replace('"content": content}', '"content": HANDLERS[block.name](**block.input)}')
    assert "result-not-text" in rules(loop(step, start=start))
    assert "result-not-text" not in rules(loop(step))


# ---- tool-mismatch

def test_tool_mismatch() -> None:
    start = ANTHROPIC.replace("def read_file(path):\n    return open(path)", "def read_file(filename):\n    return open(filename)")
    found = [f for f in check_source(loop(GOOD_STEP, start=start)).findings if f.rule == "tool-mismatch"]
    assert len(found) == 1
    assert "`path`" in found[0].why and "`filename`" in found[0].why


@pytest.mark.parametrize("signature", ["path", "path, limit=10", "*, path", "**kwargs", "path: str = '.'"])
def test_matching_signatures(signature: str) -> None:
    start = ANTHROPIC.replace("def read_file(path)", f"def read_file({signature})")
    assert "tool-mismatch" not in rules(loop(GOOD_STEP, start=start))


def test_argument_the_model_is_not_told_about() -> None:
    start = ANTHROPIC.replace("def read_file(path)", "def read_file(path, encoding)")
    found = [f for f in check_source(loop(GOOD_STEP, start=start)).findings if f.rule == "tool-mismatch"]
    assert "never told about `encoding`" in found[0].title


def test_argument_the_model_may_leave_out() -> None:
    start = ANTHROPIC.replace('"required": ["path"]', '"required": []')
    found = [f for f in check_source(loop(GOOD_STEP, start=start)).findings if f.rule == "tool-mismatch"]
    assert "may leave out `path`" in found[0].title


@pytest.mark.parametrize("key, caught", [("filename", True), ("path", False)])
def test_mismatch_in_an_if_chain(key: str, caught: bool) -> None:
    source = ANTHROPIC.replace("HANDLERS = {\"read_file\": read_file}", "") + dedent(f"""
    def run_tool(name, tool_input):
        if name == "read_file":
            return read_file(tool_input["{key}"])
        return "unknown tool"
    """)
    assert ("tool-mismatch" in rules(source)) is caught


# ---- tool-without-code

SECOND = ANTHROPIC.replace("TOOLS = [", """TOOLS = [{"name": "search_web", "description": "Search the web for a few words.",
    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}, """)


def test_tool_without_code() -> None:
    assert "tool-without-code" in rules(loop(GOOD_STEP, start=SECOND))
    assert "tool-without-code" not in rules(loop(GOOD_STEP))


def test_a_name_that_is_nearly_right() -> None:
    start = SECOND.replace('{"read_file": read_file}', '{"read_file": read_file, "web_search": web_search}')
    found = [f for f in check_source(loop(GOOD_STEP, start=start)).findings if f.rule == "tool-without-code"]
    assert "`web_search`" in found[0].fix


def test_a_table_that_grows_is_not_judged() -> None:
    assert "tool-without-code" not in rules(loop(GOOD_STEP, start=SECOND + "HANDLERS.update(more)\n"))


# ---- tool-crash

def test_tool_crash() -> None:
    bare = f"""
    {CALL}
    messages.append({{"role": "assistant", "content": reply.content}})
    messages.append({{"role": "user", "content": [
        {{"type": "tool_result", "tool_use_id": b.id, "content": HANDLERS[b.name](**b.input)}}
        for b in reply.content if b.type == "tool_use"]}})
    """
    assert "tool-crash" in rules(loop(bare))
    safe = ANTHROPIC.replace("    return open(path).read()", "    try:\n        return open(path).read()\n    except OSError:\n        return 'no'")
    assert "tool-crash" not in rules(loop(bare, start=safe))


# ---- first-block-text

def ask(model: str, extra: str = "") -> str:
    return (f"import anthropic\nclient = anthropic.Anthropic()\n"
            f"reply = client.messages.create(model='{model}', max_tokens=9, messages=[]{extra})\nprint(reply.content[0].text)\n")


def test_first_block_text() -> None:
    assert "first-block-text" in rules(ask("claude-opus-5-6"))
    assert "first-block-text" in rules(ask("claude-haiku-4-5", ", tools=TOOLS"))
    assert "first-block-text" not in rules(ask("claude-haiku-4-5"))


def test_mcp_results_are_not_replies() -> None:
    assert rules("import anthropic\nresult = session.call_tool('x')\nprint(result.content[0].text)\n") == set()


# ---- missing-await

def test_missing_await() -> None:
    source = dedent("""
    from anthropic import AsyncAnthropic
    client = AsyncAnthropic()
    async def ask():
        reply = AWAIT client.messages.create(model="claude-opus-5-6", max_tokens=9, messages=[])
        return reply
    """)
    assert "missing-await" in rules(source.replace("AWAIT ", ""))
    assert "missing-await" not in rules(source.replace("AWAIT", "await"))


# ---- cut-off-reply

def test_cut_off_reply() -> None:
    assert "cut-off-reply" in rules(loop(GOOD_STEP))
    assert "cut-off-reply" not in rules(loop(GOOD_STEP + "if reply.stop_reason == 'max_tokens':\n    break"))


# ---- out of date

def chat(model: str, start: str = "from openai import OpenAI\nclient = OpenAI()\n") -> str:
    return f"{start}client.chat.completions.create(model={model}, messages=[])\n"


def claude(extra: str = "", model: str = "claude-opus-5-6") -> str:
    return (
        "import anthropic\nclient = anthropic.Anthropic()\n"
        f"client.messages.create(model={model!r}, max_tokens=9000, messages=[], {extra})\n"
    )


@pytest.mark.usefixtures("today")
def test_gone_model() -> None:
    assert "gone-model" in rules(chat("'gpt-4'"))
    assert "gone-model" in rules(claude(model="claude-3-5-sonnet-20241022"))
    assert "gone-model" in rules("import litellm\nlitellm.completion(model='openai/gpt-3.5-turbo', messages=[])")
    assert "gone-model" in rules("MODEL = 'gpt-4'\n" + chat("MODEL"))
    assert "gone-model" in rules("def ask(client, model='gpt-4'):\n    client.chat.completions.create(model=model)")
    assert "gone-model" not in rules("PRICES = {'gpt-4': 30}")
    assert "gone-model" in rules("import google.generativeai as g\ng.GenerativeModel('gemini-2.0-flash')")
    assert "gone-model" not in rules(chat("'gpt-6-luna'"))
    assert "gone-model" not in rules(chat("'gpt-4o-mini'"))
    assert "gone-model" not in rules(claude())


@pytest.mark.usefixtures("today")
@pytest.mark.parametrize("line, caught", [
    ("MODEL = os.getenv('MODEL', 'gpt-4')", True),
    ("MODEL = settings.get('model') or 'gpt-4'", True),
    ("MODEL = 'gpt-4' if slow else 'gpt-6-luna'", True),
    ("class Agent:\n    def __init__(self):\n        self.model = 'gpt-4'", True),
    ("class Settings:\n    default_model: str = 'gpt-4'", True),
    ("def ask(text, *, model_name='gpt-4'): ...", True),
    ("body = {'model': 'gpt-4', 'messages': []}", True),
    ("llm = ChatOpenAI(model='gpt-4')", True),
    ("agent = Agent('openai:gpt-4')", True),
    ("agent = Agent('gpt-4')", False),  # the agent's name
    ("name = 'gpt-4'", False),
    ("OLD = ['gpt-4']", False),
    ("row = {'model': 'gpt-4', 'seconds': 3}", False),
    ("if model == 'gpt-4': ...", False),
    ("def count_tokens(text, model='gpt-4'): ...", False),
    ("size = tiktoken.encoding_for_model(model_name='gpt-4')", False),
    ("llm = LLM(model='openai/gpt-4', base_url=mine)", False),
    ("ModelCapabilities(model='gpt-4', tools=True)", False),
    ("class CostTracker:\n    model: str = 'gpt-4'", False),
])
def test_models_in_settings(line: str, caught: bool) -> None:
    assert ("gone-model" in rules("import os, openai\n" + line)) is caught
    assert "gone-model" not in rules("import os\n" + line)  # nothing here talks to an AI


@pytest.mark.usefixtures("today")
def test_a_model_is_reported_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("examples/a.py", "b.py", "c.py"):
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True)
        file.write_text("import openai\nMODEL = 'gpt-4'\nmodel = 'gpt-4'\n")
    (tmp_path / "pricing.py").write_text("import openai\nmodel = 'gpt-4'\n")
    (found,) = check(tmp_path).findings
    assert (found.file, found.line) == ("b.py", 2)
    assert "Also asked for in b.py line 3, c.py line 2, c.py line 3, examples/a.py line 2 and examples/a.py line 3." in (
        found.why
    )


@pytest.mark.usefixtures("today")
def test_leaving_model() -> None:
    assert "leaving-model" in rules(chat("'gpt-4o-mini'"))
    assert "leaving-model" in rules(claude(model="claude-opus-4-5"))
    assert "leaving-model" not in rules(chat("'gpt-5.1'"))  # more than 90 days left
    assert "leaving-model" not in rules(chat("'gpt-4'"))


@pytest.mark.usefixtures("today")
@pytest.mark.parametrize("client", [
    "from openai import AzureOpenAI\nclient = AzureOpenAI()\n",
    "from openai import OpenAI\nclient = OpenAI(base_url='http://localhost:11434/v1')\n",
    "from google import genai\nclient = genai.Client(vertexai=True)\n",
])
def test_other_places_set_their_own_dates(client: str) -> None:
    assert not rules(chat("'gpt-4'", client)) & {"gone-model", "leaving-model"}


def test_no_replacement_is_on_its_way_out() -> None:
    assert not {new for _, new in ENDINGS.values()} & set(ENDINGS)


@pytest.mark.parametrize("extra, model, caught", [
    ("temperature=0", "claude-opus-5-6", True),
    ("top_p=0.9, top_k=5", "claude-haiku-4-5", True),
    ("thinking={'type': 'enabled', 'budget_tokens': 2000}", "claude-opus-5-6", True),
    ("thinking={'type': 'enabled', 'budget_tokens': 2000}", "claude-haiku-4-5", False),
    ("thinking={'type': 'adaptive'}", "claude-opus-5-6", False),
    ("thinking={'type': 'disabled'}", "claude-sonnet-5-6", True),
    ("thinking={'type': 'disabled'}", "claude-sonnet-5", False),
    ("tool_choice={'type': 'any'}", "claude-sonnet-5-6", True),
    ("tool_choice={'type': 'any'}", "claude-sonnet-4-6", False),
    ("tool_choice={'type': 'auto'}", "claude-sonnet-5-6", False),
])
def test_old_setting(extra: str, model: str, caught: bool) -> None:
    assert ("old-setting" in rules(claude(extra, model))) is caught


def test_old_setting_is_only_about_claude() -> None:
    source = "from openai import OpenAI\nclient = OpenAI()\nclient.chat.completions.create(model='x', temperature=0)"
    assert "old-setting" not in rules(source)


def test_a_later_model_is_not_judged() -> None:
    assert not any(refuses("claude-opus-7", what) for what in ("budget", "off", "forced"))


def test_old_code() -> None:
    assert "old-code" in rules("import openai\nopenai.ChatCompletion.create(model='x', messages=[])")
    assert "old-code" in rules(
        "import anthropic\nc = anthropic.Anthropic()\nc.completions.create(model='x', prompt='', max_tokens_to_sample=9)"
    )
    assert "old-code" not in rules("import openai\nopenai.chat.completions.create(model='x', messages=[])")
    assert "old-code" not in rules("import openai\nopenai.OpenAI().completions.create(model='x', prompt='')")


@pytest.mark.parametrize("file, text, caught", [
    ("requirements.txt", "requests\nopenai==0.28.1\n", False),
    ("requirements.txt", "openai[datalib]>=0.27,<1\n", False),
    ("requirements.txt", "openai>=0.28\n", True),
    ("requirements.txt", "openai<10\n", True),
    ("requirements.txt", "my-openai==0.2\n", True),
    ("pyproject.toml", '[tool.poetry.dependencies]\nopenai = "^0.28"\n', False),
    ("pyproject.toml", '[project]\ndependencies = [\n    "openai~=0.28",\n]\n', False),
    ("uv.lock", '[[package]]\nname = "openai"\nversion = "0.28.1"\n', False),
    ("uv.lock", '[[package]]\nname = "openai"\nversion = "3.76.1"\n', True),
    ("requirements.txt", "openai>=0.27,<0.29\n", False),
    ("requirements.txt", "openai >= 0.27, < 1.0.0  # old\n", False),
    ("requirements.txt", "openai<1.5\n", True),
    ("requirements.txt", "openai  # not openai==0.28\n", False),  # better quiet than wrong
    ("requirements.txt", "# see github.com/openai/0.28\nopenai\n", True),
    ("pyproject.toml", '[project]\ndependencies = ["requests", "openai==0.28", "rich"]\n', False),
    ("pyproject.toml", '[project]\ndependencies = ["openai", "rich==0.28"]\n', True),
    ("pyproject.toml", '[tool.poetry.dependencies]\nopenai = {version = "0.28", optional = true}\n', False),
    ("pyproject.toml", '[tool.poetry.dependencies]\nopenai = "*"\nrich = "0.28"\n', True),
    ("setup.py", "setup(install_requires=['openai<1'])\n", False),
    ("environment.yml", "dependencies:\n  - python=3.11\n  - openai=0.28.1\n", False),
    ("Pipfile", '[packages]\nopenai = "==0.28.1"\n', False),
])
def test_a_project_can_stay_on_an_old_version(tmp_path: Path, file: str, text: str, caught: bool) -> None:
    (tmp_path / file).write_text(text)
    (tmp_path / "agent.py").write_text("import openai\nopenai.ChatCompletion.create(model='x', messages=[])\n")
    assert bool(check(tmp_path).findings) is caught


def test_the_version_that_is_installed_counts(tmp_path: Path) -> None:
    (tmp_path / "agent.py").write_text("import openai\nopenai.ChatCompletion.create(model='x', messages=[])\n")
    packages = tmp_path / ".venv" / "lib" / "python3.12" / "site-packages"
    (packages / "openai-3.76.1.dist-info").mkdir(parents=True)
    assert check(tmp_path).findings
    (packages / "openai-3.76.1.dist-info").rename(packages / "openai-0.28.1.dist-info")
    assert not check(tmp_path).findings


@pytest.mark.parametrize("file", ["backend/requirements.txt", "requirements/base.txt", "backend/agent/pyproject.toml"])
def test_versions_in_a_folder_of_the_project_count(tmp_path: Path, file: str) -> None:
    (tmp_path / file).parent.mkdir(parents=True)
    (tmp_path / "agent.py").write_text("import openai\nopenai.ChatCompletion.create(model='x', messages=[])\n")
    assert check(tmp_path).findings
    (tmp_path / file).write_text('dependencies = ["openai==0.28.1"]\n')
    assert not check(tmp_path).findings


def test_versions_at_the_top_of_the_repository_count(tmp_path: Path) -> None:
    folder = tmp_path / "src" / "agent"
    folder.mkdir(parents=True)
    (folder / "agent.py").write_text("import openai\nopenai.ChatCompletion.create(model='x', messages=[])\n")
    (tmp_path / "requirements.txt").write_text("openai==0.28.1\n")
    assert check(folder).findings  # these two may have nothing to do with each other
    (tmp_path / ".git").mkdir()
    assert not check(folder).findings
    assert not check(folder / "agent.py").findings


def test_old_package() -> None:
    assert "old-package" in rules("import google.generativeai as genai")
    assert "old-package" in rules("from google import generativeai")
    assert "old-package" in rules("from google.generativeai import GenerativeModel")
    assert "old-package" not in rules("from google import genai\nfrom google.genai import types")


# ---- Gemini and Ollama

GEMINI = """
from google import genai
from google.genai import types
client = genai.Client()
def get_weather(city):
    return {"temp": 20}
weather = types.FunctionDeclaration(
    name="get_weather", description="Get the weather for a city right now.",
    parameters_json_schema={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
)
HANDLERS = {"get_weather": get_weather}
config = types.GenerateContentConfig(tools=[types.Tool(function_declarations=[weather])])
contents = [types.Content(role="user", parts=[types.Part(text="hi")])]
for step in range(20):
    reply = client.models.generate_content(model="gemini-3.6-flash", contents=contents, config=config)
    if not reply.function_calls:
        break
    contents.append(reply.candidates[0].content)
    parts = []
    for call in reply.function_calls:
        try:
            result = HANDLERS[call.name](**call.args)
        except Exception as error:
            result = {"error": str(error)}
        parts.append(types.Part.from_function_response(name=call.name, response=result))
    contents.append(types.Content(role="user", parts=parts))
"""
OLLAMA = """
import ollama
def add(a: int, b: int) -> int:
    "Add two whole numbers and return the sum."
    return a + b
HANDLERS = {"add": add}
messages = [{"role": "user", "content": "3 + 4?"}]
for step in range(20):
    reply = ollama.chat(model="qwen3", messages=messages, tools=[add])
    messages.append(reply.message)
    if not reply.message.tool_calls:
        break
    for call in reply.message.tool_calls:
        try:
            result = HANDLERS[call.function.name](**call.function.arguments)
        except Exception as error:
            result = error
        messages.append({"role": "tool", "content": str(result), "tool_name": call.function.name})
"""


def test_good_gemini_and_ollama_loops_are_left_alone() -> None:
    assert rules(GEMINI) == set()
    assert rules(OLLAMA) == set()


@pytest.mark.parametrize("old, new, rule", [
    ("for step in range(20):", "while True:", "endless-loop"),
    ("    contents.append(reply.candidates[0].content)\n", "", "reply-not-saved"),
    ('{"city": {', '{"town": {', "tool-mismatch"),
    ('HANDLERS = {"get_weather"', 'HANDLERS = {"weather"', "tool-without-code"),
    ("Get the weather for a city right now.", "Weather", "vague-tool"),
    ("gemini-3.6-flash", "gemini-2.0-flash", "gone-model"),
    ("reply.candidates[0].content", "types.Content(role='model', parts=[types.Part.from_function_call("
     "name=c.name, args=c.args) for c in reply.function_calls])", "rebuilt-call"),
])
def test_gemini_mistakes(old: str, new: str, rule: str) -> None:
    assert old in GEMINI
    assert rules(GEMINI.replace(old, new)) == {rule}


def test_gemini_needs_an_answer_to_every_call() -> None:
    one = """
    call = reply.function_calls[0]
    contents.append(types.Content(role="user", parts=[
        types.Part.from_function_response(name=call.name, response=HANDLERS[call.name](**call.args))]))
"""
    assert rules(GEMINI.split("    parts = []")[0] + one) == {"only-first-tool", "tool-crash"}


def test_a_kept_signature_is_fine() -> None:
    rebuilt = "types.Content(role='model', parts=[types.Part(function_call=types.FunctionCall(name='x', args={}), " \
              "thought_signature=reply.candidates[0].content.parts[0].thought_signature)])"
    assert "rebuilt-call" not in rules(GEMINI.replace("reply.candidates[0].content", rebuilt))
    copied = GEMINI.replace("reply.candidates[0].content", "types.Part.from_function_call(name='x', args={})")
    assert "rebuilt-call" in rules(copied)
    assert "rebuilt-call" not in rules(copied.replace("gemini-3.6-flash", "gemini-2.5-flash"))


@pytest.mark.parametrize("old, new, rule, level", [
    ("for step in range(20):", "while True:", "endless-loop", "costs"),
    ("    messages.append(reply.message)\n", "", "reply-not-saved", "risky"),
    ('    "Add two whole numbers and return the sum."\n', "", "vague-tool", "tip"),
])
def test_ollama_mistakes(old: str, new: str, rule: str, level: str) -> None:
    assert old in OLLAMA
    (found,) = check_source(OLLAMA.replace(old, new)).findings
    assert (found.rule, found.level) == (rule, level)
    assert "you pay" not in found.why


# ---- safety

FAKE_KEY = "sk-ant-not-a-real-key-0000000000"


def test_key_in_code() -> None:
    report = check_source(f'client = anthropic.Anthropic(api_key="{FAKE_KEY}")')
    assert [f.rule for f in report.findings] == ["key-in-code"]
    for text in (report.to_text(), report.to_agent(), str(report.to_dict())):
        assert FAKE_KEY not in text


@pytest.mark.parametrize("text", ["sk-ant-your-key-goes-here-please", "sk-ant-xxxxxxxxxxxxxxxxxxxx", "sk-learn", "task-force",
                                  "sk-1234567890abcdef1234567890"])
def test_placeholders_are_not_keys(text: str) -> None:
    assert rules(f'KEY = "{text}"') == set()


def test_made_up_keys_are_fine() -> None:
    assert "key-in-code" not in rules(f'fake_key = "{FAKE_KEY}"')
    assert "key-in-code" in rules(f'key = "{FAKE_KEY}"')


def tool(body: str) -> str:
    return "import subprocess, requests\n@tool\ndef go(text: str) -> str:\n    'Do the thing the user asked for.'\n" + indent(body, "    ")


@pytest.mark.parametrize("body, caught", [
    ("return subprocess.run(text, shell=True, timeout=5).stdout", True),
    ("return eval(text)", True),
    ("os.system(f'say {text}')", True),
    ("return subprocess.run(['ls', text], timeout=5).stdout", False),
    ("return subprocess.run('ls', shell=True, timeout=5).stdout", False),
    ("if input('ok?') == 'y':\n    return eval(text)", False),
])
def test_runs_anything(body: str, caught: bool) -> None:
    assert ("runs-anything" in rules(tool(body))) is caught


@pytest.mark.parametrize("body, caught", [
    ("return requests.get(text).text", True),
    ("return requests.get(text, timeout=5).text", False),
    ("return subprocess.run(['ls']).stdout", True),
    ("return httpx.get(text).text", False),
])
def test_tool_can_hang(body: str, caught: bool) -> None:
    assert ("tool-can-hang" in rules(tool(body))) is caught


def test_vague_tool() -> None:
    assert "vague-tool" in rules("@tool\ndef go(text): return text")
    assert "vague-tool" in rules(ANTHROPIC.replace("Read a text file and return all of it.", "Reads file"))
    assert "vague-tool" not in rules(ANTHROPIC)
    assert "vague-tool" not in rules(ANTHROPIC.replace('"Read a text file and return all of it."', "DESCRIPTION"))


@pytest.mark.parametrize("step", [
    "text = read_input()", "text = self._read_input()", "text = ui.get_multiline_input()", "time.sleep(300)", "await asyncio.sleep(self.interval)",
])
def test_a_person_or_a_timer_sets_the_pace(step: str) -> None:
    talk = f"async def run(self):\n    while True:\n        {step}\n        {CHAT}\n"
    assert "endless-loop" not in rules(OPENAI + talk)
    assert "endless-loop" in rules(OPENAI + talk.replace(step, "time.sleep(1)"))


OWN_CLASS = """
def go(self, messages):
    while True:
        reply = self.llm.chat(messages, self.tools)
        if not reply.tool_calls:
            return reply.text
        for call in reply.tool_calls:
            messages.append(ToolMessage(tool_call_id=call.id, content=str(HANDLERS[call.name](**call.arguments))))
"""


def test_a_loop_around_your_own_class() -> None:
    assert rules(ANTHROPIC + OWN_CLASS) == {"endless-loop", "tool-crash"}
    assert rules(ANTHROPIC + OWN_CLASS.replace("while True:", "for step in range(9):")) == {"tool-crash"}
    assert "endless-loop" not in rules(ANTHROPIC + OWN_CLASS.replace("self.tools", "self.tools, self.limit"))
    assert "endless-loop" not in rules(ANTHROPIC + OWN_CLASS.replace(", self.tools", ""))  # may be anything


def test_the_only_tool_has_another_name_in_the_table() -> None:
    source = loop(GOOD_STEP)
    found = check_source(source.replace('HANDLERS = {"read_file"', 'HANDLERS = {"file_read"')).findings
    assert "tool-without-code" in {f.rule for f in found}
    assert "It does have `file_read`, which looks like the same tool." in found[0].why


RETRY = """
def ask(text):
    while True:
        try:
            reply = client.chat.completions.create(model="gpt-5.2", messages=text)
            return reply.choices[0].message.content
        except Exception as error:
            print(error)
"""


def test_a_retry_that_never_gives_up() -> None:
    (found,) = check_source("from openai import OpenAI\nclient = OpenAI()\n" + RETRY).findings
    assert (found.rule, found.title) == ("endless-loop", "This loop tries again forever")
    assert not rules(RETRY.replace("print(error)", "raise"))
    assert not rules(RETRY.replace("print(error)", "tries += 1\n            if tries > 3:\n                raise"))


@pytest.mark.parametrize("step", ["text = MyPrompt.run()", "text = questionary.text('?').ask()", "if terminated: break"])
def test_something_else_ends_the_loop(step: str) -> None:
    talk = f"def run():\n    while True:\n        {step}\n        {CHAT}\n"
    assert "endless-loop" not in rules(OPENAI + talk)


@pytest.mark.parametrize("words, vague", [
    ("Reads file", True), ("Read a file and return it.", False), ("读取文件内容并返回全部文字。", False), ("读取文件", True),
    ("ファイルの内容を読み込みます。", False), ("อ่านไฟล์แล้วส่งข้อความทั้งหมดกลับมา", False), ("", True),
])
def test_descriptions_in_other_languages(words: str, vague: bool) -> None:
    assert ("vague-tool" in rules(ANTHROPIC.replace("Read a text file and return all of it.", words))) is vague


@pytest.mark.parametrize("line", [
    'STEP = {"name": "Make a folder", "parameters": {}}',
    'INDEX = {"name": "hnsw", "parameters": {"m": 16}}',
])
def test_what_is_not_a_tool(line: str) -> None:
    assert check_source(line).tools == 0


def test_every_rule_has_a_test() -> None:
    here = Path(__file__).parent
    source = "".join((here / name).read_text(encoding="utf-8") for name in ("test_rules.py", "test_frameworks.py", "test_mixups.py", "test_beginners.py", "test_gaps.py", "test_kits.py", "test_messages.py", "test_more_cases.py", "test_webapps.py", "test_prompts.py", "test_tool_steps.py", "test_around_the_agent.py", "test_data.py", "test_habits.py", "test_services.py", "test_files.py", "test_functions.py", "test_around.py", "test_across.py", "test_limits.py", "test_timing.py", "test_classes.py", "test_emoji.py", "test_letters.py", "test_typos.py", "test_slips.py", "test_everyday.py", "test_often.py", "test_gone.py", "test_moved.py"))
    assert [name for name in RULES if f'"{name}" in rules' not in source and f'== "{name}"' not in source
            and f'["{name}"]' not in source and f', "{name}"' not in source and f'{{"{name}"}}' not in source
            and f', "{name}")' not in source and f'of("{name}"' not in source] == []


# ---- what OpenAI's reasoning models refuse

ASK = "from openai import OpenAI\nclient = OpenAI()\nclient.chat.completions.create(messages=messages, "
ASK_NEWER = "from openai import OpenAI\nclient = OpenAI()\nclient.responses.create(input=question, "


@pytest.mark.parametrize("source, title, fix", [
    (ASK + "model='gpt-6-luna', tools=tools)", "`gpt-6-luna` doesn't take tools in Chat Completions while it reasons", 'Add `reasoning_effort="none"`'),
    (ASK + "model='gpt-5.6-sol', tools=tools, reasoning_effort='low')", "`gpt-5.6-sol` doesn't take tools in Chat Completions while it reasons", "none"),
    (ASK + "model='gpt-6.2-sol', tools=tools)", "`gpt-6.2-sol` doesn't take tools in Chat Completions", "client.responses.create"),
    (ASK + "model='gpt-6-luna', max_tokens=500)", "`gpt-6-luna` doesn't take `max_tokens`", "`max_completion_tokens=500`"),
    (ASK + "model='gpt-6-luna', temperature=0.2)", "`gpt-6-luna` doesn't take `temperature` while it reasons", 'reasoning_effort="none"'),
    (ASK_NEWER + "model='gpt-6-luna', temperature=0)", "`gpt-6-luna` doesn't take `temperature` while it reasons", 'reasoning={"effort": "none"}'),
    (ASK_NEWER + "model='gpt-6.3-astra', top_p=0.5)", "`gpt-6.3-astra` doesn't take `top_p`", "Delete `top_p`"),
    ("from langchain_openai import ChatOpenAI\nllm = ChatOpenAI(model='gpt-6-luna', temperature=0)", "`gpt-6-luna` doesn't take `temperature` while it reasons", "Delete"),
])
def test_what_openai_refuses(source: str, title: str, fix: str) -> None:
    [finding] = [f for f in check_source(source).findings if f.rule == "old-setting"]
    assert finding.title == title
    assert fix in finding.fix


@pytest.mark.parametrize("source", [
    ASK + "model='gpt-6-luna', tools=tools, reasoning_effort='none')",
    ASK + "model='gpt-6-luna', tools=tools, reasoning_effort=effort)",
    ASK + "model='gpt-6-luna', tools=tools, **settings)",
    ASK + "model='gpt-6-luna', tools=None)",
    ASK + "model='gpt-6-luna', temperature=1)",
    ASK + "model='gpt-6-luna', temperature=0, reasoning_effort='none')",
    ASK + "model='gpt-5.4-mini', tools=tools, temperature=0)",
    ASK + "model=model, tools=tools, max_tokens=5)",
    ASK + "model='qwen3', tools=tools, max_tokens=5)",
    ASK_NEWER + "model='gpt-6-luna', tools=tools)",
    ASK_NEWER + "model='gpt-6-luna', temperature=0, reasoning={'effort': 'none'})",
    "from langchain_openai import ChatOpenAI\nllm = ChatOpenAI(model='gpt-5.6-sol', temperature=0)",  # LangChain drops it
    ASK.replace("OpenAI()", "OpenAI(base_url='http://localhost:8000/v1')") + "model='gpt-6-luna', tools=tools)",
])
def test_what_openai_takes(source: str) -> None:
    assert "old-setting" not in rules(source)


def test_a_new_model_that_needs_more_than_its_name() -> None:
    fixes = [f.fix for f in check_source(ASK + "model='gpt-4', tools=tools)").findings if f.rule == "gone-model"]
    assert 'reasoning_effort="none"' in fixes[0]
    fixes = [f.fix for f in check_source(ASK + "model='gpt-4')").findings if f.rule == "gone-model"]
    assert "reasoning_effort" not in fixes[0]


# ---- found by reading 1,393 packages it had never seen

@pytest.mark.parametrize("before, extra", [
    ("from prompt_toolkit import prompt as pt_prompt\n", "messages.append({'role': 'user', 'content': pt_prompt('> ')})"),
    ("", "text = await session.prompt_async('You: ')"),
    ("import keyboard\n", "while not keyboard.is_pressed('space'):\n    pass"),
    ("", "line = server.read_until(b'\\n')"),
])
def test_a_person_or_a_server_sets_the_pace(before: str, extra: str) -> None:
    assert "endless-loop" not in rules(before + loop(GOOD_STEP + extra, "while True:"))


def test_a_person_sets_the_pace_a_few_functions_away() -> None:
    ask = ANTHROPIC + (
        "def question():\n    return input('> ')\ndef turn(messages):\n    messages.append({'role': 'user', 'content': question()})\n"
        f"    {CALL}\ndef main():\n    while True:\n        turn(messages)"
    )
    assert "endless-loop" not in rules(ask)
    assert "endless-loop" in rules(ask.replace("input('> ')", "'And then?'"))


def test_a_loop_that_always_leaves_is_no_loop() -> None:
    source = ANTHROPIC + f"def ask(messages):\n    while True:\n        {CALL}\n        return reply\n"
    assert "endless-loop" not in rules(source)


def test_a_retry_inside_a_with_block_is_still_a_retry() -> None:
    source = ANTHROPIC + dedent(f"""
    def ask(messages):
        while True:
            try:
                with spinner():
                    {CALL}
                    return reply
            except anthropic.RateLimitError:
                time.sleep(1)
    """)
    found = [f.title for f in check_source(source).findings if f.rule == "endless-loop"]
    assert found == ["This loop tries again forever"]


OWN_RUNNER = """
class Agent:
    def ask(self, messages, tools, **kwargs):
        return client.messages.create(model="claude-opus-5-6", max_tokens=9000, messages=messages, tools=tools)
    def run_tool(self, name, arguments):
        result = {way}
        return result
    def run(self, messages, tools, **kwargs):
        for step in range(20):
            reply = self.ask(messages, tools=tools, **kwargs)
            messages.append({{"role": "assistant", "content": reply.content}})
            if reply.stop_reason != "tool_use":
                return reply
            results = []
            for block in reply.content:
                if block.type == "tool_use":
                    results.append({{"type": "tool_result", "tool_use_id": block.id,
                                    "content": str(self.run_tool(block.name, block.input))}})
            messages.append({{"role": "user", "content": results}})
"""


@pytest.mark.parametrize("way, crashes", [
    ("self.tools.execute(name, arguments)", False),  # it may catch errors by itself: that can't be read from here
    ("TOOLS[name](**arguments)", True),
])
def test_a_helper_that_hands_the_tool_call_over(way: str, crashes: bool) -> None:
    found = [f for f in check_source(ANTHROPIC + OWN_RUNNER.format(way=way)).findings if f.rule == "tool-crash"]
    assert len(found) == crashes
    assert all("run_tool" in f.code for f in found)


@pytest.mark.parametrize("text", [
    "ask-each-person-for-their-name", "task-list-of-the-current-user", "sk-put-your-own-openai-key-here",
])
def test_an_ordinary_word_is_not_a_key(text: str) -> None:
    assert "key-in-code" not in rules(f'name = "{text}"')


@pytest.mark.parametrize("check, caught", [
    ("if not all(c in '0123456789+-*/(). ' for c in expression):\n        return 'Not a sum'", False),
    ("if not re.fullmatch(r'[0-9+*/() .-]+', expression):\n        return 'Not a sum'", False),
    ("if not set(expression) <= ALLOWED:\n        return 'Not a sum'", False),
    ("if expression not in ALLOWED_SUMS:\n        return 'Not a sum'", False),
    ("if 'import' in expression:\n        return 'No'", True),
    ("if expression in FORBIDDEN:\n        return 'No'", True),
    ("if len(expression) > 100:\n        return 'Too long'", True),
])
def test_a_calculator_that_only_takes_sums(check: str, caught: bool) -> None:
    source = f'''
from langchain_core.tools import tool
@tool
def calculate(expression: str) -> str:
    """Work out a sum such as 2 + 3 and give back the answer."""
    {check}
    return str(eval(expression))
'''
    assert ("runs-anything" in rules(source)) is caught


def test_a_description_that_is_given_later() -> None:
    source = "from agents import function_tool as tool\n@tool\ndef find(name: str) -> str:\n    return name\n"
    assert "vague-tool" in rules(source)
    assert "vague-tool" not in rules(source + "find.description = make_description()\n")


@pytest.mark.parametrize("source, title", [
    ("import openai\nopenai.Image.create(prompt='a cat')", "`openai.Image.create` was removed from the OpenAI package"),
    ("import openai\nopenai.Audio.transcribe('whisper-1', f)", "`openai.Audio.transcribe` was removed from the OpenAI package"),
    ("from openai import OpenAI\nclient = OpenAI()\nthread = client.beta.threads.create()\n"
     "client.beta.threads.messages.create(thread_id=thread.id, role='user', content='Hi')",
     "OpenAI has switched off the Assistants API"),
    ("import openai\ntry:\n    go()\nexcept openai.error.RateLimitError:\n    wait()",
     "`openai.error` was removed from the OpenAI package"),
    ("from openai.error import RateLimitError", "`openai.error` was removed from the OpenAI package"),
    ("import openai\nopenai.api_base = 'http://localhost:1234/v1'\nopenai.chat.completions.create(model='m', messages=[])",
     "`openai.api_base` does nothing any more"),
])
def test_commands_that_openai_removed(source: str, title: str) -> None:
    assert [f.title for f in check_source(source).findings if f.rule == "old-code"] == [title]


@pytest.mark.parametrize("source", [
    "from openai import AzureOpenAI\nclient = AzureOpenAI()\nclient.beta.threads.create()",
    "import openai\ntry:\n    from openai.error import RateLimitError\nexcept ImportError:\n    from openai import RateLimitError",
    "import openai\nopenai.api_base = URL\nclient = openai.OpenAI(base_url=URL)",
    "import openai\nopenai.images.generate(prompt='a cat')",
    "from openai import OpenAI\nOpenAI().beta.chat.completions.parse(model='gpt-6-luna', messages=[])",
    "import openai\nopenai.File.name",
])
def test_commands_that_still_work(source: str) -> None:
    assert "old-code" not in rules(source)


def test_an_old_error_name_outside_an_except_line() -> None:
    source = "import openai\nretry = retry_on(openai.error.RateLimitError)"
    found, = [f for f in check_source(source).findings if f.rule == "old-code"]
    assert found.why == "With the current package, this line stops your program with an error."


@pytest.mark.parametrize("source", [
    "import ollama\nkwargs = {}\nreply = ollama.chat(**kwargs)",
    "from google import genai\nchat_session = client.chats.create(model='gemini-3.5-flash')\nchat_session.send_message('Hi')",
])
def test_more_ways_to_call_a_model(source: str) -> None:
    assert check_source(source).model_calls == 1
