"""Mistakes in the steps around a tool, each before and after the fix.

test_tool_steps.py looks whether botcheckup finds the one before and leaves the one after alone. test_lessons_run.py runs
both with the real packages and a pretend AI service, which asks for two tools at once, and does it again for "twice".
"""

from more_cases import CHAT_TOOL, CLAUDE, CLAUDE_TOOL, OPENAI, WITH_TOOL

CODE = "def get_weather(city):\n    return 'Sunny in ' + city\nCODE = {'get_weather': get_weather}\n"
CLAUDE_AGENT = CLAUDE + CODE + CLAUDE_TOOL + """HI = [{'role': 'user', 'content': 'Look at the weather twice.'}]
BEFORE
for step in range(20):
    reply = client.messages.create(model='claude-sonnet-5-6', max_tokens=4000, messages=HI, tools=TOOLS)
    HI.append({'role': 'assistant', 'content': reply.content})
    if reply.stop_reason == 'max_tokens':
        raise RuntimeError('cut off')
    if reply.stop_reason != 'tool_use':
        break
    FIRST
    for block in reply.content:
        if block.type == 'tool_use':
            try:
                answer = RUN
            except KeyError as error:
                answer = str(error)
            results.append({'type': 'tool_result', 'tool_use_id': ID, 'content': answer})
    SEND
"""
CHAT_AGENT = CHAT_TOOL + "CODE = {'get_weather': get_weather}\n" + """for step in range(20):
    message = ASK.choices[0].message
    HI.append(message)
    if not message.tool_calls:
        break
    for call in message.tool_calls:
        try:
            answer = RUN
        except KeyError as error:
            answer = str(error)
        HI.append({'role': 'tool', 'tool_call_id': ID, 'content': answer})
""".replace("ASK", WITH_TOOL.format("n=1"))
SEND = "HI.append({'role': 'user', 'content': results})"


def claude(run: str = "CODE[block.name](**block.input)", id_: str = "block.id", before: str = "", first: str = "results = []",
           send: str = SEND) -> str:
    code = CLAUDE_AGENT.replace("BEFORE\n", before).replace("FIRST", first).replace("SEND", send)
    return code.replace("RUN", run).replace("ID", id_)


def chat(run: str = "CODE[call.function.name](**json.loads(call.function.arguments))", id_: str = "call.id") -> str:
    return CHAT_AGENT.replace("RUN", run).replace("ID", id_)


TEXT = "''.join(part.text for part in reply.content if part.type == 'text')"
THINK = CLAUDE + (
    "for step in range(3):\n    reply = client.messages.create(model='claude-sonnet-5-6', max_tokens=4000, messages=HI)\n"
    f"    HI.append({{'role': 'assistant', 'content': {TEXT}}})\n%s"
)
DEBATE = CLAUDE + (
    "def ask(system, history):\n"
    "    reply = client.messages.create(model='claude-sonnet-5-6', max_tokens=4000, system=system, messages=history)\n"
    f"    return {TEXT}\nfor step in range(3):\n    HI.append({{'role': '%s', 'content': ask('Say no.', HI)}})\n"
)
JSON_MODE = "client.chat.completions.create(model='gpt-6-luna', messages=[{'role': 'user', 'content': '%s'}], response_format={'type': 'json_object'})"

CASES = [  # the rule, before, after, and what the code before stops with
    # what a tool is given
    ("tool-mismatch", claude("CODE[block.name](block.input)"), claude(), "can only concatenate str"),
    ("tool-mismatch", claude("get_weather(block.input)"), claude("get_weather(**block.input)"), "can only concatenate str"),
    ("tool-mismatch", chat("CODE[call.function.name](json.loads(call.function.arguments))"), chat(), "can only concatenate str"),
    # which id its answer gets
    ("wrong-tool-shape", claude(id_="block.name"), claude(), "without the tool_use it answers"),
    ("wrong-tool-shape", claude(id_="reply.id"), claude(), "without the tool_use it answers"),
    ("wrong-tool-shape", chat(id_="call.function.name"), chat(), "without the tool call it answers"),
    # what goes back to the model
    ("wrong-message", claude(before="results = []\n", first="pass"), claude(), "without the tool_use it answers"),
    ("wrong-message", claude(send="    " + SEND), claude(), "without the tool_use it answers|a single result"),
    ("memory-wiped", chat().replace("HI.append(message)", "HI = HI.append(message)"), chat(), "'NoneType' object"),
    # Claude's turn twice in a row
    ("wrong-message", THINK % "", THINK % "    HI.append({'role': 'user', 'content': 'Go on.'})\n", "does not support assistant message prefill"),
    ("wrong-message", DEBATE % "assistant", DEBATE % "user", "does not support assistant message prefill"),
    # json_object without the word JSON
    ("wrong-argument", OPENAI + JSON_MODE % "Who is this? Sam, 40", OPENAI + JSON_MODE % "Who is this? Answer in JSON. Sam, 40",
     "must contain the word 'json'"),
]
