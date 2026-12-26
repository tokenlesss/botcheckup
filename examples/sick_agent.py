"""A small agent with the mistakes people make in their first one. Try: botcheckup sick_agent.py"""

import subprocess

import anthropic

client = anthropic.Anthropic()

TOOLS = [
    {
        "name": "read_file",
        "description": "Reads a file",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "run_command",
        "description": "Run a shell command and return what it prints.",
        "input_schema": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
]


def read_file(filename):
    return open(filename).read()


def run_command(command):
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


HANDLERS = {"read_file": read_file, "run_command": run_command}

messages = [{"role": "user", "content": "Summarise notes.txt"}]
while True:
    reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
    if reply.stop_reason != "tool_use":
        break
    block = reply.content[0]
    result = HANDLERS[block.name](**block.input)
    messages.append(
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": block.id, "content": result}]}
    )
print(reply.content[0].text)
