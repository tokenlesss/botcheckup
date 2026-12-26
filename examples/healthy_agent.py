"""The same agent as sick_agent.py, with every problem fixed. botcheckup finds nothing here."""

import subprocess

import anthropic

client = anthropic.Anthropic()
MAX_STEPS = 20

TOOLS = [
    {
        "name": "read_file",
        "description": "Read a text file and return everything in it. Use it when the user names a file. "
        "Paths are relative to the current folder.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "run_command",
        "description": "Run a shell command and return what it prints. The user is asked first and may say no.",
        "input_schema": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
]


def read_file(path):
    with open(path, encoding="utf-8") as file:
        return file.read()


def run_command(command):
    if input(f"Run `{command}`? [y/N] ").lower() != "y":
        return "The user said no."
    done = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
    return done.stdout + done.stderr


HANDLERS = {"read_file": read_file, "run_command": run_command}


def run_tool(block):
    try:
        return {"type": "tool_result", "tool_use_id": block.id, "content": HANDLERS[block.name](**block.input)}
    except Exception as error:
        return {"type": "tool_result", "tool_use_id": block.id, "content": f"Error: {error}", "is_error": True}


def main():
    messages = [{"role": "user", "content": "Summarise notes.txt"}]
    for step in range(MAX_STEPS):
        reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": reply.content})
        if reply.stop_reason == "max_tokens":
            print("The reply was cut off. Raise max_tokens and try again.")
            return
        if reply.stop_reason != "tool_use":
            print("".join(block.text for block in reply.content if block.type == "text"))
            return
        messages.append({"role": "user", "content": [run_tool(b) for b in reply.content if b.type == "tool_use"]})
    print(f"Stopped after {MAX_STEPS} steps without finishing.")


if __name__ == "__main__":
    main()
