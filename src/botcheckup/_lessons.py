"""What `botcheckup explain` shows: each mistake as code before and after the fix.

The tests run the checkup on both, so the code before must be caught and the code after must come out clean.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass

from ._rules import RULES


@dataclass(frozen=True)
class Lesson:
    why: str
    before: str
    after: str
    setup: str = ""  # what the code needs around it, with the code in place of HERE or else after it. Not shown.
    files: tuple[str, str] = ("agent.py", "agent.py")  # their names, when that's what it's about
    beside: str = ""  # what another file has in it, when it takes two. Not shown.
    other: str = "agent.py"  # the name of that one

    def whole(self, code: str) -> str:
        """The code with what it needs around it."""
        place = re.search(r"^( *)HERE$", self.setup, re.M)
        if place is None:
            return f"{self.setup}\n{_code(code)}\n"
        return self.setup[: place.start()] + textwrap.indent(_code(code), place[1]) + self.setup[place.end():]


_CLAUDE = """
import json, os, subprocess, requests
import anthropic
client = anthropic.Anthropic()
TOOLS = [{"name": "read_file", "description": "Read a text file and return everything in it.",
          "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}]
def read_file(path):
    return open(path).read()
HANDLERS = {"read_file": read_file}
messages = [{"role": "user", "content": "Summarise notes.txt"}]
def run_tool(block):
    try:
        text = HANDLERS[block.name](**block.input)
    except Exception as error:
        text = f"Error: {error}"
    return {"type": "tool_result", "tool_use_id": block.id, "content": text}
"""
_CLAUDE_LOOP = _CLAUDE + """
for step in range(20):
    reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
    messages.append({"role": "assistant", "content": reply.content})
    if reply.stop_reason == "end_turn":
        break
    if reply.stop_reason == "max_tokens":
        raise RuntimeError("cut off")
    HERE
"""
_OPENAI = """
import json
from openai import OpenAI
client = OpenAI()
"""
_ASKING = _OPENAI + """
def ask(system, text):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    return client.chat.completions.create(model="gpt-6-luna", messages=messages).choices[0].message.content or ""
"""
_ANSWERING = _OPENAI + """
message = client.chat.completions.create(model="gpt-6-luna", messages=messages).choices[0].message
messages.append(message)
for call in message.tool_calls or []:
    HERE
"""
_WEATHER = _OPENAI + """
def get_weather(city):
    return "Sunny in " + city
message = client.chat.completions.create(model="gpt-6-luna", messages=messages).choices[0].message
messages.append(message)
for call in message.tool_calls or []:
    try:
        HERE
    except Exception as error:
        text = str(error)
    messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
"""
_GEMINI = """
from google import genai
from google.genai import types
client = genai.Client()
contents = []
reply = client.models.generate_content(model="gemini-3.6-flash", contents=contents)
"""

LESSONS = {
    "tool-mismatch": Lesson(
        "The model reads the tool's definition and sends exactly those names. Python then calls your function with them. "
        "One different name and the call fails.",
        '''
        TOOLS = [{
            "name": "get_weather",
            "description": "Get today's weather for a city.",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }]

        def get_weather(location):
            return f"Sunny in {location}"

        HANDLERS = {"get_weather": get_weather}
        text = HANDLERS[block.name](**block.input)
        ''',
        '''
        TOOLS = [{
            "name": "get_weather",
            "description": "Get today's weather for a city.",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }]

        def get_weather(city):
            return f"Sunny in {city}"

        HANDLERS = {"get_weather": get_weather}
        text = HANDLERS[block.name](**block.input)
        ''',
    ),
    "tool-without-code": Lesson(
        "The model can pick any tool you list. When there is no function behind the one it picks, your program has nothing "
        "to run, and usually stops with a KeyError.",
        '''
        TOOLS = [
            {"name": "add_note", "description": "Save a short note for later.", "input_schema": NOTE},
            {"name": "list_notes", "description": "Return every saved note, newest first.", "input_schema": NOTHING},
        ]
        HANDLERS = {"add_note": add_note}
        ''',
        '''
        TOOLS = [
            {"name": "add_note", "description": "Save a short note for later.", "input_schema": NOTE},
            {"name": "list_notes", "description": "Return every saved note, newest first.", "input_schema": NOTHING},
        ]
        HANDLERS = {"add_note": add_note, "list_notes": list_notes}
        ''',
        "result = {'type': 'tool_result', 'tool_use_id': block.id, 'content': ''}",
    ),
    "wrong-tool-shape": Lesson(
        "Every AI service wants its tools written a little differently, and OpenAI has two shapes of its own. This one is "
        "for `client.chat.completions`. For `client.responses`, everything goes on one level.",
        '''
        CITY = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        tools = [{
            "name": "get_weather",
            "description": "Get today's weather for a city.",
            "input_schema": CITY,
        }]
        reply = client.chat.completions.create(
            model="gpt-6-luna", messages=messages, tools=tools, reasoning_effort="none"
        )
        ''',
        '''
        CITY = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get today's weather for a city.",
                "parameters": CITY,
            },
        }]
        reply = client.chat.completions.create(
            model="gpt-6-luna", messages=messages, tools=tools, reasoning_effort="none"
        )
        ''',
        _OPENAI + "def get_weather(city):\n    return 'Sunny'\n",
    ),
    "wrong-argument": Lesson(
        "Each AI service has its own names for the same thing. Claude also has to be told how long the answer may get, "
        "and OpenAI doesn't, so it's easily forgotten.",
        '''
        reply = client.messages.create(
            model="claude-sonnet-5-6",
            messages=messages,
        )
        ''',
        '''
        reply = client.messages.create(
            model="claude-sonnet-5-6",
            max_tokens=4000,
            messages=messages,
        )
        ''',
        _CLAUDE,
    ),
    "wrong-reply": Lesson(
        "`choices` is where OpenAI puts the answer. Claude sends a list of parts called `content`. Code that was made for "
        "one service has to change in both places: the call and the reading.",
        '''
        reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, messages=messages)
        print(reply.choices[0].message.content)
        ''',
        '''
        reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, messages=messages)
        print("".join(part.text for part in reply.content if part.type == "text"))
        ''',
        _CLAUDE,
    ),
    "wrong-word": Lesson(
        "Every service says in its own words why a reply ended. Claude says `tool_use` when it wants a tool, OpenAI says "
        "`tool_calls`. With the wrong word nothing stops with an error. The tools just never run.",
        '''
        if reply.stop_reason == "tool_calls":
            results = [run_tool(part) for part in reply.content if part.type == "tool_use"]
            messages.append({"role": "user", "content": results})
        else:
            break
        ''',
        '''
        if reply.stop_reason == "tool_use":
            results = [run_tool(part) for part in reply.content if part.type == "tool_use"]
            messages.append({"role": "user", "content": results})
        else:
            break
        ''',
        _CLAUDE + """
for step in range(20):
    reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
    messages.append({"role": "assistant", "content": reply.content})
    HERE
""",
    ),
    "text-arguments": Lesson(
        "OpenAI sends the arguments as a piece of text that looks like a dict. `json.loads` makes a dict of it. Claude, "
        "Gemini and Ollama do this for you, so there `json.loads` is the mistake.",
        '''
        args = call.function.arguments
        text = get_weather(args["city"])
        ''',
        '''
        args = json.loads(call.function.arguments)
        text = get_weather(args["city"])
        ''',
        _WEATHER,
    ),
    "only-first-tool": Lesson(
        "Models often ask for two or three tools in one reply, because that's faster. Each request needs its own answer "
        "before the conversation can go on.",
        '''
        block = next(b for b in reply.content if b.type == "tool_use")
        messages.append({"role": "user", "content": [run_tool(block)]})
        ''',
        '''
        results = [run_tool(b) for b in reply.content if b.type == "tool_use"]
        messages.append({"role": "user", "content": results})
        ''',
        _CLAUDE_LOOP,
    ),
    "reply-not-saved": Lesson(
        "The model has no memory. It only knows what is in the list you send. A tool result without the request it "
        "answers makes no sense there, so the API refuses it.",
        '''
        for step in range(20):
            reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
            if reply.stop_reason != "tool_use":
                break
            results = []
            for block in reply.content:
                if block.type == "tool_use":
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": use(block)})
            messages.append({"role": "user", "content": results})
        ''',
        '''
        for step in range(20):
            reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
            messages.append({"role": "assistant", "content": reply.content})
            if reply.stop_reason != "tool_use":
                break
            results = []
            for block in reply.content:
                if block.type == "tool_use":
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": use(block)})
            messages.append({"role": "user", "content": results})
        ''',
        _CLAUDE,
    ),
    "reply-saved-twice": Lesson(
        "One message can hold several tool calls. The API wants that message once, with all the answers right after it.",
        '''
        for call in message.tool_calls or []:
            messages.append(message)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": use(call)})
        ''',
        '''
        messages.append(message)
        for call in message.tool_calls or []:
            messages.append({"role": "tool", "tool_call_id": call.id, "content": use(call)})
        ''',
        _OPENAI + 'message = client.chat.completions.create(model="gpt-6-luna", messages=messages).choices[0].message',
    ),
    "rebuilt-call": Lesson(
        "Gemini 3 and 4 sign their tool requests, and check the signature when you send the conversation back. A copy made "
        "from the name and the arguments has no signature.",
        '''
        for call in reply.function_calls or []:
            part = types.Part.from_function_call(name=call.name, args=call.args)
            contents.append(types.Content(role="model", parts=[part]))
        ''',
        '''
        contents.append(reply.candidates[0].content)
        ''',
        _GEMINI,
    ),
    "missing-tool-id": Lesson(
        "Every tool request has an id. The answer must carry the same one, so the API knows which request it belongs to.",
        '''
        messages.append({"role": "tool", "content": text})
        ''',
        '''
        messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
        ''',
        _ANSWERING,
    ),
    "result-not-text": Lesson(
        "The API takes text as the result of a tool. json.dumps turns a dict, a list or a number into text that the model "
        "reads well.",
        '''
        def get_order(number):
            return {"number": number, "status": "sent"}

        messages.append({"role": "tool", "tool_call_id": call.id, "content": get_order(7)})
        ''',
        '''
        def get_order(number):
            return {"number": number, "status": "sent"}

        messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(get_order(7))})
        ''',
        _ANSWERING,
    ),
    "lost-answer": Lesson(
        "The model only gets what a tool returns. What it prints is on your screen and nowhere else. The Claude Agent SDK "
        "is stricter still: there, the answer is a dict with a list called `content`.",
        '''
        @function_tool
        def get_weather(city: str) -> str:
            """Get the weather in a city right now, such as "Sunny, 21 degrees"."""
            print(f"Sunny in {city}, 21 degrees")
        ''',
        '''
        @function_tool
        def get_weather(city: str) -> str:
            """Get the weather in a city right now, such as "Sunny, 21 degrees"."""
            return f"Sunny in {city}, 21 degrees"
        ''',
        "from agents import Agent, function_tool",
    ),
    "refused-tool": Lesson(
        "Every framework has its own way to turn a function into a tool. The OpenAI Agents SDK, CrewAI and smolagents want "
        "a line above it. LangChain wants a description in the function. Pydantic AI has one kind of tool that gets the "
        "context, and one that doesn't.",
        '''
        def get_weather(city: str) -> str:
            """Get the weather in a city right now, such as "Sunny, 21 degrees"."""
            return f"Sunny in {city}, 21 degrees"

        agent = Agent(name="Helper", instructions="Help people plan their day.", tools=[get_weather])
        ''',
        '''
        @function_tool
        def get_weather(city: str) -> str:
            """Get the weather in a city right now, such as "Sunny, 21 degrees"."""
            return f"Sunny in {city}, 21 degrees"

        agent = Agent(name="Helper", instructions="Help people plan their day.", tools=[get_weather])
        ''',
        "from agents import Agent, function_tool",
    ),
    "wrong-message": Lesson(
        "Every message says whose it is, with a fixed word. OpenAI, Claude and Ollama call the model `assistant`, and Gemini "
        "calls it `model`. The conversation is always a list, also when there's one message in it.",
        '''
        history = []
        for question in ["Hi, I'm Sam.", "What's my name?"]:
            history.append({"role": "human", "content": question})
            reply = client.chat.completions.create(model="gpt-6-luna", messages=history)
            history.append({"role": "bot", "content": reply.choices[0].message.content})
        ''',
        '''
        history = []
        for question in ["Hi, I'm Sam.", "What's my name?"]:
            history.append({"role": "user", "content": question})
            reply = client.chat.completions.create(model="gpt-6-luna", messages=history)
            history.append({"role": "assistant", "content": reply.choices[0].message.content})
        ''',
        "from openai import OpenAI\nclient = OpenAI()",
    ),
    "tool-crash": Lesson(
        "Tools fail in normal use: a file is missing, a site is down. Send the error back as the result, and the model can "
        "say what went wrong or try something else.",
        '''
        text = HANDLERS[block.name](**block.input)
        ''',
        '''
        try:
            text = HANDLERS[block.name](**block.input)
        except Exception as error:
            text = f"Error: {error}"
        ''',
        _CLAUDE_LOOP.replace("    HERE", """    for block in reply.content:
        HERE
    results = [{"type": "tool_result", "tool_use_id": block.id, "content": text}]"""),
    ),
    "memory-wiped": Lesson(
        "The list of messages is the model's whole memory. When the loop makes a new list each time, the model starts from "
        "zero and asks for the same tool again.",
        '''
        for step in range(20):
            messages = [{"role": "user", "content": question}]
            reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
            messages.append({"role": "assistant", "content": reply.content})
            if reply.stop_reason != "tool_use":
                break
            results = []
            for block in reply.content:
                if block.type == "tool_use":
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": use(block)})
            messages.append({"role": "user", "content": results})
        ''',
        '''
        messages = [{"role": "user", "content": question}]
        for step in range(20):
            reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
            messages.append({"role": "assistant", "content": reply.content})
            if reply.stop_reason != "tool_use":
                break
            results = []
            for block in reply.content:
                if block.type == "tool_use":
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": use(block)})
            messages.append({"role": "user", "content": results})
        ''',
        _CLAUDE,
    ),
    "no-memory": Lesson(
        "The model has no memory of its own. A chat only works when you send everything that was said, every time.",
        '''
        while True:
            messages = [{"role": "user", "content": input("You: ")}]
            reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)
            print(reply.choices[0].message.content)
        ''',
        '''
        messages = []
        while True:
            messages.append({"role": "user", "content": input("You: ")})
            reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)
            messages.append(reply.choices[0].message)
            print(reply.choices[0].message.content)
        ''',
        _OPENAI,
    ),
    "first-block-text": Lesson(
        "A Claude reply is a list of parts. The first can be its thinking or a tool request, and those have no text.",
        '''
        print(reply.content[0].text)
        ''',
        '''
        print("".join(part.text for part in reply.content if part.type == "text"))
        ''',
        _CLAUDE + 'reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, messages=messages)',
    ),
    "empty-text": Lesson(
        "A reply isn't always text. The last piece of a stream only says that the reply is complete, and a model that asks "
        "for a tool often says nothing next to it. The text is `None` then.",
        '''
        stream = client.chat.completions.create(model="gpt-6-luna", messages=messages, stream=True)
        answer = ""
        for chunk in stream:
            answer += chunk.choices[0].delta.content
        print(answer)
        ''',
        '''
        stream = client.chat.completions.create(model="gpt-6-luna", messages=messages, stream=True)
        answer = ""
        for chunk in stream:
            answer += chunk.choices[0].delta.content or ""
        print(answer)
        ''',
        _OPENAI,
    ),
    "broken-prompt": Lesson(
        "Braces do nothing by themselves. With an `f` in front of the text, Python fills in the names between them. Without "
        "it, the model gets the word `{text}`, and often makes something up. With `.format`, all the other braces in the "
        "prompt have to be written twice, such as the ones in a JSON example.",
        '''
        def summarise(text):
            return client.responses.create(
                model="gpt-6-luna", input="Summarise this in one sentence: {text}"
            ).output_text
        ''',
        '''
        def summarise(text):
            return client.responses.create(
                model="gpt-6-luna", input=f"Summarise this in one sentence: {text}"
            ).output_text
        ''',
        _OPENAI,
    ),
    "wrong-search": Lesson(
        "To let a model answer from your own texts, you turn them into numbers, and look for the ones that are most like the "
        "question. A high score means a good fit, but Python sorts from low to high. So turn it around, use the same "
        "embedding model for the texts and the question, and put what you find in the prompt.",
        '''
        question = "When do you open on Sunday?"
        scores = [np.dot(embed(question), numbers) for numbers in saved]
        best = [TEXTS[i] for i in np.argsort(scores)[:3]]
        reply = client.responses.create(model="gpt-6-luna", input=f"Use only this: {best}\\n\\n{question}")
        ''',
        '''
        question = "When do you open on Sunday?"
        scores = [np.dot(embed(question), numbers) for numbers in saved]
        best = [TEXTS[i] for i in np.argsort(scores)[::-1][:3]]
        reply = client.responses.create(model="gpt-6-luna", input=f"Use only this: {best}\\n\\n{question}")
        ''',
        _OPENAI + """import numpy as np
TEXTS = ["We open at nine.", "We sell bread.", "We're closed on Sunday.", "Parking is free."]
def embed(text):
    return client.embeddings.create(model="text-embedding-3-small", input=text).data[0].embedding
saved = [embed(text) for text in TEXTS]
""",
    ),
    "same-name": Lesson(
        why="Python looks for a package next to your own files first. When your first try with the `openai` package is "
        "saved as `openai.py`, that file gets itself instead of the package, and stops with an ImportError. It's the "
        "same with a folder called `agents` and the OpenAI Agents SDK, and with names that Python itself uses, such as "
        "`calendar.py`, `random.py` or `email.py`.",
        before="""
            # the file is called openai.py
            from openai import OpenAI
            client = OpenAI()
        """,
        after="""
            # the file is called my_agent.py
            from openai import OpenAI
            client = OpenAI()
        """,
        files=("openai.py", "my_agent.py"),
    ),
    "wrong-package-list": Lesson(
        why="`requirements.txt` tells pip what to install on another computer, such as the one of a friend or a server. "
        "The name of a package isn't always the word after `import`: `dotenv` is in `python-dotenv`, and `telegram` in "
        "`python-telegram-bot`. What comes with Python, such as `json`, doesn't belong in there.",
        before="""
            # requirements.txt
            openai
            json
            telegram
        """,
        after="""
            # requirements.txt
            openai
            python-dotenv
            python-telegram-bot
        """,
        files=("requirements.txt", "requirements.txt"),
        beside="import json\nimport telegram\nfrom dotenv import load_dotenv\n"
        "load_dotenv()\nfrom openai import OpenAI\nclient = OpenAI()\n"
        "print(client.responses.create(model='gpt-6-luna', input='Hi').output_text)\n",
    ),
    "stops-too-soon": Lesson(
        why="A reply of Claude has several parts, and a sentence can come before a tool call: \"Let me look that up\", and "
        "then the request for the tool. Code that returns the first text it finds stops right there. You get only that "
        "sentence, and the tool never runs. `stop_reason` tells you whether Claude is done or waits for a tool.",
        before="""
            def ask(messages):
                for step in range(20):
                    reply = client.messages.create(
                        model="claude-haiku-5-5", max_tokens=4000, tools=TOOLS, messages=messages)
                    messages.append({"role": "assistant", "content": reply.content})
                    results = []
                    for block in reply.content:
                        if block.type == "text":
                            return block.text
                        if block.type == "tool_use":
                            results.append(run_tool(block))
                    messages.append({"role": "user", "content": results})
        """,
        after="""
            def ask(messages):
                for step in range(20):
                    reply = client.messages.create(
                        model="claude-haiku-5-5", max_tokens=4000, tools=TOOLS, messages=messages)
                    messages.append({"role": "assistant", "content": reply.content})
                    if reply.stop_reason == "max_tokens":
                        raise RuntimeError("The answer was cut off. Set max_tokens higher.")
                    if reply.stop_reason != "tool_use":
                        return "".join(block.text for block in reply.content if block.type == "text")
                    results = [run_tool(block) for block in reply.content if block.type == "tool_use"]
                    messages.append({"role": "user", "content": results})
        """,
        setup=_CLAUDE,
    ),
    "used-up-stream": Lesson(
        why="With `stream=True` you get the answer bit by bit, and every piece only once. When the first loop is done, "
        "the stream is empty. A second loop over it does nothing, and Python doesn't complain, so you end up with an "
        "empty text or an empty file. Keep the pieces while they come in.",
        before="""
            stream = client.chat.completions.create(model="gpt-6-luna", messages=messages, stream=True)
            for chunk in stream:
                print(chunk.choices[0].delta.content or "", end="")
            answer = "".join(chunk.choices[0].delta.content or "" for chunk in stream)
        """,
        after="""
            stream = client.chat.completions.create(model="gpt-6-luna", messages=messages, stream=True)
            pieces = []
            for chunk in stream:
                text = chunk.choices[0].delta.content or ""
                print(text, end="")
                pieces.append(text)
            answer = "".join(pieces)
        """,
        setup=_OPENAI,
    ),
    "long-answer": Lesson(
        why="`max_tokens` is the most the model may write in one answer, thinking included. Each model has a highest "
        "number, and asking for more is an error. Claude's package has a lower one, 21,333, when you wait for the whole "
        "answer at once, because a longer one can take more than 10 minutes and the connection may break off. With "
        "`stream`, the answer comes in pieces, and `get_final_message()` puts them together for you.",
        before="""
            reply = client.messages.create(
                model="claude-opus-5-6",
                max_tokens=64000,
                messages=messages,
            )
        """,
        after="""
            with client.messages.stream(
                model="claude-opus-5-6",
                max_tokens=64000,
                messages=messages,
            ) as stream:
                reply = stream.get_final_message()
        """,
        setup=_CLAUDE,
    ),
    "broken-import": Lesson(
        why="A name that you import has to be in the other file, letter by letter. It also has to be there in time. When "
        "`agent.py` starts with `from tools import run`, and `tools.py` with `from agent import ask`, each one waits for "
        "the other, and Python stops with an ImportError. Then move one of these lines into the function that needs it.",
        before="""
            # helpers.py has: def ask_model(prompt)
            from helpers import ask_ai

            print(ask_ai("Write a poem about the sea"))
        """,
        after="""
            # helpers.py has: def ask_model(prompt)
            from helpers import ask_model

            print(ask_model("Write a poem about the sea"))
        """,
        files=("main.py", "main.py"),
        beside="from openai import OpenAI\nclient = OpenAI()\n\ndef ask_model(prompt):\n"
        "    return client.responses.create(model='gpt-6-luna', input=prompt).output_text\n",
        other="helpers.py",
    ),
    "keys-in-git": Lesson(
        why="A `.env` file is a good place for your keys, as long as it stays on your computer. Git takes every file along, "
        "until you name it in a file called `.gitignore`. Bots look for keys on GitHub all day, and use them within "
        "minutes. A key that was online once is no longer yours: make a new one.",
        before="""
            # .gitignore
            __pycache__/
        """,
        after="""
            # .gitignore
            __pycache__/
            .env
        """,
        files=(".gitignore", ".gitignore"),
        beside="from dotenv import load_dotenv\nload_dotenv()\nfrom openai import OpenAI\nclient = OpenAI()\n",
    ),
    "no-return": Lesson(
        "A function without `return` gives back `None`. The answer was made and paid for, and then it's gone. The next "
        "agent gets the word \"None\", or the program stops with an error somewhere else. `print` only shows the answer, "
        "it doesn't hand it over.",
        """
        def write(topic):
            ask("You write short stories.", topic)

        story = write("a lost dog")
        print(ask("You are a strict critic.", story))
        """,
        """
        def write(topic):
            return ask("You write short stories.", topic)

        story = write("a lost dog")
        print(ask("You are a strict critic.", story))
        """,
        _ASKING,
    ),
    "too-early": Lesson(
        "`ask` is a function, and `ask(\"bees\")` is what comes out of it. Threads, buttons and timers want the "
        "function, so they can start it when it's time. With the brackets it runs at once, one after the other, and the "
        "button does nothing.",
        """
        from threading import Thread

        for topic in ["bees", "ants"]:
            Thread(target=tell("You are a teacher.", topic)).start()
        """,
        """
        from threading import Thread

        for topic in ["bees", "ants"]:
            Thread(target=tell, args=("You are a teacher.", topic)).start()
        """,
        _ASKING + """
def tell(system, text):
    print(ask(system, text))
""",
    ),
    "python-slip": Lesson(
        "Two rules of Python that show up as soon as an agent grows. A function that sets a name from above needs "
        "`global`, or else Python looks for a new one with that name and stops. And a method in a class needs `self` as "
        "its first value.",
        """
        count = 0

        def answer(text):
            count += 1
            return ask(f"This is question {count}.", text)

        print(answer("How do bees fly?"))
        """,
        """
        count = 0

        def answer(text):
            global count
            count += 1
            return ask(f"This is question {count}.", text)

        print(answer("How do bees fly?"))
        """,
        _ASKING,
    ),
    "text-as-number": Lesson(
        "Ask for a number, and you get the text `8`, or `8/10`, or `I'd say 8`. Take the number out before you count "
        "with it.",
        """
        grade = ask("Rate this story from 1 to 10. Only the number.", "Once upon a time...")
        if grade > 7:
            print("Good enough!")
        """,
        """
        grade = ask("Rate this story from 1 to 10. Only the number.", "Once upon a time...")
        number = re.search("[0-9]+", grade)
        if number and int(number[0]) > 7:
            print("Good enough!")
        """,
        "import re\n" + _ASKING,
    ),
    "wrong-thread": Lesson(
        "Some frameworks run a tool in another thread, so beside the rest of your program. That's also how Flask, FastAPI, "
        "Gradio and Streamlit handle a visitor. SQLite only listens to the thread that opened the database. When the tool "
        "opens it by itself, they are always the same, and `with` saves the change too.",
        '''
        db = sqlite3.connect("notes.db")

        @tool
        def add_note(text: str) -> str:
            """Save a short note, such as "Buy milk", for later."""
            db.execute("INSERT INTO notes VALUES (?)", (text,))
            db.commit()
            return "Saved."
        ''',
        '''
        @tool
        def add_note(text: str) -> str:
            """Save a short note, such as "Buy milk", for later."""
            with sqlite3.connect("notes.db") as db:
                db.execute("INSERT INTO notes VALUES (?)", (text,))
            return "Saved."
        ''',
        "import sqlite3\nfrom langchain.tools import tool",
    ),
    "not-saved": Lesson(
        "A database keeps every change on hold until you say `commit()`. Without it, the change disappears and you get no "
        "error. The tool still answers \"Saved\", so the model tells you that all is well.",
        '''
        def add_note(text):
            db = sqlite3.connect("notes.db")
            db.execute("INSERT INTO notes VALUES (?)", (text,))
            db.close()
            return "Saved."
        ''',
        '''
        def add_note(text):
            db = sqlite3.connect("notes.db")
            db.execute("INSERT INTO notes VALUES (?)", (text,))
            db.commit()
            db.close()
            return "Saved."
        ''',
        "import sqlite3",
    ),
    "always-true": Lesson(
        "To Python, `or \"quit\"` is a question by itself, and a text that isn't empty counts as yes. So this chat stops at "
        "the first question, whatever you type.",
        '''
        question = input("> ")
        if question == "exit" or "quit":
            sys.exit()
        ''',
        '''
        question = input("> ")
        if question in ("exit", "quit"):
            sys.exit()
        ''',
        "import sys",
    ),
    "letter-by-letter": Lesson(
        "A model answers with one text, also when you ask for a list. A loop through a text gives you its letters, one by one. "
        "`splitlines()` makes a list of its lines.",
        '''
        reply = client.responses.create(model="gpt-6-luna", input="Give me five names for a cat, one per line")
        names = reply.output_text
        for name in names:
            print("Maybe", name)
        ''',
        '''
        reply = client.responses.create(model="gpt-6-luna", input="Give me five names for a cat, one per line")
        names = reply.output_text.splitlines()
        for name in names:
            print("Maybe", name)
        ''',
        _OPENAI,
    ),
    "unread-file": Lesson(
        "A model can't open a web page or a file on your computer. From the address alone it makes up a summary that sounds "
        "right. The same goes for a PDF, Word or Excel file that is opened as if it were text: take the text out first.",
        '''
        url = input("Address of the article: ")
        reply = client.responses.create(model="gpt-6-luna", input=f"Summarise this article: {url}")
        print(reply.output_text)
        ''',
        '''
        import requests
        from bs4 import BeautifulSoup

        url = input("Address of the article: ")
        page = requests.get(url, timeout=20).text
        text = BeautifulSoup(page, "html.parser").get_text()
        reply = client.responses.create(model="gpt-6-luna", input=f"Summarise this article: {text}")
        print(reply.output_text)
        ''',
        _OPENAI,
    ),
    "exact-answer": Lesson(
        "You ask for yes or no, and most of the time that's what you get. But a model can also write \"Yes.\", or \"Yes, this "
        "is spam\", and then the two aren't equal. Ask for only the word, and look whether it's in there.",
        '''
        question = f"Is this mail spam? Answer yes or no.\\n\\n{mail}"
        reply = client.responses.create(model="gpt-6-luna", input=question)
        if reply.output_text == "yes":
            print("This is spam.")
        ''',
        '''
        question = f"Is this mail spam? Answer with only the word yes or no.\\n\\n{mail}"
        reply = client.responses.create(model="gpt-6-luna", input=question)
        if "yes" in reply.output_text.lower():
            print("This is spam.")
        ''',
        _OPENAI + 'mail = "You have won a car!"\n',
    ),
    "no-date": Lesson(
        "A model learned from texts that are months or years old, and it has no clock. When you say \"tomorrow at nine\", it has "
        "to guess what day that is. One line in the instructions is enough.",
        '''
        instructions = "You keep the calendar of the user."
        reply = client.responses.create(model="gpt-6-luna", instructions=instructions, tools=TOOLS, input=question)
        ''',
        '''
        instructions = f"You keep the calendar of the user. Today is {date.today():%A, %d %B %Y}."
        reply = client.responses.create(model="gpt-6-luna", instructions=instructions, tools=TOOLS, input=question)
        ''',
        """from datetime import date
from openai import OpenAI
client = OpenAI()
question = "Dentist, tomorrow at nine."
TOOLS = [{"type": "function", "name": "add_event", "description": "Add one event to the calendar of the user.",
          "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "date": {"type": "string"}}}}]
def add_event(title, date):
    return "Added."
CODE = {"add_event": add_event}
""",
    ),
    "everyone-waits": Lesson(
        "An async program does many things in turn, but only at the places where it says `await`. An ordinary call to an AI "
        "service has none, so nobody else gets an answer until it's done. With the async client, others go on in the "
        "meantime.",
        '''
        client = OpenAI()

        @app.get("/ask")
        async def ask(question: str):
            reply = client.responses.create(model="gpt-6-luna", input=question)
            return {"answer": reply.output_text}
        ''',
        '''
        client = AsyncOpenAI()

        @app.get("/ask")
        async def ask(question: str):
            reply = await client.responses.create(model="gpt-6-luna", input=question)
            return {"answer": reply.output_text}
        ''',
        "from fastapi import FastAPI\nfrom openai import AsyncOpenAI, OpenAI\napp = FastAPI()\n",
    ),
    "hidden-error": Lesson(
        "An AI call fails for all kinds of reasons: a wrong key, no money left, a model that's gone. The error says which one "
        "it is. When you throw it away, your agent just does nothing, and you have to guess.",
        '''
        def summarise(text):
            try:
                return client.responses.create(model="gpt-6-luna", input=f"Summarise this: {text}").output_text
            except Exception:
                pass
        ''',
        '''
        def summarise(text):
            try:
                return client.responses.create(model="gpt-6-luna", input=f"Summarise this: {text}").output_text
            except Exception as error:
                print(f"The AI call failed: {error}")
        ''',
        _OPENAI,
    ),
    "other-model": Lesson(
        "Each AI company has its own package, its own address and its own models. A Claude model can only be asked from "
        "Anthropic, and a GPT model only from OpenAI. The key has to come from the same company too.",
        '''
        client = OpenAI()
        reply = client.chat.completions.create(model="claude-sonnet-5-6", messages=messages)
        print(reply.choices[0].message.content or "")
        ''',
        '''
        client = anthropic.Anthropic()
        reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, messages=messages)
        print("".join(part.text for part in reply.content if part.type == "text"))
        ''',
        "import anthropic\nfrom openai import OpenAI\nmessages = [{'role': 'user', 'content': 'Hi'}]\n",
    ),
    "long-text": Lesson(
        "A model on your own computer has to keep everything it reads in memory, so Ollama starts small: 4,096 tokens on most "
        "computers, or about 3,000 words. That includes the question, the earlier messages and the answer. With "
        "`num_ctx` you give it more room.",
        '''
        text = open("book.txt").read()
        messages = [{"role": "user", "content": f"Summarise this:\\n\\n{text}"}]
        reply = ollama.chat(model="qwen3.5:4b", messages=messages)
        ''',
        '''
        text = open("book.txt").read()
        messages = [{"role": "user", "content": f"Summarise this:\\n\\n{text}"}]
        reply = ollama.chat(model="qwen3.5:4b", messages=messages, options={"num_ctx": 32768})
        ''',
        "import ollama",
    ),
    "lost-work": Lesson(
        "In a long list, some call fails sooner or later. If you save the answers after the loop, that one error throws all of "
        "them away, and you pay again. Save each one at once. Then you can also go on where it stopped.",
        '''
        summaries = []
        for text in texts:
            reply = client.responses.create(model="gpt-6-luna", input=f"Summarise this: {text}")
            summaries.append(reply.output_text)
        with open("summaries.txt", "w", encoding="utf-8") as file:
            file.write("\\n".join(summaries))
        ''',
        '''
        for text in texts:
            reply = client.responses.create(model="gpt-6-luna", input=f"Summarise this: {text}")
            with open("summaries.txt", "a", encoding="utf-8") as file:
                file.write(reply.output_text + "\\n")
        ''',
        _OPENAI + 'texts = open("texts.txt").read().splitlines()\n',
    ),
    "asks-again": Lesson(
        "Streamlit runs your whole file again when somebody opens the page, types something or moves a slider. Everything that "
        "isn't behind an `if` happens each time, and an AI call costs money each time.",
        '''
        question = st.text_input("Your question")
        reply = client.responses.create(model="gpt-6-luna", input=question)
        st.write(reply.output_text)
        ''',
        '''
        question = st.text_input("Your question")
        if st.button("Ask") and question:
            reply = client.responses.create(model="gpt-6-luna", input=question)
            st.write(reply.output_text)
        ''',
        _OPENAI + "import streamlit as st\n",
    ),
    "chat-app-limit": Lesson(
        "Chat apps have their own rules. Discord takes at most 2,000 characters in a message, and Telegram 4,096. After a "
        "slash command, Discord and Slack wait 3 seconds for a first sign of life. An answer from a model is often longer "
        "than that, and slower.",
        '''
        client = AsyncOpenAI()

        @tree.command(name="ask", description="Ask the AI something")
        async def ask(interaction: discord.Interaction, question: str):
            reply = await client.responses.create(model="gpt-6-luna", input=question)
            await interaction.response.send_message(reply.output_text)
        ''',
        '''
        client = AsyncOpenAI()

        @tree.command(name="ask", description="Ask the AI something")
        async def ask(interaction: discord.Interaction, question: str):
            await interaction.response.defer()  # this shows that the bot is thinking
            reply = await client.responses.create(model="gpt-6-luna", input=question)
            text = reply.output_text
            for i in range(0, len(text), 2000):
                await interaction.followup.send(text[i:i + 2000])
        ''',
        "import discord\nfrom discord import app_commands\nfrom openai import AsyncOpenAI\n"
        "tree = app_commands.CommandTree(discord.Client(intents=discord.Intents.default()))\n",
    ),
    "unused-prompt": Lesson(
        "The model only sees what you send. A text in your code does nothing by itself, however well it's written. Claude "
        "takes it as `system`, the Responses API as `instructions`, and Chat Completions as a first message with the role "
        "`system`.",
        '''
        SYSTEM = "You help people cook. Answer in two sentences."

        reply = client.messages.create(
            model="claude-sonnet-5-6", max_tokens=4000, messages=messages
        )
        ''',
        '''
        SYSTEM = "You help people cook. Answer in two sentences."

        reply = client.messages.create(
            model="claude-sonnet-5-6", max_tokens=4000, system=SYSTEM, messages=messages
        )
        ''',
        _CLAUDE,
    ),
    "bare-request": Lesson(
        "The package of OpenAI or Anthropic adds a few things to every request: your key, in the way the service wants it, "
        "and the version of the API. When you send the request yourself, you have to add them. The package is easier, and it "
        "tries again when the service is busy.",
        '''
        reply = requests.post(
            "https://api.openai.com/v1/responses",
            headers={"Authorization": os.environ["OPENAI_API_KEY"]},
            json={"model": "gpt-6-luna", "input": question},
        )
        reply.raise_for_status()
        ''',
        '''
        key = os.environ["OPENAI_API_KEY"]
        reply = requests.post(
            "https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "gpt-6-luna", "input": question},
        )
        reply.raise_for_status()
        ''',
        "import os\nimport requests",
    ),
    "no-tool-calls": Lesson(
        "The model decides whether it needs a tool. When it can answer by itself, `tool_calls` is `None`, and Python can't "
        "loop over that. It works in your first tries, and stops the first time someone says hello.",
        '''
        message = client.chat.completions.create(
            model="gpt-6-luna", reasoning_effort="none", messages=messages, tools=TOOLS
        ).choices[0].message
        for call in message.tool_calls:
            print("The model wants", call.function.name)
        ''',
        '''
        message = client.chat.completions.create(
            model="gpt-6-luna", reasoning_effort="none", messages=messages, tools=TOOLS
        ).choices[0].message
        for call in message.tool_calls or []:
            print("The model wants", call.function.name)
        ''',
        _OPENAI,
    ),
    "late-key": Lesson(
        "`OpenAI()` looks for your key as soon as it's made. If `load_dotenv()` comes later, the key from your `.env` file "
        "isn't there yet, and the program stops before it asks anything. The same goes for a file that you import: it runs "
        "first.",
        '''
        from dotenv import load_dotenv
        from openai import OpenAI

        client = OpenAI()
        load_dotenv()
        ''',
        '''
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv()
        client = OpenAI()
        ''',
    ),
    "loose-json": Lesson(
        "Ask for JSON in words, and the model often sends it with ```json around it, or with a friendly sentence first. Every "
        "AI service has a setting that gives you JSON and nothing else. With OpenAI, keep the word JSON in your question too.",
        '''
        question = "Make up a person. Answer in JSON, with name and age."
        reply = client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": question}])
        person = json.loads(reply.choices[0].message.content)
        ''',
        '''
        question = "Make up a person. Answer in JSON, with name and age."
        reply = client.chat.completions.create(
            model="gpt-6-luna", messages=[{"role": "user", "content": question}], response_format={"type": "json_object"}
        )
        person = json.loads(reply.choices[0].message.content)
        ''',
        "import json\nfrom openai import OpenAI\nclient = OpenAI()",
    ),
    "old-reply": Lesson(
        "A `while` loop ends when what it looks at changes. Here it looks at `reply`, but the new answer is kept in "
        "`answer`. So the loop answers the same tool request over and over.",
        '''
        reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
        steps = 0
        while reply.stop_reason == "tool_use" and steps < 20:
            steps += 1
            messages.append({"role": "assistant", "content": reply.content})
            results = [run_tool(part) for part in reply.content if part.type == "tool_use"]
            messages.append({"role": "user", "content": results})
            answer = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
        ''',
        '''
        reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
        steps = 0
        while reply.stop_reason == "tool_use" and steps < 20:
            steps += 1
            messages.append({"role": "assistant", "content": reply.content})
            results = [run_tool(part) for part in reply.content if part.type == "tool_use"]
            messages.append({"role": "user", "content": results})
            reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
        ''',
        _CLAUDE,
    ),
    "shared-memory": Lesson(
        "Python makes the list in `history=[]` once, when it reads the function. Every chat that brings no list of its own "
        "adds to that same one. So the second person's chat starts with everything the first one said.",
        '''
        def ask(question, history=[]):
            history.append({"role": "user", "content": question})
            reply = client.chat.completions.create(model="gpt-6-luna", messages=history)
            text = reply.choices[0].message.content
            history.append({"role": "assistant", "content": text})
            return text
        ''',
        '''
        def ask(question, history=None):
            if history is None:
                history = []
            history.append({"role": "user", "content": question})
            reply = client.chat.completions.create(model="gpt-6-luna", messages=history)
            text = reply.choices[0].message.content
            history.append({"role": "assistant", "content": text})
            return text
        ''',
        _OPENAI,
    ),
    "missing-await": Lesson(
        "An async client gives you a promise, not a reply. `await` waits for the reply.",
        '''
        client = AsyncOpenAI()

        async def ask(question):
            reply = client.chat.completions.create(model="gpt-6-luna", messages=question)
            return reply.choices[0].message.content
        ''',
        '''
        client = AsyncOpenAI()

        async def ask(question):
            reply = await client.chat.completions.create(model="gpt-6-luna", messages=question)
            return reply.choices[0].message.content
        ''',
        "from openai import AsyncOpenAI",
    ),
    "second-run": Lesson(
        "What a program puts on your disk is still there the next time: a folder, a table, a collection of texts. Making it "
        "again is an error. So the first run goes well, and every run after it stops.",
        '''
        db = sqlite3.connect("answers.db")
        db.execute("CREATE TABLE answers (question TEXT, answer TEXT)")

        def ask(question):
            reply = client.responses.create(model="gpt-6-luna", input=question)
            db.execute("INSERT INTO answers VALUES (?, ?)", (question, reply.output_text))
            db.commit()
            return reply.output_text
        ''',
        '''
        db = sqlite3.connect("answers.db")
        db.execute("CREATE TABLE IF NOT EXISTS answers (question TEXT, answer TEXT)")

        def ask(question):
            reply = client.responses.create(model="gpt-6-luna", input=question)
            db.execute("INSERT INTO answers VALUES (?, ?)", (question, reply.output_text))
            db.commit()
            return reply.output_text
        ''',
        "import sqlite3\nfrom openai import OpenAI\nclient = OpenAI()",
    ),
    "run-inside-async": Lesson(
        "Async code runs in an event loop, and there can only be one at a time. An async function is already in one, and "
        "so is every notebook.",
        '''
        agent = Agent(name="Helper", instructions="Answer in one sentence.")

        async def answer(question):
            result = Runner.run_sync(agent, question)
            return result.final_output
        ''',
        '''
        agent = Agent(name="Helper", instructions="Answer in one sentence.")

        async def answer(question):
            result = await Runner.run(agent, question)
            return result.final_output
        ''',
        "from agents import Agent, Runner",
    ),
    "gone-model": Lesson(
        "Companies switch old models off. Tutorials and AI assistants keep suggesting them, because they learned from older "
        "code.",
        '''
        client = OpenAI()
        reply = client.chat.completions.create(model="gpt-3.5-turbo", messages=messages)
        ''',
        '''
        client = OpenAI()
        reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)
        ''',
        _OPENAI,
    ),
    "leaving-model": Lesson(
        "The maker has set a day on which this model is switched off, and it's less than 90 days away. Change it now, while "
        "you can still compare the old one and the new one.",
        '''
        client = OpenAI()
        reply = client.chat.completions.create(model="gpt-4o", messages=messages)
        ''',
        '''
        client = OpenAI()
        reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)
        ''',
        _OPENAI,
    ),
    "old-setting": Lesson(
        "Newer models decide more by themselves, and refuse settings that older ones took. Current Claude models don't take "
        "`temperature`. OpenAI's newest ones think before they answer, and in Chat Completions they only take tools when "
        "you turn that off. The Responses API, `client.responses.create`, can do both at once.",
        '''
        reply = client.chat.completions.create(
            model="gpt-6-luna",
            messages=messages,
            tools=TOOLS,
        )
        ''',
        '''
        reply = client.chat.completions.create(
            model="gpt-6-luna",
            messages=messages,
            tools=TOOLS,
            reasoning_effort="none",
        )
        ''',
        _OPENAI + '''def get_weather(city):
    return "Sunny in " + city
CITY = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get today's weather for a city.", "parameters": CITY}}]
''',
    ),
    "typo": Lesson(
        "One letter too few, or one in the wrong place, and Python doesn't know what you mean. The error it gives, such as "
        "\"'Chat' object has no attribute 'completion'\", doesn't say how to write it. The names here come from the "
        "packages of OpenAI, Anthropic, Google and Groq themselves.",
        '''
        from openai import OpenAI

        client = OpenAI()
        reply = client.chat.completion.create(model="gpt-6-luna", message=messages)
        print(reply.choice[0].message.content)
        ''',
        '''
        from openai import OpenAI

        client = OpenAI()
        reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)
        print(reply.choices[0].message.content)
        ''',
    ),
    "old-code": Lesson(
        "The OpenAI and Anthropic packages were redone, and the first way to call them is gone. OpenAI switched off "
        "its Assistants API too, LangChain, LlamaIndex and Mistral moved their parts to other places, and Gradio and "
        "Streamlit dropped some commands. Older tutorials still show all of these.",
        '''
        import openai

        reply = openai.ChatCompletion.create(model="gpt-6-luna", messages=messages)
        print(reply["choices"][0]["message"]["content"])
        ''',
        '''
        import openai

        client = openai.OpenAI()
        reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)
        print(reply.choices[0].message.content)
        ''',
    ),
    "endless-loop": Lesson(
        "An agent works in steps, and each step costs money. A model that gets confused can keep asking for the same tool. "
        "A limit turns a big bill into a clear message.",
        '''
        while True:
            reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
            messages.append({"role": "assistant", "content": reply.content})
            if reply.stop_reason != "tool_use":
                break
            messages.append({"role": "user", "content": [run_tool(b) for b in reply.content if b.type == "tool_use"]})
        ''',
        '''
        for step in range(20):
            reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
            messages.append({"role": "assistant", "content": reply.content})
            if reply.stop_reason != "tool_use":
                break
            messages.append({"role": "user", "content": [run_tool(b) for b in reply.content if b.type == "tool_use"]})
        else:
            print("Stopped after 20 steps without finishing.")
        ''',
        _CLAUDE,
    ),
    "old-package": Lesson(
        "Google made one new package for Gemini and stopped supporting the first one. The commands differ, so follow "
        "Google's guide: https://ai.google.dev/gemini-api/docs/migrate",
        '''
        import google.generativeai as genai

        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        model = genai.GenerativeModel("gemini-3.6-flash")
        print(model.generate_content("Hello").text)
        ''',
        '''
        from google import genai

        client = genai.Client()  # reads GEMINI_API_KEY by itself
        reply = client.models.generate_content(model="gemini-3.6-flash", contents="Hello")
        print(reply.text)
        ''',
        "import os",
    ),
    "key-in-code": Lesson(
        "Whoever has your key can use it, and you pay. A key in the code goes wherever the code goes: GitHub, a friend, a "
        "chat.",
        '''
        client = anthropic.Anthropic(api_key="sk-ant-not-a-real-key-0000")
        ''',
        '''
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from your environment
        ''',
        "import anthropic",
    ),
    "runs-anything": Lesson(
        "The model picks the command, and a web page or file it reads can talk it into a bad one. The same goes for a file it "
        "may delete, or a command for your database. Let a person say yes each time, or allow only what does no harm.",
        '''
        @tool
        def run(command: str) -> str:
            """Run a shell command and return what it prints."""
            done = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
            return done.stdout + done.stderr
        ''',
        '''
        @tool
        def run(command: str) -> str:
            """Run a shell command and return what it prints. The user is asked first and may say no."""
            if input(f"Run `{command}`? [y/N] ").lower() != "y":
                return "The user said no."
            done = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
            return done.stdout + done.stderr
        ''',
        "import subprocess",
    ),
    "emoji-crash": Lesson(
        "Before Python 3.15, Windows writes a file in an old alphabet without emojis, and without signs such as ≥ or ✓. "
        "On a Mac or Linux it goes well, so you only hear of it from somebody else.",
        '''
        with open("answer.txt", "w") as file:
            file.write(reply.choices[0].message.content)
        ''',
        '''
        with open("answer.txt", "w", encoding="utf-8") as file:
            file.write(reply.choices[0].message.content)
        ''',
        _OPENAI + 'reply = client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": "Hi!"}])\n',
    ),
    "tool-can-hang": Lesson(
        "A site that never answers, or a command that waits for a key press, stops your agent for good. With a time limit "
        "you get an error, and the model can go on.",
        '''
        @tool
        def get_weather(city: str) -> str:
            """Tell what the weather is like in a city right now, such as Oslo."""
            return requests.get(f"https://wttr.in/{city}?format=3").text
        ''',
        '''
        @tool
        def get_weather(city: str) -> str:
            """Tell what the weather is like in a city right now, such as Oslo."""
            return requests.get(f"https://wttr.in/{city}?format=3", timeout=20).text
        ''',
        "import requests",
    ),
    "whole-page": Lesson(
        "The code behind a web page can be as long as a book, and it's mostly menus and scripts. Everything a tool returns "
        "is sent again with each next step, so you pay for it many times. The text on the page, cut to a size you choose, "
        "is nearly always enough.",
        '''
        @tool
        def read_page(url: str) -> str:
            """Download a web page and return its text."""
            return requests.get(url, timeout=20).text
        ''',
        '''
        @tool
        def read_page(url: str) -> str:
            """Download a web page and return its text."""
            page = requests.get(url, timeout=20)
            return BeautifulSoup(page.text, "html.parser").get_text(" ", strip=True)[:20_000]
        ''',
        "import requests\nfrom bs4 import BeautifulSoup",
    ),
    "vague-tool": Lesson(
        "The model never sees your code. It chooses a tool by its description alone, so write it for someone who can't look "
        "inside.",
        '''
        @tool
        def search(text: str) -> str:
            """Search."""
            return find(text)
        ''',
        '''
        @tool
        def search(text: str) -> str:
            """Search the user's saved notes and return the five that fit best, newest first.

            Use it before you say that something isn't in the notes. It doesn't search the web.
            """
            return find(text)
        ''',
    ),
    "cut-off-reply": Lesson(
        "A reply has a maximum length. When it hits that, it stops in the middle, and nothing else tells you.",
        '''
        for step in range(20):
            reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
            messages.append({"role": "assistant", "content": reply.content})
            if reply.stop_reason != "tool_use":
                break
            results = []
            for block in reply.content:
                if block.type == "tool_use":
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": use(block)})
            messages.append({"role": "user", "content": results})
        ''',
        '''
        for step in range(20):
            reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
            messages.append({"role": "assistant", "content": reply.content})
            if reply.stop_reason == "max_tokens":
                print("The reply was cut off. Raise max_tokens and try again.")
                break
            if reply.stop_reason != "tool_use":
                break
            results = []
            for block in reply.content:
                if block.type == "tool_use":
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": use(block)})
            messages.append({"role": "user", "content": results})
        ''',
        _CLAUDE,
    ),
}


def _code(text: str) -> str:
    return textwrap.dedent(text).strip("\n")


def explain(name: str, width: int = 88) -> str:
    """One mistake in plain words, with the code before and after."""
    rule, lesson = RULES[name], LESSONS[name]
    before, after = (textwrap.indent(_code(text), "    ") for text in (lesson.before, lesson.after))
    return "\n\n".join([
        f"{rule.name} ({rule.level})", textwrap.fill(f"{rule.summary} {lesson.why}", width, break_on_hyphens=False),
        "Before:", before, "After:", after,
    ])


LEVELS = {
    "breaks": "These break the agent, or give a wrong answer:",
    "costs": "These can cost you money:",
    "risky": "These go well until they don't:",
    "tip": "These would make it better:",
}


def _fenced(lesson: Lesson, code: str) -> str:
    return f"```{'python' if lesson.files[0].endswith('.py') else 'text'}\n{_code(code)}\n```"


def page() -> str:
    """All of them as one Markdown page, docs/mistakes.md."""
    parts = [
        "# The mistakes botcheckup finds",
        "Each one with the code before and after the fix. `botcheckup explain tool-mismatch` shows one in your terminal.",
        "This page is written by `python -m botcheckup._lessons`.",
    ]
    for level, meaning in LEVELS.items():
        names = [name for name in LESSONS if RULES[name].level == level]
        parts += [meaning, "\n".join(f"- [`{name}`](#{name}): {RULES[name].summary}" for name in names)]
    for name in LESSONS:
        rule, lesson = RULES[name], LESSONS[name]
        parts += [
            f"## {name}", f"**{rule.level}** · {rule.summary}", lesson.why,
            "Before:", _fenced(lesson, lesson.before), "After:", _fenced(lesson, lesson.after),
        ]
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    print(page(), end="")
