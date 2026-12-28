# The mistakes botcheckup finds

Each one with the code before and after the fix. `botcheckup explain tool-mismatch` shows one in your terminal.

This page is written by `python -m botcheckup._lessons`.

These break the agent, or give a wrong answer:

- [`tool-mismatch`](#tool-mismatch): A tool's definition and its Python function disagree on the arguments.
- [`tool-without-code`](#tool-without-code): A tool is offered to the model, but nothing runs it.
- [`wrong-tool-shape`](#wrong-tool-shape): A tool or its result is written in a way that this AI service refuses.
- [`wrong-argument`](#wrong-argument): An AI call lacks something it needs, or gets something it doesn't take.
- [`wrong-reply`](#wrong-reply): A reply is read in a way that works elsewhere, but not here.
- [`wrong-word`](#wrong-word): The reason a reply stopped is compared with a word of another AI service.
- [`text-arguments`](#text-arguments): What the model sends to a tool is used as a dict while it's text, or the other way.
- [`only-first-tool`](#only-first-tool): Only one of the tool calls in a reply gets an answer.
- [`reply-not-saved`](#reply-not-saved): Tool results are sent without the model's request before them.
- [`reply-saved-twice`](#reply-saved-twice): The model's message is saved again for every tool call in it.
- [`rebuilt-call`](#rebuilt-call): Gemini's tool request is written out again, without its signature.
- [`missing-tool-id`](#missing-tool-id): A tool result doesn't say which call it answers.
- [`result-not-text`](#result-not-text): A tool result is the wrong kind of value, such as a dict where only text will do.
- [`lost-answer`](#lost-answer): A tool's answer never reaches the model.
- [`refused-tool`](#refused-tool): A tool is made or called in a way that its framework refuses.
- [`wrong-message`](#wrong-message): A message is written in a way that this AI service refuses.
- [`tool-crash`](#tool-crash): One failing tool call ends the whole run.
- [`memory-wiped`](#memory-wiped): The conversation is reset while it's still going on, or it can't be read back.
- [`first-block-text`](#first-block-text): The code assumes the first part of a reply is text.
- [`empty-text`](#empty-text): The code takes for granted that there's text, and sometimes there's nothing.
- [`broken-prompt`](#broken-prompt): A prompt isn't filled in the way you meant.
- [`wrong-search`](#wrong-search): A search in your own texts stops, finds the wrong ones, or is never used.
- [`same-name`](#same-name): A file has the same name as a package, so Python takes the wrong one.
- [`wrong-package-list`](#wrong-package-list): Your `requirements.txt` lacks a package, or asks for one that isn't it.
- [`stops-too-soon`](#stops-too-soon): The agent stops at the first text, while the model still wants to use a tool.
- [`used-up-stream`](#used-up-stream): A stream is read a second time, when nothing is left in it.
- [`long-answer`](#long-answer): The code asks for a longer answer than it can get.
- [`broken-import`](#broken-import): A file imports something of your own that isn't there, or not yet.
- [`no-return`](#no-return): A function asks the model, and doesn't hand back the answer.
- [`too-early`](#too-early): Something runs too early, or is used before it's there.
- [`python-slip`](#python-slip): A function that asks the model trips over a rule of Python itself.
- [`text-as-number`](#text-as-number): An answer is used as a number, and it's text.
- [`wrong-thread`](#wrong-thread): A tool uses a database that was opened in another thread.
- [`not-saved`](#not-saved): A change to a database is never saved.
- [`always-true`](#always-true): A question in the code always gets the same answer.
- [`letter-by-letter`](#letter-by-letter): A text is used as a list, so the code goes through its letters.
- [`unread-file`](#unread-file): The model gets a file's name, raw bytes or half a table, and not what's in the file.
- [`other-model`](#other-model): The code asks an AI service for a model of another one.
- [`long-text`](#long-text): A long text doesn't fit in what Ollama reads at once.
- [`chat-app-limit`](#chat-app-limit): A chat app refuses an answer that's too long or late, or hides the question.
- [`unused-prompt`](#unused-prompt): The instructions for the model are written down, but never sent.
- [`bare-request`](#bare-request): A web request to an AI service lacks something the service needs.
- [`no-tool-calls`](#no-tool-calls): The code takes for granted that the model asks for a tool.
- [`late-key`](#late-key): The key is loaded after the code that needs it, or it has another name.
- [`old-reply`](#old-reply): A loop keeps looking at the first reply.
- [`missing-await`](#missing-await): Something async is never awaited, so it never runs.
- [`second-run`](#second-run): Something works the first time, and stops the next time.
- [`run-inside-async`](#run-inside-async): Something that starts its own event loop is used where one is running already.
- [`gone-model`](#gone-model): The code asks for a model that no longer exists.
- [`old-setting`](#old-setting): The model refuses a setting, or a setting it needs is missing.
- [`typo`](#typo): A command, a setting, a class or a model is misspelled.
- [`old-code`](#old-code): The code uses a command that doesn't exist, or no longer does.

These can cost you money:

- [`lost-work`](#lost-work): Answers you paid for get lost.
- [`asks-again`](#asks-again): The model is asked the same thing more than once.
- [`endless-loop`](#endless-loop): The agent's loop has no limit on steps.
- [`whole-page`](#whole-page): A tool sends a whole web page to the model.

These go well until they don't:

- [`keys-in-git`](#keys-in-git): Your keys are about to end up on GitHub, or they are there already.
- [`exact-answer`](#exact-answer): The code counts on the exact words of a reply.
- [`no-date`](#no-date): The model has to guess today's date.
- [`everyone-waits`](#everyone-waits): One slow answer makes everyone else wait.
- [`loose-json`](#loose-json): The code takes for granted that a reply is clean JSON.
- [`shared-memory`](#shared-memory): Different people end up in the same conversation.
- [`leaving-model`](#leaving-model): The code asks for a model that is about to be switched off.
- [`key-in-code`](#key-in-code): A secret key is written in the code.
- [`runs-anything`](#runs-anything): A tool lets the model run or delete anything.
- [`emoji-crash`](#emoji-crash): An answer goes into a file in a way that stops at the first emoji on Windows.
- [`tool-can-hang`](#tool-can-hang): A tool can wait forever.

These would make it better:

- [`no-memory`](#no-memory): A chat forgets every question as soon as it's answered.
- [`hidden-error`](#hidden-error): When an AI call fails, nothing says why.
- [`old-package`](#old-package): The code uses a package that its maker no longer supports.
- [`vague-tool`](#vague-tool): A tool's description is missing or too short to help the model.
- [`cut-off-reply`](#cut-off-reply): The code never checks whether a reply was cut off.

## tool-mismatch

**breaks** · A tool's definition and its Python function disagree on the arguments.

The model reads the tool's definition and sends exactly those names. Python then calls your function with them. One different name and the call fails.

Before:

```python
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
```

After:

```python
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
```

## tool-without-code

**breaks** · A tool is offered to the model, but nothing runs it.

The model can pick any tool you list. When there is no function behind the one it picks, your program has nothing to run, and usually stops with a KeyError.

Before:

```python
TOOLS = [
    {"name": "add_note", "description": "Save a short note for later.", "input_schema": NOTE},
    {"name": "list_notes", "description": "Return every saved note, newest first.", "input_schema": NOTHING},
]
HANDLERS = {"add_note": add_note}
```

After:

```python
TOOLS = [
    {"name": "add_note", "description": "Save a short note for later.", "input_schema": NOTE},
    {"name": "list_notes", "description": "Return every saved note, newest first.", "input_schema": NOTHING},
]
HANDLERS = {"add_note": add_note, "list_notes": list_notes}
```

## wrong-tool-shape

**breaks** · A tool or its result is written in a way that this AI service refuses.

Every AI service wants its tools written a little differently, and OpenAI has two shapes of its own. This one is for `client.chat.completions`. For `client.responses`, everything goes on one level.

Before:

```python
CITY = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
tools = [{
    "name": "get_weather",
    "description": "Get today's weather for a city.",
    "input_schema": CITY,
}]
reply = client.chat.completions.create(
    model="gpt-6-luna", messages=messages, tools=tools, reasoning_effort="none"
)
```

After:

```python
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
```

## wrong-argument

**breaks** · An AI call lacks something it needs, or gets something it doesn't take.

Each AI service has its own names for the same thing. Claude also has to be told how long the answer may get, and OpenAI doesn't, so it's easily forgotten.

Before:

```python
reply = client.messages.create(
    model="claude-sonnet-5-6",
    messages=messages,
)
```

After:

```python
reply = client.messages.create(
    model="claude-sonnet-5-6",
    max_tokens=4000,
    messages=messages,
)
```

## wrong-reply

**breaks** · A reply is read in a way that works elsewhere, but not here.

`choices` is where OpenAI puts the answer. Claude sends a list of parts called `content`. Code that was made for one service has to change in both places: the call and the reading.

Before:

```python
reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, messages=messages)
print(reply.choices[0].message.content)
```

After:

```python
reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, messages=messages)
print("".join(part.text for part in reply.content if part.type == "text"))
```

## wrong-word

**breaks** · The reason a reply stopped is compared with a word of another AI service.

Every service says in its own words why a reply ended. Claude says `tool_use` when it wants a tool, OpenAI says `tool_calls`. With the wrong word nothing stops with an error. The tools just never run.

Before:

```python
if reply.stop_reason == "tool_calls":
    results = [run_tool(part) for part in reply.content if part.type == "tool_use"]
    messages.append({"role": "user", "content": results})
else:
    break
```

After:

```python
if reply.stop_reason == "tool_use":
    results = [run_tool(part) for part in reply.content if part.type == "tool_use"]
    messages.append({"role": "user", "content": results})
else:
    break
```

## text-arguments

**breaks** · What the model sends to a tool is used as a dict while it's text, or the other way.

OpenAI sends the arguments as a piece of text that looks like a dict. `json.loads` makes a dict of it. Claude, Gemini and Ollama do this for you, so there `json.loads` is the mistake.

Before:

```python
args = call.function.arguments
text = get_weather(args["city"])
```

After:

```python
args = json.loads(call.function.arguments)
text = get_weather(args["city"])
```

## only-first-tool

**breaks** · Only one of the tool calls in a reply gets an answer.

Models often ask for two or three tools in one reply, because that's faster. Each request needs its own answer before the conversation can go on.

Before:

```python
block = next(b for b in reply.content if b.type == "tool_use")
messages.append({"role": "user", "content": [run_tool(block)]})
```

After:

```python
results = [run_tool(b) for b in reply.content if b.type == "tool_use"]
messages.append({"role": "user", "content": results})
```

## reply-not-saved

**breaks** · Tool results are sent without the model's request before them.

The model has no memory. It only knows what is in the list you send. A tool result without the request it answers makes no sense there, so the API refuses it.

Before:

```python
for step in range(20):
    reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
    if reply.stop_reason != "tool_use":
        break
    results = []
    for block in reply.content:
        if block.type == "tool_use":
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": use(block)})
    messages.append({"role": "user", "content": results})
```

After:

```python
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
```

## reply-saved-twice

**breaks** · The model's message is saved again for every tool call in it.

One message can hold several tool calls. The API wants that message once, with all the answers right after it.

Before:

```python
for call in message.tool_calls or []:
    messages.append(message)
    messages.append({"role": "tool", "tool_call_id": call.id, "content": use(call)})
```

After:

```python
messages.append(message)
for call in message.tool_calls or []:
    messages.append({"role": "tool", "tool_call_id": call.id, "content": use(call)})
```

## rebuilt-call

**breaks** · Gemini's tool request is written out again, without its signature.

Gemini 3 and 4 sign their tool requests, and check the signature when you send the conversation back. A copy made from the name and the arguments has no signature.

Before:

```python
for call in reply.function_calls or []:
    part = types.Part.from_function_call(name=call.name, args=call.args)
    contents.append(types.Content(role="model", parts=[part]))
```

After:

```python
contents.append(reply.candidates[0].content)
```

## missing-tool-id

**breaks** · A tool result doesn't say which call it answers.

Every tool request has an id. The answer must carry the same one, so the API knows which request it belongs to.

Before:

```python
messages.append({"role": "tool", "content": text})
```

After:

```python
messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
```

## result-not-text

**breaks** · A tool result is the wrong kind of value, such as a dict where only text will do.

The API takes text as the result of a tool. json.dumps turns a dict, a list or a number into text that the model reads well.

Before:

```python
def get_order(number):
    return {"number": number, "status": "sent"}

messages.append({"role": "tool", "tool_call_id": call.id, "content": get_order(7)})
```

After:

```python
def get_order(number):
    return {"number": number, "status": "sent"}

messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(get_order(7))})
```

## lost-answer

**breaks** · A tool's answer never reaches the model.

The model only gets what a tool returns. What it prints is on your screen and nowhere else. The Claude Agent SDK is stricter still: there, the answer is a dict with a list called `content`.

Before:

```python
@function_tool
def get_weather(city: str) -> str:
    """Get the weather in a city right now, such as "Sunny, 21 degrees"."""
    print(f"Sunny in {city}, 21 degrees")
```

After:

```python
@function_tool
def get_weather(city: str) -> str:
    """Get the weather in a city right now, such as "Sunny, 21 degrees"."""
    return f"Sunny in {city}, 21 degrees"
```

## refused-tool

**breaks** · A tool is made or called in a way that its framework refuses.

Every framework has its own way to turn a function into a tool. The OpenAI Agents SDK, CrewAI and smolagents want a line above it. LangChain wants a description in the function. Pydantic AI has one kind of tool that gets the context, and one that doesn't.

Before:

```python
def get_weather(city: str) -> str:
    """Get the weather in a city right now, such as "Sunny, 21 degrees"."""
    return f"Sunny in {city}, 21 degrees"

agent = Agent(name="Helper", instructions="Help people plan their day.", tools=[get_weather])
```

After:

```python
@function_tool
def get_weather(city: str) -> str:
    """Get the weather in a city right now, such as "Sunny, 21 degrees"."""
    return f"Sunny in {city}, 21 degrees"

agent = Agent(name="Helper", instructions="Help people plan their day.", tools=[get_weather])
```

## wrong-message

**breaks** · A message is written in a way that this AI service refuses.

Every message says whose it is, with a fixed word. OpenAI, Claude and Ollama call the model `assistant`, and Gemini calls it `model`. The conversation is always a list, also when there's one message in it.

Before:

```python
history = []
for question in ["Hi, I'm Sam.", "What's my name?"]:
    history.append({"role": "human", "content": question})
    reply = client.chat.completions.create(model="gpt-6-luna", messages=history)
    history.append({"role": "bot", "content": reply.choices[0].message.content})
```

After:

```python
history = []
for question in ["Hi, I'm Sam.", "What's my name?"]:
    history.append({"role": "user", "content": question})
    reply = client.chat.completions.create(model="gpt-6-luna", messages=history)
    history.append({"role": "assistant", "content": reply.choices[0].message.content})
```

## tool-crash

**breaks** · One failing tool call ends the whole run.

Tools fail in normal use: a file is missing, a site is down. Send the error back as the result, and the model can say what went wrong or try something else.

Before:

```python
text = HANDLERS[block.name](**block.input)
```

After:

```python
try:
    text = HANDLERS[block.name](**block.input)
except Exception as error:
    text = f"Error: {error}"
```

## memory-wiped

**breaks** · The conversation is reset while it's still going on, or it can't be read back.

The list of messages is the model's whole memory. When the loop makes a new list each time, the model starts from zero and asks for the same tool again.

Before:

```python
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
```

After:

```python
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
```

## no-memory

**tip** · A chat forgets every question as soon as it's answered.

The model has no memory of its own. A chat only works when you send everything that was said, every time.

Before:

```python
while True:
    messages = [{"role": "user", "content": input("You: ")}]
    reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)
    print(reply.choices[0].message.content)
```

After:

```python
messages = []
while True:
    messages.append({"role": "user", "content": input("You: ")})
    reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)
    messages.append(reply.choices[0].message)
    print(reply.choices[0].message.content)
```

## first-block-text

**breaks** · The code assumes the first part of a reply is text.

A Claude reply is a list of parts. The first can be its thinking or a tool request, and those have no text.

Before:

```python
print(reply.content[0].text)
```

After:

```python
print("".join(part.text for part in reply.content if part.type == "text"))
```

## empty-text

**breaks** · The code takes for granted that there's text, and sometimes there's nothing.

A reply isn't always text. The last piece of a stream only says that the reply is complete, and a model that asks for a tool often says nothing next to it. The text is `None` then.

Before:

```python
stream = client.chat.completions.create(model="gpt-6-luna", messages=messages, stream=True)
answer = ""
for chunk in stream:
    answer += chunk.choices[0].delta.content
print(answer)
```

After:

```python
stream = client.chat.completions.create(model="gpt-6-luna", messages=messages, stream=True)
answer = ""
for chunk in stream:
    answer += chunk.choices[0].delta.content or ""
print(answer)
```

## broken-prompt

**breaks** · A prompt isn't filled in the way you meant.

Braces do nothing by themselves. With an `f` in front of the text, Python fills in the names between them. Without it, the model gets the word `{text}`, and often makes something up. With `.format`, all the other braces in the prompt have to be written twice, such as the ones in a JSON example.

Before:

```python
def summarise(text):
    return client.responses.create(
        model="gpt-6-luna", input="Summarise this in one sentence: {text}"
    ).output_text
```

After:

```python
def summarise(text):
    return client.responses.create(
        model="gpt-6-luna", input=f"Summarise this in one sentence: {text}"
    ).output_text
```

## wrong-search

**breaks** · A search in your own texts stops, finds the wrong ones, or is never used.

To let a model answer from your own texts, you turn them into numbers, and look for the ones that are most like the question. A high score means a good fit, but Python sorts from low to high. So turn it around, use the same embedding model for the texts and the question, and put what you find in the prompt.

Before:

```python
question = "When do you open on Sunday?"
scores = [np.dot(embed(question), numbers) for numbers in saved]
best = [TEXTS[i] for i in np.argsort(scores)[:3]]
reply = client.responses.create(model="gpt-6-luna", input=f"Use only this: {best}\n\n{question}")
```

After:

```python
question = "When do you open on Sunday?"
scores = [np.dot(embed(question), numbers) for numbers in saved]
best = [TEXTS[i] for i in np.argsort(scores)[::-1][:3]]
reply = client.responses.create(model="gpt-6-luna", input=f"Use only this: {best}\n\n{question}")
```

## same-name

**breaks** · A file has the same name as a package, so Python takes the wrong one.

Python looks for a package next to your own files first. When your first try with the `openai` package is saved as `openai.py`, that file gets itself instead of the package, and stops with an ImportError. It's the same with a folder called `agents` and the OpenAI Agents SDK, and with names that Python itself uses, such as `calendar.py`, `random.py` or `email.py`.

Before:

```python
# the file is called openai.py
from openai import OpenAI
client = OpenAI()
```

After:

```python
# the file is called my_agent.py
from openai import OpenAI
client = OpenAI()
```

## wrong-package-list

**breaks** · Your `requirements.txt` lacks a package, or asks for one that isn't it.

`requirements.txt` tells pip what to install on another computer, such as the one of a friend or a server. The name of a package isn't always the word after `import`: `dotenv` is in `python-dotenv`, and `telegram` in `python-telegram-bot`. What comes with Python, such as `json`, doesn't belong in there.

Before:

```text
# requirements.txt
openai
json
telegram
```

After:

```text
# requirements.txt
openai
python-dotenv
python-telegram-bot
```

## stops-too-soon

**breaks** · The agent stops at the first text, while the model still wants to use a tool.

A reply of Claude has several parts, and a sentence can come before a tool call: "Let me look that up", and then the request for the tool. Code that returns the first text it finds stops right there. You get only that sentence, and the tool never runs. `stop_reason` tells you whether Claude is done or waits for a tool.

Before:

```python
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
```

After:

```python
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
```

## used-up-stream

**breaks** · A stream is read a second time, when nothing is left in it.

With `stream=True` you get the answer bit by bit, and every piece only once. When the first loop is done, the stream is empty. A second loop over it does nothing, and Python doesn't complain, so you end up with an empty text or an empty file. Keep the pieces while they come in.

Before:

```python
stream = client.chat.completions.create(model="gpt-6-luna", messages=messages, stream=True)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
answer = "".join(chunk.choices[0].delta.content or "" for chunk in stream)
```

After:

```python
stream = client.chat.completions.create(model="gpt-6-luna", messages=messages, stream=True)
pieces = []
for chunk in stream:
    text = chunk.choices[0].delta.content or ""
    print(text, end="")
    pieces.append(text)
answer = "".join(pieces)
```

## long-answer

**breaks** · The code asks for a longer answer than it can get.

`max_tokens` is the most the model may write in one answer, thinking included. Each model has a highest number, and asking for more is an error. Claude's package has a lower one, 21,333, when you wait for the whole answer at once, because a longer one can take more than 10 minutes and the connection may break off. With `stream`, the answer comes in pieces, and `get_final_message()` puts them together for you.

Before:

```python
reply = client.messages.create(
    model="claude-opus-5-6",
    max_tokens=64000,
    messages=messages,
)
```

After:

```python
with client.messages.stream(
    model="claude-opus-5-6",
    max_tokens=64000,
    messages=messages,
) as stream:
    reply = stream.get_final_message()
```

## broken-import

**breaks** · A file imports something of your own that isn't there, or not yet.

A name that you import has to be in the other file, letter by letter. It also has to be there in time. When `agent.py` starts with `from tools import run`, and `tools.py` with `from agent import ask`, each one waits for the other, and Python stops with an ImportError. Then move one of these lines into the function that needs it.

Before:

```python
# helpers.py has: def ask_model(prompt)
from helpers import ask_ai

print(ask_ai("Write a poem about the sea"))
```

After:

```python
# helpers.py has: def ask_model(prompt)
from helpers import ask_model

print(ask_model("Write a poem about the sea"))
```

## keys-in-git

**risky** · Your keys are about to end up on GitHub, or they are there already.

A `.env` file is a good place for your keys, as long as it stays on your computer. Git takes every file along, until you name it in a file called `.gitignore`. Bots look for keys on GitHub all day, and use them within minutes. A key that was online once is no longer yours: make a new one.

Before:

```text
# .gitignore
__pycache__/
```

After:

```text
# .gitignore
__pycache__/
.env
```

## no-return

**breaks** · A function asks the model, and doesn't hand back the answer.

A function without `return` gives back `None`. The answer was made and paid for, and then it's gone. The next agent gets the word "None", or the program stops with an error somewhere else. `print` only shows the answer, it doesn't hand it over.

Before:

```python
def write(topic):
    ask("You write short stories.", topic)

story = write("a lost dog")
print(ask("You are a strict critic.", story))
```

After:

```python
def write(topic):
    return ask("You write short stories.", topic)

story = write("a lost dog")
print(ask("You are a strict critic.", story))
```

## too-early

**breaks** · Something runs too early, or is used before it's there.

`ask` is a function, and `ask("bees")` is what comes out of it. Threads, buttons and timers want the function, so they can start it when it's time. With the brackets it runs at once, one after the other, and the button does nothing.

Before:

```python
from threading import Thread

for topic in ["bees", "ants"]:
    Thread(target=tell("You are a teacher.", topic)).start()
```

After:

```python
from threading import Thread

for topic in ["bees", "ants"]:
    Thread(target=tell, args=("You are a teacher.", topic)).start()
```

## python-slip

**breaks** · A function that asks the model trips over a rule of Python itself.

Two rules of Python that show up as soon as an agent grows. A function that sets a name from above needs `global`, or else Python looks for a new one with that name and stops. And a method in a class needs `self` as its first value.

Before:

```python
count = 0

def answer(text):
    count += 1
    return ask(f"This is question {count}.", text)

print(answer("How do bees fly?"))
```

After:

```python
count = 0

def answer(text):
    global count
    count += 1
    return ask(f"This is question {count}.", text)

print(answer("How do bees fly?"))
```

## text-as-number

**breaks** · An answer is used as a number, and it's text.

Ask for a number, and you get the text `8`, or `8/10`, or `I'd say 8`. Take the number out before you count with it.

Before:

```python
grade = ask("Rate this story from 1 to 10. Only the number.", "Once upon a time...")
if grade > 7:
    print("Good enough!")
```

After:

```python
grade = ask("Rate this story from 1 to 10. Only the number.", "Once upon a time...")
number = re.search("[0-9]+", grade)
if number and int(number[0]) > 7:
    print("Good enough!")
```

## wrong-thread

**breaks** · A tool uses a database that was opened in another thread.

Some frameworks run a tool in another thread, so beside the rest of your program. That's also how Flask, FastAPI, Gradio and Streamlit handle a visitor. SQLite only listens to the thread that opened the database. When the tool opens it by itself, they are always the same, and `with` saves the change too.

Before:

```python
db = sqlite3.connect("notes.db")

@tool
def add_note(text: str) -> str:
    """Save a short note, such as "Buy milk", for later."""
    db.execute("INSERT INTO notes VALUES (?)", (text,))
    db.commit()
    return "Saved."
```

After:

```python
@tool
def add_note(text: str) -> str:
    """Save a short note, such as "Buy milk", for later."""
    with sqlite3.connect("notes.db") as db:
        db.execute("INSERT INTO notes VALUES (?)", (text,))
    return "Saved."
```

## not-saved

**breaks** · A change to a database is never saved.

A database keeps every change on hold until you say `commit()`. Without it, the change disappears and you get no error. The tool still answers "Saved", so the model tells you that all is well.

Before:

```python
def add_note(text):
    db = sqlite3.connect("notes.db")
    db.execute("INSERT INTO notes VALUES (?)", (text,))
    db.close()
    return "Saved."
```

After:

```python
def add_note(text):
    db = sqlite3.connect("notes.db")
    db.execute("INSERT INTO notes VALUES (?)", (text,))
    db.commit()
    db.close()
    return "Saved."
```

## always-true

**breaks** · A question in the code always gets the same answer.

To Python, `or "quit"` is a question by itself, and a text that isn't empty counts as yes. So this chat stops at the first question, whatever you type.

Before:

```python
question = input("> ")
if question == "exit" or "quit":
    sys.exit()
```

After:

```python
question = input("> ")
if question in ("exit", "quit"):
    sys.exit()
```

## letter-by-letter

**breaks** · A text is used as a list, so the code goes through its letters.

A model answers with one text, also when you ask for a list. A loop through a text gives you its letters, one by one. `splitlines()` makes a list of its lines.

Before:

```python
reply = client.responses.create(model="gpt-6-luna", input="Give me five names for a cat, one per line")
names = reply.output_text
for name in names:
    print("Maybe", name)
```

After:

```python
reply = client.responses.create(model="gpt-6-luna", input="Give me five names for a cat, one per line")
names = reply.output_text.splitlines()
for name in names:
    print("Maybe", name)
```

## unread-file

**breaks** · The model gets a file's name, raw bytes or half a table, and not what's in the file.

A model can't open a web page or a file on your computer. From the address alone it makes up a summary that sounds right. The same goes for a PDF, Word or Excel file that is opened as if it were text: take the text out first.

Before:

```python
url = input("Address of the article: ")
reply = client.responses.create(model="gpt-6-luna", input=f"Summarise this article: {url}")
print(reply.output_text)
```

After:

```python
import requests
from bs4 import BeautifulSoup

url = input("Address of the article: ")
page = requests.get(url, timeout=20).text
text = BeautifulSoup(page, "html.parser").get_text()
reply = client.responses.create(model="gpt-6-luna", input=f"Summarise this article: {text}")
print(reply.output_text)
```

## exact-answer

**risky** · The code counts on the exact words of a reply.

You ask for yes or no, and most of the time that's what you get. But a model can also write "Yes.", or "Yes, this is spam", and then the two aren't equal. Ask for only the word, and look whether it's in there.

Before:

```python
question = f"Is this mail spam? Answer yes or no.\n\n{mail}"
reply = client.responses.create(model="gpt-6-luna", input=question)
if reply.output_text == "yes":
    print("This is spam.")
```

After:

```python
question = f"Is this mail spam? Answer with only the word yes or no.\n\n{mail}"
reply = client.responses.create(model="gpt-6-luna", input=question)
if "yes" in reply.output_text.lower():
    print("This is spam.")
```

## no-date

**risky** · The model has to guess today's date.

A model learned from texts that are months or years old, and it has no clock. When you say "tomorrow at nine", it has to guess what day that is. One line in the instructions is enough.

Before:

```python
instructions = "You keep the calendar of the user."
reply = client.responses.create(model="gpt-6-luna", instructions=instructions, tools=TOOLS, input=question)
```

After:

```python
instructions = f"You keep the calendar of the user. Today is {date.today():%A, %d %B %Y}."
reply = client.responses.create(model="gpt-6-luna", instructions=instructions, tools=TOOLS, input=question)
```

## everyone-waits

**risky** · One slow answer makes everyone else wait.

An async program does many things in turn, but only at the places where it says `await`. An ordinary call to an AI service has none, so nobody else gets an answer until it's done. With the async client, others go on in the meantime.

Before:

```python
client = OpenAI()

@app.get("/ask")
async def ask(question: str):
    reply = client.responses.create(model="gpt-6-luna", input=question)
    return {"answer": reply.output_text}
```

After:

```python
client = AsyncOpenAI()

@app.get("/ask")
async def ask(question: str):
    reply = await client.responses.create(model="gpt-6-luna", input=question)
    return {"answer": reply.output_text}
```

## hidden-error

**tip** · When an AI call fails, nothing says why.

An AI call fails for all kinds of reasons: a wrong key, no money left, a model that's gone. The error says which one it is. When you throw it away, your agent just does nothing, and you have to guess.

Before:

```python
def summarise(text):
    try:
        return client.responses.create(model="gpt-6-luna", input=f"Summarise this: {text}").output_text
    except Exception:
        pass
```

After:

```python
def summarise(text):
    try:
        return client.responses.create(model="gpt-6-luna", input=f"Summarise this: {text}").output_text
    except Exception as error:
        print(f"The AI call failed: {error}")
```

## other-model

**breaks** · The code asks an AI service for a model of another one.

Each AI company has its own package, its own address and its own models. A Claude model can only be asked from Anthropic, and a GPT model only from OpenAI. The key has to come from the same company too.

Before:

```python
client = OpenAI()
reply = client.chat.completions.create(model="claude-sonnet-5-6", messages=messages)
print(reply.choices[0].message.content or "")
```

After:

```python
client = anthropic.Anthropic()
reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, messages=messages)
print("".join(part.text for part in reply.content if part.type == "text"))
```

## long-text

**breaks** · A long text doesn't fit in what Ollama reads at once.

A model on your own computer has to keep everything it reads in memory, so Ollama starts small: 4,096 tokens on most computers, or about 3,000 words. That includes the question, the earlier messages and the answer. With `num_ctx` you give it more room.

Before:

```python
text = open("book.txt").read()
messages = [{"role": "user", "content": f"Summarise this:\n\n{text}"}]
reply = ollama.chat(model="qwen3.5:4b", messages=messages)
```

After:

```python
text = open("book.txt").read()
messages = [{"role": "user", "content": f"Summarise this:\n\n{text}"}]
reply = ollama.chat(model="qwen3.5:4b", messages=messages, options={"num_ctx": 32768})
```

## lost-work

**costs** · Answers you paid for get lost.

In a long list, some call fails sooner or later. If you save the answers after the loop, that one error throws all of them away, and you pay again. Save each one at once. Then you can also go on where it stopped.

Before:

```python
summaries = []
for text in texts:
    reply = client.responses.create(model="gpt-6-luna", input=f"Summarise this: {text}")
    summaries.append(reply.output_text)
with open("summaries.txt", "w", encoding="utf-8") as file:
    file.write("\n".join(summaries))
```

After:

```python
for text in texts:
    reply = client.responses.create(model="gpt-6-luna", input=f"Summarise this: {text}")
    with open("summaries.txt", "a", encoding="utf-8") as file:
        file.write(reply.output_text + "\n")
```

## asks-again

**costs** · The model is asked the same thing more than once.

Streamlit runs your whole file again when somebody opens the page, types something or moves a slider. Everything that isn't behind an `if` happens each time, and an AI call costs money each time.

Before:

```python
question = st.text_input("Your question")
reply = client.responses.create(model="gpt-6-luna", input=question)
st.write(reply.output_text)
```

After:

```python
question = st.text_input("Your question")
if st.button("Ask") and question:
    reply = client.responses.create(model="gpt-6-luna", input=question)
    st.write(reply.output_text)
```

## chat-app-limit

**breaks** · A chat app refuses an answer that's too long or late, or hides the question.

Chat apps have their own rules. Discord takes at most 2,000 characters in a message, and Telegram 4,096. After a slash command, Discord and Slack wait 3 seconds for a first sign of life. An answer from a model is often longer than that, and slower.

Before:

```python
client = AsyncOpenAI()

@tree.command(name="ask", description="Ask the AI something")
async def ask(interaction: discord.Interaction, question: str):
    reply = await client.responses.create(model="gpt-6-luna", input=question)
    await interaction.response.send_message(reply.output_text)
```

After:

```python
client = AsyncOpenAI()

@tree.command(name="ask", description="Ask the AI something")
async def ask(interaction: discord.Interaction, question: str):
    await interaction.response.defer()  # this shows that the bot is thinking
    reply = await client.responses.create(model="gpt-6-luna", input=question)
    text = reply.output_text
    for i in range(0, len(text), 2000):
        await interaction.followup.send(text[i:i + 2000])
```

## unused-prompt

**breaks** · The instructions for the model are written down, but never sent.

The model only sees what you send. A text in your code does nothing by itself, however well it's written. Claude takes it as `system`, the Responses API as `instructions`, and Chat Completions as a first message with the role `system`.

Before:

```python
SYSTEM = "You help people cook. Answer in two sentences."

reply = client.messages.create(
    model="claude-sonnet-5-6", max_tokens=4000, messages=messages
)
```

After:

```python
SYSTEM = "You help people cook. Answer in two sentences."

reply = client.messages.create(
    model="claude-sonnet-5-6", max_tokens=4000, system=SYSTEM, messages=messages
)
```

## bare-request

**breaks** · A web request to an AI service lacks something the service needs.

The package of OpenAI or Anthropic adds a few things to every request: your key, in the way the service wants it, and the version of the API. When you send the request yourself, you have to add them. The package is easier, and it tries again when the service is busy.

Before:

```python
reply = requests.post(
    "https://api.openai.com/v1/responses",
    headers={"Authorization": os.environ["OPENAI_API_KEY"]},
    json={"model": "gpt-6-luna", "input": question},
)
reply.raise_for_status()
```

After:

```python
key = os.environ["OPENAI_API_KEY"]
reply = requests.post(
    "https://api.openai.com/v1/responses",
    headers={"Authorization": f"Bearer {key}"},
    json={"model": "gpt-6-luna", "input": question},
)
reply.raise_for_status()
```

## no-tool-calls

**breaks** · The code takes for granted that the model asks for a tool.

The model decides whether it needs a tool. When it can answer by itself, `tool_calls` is `None`, and Python can't loop over that. It works in your first tries, and stops the first time someone says hello.

Before:

```python
message = client.chat.completions.create(
    model="gpt-6-luna", reasoning_effort="none", messages=messages, tools=TOOLS
).choices[0].message
for call in message.tool_calls:
    print("The model wants", call.function.name)
```

After:

```python
message = client.chat.completions.create(
    model="gpt-6-luna", reasoning_effort="none", messages=messages, tools=TOOLS
).choices[0].message
for call in message.tool_calls or []:
    print("The model wants", call.function.name)
```

## late-key

**breaks** · The key is loaded after the code that needs it, or it has another name.

`OpenAI()` looks for your key as soon as it's made. If `load_dotenv()` comes later, the key from your `.env` file isn't there yet, and the program stops before it asks anything. The same goes for a file that you import: it runs first.

Before:

```python
from dotenv import load_dotenv
from openai import OpenAI

client = OpenAI()
load_dotenv()
```

After:

```python
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
```

## loose-json

**risky** · The code takes for granted that a reply is clean JSON.

Ask for JSON in words, and the model often sends it with ```json around it, or with a friendly sentence first. Every AI service has a setting that gives you JSON and nothing else. With OpenAI, keep the word JSON in your question too.

Before:

```python
question = "Make up a person. Answer in JSON, with name and age."
reply = client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": question}])
person = json.loads(reply.choices[0].message.content)
```

After:

```python
question = "Make up a person. Answer in JSON, with name and age."
reply = client.chat.completions.create(
    model="gpt-6-luna", messages=[{"role": "user", "content": question}], response_format={"type": "json_object"}
)
person = json.loads(reply.choices[0].message.content)
```

## old-reply

**breaks** · A loop keeps looking at the first reply.

A `while` loop ends when what it looks at changes. Here it looks at `reply`, but the new answer is kept in `answer`. So the loop answers the same tool request over and over.

Before:

```python
reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
steps = 0
while reply.stop_reason == "tool_use" and steps < 20:
    steps += 1
    messages.append({"role": "assistant", "content": reply.content})
    results = [run_tool(part) for part in reply.content if part.type == "tool_use"]
    messages.append({"role": "user", "content": results})
    answer = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
```

After:

```python
reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
steps = 0
while reply.stop_reason == "tool_use" and steps < 20:
    steps += 1
    messages.append({"role": "assistant", "content": reply.content})
    results = [run_tool(part) for part in reply.content if part.type == "tool_use"]
    messages.append({"role": "user", "content": results})
    reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
```

## shared-memory

**risky** · Different people end up in the same conversation.

Python makes the list in `history=[]` once, when it reads the function. Every chat that brings no list of its own adds to that same one. So the second person's chat starts with everything the first one said.

Before:

```python
def ask(question, history=[]):
    history.append({"role": "user", "content": question})
    reply = client.chat.completions.create(model="gpt-6-luna", messages=history)
    text = reply.choices[0].message.content
    history.append({"role": "assistant", "content": text})
    return text
```

After:

```python
def ask(question, history=None):
    if history is None:
        history = []
    history.append({"role": "user", "content": question})
    reply = client.chat.completions.create(model="gpt-6-luna", messages=history)
    text = reply.choices[0].message.content
    history.append({"role": "assistant", "content": text})
    return text
```

## missing-await

**breaks** · Something async is never awaited, so it never runs.

An async client gives you a promise, not a reply. `await` waits for the reply.

Before:

```python
client = AsyncOpenAI()

async def ask(question):
    reply = client.chat.completions.create(model="gpt-6-luna", messages=question)
    return reply.choices[0].message.content
```

After:

```python
client = AsyncOpenAI()

async def ask(question):
    reply = await client.chat.completions.create(model="gpt-6-luna", messages=question)
    return reply.choices[0].message.content
```

## second-run

**breaks** · Something works the first time, and stops the next time.

What a program puts on your disk is still there the next time: a folder, a table, a collection of texts. Making it again is an error. So the first run goes well, and every run after it stops.

Before:

```python
db = sqlite3.connect("answers.db")
db.execute("CREATE TABLE answers (question TEXT, answer TEXT)")

def ask(question):
    reply = client.responses.create(model="gpt-6-luna", input=question)
    db.execute("INSERT INTO answers VALUES (?, ?)", (question, reply.output_text))
    db.commit()
    return reply.output_text
```

After:

```python
db = sqlite3.connect("answers.db")
db.execute("CREATE TABLE IF NOT EXISTS answers (question TEXT, answer TEXT)")

def ask(question):
    reply = client.responses.create(model="gpt-6-luna", input=question)
    db.execute("INSERT INTO answers VALUES (?, ?)", (question, reply.output_text))
    db.commit()
    return reply.output_text
```

## run-inside-async

**breaks** · Something that starts its own event loop is used where one is running already.

Async code runs in an event loop, and there can only be one at a time. An async function is already in one, and so is every notebook.

Before:

```python
agent = Agent(name="Helper", instructions="Answer in one sentence.")

async def answer(question):
    result = Runner.run_sync(agent, question)
    return result.final_output
```

After:

```python
agent = Agent(name="Helper", instructions="Answer in one sentence.")

async def answer(question):
    result = await Runner.run(agent, question)
    return result.final_output
```

## gone-model

**breaks** · The code asks for a model that no longer exists.

Companies switch old models off. Tutorials and AI assistants keep suggesting them, because they learned from older code.

Before:

```python
client = OpenAI()
reply = client.chat.completions.create(model="gpt-3.5-turbo", messages=messages)
```

After:

```python
client = OpenAI()
reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)
```

## leaving-model

**risky** · The code asks for a model that is about to be switched off.

The maker has set a day on which this model is switched off, and it's less than 90 days away. Change it now, while you can still compare the old one and the new one.

Before:

```python
client = OpenAI()
reply = client.chat.completions.create(model="gpt-4o", messages=messages)
```

After:

```python
client = OpenAI()
reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)
```

## old-setting

**breaks** · The model refuses a setting, or a setting it needs is missing.

Newer models decide more by themselves, and refuse settings that older ones took. Current Claude models don't take `temperature`. OpenAI's newest ones think before they answer, and in Chat Completions they only take tools when you turn that off. The Responses API, `client.responses.create`, can do both at once.

Before:

```python
reply = client.chat.completions.create(
    model="gpt-6-luna",
    messages=messages,
    tools=TOOLS,
)
```

After:

```python
reply = client.chat.completions.create(
    model="gpt-6-luna",
    messages=messages,
    tools=TOOLS,
    reasoning_effort="none",
)
```

## typo

**breaks** · A command, a setting, a class or a model is misspelled.

One letter too few, or one in the wrong place, and Python doesn't know what you mean. The error it gives, such as "'Chat' object has no attribute 'completion'", doesn't say how to write it. The names here come from the packages of OpenAI, Anthropic, Google and Groq themselves.

Before:

```python
from openai import OpenAI

client = OpenAI()
reply = client.chat.completion.create(model="gpt-6-luna", message=messages)
print(reply.choice[0].message.content)
```

After:

```python
from openai import OpenAI

client = OpenAI()
reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)
print(reply.choices[0].message.content)
```

## old-code

**breaks** · The code uses a command that doesn't exist, or no longer does.

The OpenAI and Anthropic packages were redone, and the first way to call them is gone. OpenAI switched off its Assistants API too, LangChain, LlamaIndex and Mistral moved their parts to other places, and Gradio and Streamlit dropped some commands. Older tutorials still show all of these.

Before:

```python
import openai

reply = openai.ChatCompletion.create(model="gpt-6-luna", messages=messages)
print(reply["choices"][0]["message"]["content"])
```

After:

```python
import openai

client = openai.OpenAI()
reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)
print(reply.choices[0].message.content)
```

## endless-loop

**costs** · The agent's loop has no limit on steps.

An agent works in steps, and each step costs money. A model that gets confused can keep asking for the same tool. A limit turns a big bill into a clear message.

Before:

```python
while True:
    reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
    messages.append({"role": "assistant", "content": reply.content})
    if reply.stop_reason != "tool_use":
        break
    messages.append({"role": "user", "content": [run_tool(b) for b in reply.content if b.type == "tool_use"]})
```

After:

```python
for step in range(20):
    reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=4000, tools=TOOLS, messages=messages)
    messages.append({"role": "assistant", "content": reply.content})
    if reply.stop_reason != "tool_use":
        break
    messages.append({"role": "user", "content": [run_tool(b) for b in reply.content if b.type == "tool_use"]})
else:
    print("Stopped after 20 steps without finishing.")
```

## old-package

**tip** · The code uses a package that its maker no longer supports.

Google made one new package for Gemini and stopped supporting the first one. The commands differ, so follow Google's guide: https://ai.google.dev/gemini-api/docs/migrate

Before:

```python
import google.generativeai as genai

genai.configure(api_key=os.environ["GEMINI_API_KEY"])
model = genai.GenerativeModel("gemini-3.6-flash")
print(model.generate_content("Hello").text)
```

After:

```python
from google import genai

client = genai.Client()  # reads GEMINI_API_KEY by itself
reply = client.models.generate_content(model="gemini-3.6-flash", contents="Hello")
print(reply.text)
```

## key-in-code

**risky** · A secret key is written in the code.

Whoever has your key can use it, and you pay. A key in the code goes wherever the code goes: GitHub, a friend, a chat.

Before:

```python
client = anthropic.Anthropic(api_key="sk-ant-not-a-real-key-0000")
```

After:

```python
client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from your environment
```

## runs-anything

**risky** · A tool lets the model run or delete anything.

The model picks the command, and a web page or file it reads can talk it into a bad one. The same goes for a file it may delete, or a command for your database. Let a person say yes each time, or allow only what does no harm.

Before:

```python
@tool
def run(command: str) -> str:
    """Run a shell command and return what it prints."""
    done = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
    return done.stdout + done.stderr
```

After:

```python
@tool
def run(command: str) -> str:
    """Run a shell command and return what it prints. The user is asked first and may say no."""
    if input(f"Run `{command}`? [y/N] ").lower() != "y":
        return "The user said no."
    done = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
    return done.stdout + done.stderr
```

## emoji-crash

**risky** · An answer goes into a file in a way that stops at the first emoji on Windows.

Before Python 3.15, Windows writes a file in an old alphabet without emojis, and without signs such as ≥ or ✓. On a Mac or Linux it goes well, so you only hear of it from somebody else.

Before:

```python
with open("answer.txt", "w") as file:
    file.write(reply.choices[0].message.content)
```

After:

```python
with open("answer.txt", "w", encoding="utf-8") as file:
    file.write(reply.choices[0].message.content)
```

## tool-can-hang

**risky** · A tool can wait forever.

A site that never answers, or a command that waits for a key press, stops your agent for good. With a time limit you get an error, and the model can go on.

Before:

```python
@tool
def get_weather(city: str) -> str:
    """Tell what the weather is like in a city right now, such as Oslo."""
    return requests.get(f"https://wttr.in/{city}?format=3").text
```

After:

```python
@tool
def get_weather(city: str) -> str:
    """Tell what the weather is like in a city right now, such as Oslo."""
    return requests.get(f"https://wttr.in/{city}?format=3", timeout=20).text
```

## whole-page

**costs** · A tool sends a whole web page to the model.

The code behind a web page can be as long as a book, and it's mostly menus and scripts. Everything a tool returns is sent again with each next step, so you pay for it many times. The text on the page, cut to a size you choose, is nearly always enough.

Before:

```python
@tool
def read_page(url: str) -> str:
    """Download a web page and return its text."""
    return requests.get(url, timeout=20).text
```

After:

```python
@tool
def read_page(url: str) -> str:
    """Download a web page and return its text."""
    page = requests.get(url, timeout=20)
    return BeautifulSoup(page.text, "html.parser").get_text(" ", strip=True)[:20_000]
```

## vague-tool

**tip** · A tool's description is missing or too short to help the model.

The model never sees your code. It chooses a tool by its description alone, so write it for someone who can't look inside.

Before:

```python
@tool
def search(text: str) -> str:
    """Search."""
    return find(text)
```

After:

```python
@tool
def search(text: str) -> str:
    """Search the user's saved notes and return the five that fit best, newest first.

    Use it before you say that something isn't in the notes. It doesn't search the web.
    """
    return find(text)
```

## cut-off-reply

**tip** · The code never checks whether a reply was cut off.

A reply has a maximum length. When it hits that, it stops in the middle, and nothing else tells you.

Before:

```python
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
```

After:

```python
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
```
