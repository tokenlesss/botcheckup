"""Mistakes of beginners, each before and after the fix.

test_more_cases.py looks whether botcheckup finds the one before and leaves the one after alone. test_lessons_run.py runs
both with the real packages and a pretend AI service.
"""

OPENAI = "from openai import OpenAI\nclient = OpenAI()\nHI = [{'role': 'user', 'content': 'Hi'}]\n"
CLAUDE = "import anthropic\nclient = anthropic.Anthropic()\nHI = [{'role': 'user', 'content': 'Hi'}]\n"
GEMINI = "from google import genai\nfrom google.genai import types\nclient = genai.Client()\n"
CHAT = "reply = client.chat.completions.create(model='gpt-6-luna', messages=HI)\n"
RESPONSE = "reply = client.responses.create(model='gpt-6-luna', input='Hi')\n"
MESSAGE = "reply = client.messages.create(model='claude-sonnet-5-6', max_tokens=4000, messages=HI)\n"
CONTENT = "reply = client.models.generate_content(model='gemini-3.6-flash', contents='Hi')\n"
CHAT_TOOL = (
    "import json\nfrom openai import OpenAI\nclient = OpenAI()\nHI = [{'role': 'user', 'content': 'Hi'}]\n"
    "def get_weather(city):\n    return 'Sunny in ' + city\n"
    "TOOLS = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Tells the weather of a city, now.',"
    " 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]\n"
)
WITH_TOOL = "client.chat.completions.create(model='gpt-6-luna', reasoning_effort='none', messages=HI, tools=TOOLS, {})"
CLAUDE_TOOL = (
    "TOOLS = [{'name': 'get_weather', 'description': 'Tells the weather of a city, now.', 'input_schema': "
    "{'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}]\n"
)
STREAM = "client.messages.create(model='claude-sonnet-5-6', max_tokens=4000, messages=HI, stream=True)"
WITH_STREAM = "with client.messages.stream(model='claude-sonnet-5-6', max_tokens=4000, messages=HI) as stream:\n"
PERSON = "from pydantic import BaseModel\nclass Person(BaseModel):\n    name: str\n"
ASKING = (  # a small function that asks the model
    "import os, tempfile\nfrom openai import OpenAI\nclient = OpenAI()\nNAME = os.path.join(tempfile.mkdtemp(), 'a.txt')\n"
    "def ask(text, model='gpt-6-luna'):\n    messages = [{'role': 'user', 'content': text}]\n"
    "    return client.chat.completions.create(model=model, messages=messages).choices[0].message.content or ''\n"
)
ASKING_LATER = (
    "import asyncio\nfrom openai import AsyncOpenAI\nclient = AsyncOpenAI()\nasync def ask(text):\n"
    "    messages = [{'role': 'user', 'content': text}]\n"
    "    reply = await client.chat.completions.create(model='gpt-6-luna', messages=messages)\n"
    "    return reply.choices[0].message.content or ''\n"
)
PICTURE = "import base64\ndata = base64.b64encode(b'a picture')"
SEE = "client.chat.completions.create(model='gpt-6-luna', messages=[{'role': 'user', 'content': [PART]}])"
SEE_NEW = "client.responses.create(model='gpt-6-luna', input=[{'role': 'user', 'content': [PART]}])"
SEE_CLAUDE = "client.messages.create(model='claude-sonnet-5-6', max_tokens=4000, messages=[{'role': 'user', 'content': [PART]}])"
URL = "'https://example.com/cat.png'"
CLAUDE_PART = "{'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': data}}"
ASK_CLAUDE = "client.messages.create(model='%s', max_tokens=4000, messages=HI)"
SOUND = (
    "import os, tempfile\nfrom openai import OpenAI\nclient = OpenAI()\nNAME = os.path.join(tempfile.mkdtemp(), 'a.mp3')\n"
    "with open(NAME, 'wb') as file:\n    file.write(b'sound')\n"
)
HEAR = "assert client.audio.transcriptions.create(model='gpt-transcribe', file=%s).text"
DRAW = "picture = client.images.generate(model='gpt-image-2.6-flare', prompt='A red fox')\n"
SAY = "speech = client.audio.speech.create(model='gpt-4o-mini-tts', voice='alloy', input='Hi')\n"

CASES = [  # the rule, before, after, and what the code before stops with
    # a token count of another service
    ("wrong-reply", OPENAI + CHAT + "reply.usage.input_tokens", OPENAI + CHAT + "reply.usage.prompt_tokens", "input_tokens"),
    ("wrong-reply", OPENAI + CHAT + "reply.usage['total_tokens']", OPENAI + CHAT + "reply.usage.total_tokens",
     "not subscriptable"),
    ("wrong-reply", OPENAI + RESPONSE + "reply.usage.prompt_tokens", OPENAI + RESPONSE + "reply.usage.input_tokens",
     "prompt_tokens"),
    ("wrong-reply", CLAUDE + MESSAGE + "reply.usage.total_tokens",
     CLAUDE + MESSAGE + "reply.usage.input_tokens + reply.usage.output_tokens", "total_tokens"),
    ("wrong-reply", GEMINI + CONTENT + "reply.usage", GEMINI + CONTENT + "reply.usage_metadata", "usage"),
    # brackets after text
    ("wrong-reply", GEMINI + CONTENT + "reply.text()", GEMINI + CONTENT + "reply.text", "not callable"),
    ("wrong-reply", OPENAI + RESPONSE + "reply.output_text()", OPENAI + RESPONSE + "reply.output_text", "not callable"),
    ("wrong-reply", OPENAI + CHAT + "reply.choices[0].message.content.text", OPENAI + CHAT + "reply.choices[0].message.content",
     "no attribute 'text'"),
    # pieces of a stream
    ("wrong-reply", CLAUDE + "answer = ''\n" + WITH_STREAM + "    for text in stream:\n        answer += text",
     CLAUDE + "answer = ''\n" + WITH_STREAM + "    for text in stream.text_stream:\n        answer += text", "str"),
    ("first-block-text",
     CLAUDE + f"for event in {STREAM}:\n    if event.type == 'content_block_delta':\n        print(event.delta.text)",
     CLAUDE + f"for event in {STREAM}:\n    if event.type == 'content_block_delta' and event.delta.type == 'text_delta':\n"
     "        print(event.delta.text)", "no attribute 'text'"),
    ("text-arguments",
     CHAT_TOOL + f"for chunk in {WITH_TOOL.format('stream=True')}:\n    delta = chunk.choices[0].delta\n"
     "    if delta.tool_calls:\n        print(get_weather(**json.loads(delta.tool_calls[0].function.arguments)))",
     CHAT_TOOL + f"given = ''\nfor chunk in {WITH_TOOL.format('stream=True')}:\n    delta = chunk.choices[0].delta\n"
     "    if delta.tool_calls:\n        given += delta.tool_calls[0].function.arguments\nprint(get_weather(**json.loads(given)))",
     "Unterminated string|Expecting"),
    ("text-arguments",
     "import json\n" + CLAUDE + CLAUDE_TOOL + f"for event in {STREAM.replace('stream=True', 'stream=True, tools=TOOLS')}:\n"
     "    if event.type == 'content_block_delta' and event.delta.type == 'input_json_delta':\n"
     "        print(json.loads(event.delta.partial_json))",
     CLAUDE + CLAUDE_TOOL + WITH_STREAM.replace("messages=HI", "messages=HI, tools=TOOLS")
     + "    reply = stream.get_final_message()\nprint([part.input for part in reply.content if part.type == 'tool_use'])",
     "Expecting"),
    # settings
    ("wrong-argument", GEMINI + "chat = client.chats.create(model='gemini-3.6-flash', system_instruction='Be kind.')",
     GEMINI + "chat = client.chats.create(model='gemini-3.6-flash', config=types.GenerateContentConfig("
     "system_instruction='Be kind.'))\nchat.send_message('Hi')", "unexpected keyword argument"),
    ("wrong-argument", CHAT_TOOL + WITH_TOOL.format("tool_choice='get_weather'"),
     CHAT_TOOL + WITH_TOOL.format("tool_choice={'type': 'function', 'function': {'name': 'get_weather'}}"), "tool_choice"),
    ("wrong-argument", CHAT_TOOL + WITH_TOOL.format("tool_choice='any'"),
     CHAT_TOOL + WITH_TOOL.format("tool_choice='required'"), "tool_choice"),
    ("wrong-argument", CLAUDE + CLAUDE_TOOL + MESSAGE.replace("messages=HI", "messages=HI, tools=TOOLS, tool_choice='auto'"),
     CLAUDE + CLAUDE_TOOL + MESSAGE.replace("messages=HI", "messages=HI, tools=TOOLS, tool_choice={'type': 'auto'}"),
     "tool_choice"),
    # pictures
    ("wrong-message", OPENAI + SEE.replace("PART", "{'type': 'image_url', 'image_url': " + URL + "}"),
     OPENAI + SEE.replace("PART", "{'type': 'image_url', 'image_url': {'url': " + URL + "}}"), "expected an object"),
    ("wrong-message", OPENAI + SEE.replace("PART", "{'type': 'input_text', 'text': 'Hi'}"),
     OPENAI + SEE.replace("PART", "{'type': 'text', 'text': 'Hi'}"), "input_text"),
    ("wrong-message", OPENAI + SEE_NEW.replace("PART", "{'type': 'text', 'text': 'Hi'}"),
     OPENAI + SEE_NEW.replace("PART", "{'type': 'input_text', 'text': 'Hi'}"), "Invalid value: 'text'"),
    ("wrong-message", OPENAI + SEE_NEW.replace("PART", "{'type': 'input_image', 'image_url': {'url': " + URL + "}}"),
     OPENAI + SEE_NEW.replace("PART", "{'type': 'input_image', 'image_url': " + URL + "}"), "got an object"),
    ("wrong-message", CLAUDE + SEE_CLAUDE.replace("PART", "{'type': 'image_url', 'image_url': {'url': " + URL + "}}"),
     CLAUDE + SEE_CLAUDE.replace("PART", "{'type': 'image', 'source': {'type': 'url', 'url': " + URL + "}}"), "image_url"),
    ("wrong-message", OPENAI + PICTURE + "\n"
     + SEE.replace("PART", "{'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{data}'}}"),
     OPENAI + PICTURE + ".decode()\n"
     + SEE.replace("PART", "{'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{data}'}}"), "Invalid base64"),
    ("wrong-message", OPENAI + PICTURE + "\nurl = 'data:image/png;base64,' + data",
     OPENAI + PICTURE + ".decode()\nurl = 'data:image/png;base64,' + data\n" + CHAT, "concatenate"),
    ("wrong-message", CLAUDE + PICTURE + "\n" + SEE_CLAUDE.replace("PART", CLAUDE_PART),
     CLAUDE + PICTURE + ".decode()\n" + SEE_CLAUDE.replace("PART", CLAUDE_PART), "not JSON serializable"),
    # a model that doesn't ask for a tool
    ("no-tool-calls", CHAT_TOOL.replace("'Hi'", "'Hello'") + "message = " + WITH_TOOL.format("tool_choice='auto'")
     + ".choices[0].message\nfor call in message.tool_calls:\n    print(call.function.name)",
     CHAT_TOOL.replace("'Hi'", "'Hello'") + "message = " + WITH_TOOL.format("tool_choice='auto'")
     + ".choices[0].message\nfor call in message.tool_calls or []:\n    print(call.function.name)", "not iterable"),
    ("no-tool-calls", CHAT_TOOL.replace("'Hi'", "'Hello'") + "message = " + WITH_TOOL.format("tool_choice='auto'")
     + ".choices[0].message\nprint(message.tool_calls[0].function.name)",
     CHAT_TOOL.replace("'Hi'", "'Hello'") + "message = " + WITH_TOOL.format("tool_choice='auto'")
     + ".choices[0].message\nif message.tool_calls:\n    print(message.tool_calls[0].function.name)", "not subscriptable"),
    ("no-tool-calls", GEMINI + CONTENT + "print(reply.function_calls[0].name)",
     GEMINI + CONTENT + "if reply.function_calls:\n    print(reply.function_calls[0].name)", "not subscriptable"),
    # a whole reply in the place of a message
    ("wrong-message", CLAUDE + MESSAGE + "HI.append({'role': 'assistant', 'content': reply})\nHI.append(HI[0])\n" + MESSAGE,
     CLAUDE + MESSAGE + "HI.append({'role': 'assistant', 'content': reply.content})\nHI.append(HI[0])\n" + MESSAGE,
     "expected text or a list"),
    ("wrong-message", CLAUDE + MESSAGE + "HI.append(reply)\nHI.append(HI[0])\n" + MESSAGE,
     CLAUDE + MESSAGE + "HI.append({'role': 'assistant', 'content': reply.content})\nHI.append(HI[0])\n" + MESSAGE,
     "Extra inputs"),
    ("wrong-message", OPENAI + CHAT + "HI.append({'role': 'assistant', 'content': reply})\n" + CHAT,
     OPENAI + CHAT + "HI.append({'role': 'assistant', 'content': reply.choices[0].message.content})\n" + CHAT,
     "expected text or a list"),
    ("wrong-message", OPENAI + CHAT + "HI.append(reply)\n" + CHAT,
     OPENAI + CHAT + "HI.append(reply.choices[0].message)\n" + CHAT, "expected one of"),
    ("wrong-message", OPENAI + CHAT + "HI.append(reply.choices[0].message.content)\n" + CHAT,
     OPENAI + CHAT + "HI.append(reply.choices[0].message)\n" + CHAT, "expected an object"),
    # the schema of a tool
    ("wrong-tool-shape", CHAT_TOOL.replace("{'type': 'string'}", "{'type': 'str'}") + WITH_TOOL.format("n=1"),
     CHAT_TOOL + WITH_TOOL.format("n=1"), "'str' is not valid"),
    ("wrong-tool-shape", CHAT_TOOL.replace("{'type': 'string'}", "{'type': 'array'}") + WITH_TOOL.format("n=1"),
     CHAT_TOOL.replace("{'type': 'string'}", "{'type': 'array', 'items': {'type': 'string'}}") + WITH_TOOL.format("n=1"),
     "missing items"),
    ("wrong-tool-shape", CHAT_TOOL.replace("'type': 'object', ", "") + WITH_TOOL.format("n=1"),
     CHAT_TOOL + WITH_TOOL.format("n=1"), "must be a JSON Schema"),
    ("wrong-tool-shape", CHAT_TOOL.replace("'name': 'get_weather'", "'name': 'get_weather', 'strict': True")
     + WITH_TOOL.format("n=1"),
     CHAT_TOOL.replace("'name': 'get_weather'", "'name': 'get_weather', 'strict': True").replace(
         "'type': 'object', ", "'type': 'object', 'additionalProperties': False, ") + WITH_TOOL.format("n=1"),
     "additionalProperties"),
    ("wrong-tool-shape", CHAT_TOOL.replace("'name': 'get_weather'", "'name': 'get_weather', 'strict': True").replace(
        "'type': 'object', ", "'type': 'object', 'additionalProperties': False, ").replace("'required': ['city']", "'required': []")
     + WITH_TOOL.format("n=1"),
     CHAT_TOOL.replace("'name': 'get_weather'", "'name': 'get_weather', 'strict': True").replace(
         "'type': 'object', ", "'type': 'object', 'additionalProperties': False, ") + WITH_TOOL.format("n=1"),
     "has to include every key"),
    ("wrong-tool-shape", CLAUDE + CLAUDE_TOOL.replace("'type': 'object', ", "")
     + MESSAGE.replace("messages=HI", "messages=HI, tools=TOOLS"),
     CLAUDE + CLAUDE_TOOL + MESSAGE.replace("messages=HI", "messages=HI, tools=TOOLS"), "Field required"),
    # settings in another form
    ("wrong-argument", OPENAI + "client.chat.completions.create('gpt-6-luna', HI)",
     OPENAI + "client.chat.completions.create(model='gpt-6-luna', messages=HI)", "takes 1 argument"),
    ("wrong-argument", GEMINI + "client.models.generate_content('gemini-3.6-flash', 'Hi')",
     GEMINI + "client.models.generate_content(model='gemini-3.6-flash', contents='Hi')", "takes 1 positional argument"),
    ("wrong-argument", OPENAI + CHAT.replace("messages=HI", "messages=HI, response_format='json'"),
     OPENAI.replace("'Hi'", "'Answer in JSON'") + CHAT.replace("messages=HI", "messages=HI, response_format={'type': 'json_object'}"),
     "response_format"),
    ("wrong-argument", OPENAI + RESPONSE.replace("input='Hi'", "input='Hi', reasoning='low'"),
     OPENAI + RESPONSE.replace("input='Hi'", "input='Hi', reasoning={'effort': 'low'}"), "reasoning"),
    ("wrong-argument", CLAUDE + MESSAGE.replace("messages=HI", "messages=HI, effort='low'"),
     CLAUDE + MESSAGE.replace("messages=HI", "messages=HI, output_config={'effort': 'low'}"), "unexpected keyword argument"),
    ("wrong-argument", CLAUDE + MESSAGE.replace("messages=HI", "messages=HI, thinking=True"),
     CLAUDE + MESSAGE.replace("messages=HI", "messages=HI, thinking={'type': 'adaptive'}"), "thinking"),
    ("wrong-argument", PERSON + OPENAI + CHAT.replace("messages=HI", "messages=HI, response_format=Person"),
     PERSON + OPENAI + CHAT, "BaseModel"),
    ("wrong-argument", PERSON + OPENAI + RESPONSE.replace("input='Hi'", "input='Hi', text_format=Person"),
     PERSON + OPENAI + RESPONSE, "unexpected keyword argument"),
    # asyncio
    ("missing-await",
     "import asyncio, openai\nasync def main():\n    client = openai.AsyncOpenAI()\n    async def ask(q):\n"
     "        reply = await client.responses.create(model='gpt-6-luna', input=q)\n        return reply.output_text\n"
     "    for answer in asyncio.gather(ask('Hi'), ask('Bye')):\n        print(answer)\nasyncio.run(main())",
     "import asyncio, openai\nasync def main():\n    client = openai.AsyncOpenAI()\n    async def ask(q):\n"
     "        reply = await client.responses.create(model='gpt-6-luna', input=q)\n        return reply.output_text\n"
     "    for answer in await asyncio.gather(ask('Hi'), ask('Bye')):\n        print(answer)\nasyncio.run(main())",
     "await wasn't used with future"),
    # files, pictures and sound
    ("wrong-argument", SOUND + HEAR % "NAME", SOUND + HEAR % "open(NAME, 'rb')", "Expected entry at `file` to be bytes"),
    ("wrong-argument", SOUND + HEAR % "open(NAME)", SOUND + HEAR % "open(NAME, 'rb')", "must be opened in binary mode"),
    ("wrong-reply", OPENAI + DRAW + "print('See ' + picture.data[0].url)",
     OPENAI + DRAW + "import base64\nassert base64.b64decode(picture.data[0].b64_json) == b'a picture'", "can only concatenate"),
    ("wrong-reply", OPENAI + DRAW.replace("')", "', response_format='url')"), OPENAI + DRAW, "Unknown parameter"),
    ("gone-model", OPENAI + DRAW.replace("gpt-image-2.6-flare", "dall-e-3"), OPENAI + DRAW, "does not exist"),
    ("wrong-reply", SOUND + SAY + "open(NAME, 'wb').write(speech)", SOUND + SAY + "speech.write_to_file(NAME)", "bytes-like object"),
    # values of the wrong kind
    ("wrong-argument", OPENAI + CHAT.replace("HI)", "HI, max_completion_tokens='1000')"),
     OPENAI + CHAT.replace("HI)", "HI, max_completion_tokens=1000)"), "expected an integer"),
    ("wrong-argument", CLAUDE + "import os\nos.environ['LIMIT'] = '4000'\n" + MESSAGE.replace("4000", "os.environ['LIMIT']"),
     CLAUDE + "import os\nos.environ['LIMIT'] = '4000'\n" + MESSAGE.replace("4000", "int(os.environ['LIMIT'])"),
     "unsupported operand"),
    ("wrong-message", OPENAI + CHAT.replace("=HI", "=HI[-1]"), OPENAI + CHAT, "expected a list of messages"),
    ("result-not-text", OPENAI + CHAT + "import json\nfrom datetime import date\njson.dumps({'day': date.today()})",
     OPENAI + CHAT + "import json\nfrom datetime import date\njson.dumps({'day': date.today()}, default=str)",
     "not JSON serializable"),
    # functions around the AI call
    ("no-return", ASKING + "def write(topic):\n    print(ask(topic))\nstory = write('bees')\nprint('Story: ' + story)",
     ASKING + "def write(topic):\n    return ask(topic)\nstory = write('bees')\nprint('Story: ' + story)", "can only concatenate"),
    ("no-return", ASKING + "def write(topic):\n    ask(topic)\nwith open(NAME, 'w') as file:\n    file.write(write('bees'))",
     ASKING + "def write(topic):\n    return ask(topic)\nwith open(NAME, 'w') as file:\n    file.write(write('bees'))",
     "must be str, not None"),
    ("empty-text",
     ASKING + "def safe(text):\n    try:\n        return 'It says ' + ask(text, 'claude-sonnet-5-6')\n    except Exception as error:\n"
     "        print(error)\nanswer = safe('Hi')\nprint(answer.upper())",
     ASKING + "def safe(text):\n    try:\n        return 'It says ' + ask(text, 'claude-sonnet-5-6')\n    except Exception as error:\n"
     "        print(error)\nanswer = safe('Hi')\nif answer is not None:\n    print(answer.upper())\nask('Hi')", "no attribute 'upper'"),
    ("too-early", ASKING + "from threading import Timer\ndef news():\n    print(ask('news'))\nTimer(0, news()).run()",
     ASKING + "from threading import Timer\ndef news():\n    print(ask('news'))\nTimer(0, news).run()",
     "'NoneType' object is not callable"),
    ("wrong-argument", ASKING + "from threading import Thread\nThread(target=ask, args=('bees')).run()",
     ASKING + "from threading import Thread\nThread(target=ask, args=('bees',)).run()", "takes from 1 to 2 positional arguments but 4"),
    ("python-slip", ASKING + "count = 0\ndef answer(text):\n    count += 1\n    return ask(text)\nprint(answer('Hi'))",
     ASKING + "count = 0\ndef answer(text):\n    global count\n    count += 1\n    return ask(text)\nprint(answer('Hi'))",
     "local variable 'count'"),
    ("python-slip", ASKING + "class Bot:\n    def talk(text):\n        return ask(text)\nbob = Bot()\nprint(bob.talk('Hi'))",
     ASKING + "class Bot:\n    def talk(self, text):\n        return ask(text)\nbob = Bot()\nprint(bob.talk('Hi'))",
     "takes 1 positional argument but 2 were given"),
    ("text-as-number", ASKING + "if ask('Rate it') > 5:\n    print('Good')",
     ASKING + "import re\nif int(re.search('[0-9]+', ask('Rate it') + ' 8')[0]) > 5:\n    print('Good')", "'>' not supported"),
    ("text-as-number", ASKING + "scores = [ask(t) for t in 'ab']\nprint(sum(scores) / len(scores))",
     ASKING + "scores = [len(ask(t)) for t in 'ab']\nprint(sum(scores) / len(scores))", "unsupported operand"),
    ("missing-await", ASKING_LATER + "async def main():\n    jobs = [ask(t) for t in 'ab']\n"
     "    try:\n        print(await asyncio.gather(jobs))\n    finally:\n        [job.close() for job in jobs]\nasyncio.run(main())",
     ASKING_LATER + "async def main():\n    jobs = [ask(t) for t in 'ab']\n    print(await asyncio.gather(*jobs))\n"
     "asyncio.run(main())", "coroutine or an awaitable is required|unhashable type"),
    # a model of somebody else
    ("other-model", OPENAI + CHAT.replace("gpt-6-luna", "claude-sonnet-5-6"), OPENAI + CHAT, "does not exist"),
    ("other-model", CLAUDE + ASK_CLAUDE % "gpt-6-luna", CLAUDE + ASK_CLAUDE % "claude-sonnet-5-6", "does not exist"),
    ("wrong-reply",
     "import asyncio, openai\nclient = openai.OpenAI()\nasync def ask(q):\n"
     "    reply = await client.responses.create(model='gpt-6-luna', input=q)\n    return reply.output_text\n"
     "asyncio.run(ask('Hi'))",
     "import asyncio, openai\nclient = openai.AsyncOpenAI()\nasync def ask(q):\n"
     "    reply = await client.responses.create(model='gpt-6-luna', input=q)\n    return reply.output_text\n"
     "asyncio.run(ask('Hi'))", "can't be (used in 'await'|awaited)"),
    ("wrong-reply",
     "import anthropic, asyncio\nclient = anthropic.Anthropic()\nasync def ask():\n    return await client.messages.create("
     "model='claude-sonnet-5-6', max_tokens=4000, messages=[{'role': 'user', 'content': 'Hi'}])\nasyncio.run(ask())",
     "import anthropic, asyncio\nclient = anthropic.AsyncAnthropic()\nasync def ask():\n    return await client.messages.create("
     "model='claude-sonnet-5-6', max_tokens=4000, messages=[{'role': 'user', 'content': 'Hi'}])\nasyncio.run(ask())",
     "can't be (used in 'await'|awaited)"),
    ("wrong-reply",
     "import asyncio\nfrom google import genai\nclient = genai.Client()\nasync def ask():\n"
     "    return await client.models.generate_content(model='gemini-3.6-flash', contents='Hi')\nasyncio.run(ask())",
     "import asyncio\nfrom google import genai\nclient = genai.Client()\nasync def ask():\n"
     "    return await client.aio.models.generate_content(model='gemini-3.6-flash', contents='Hi')\nasyncio.run(ask())",
     "can't be (used in 'await'|awaited)"),
]
