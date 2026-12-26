"""Mistakes in the app around an agent, each before and after the fix.

test_webapps.py looks whether botcheckup finds the one before and leaves the one after alone. test_lessons_run.py runs both
with the real packages and a pretend AI service.
"""

from more_cases import CHAT, CHAT_TOOL, CLAUDE, CLAUDE_TOOL, CONTENT, GEMINI, MESSAGE, OPENAI, RESPONSE, WITH_TOOL

SAVE = "HI.append(reply.choices[0].message)\n"
SAVE_DICT = "HI.append(reply.choices[0].message.to_dict())\n"
SAVE_CLAUDE = "HI.append({'role': 'assistant', 'content': reply.content})\n"
SAVE_CLAUDE_DICT = "HI.append({'role': 'assistant', 'content': [part.to_dict() for part in reply.content]})\n"
AGAIN = "HI.append({'role': 'user', 'content': 'And tomorrow?'})\n"
STARTED = "client.messages.create(model='%s', max_tokens=4000, messages=[*HI, {'role': 'assistant', 'content': '{'}])"
WITH_FUNCTION = "def get_weather(city):\n    'Tells the weather of a city, now.'\n    return 'Sunny in ' + city\n"
CLAUDE_CALL = "client.messages.create(model='claude-sonnet-5-6', max_tokens=4000, messages=HI, tools=%s)"

WEB = "import os\nimport requests\nkey = os.environ['OPENAI_API_KEY']\nHI = [{'role': 'user', 'content': 'Hi'}]\n"
ASK_OPENAI = (
    "requests.post('https://api.openai.com/v1/chat/completions', headers={'Authorization': f'Bearer {key}'}, "
    "json={'model': 'gpt-6-luna', 'messages': HI}).raise_for_status()"
)
ASK_CLAUDE = (
    "requests.post('https://api.anthropic.com/v1/messages', "
    "headers={'x-api-key': key, 'anthropic-version': '2026-10-21'}, "
    "json={'model': 'claude-sonnet-5-6', 'max_tokens': 4000, 'messages': HI}).raise_for_status()"
)

CASES = [  # the rule, before, after, and what the code before stops with
    # objects of the package among the messages
    ("wrong-reply", OPENAI + CHAT + SAVE + "for m in HI:\n    print(m['role'])",
     OPENAI + CHAT + SAVE_DICT + "for m in HI:\n    print(m['role'])\n" + AGAIN + CHAT, "not subscriptable"),
    ("wrong-reply", OPENAI + CHAT + SAVE + "print([m['content'] for m in HI])",
     OPENAI + CHAT + SAVE_DICT + "print([m['content'] for m in HI])", "not subscriptable"),
    ("wrong-reply", OPENAI + CHAT + SAVE + "print(HI[-1]['content'])", OPENAI + CHAT + SAVE + "print(HI[-1].content)",
     "not subscriptable"),
    ("wrong-reply", "import json\n" + OPENAI + CHAT + SAVE + "json.dumps(HI)",
     "import json\n" + OPENAI + CHAT + SAVE_DICT + "HI = json.loads(json.dumps(HI))\n" + AGAIN + CHAT,
     "ChatCompletionMessage is not JSON serializable"),
    ("wrong-reply", "import json\n" + CLAUDE + MESSAGE + SAVE_CLAUDE + "json.dumps(HI)",
     "import json\n" + CLAUDE + MESSAGE + SAVE_CLAUDE_DICT + "HI = json.loads(json.dumps(HI))\n" + AGAIN + MESSAGE,
     "Block is not JSON serializable"),
    # a whole reply in the place of its text
    ("wrong-reply", OPENAI + CHAT + "print('Answer: ' + reply)",
     OPENAI + CHAT + "print('Answer: ' + reply.choices[0].message.content)", "concatenate"),
    ("wrong-reply", OPENAI + CHAT + "print(f'{1}: ' + reply.choices[0].message)",
     OPENAI + CHAT + "print(f'{1}: ' + reply.choices[0].message.content)", "concatenate"),
    ("wrong-reply", OPENAI + RESPONSE + "print(reply.strip())", OPENAI + RESPONSE + "print(reply.output_text.strip())",
     "no attribute 'strip'"),
    ("wrong-reply", "import io\n" + CLAUDE + MESSAGE + "io.StringIO().write(reply)",
     "import io\n" + CLAUDE + MESSAGE + "io.StringIO().write(''.join(p.text for p in reply.content if p.type == 'text'))",
     "string argument expected"),
    ("wrong-reply", "import json\n" + GEMINI + CONTENT + "json.loads(reply)",
     "import json\n" + GEMINI + CONTENT + "json.dumps(reply.text)", "must be str"),
    # tools that aren't dicts
    ("wrong-tool-shape", CLAUDE + WITH_FUNCTION + CLAUDE_CALL % "[get_weather]",
     CLAUDE + WITH_FUNCTION + CLAUDE_TOOL + CLAUDE_CALL % "TOOLS", "function is not JSON serializable"),
    ("wrong-tool-shape", CHAT_TOOL + WITH_TOOL.format("n=1").replace("=TOOLS", "=[get_weather]"),
     CHAT_TOOL + WITH_TOOL.format("n=1"), "function is not JSON serializable"),
    ("wrong-tool-shape", CHAT_TOOL + WITH_TOOL.format("n=1").replace("=TOOLS", "=json.dumps(TOOLS)"),
     CHAT_TOOL + WITH_TOOL.format("n=1"), "expected a list of tools"),
    # braces in a prompt
    ("broken-prompt", OPENAI + "client.responses.create(model='gpt-6-luna', input='{\"a\": 1} {text}'.format(text='Hi'))",
     OPENAI + "client.responses.create(model='gpt-6-luna', input='{{\"a\": 1}} {text}'.format(text='Hi'))", '"a"'),
    ("broken-prompt", OPENAI + "PROMPT = '{a} {b}'\nclient.responses.create(model='gpt-6-luna', input=PROMPT.format(a=1))",
     OPENAI + "PROMPT = '{a} {b}'\nclient.responses.create(model='gpt-6-luna', input=PROMPT.format(a=1, b=2))", "b"),
    # a reply that is started for the model
    ("old-setting", CLAUDE + (STARTED % "claude-sonnet-5-6").replace("*HI", "HI[0]"),
     CLAUDE + (STARTED % "claude-haiku-4-5").replace("*HI", "HI[0]"), "must end with a user message"),
    ("old-setting", CLAUDE + "messages = [HI[0], {'role': 'assistant', 'content': 'The answer is'}]\n" + MESSAGE.replace("=HI", "=messages"),
     CLAUDE + "messages = [HI[0], {'role': 'assistant', 'content': 'Hello.'}, HI[0]]\n" + MESSAGE.replace("=HI", "=messages"), "must end with a user message"),
    # plain web requests
    ("bare-request", WEB + ASK_OPENAI.replace("Bearer {key}", "{key}").replace("f'{key}'", "key"), WEB + ASK_OPENAI, "401"),
    ("bare-request", WEB + ASK_OPENAI.replace("f'Bearer {key}'", "os.environ['OPENAI_API_KEY']"), WEB + ASK_OPENAI, "401"),
    ("bare-request", WEB + ASK_OPENAI.replace("headers={'Authorization': f'Bearer {key}'}, ", ""), WEB + ASK_OPENAI, "401"),
    ("bare-request", WEB + ASK_OPENAI.replace("json=", "data="), WEB + ASK_OPENAI, "400"),
    ("bare-request", WEB + ASK_CLAUDE.replace(", 'anthropic-version': '2026-10-21'", ""), WEB + ASK_CLAUDE, "400"),
    ("bare-request", WEB + ASK_CLAUDE.replace("'x-api-key': key, ", ""), WEB + ASK_CLAUDE, "401"),
    ("bare-request", WEB + ASK_CLAUDE.replace("'max_tokens': 4000, ", ""), WEB + ASK_CLAUDE, "400"),
]
