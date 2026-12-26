"""Slips of the keyboard and other small mistakes, each before and after the fix, with what Python or the package says.

test_typos.py looks whether botcheckup finds the one before and leaves the one after alone. test_lessons_run.py runs
both with the real packages, and also what `botcheckup --fix` makes of the one before.
"""

SAY_HI = 'messages=[{"role": "user", "content": "Hi"}]'
OPENAI = "from openai import OpenAI\nclient = OpenAI()\n"
CLAUDE = "import anthropic\nclient = anthropic.Anthropic()\n"
GEMINI = "from google import genai\nclient = genai.Client()\n"
CHAT = f'reply = client.chat.completions.create(model="gpt-6-luna", {SAY_HI})\n'
PRINT = "print(reply.choices[0].message.content)\n"
ASK = f"{OPENAI}{CHAT}{PRINT}"
MESSAGE = f'reply = client.messages.create(model="claude-sonnet-5-6", max_tokens=500, {SAY_HI})\n'
ASK_CLAUDE = f"{CLAUDE}{MESSAGE}print(reply.content)\n"
ASK_GEMINI = f'{GEMINI}reply = client.models.generate_content(model="gemini-3.6-flash", contents="Hi")\n'
RESPONSE = 'reply = client.responses.create(model="gpt-6-luna", input="Hi")\n'
ANSWER = f"{OPENAI}{RESPONSE}print(reply.output_text)\n"


def slip(right: str, now: str, wrong: str) -> tuple[str, str]:
    """The code with the mistake in it, and the code that works."""
    assert now in right, now
    return right.replace(now, wrong, 1), right


TELL = CHAT.replace('"Hi"', "prompt")
FUNCTION = f'{OPENAI}def ask(prompt):\n    {TELL}    return {PRINT[6:-2]} or ""\n'
CASES = [  # the check, the code before, the code after, and the error before
    # commands
    ("typo", *slip(ASK, ".completions.", ".completion."), "no attribute 'completion'"),
    ("typo", *slip(ASK, ".create(", ".creat("), "no attribute 'creat'"),
    ("typo", *slip(ASK, ".chat.completions.", ".chat."), "no attribute 'create'"),
    ("typo", *slip(ASK, ".chat.completions.", ".messages."), "no attribute 'messages'"),
    ("typo", *slip(ASK, ".chat.completions.", ".ChatCompletion."), "no attribute 'ChatCompletion'"),
    ("typo", *slip(ANSWER, ".responses.", ".response."), "no attribute 'response'"),
    ("typo", *slip(ASK_CLAUDE, ".messages.", ".message."), "no attribute 'message'"),
    ("typo", *slip(ASK_CLAUDE, ".messages.", ".chat.completions."), "no attribute 'chat'"),
    ("typo", *slip(ASK_GEMINI, ".models.", ".model."), "no attribute 'model'"),
    ("typo", *slip(ASK_GEMINI, ".models.generate_content", ".generate_content"), "no attribute 'generate_content'"),
    # settings
    ("typo", *slip(ASK, "messages=", "message="), "Missing required arguments"),
    ("typo", *slip(ASK, "model=", "seed=1, temprature=1, model="), "unexpected keyword argument 'temprature'")[:2]
    + (ASK.replace("model=", "seed=1, temperature=1, model=", 1), "unexpected keyword argument 'temprature'"),
    ("typo", *slip(ASK_CLAUDE, "max_tokens=", "max_token="), "Missing required arguments"),
    ("typo", *slip(ASK_GEMINI, "contents=", "content="), "unexpected keyword argument 'content'"),
    ("typo", OPENAI.replace("()", '(apikey="x")') + CHAT, OPENAI.replace("()", '(api_key="x")') + CHAT,
     "unexpected keyword argument 'apikey'"),
    ("typo", OPENAI.replace("()", '(key="x")') + CHAT, OPENAI.replace("()", '(api_key="x")') + CHAT,
     "unexpected keyword argument 'key'"),
    ("typo", OPENAI.replace("()", '("x")') + CHAT, OPENAI.replace("()", '(api_key="x")') + CHAT,
     "takes 1 positional argument"),
    ("typo", CLAUDE.replace("()", '("x")') + MESSAGE, CLAUDE.replace("()", '(api_key="x")') + MESSAGE,
     "takes 1 positional argument"),
    ("typo", OPENAI.replace("()", '(model="gpt-6-luna")') + CHAT, OPENAI + CHAT, "unexpected keyword argument 'model'"),
    # parts of a reply
    ("typo", *slip(ASK, "reply.choices", "reply.choice"), "no attribute 'choice'"),
    ("typo", *slip(ASK, "].message.", "].messages."), "no attribute 'messages'"),
    ("typo", *slip(ASK, "message.content", "message.contents"), "no attribute 'contents'"),
    ("typo", *slip(ANSWER, "output_text", "outputtext"), "no attribute 'outputtext'"),
    ("typo", *slip(ASK_CLAUDE, "reply.content", "reply.contents"), "no attribute 'contents'"),
    # capitals and brackets
    ("typo", *slip(ASK, "from openai", "from OpenAI"), "No module named 'OpenAI'"),
    ("typo", "import OpenAI\nclient = OpenAI()\n" + CHAT, ASK, "No module named 'OpenAI'"),
    ("typo", *slip(ASK_CLAUDE, "import anthropic", "import Anthropic"), "No module named 'Anthropic'"),
    ("typo", ASK.replace("OpenAI", "OpenAi"), ASK, "cannot import name 'OpenAi'"),
    ("typo", "from openai import openai\nclient = openai.OpenAI()\n" + CHAT,
     "import openai\nclient = openai.OpenAI()\n" + CHAT, "cannot import name 'openai'"),
    ("typo", CLAUDE.replace(".Anthropic", ".anthropic") + MESSAGE, CLAUDE + MESSAGE, "no attribute 'anthropic'"),
    ("typo", "import openai\nclient = openai()\n" + CHAT, "import openai\nclient = openai.OpenAI()\n" + CHAT,
     "not callable"),
    ("typo", *slip(ASK, "OpenAI()", "OpenAI"), "no attribute 'completions'"),
    ("typo", *slip(CLAUDE + MESSAGE, ".Anthropic()", ".Anthropic"), "no attribute 'create'"),
    # the key
    ("wrong-argument", 'import pathlib\npathlib.Path("key.txt").write_text("sk-1\\n")\n'
     + OPENAI.replace("()", '(api_key=open("key.txt").read(), max_retries=0)') + CHAT,
     'import pathlib\npathlib.Path("key.txt").write_text("sk-1\\n")\n'
     + OPENAI.replace("()", '(api_key=open("key.txt").read().strip(), max_retries=0)') + CHAT, "Connection error"),
    ("hidden-error", 'import os\nos.environ.pop("SOME_KEY", None)\nos.environ["SOME_KEY"] = os.getenv("SOME_KEY")\n'
     + ASK, "import os\n" + ASK, "str expected, not NoneType"),
    # prompts
    ("broken-prompt", OPENAI + 'word = "Hi"\nreply = client.responses.create(model="gpt-6-luna", '
     """input=f'Answer like {"name": "Ann"}: {word}')\n""",
     OPENAI + 'word = "Hi"\nreply = client.responses.create(model="gpt-6-luna", '
     """input=f'Answer like {{"name": "Ann"}}: {word}')\n""", "Invalid format specifier"),
    # what comes back
    ("no-return", f'{OPENAI}def ask():\n    {CHAT}    return {PRINT[6:-2]} or ""\nanswer = print(ask())\n'
     "print(answer.upper())\n",
     f'{OPENAI}def ask():\n    {CHAT}    return {PRINT[6:-2]} or ""\nanswer = ask()\nprint(answer.upper())\n',
     "'NoneType' object has no attribute 'upper'"),
    ("no-return", f'{OPENAI}def ask():\n    {CHAT}    return print({PRINT[6:-2]} or "")\nprint(ask().upper())\n',
     f'{OPENAI}def ask():\n    {CHAT}    return {PRINT[6:-2]} or ""\nprint(ask().upper())\n',
     "'NoneType' object has no attribute 'upper'"),
    # Python itself
    ("python-slip", *slip(f'{FUNCTION}for turn in range(2):\n    question = input("You: ")\n    print(ask(question))\n',
                          "question = input(\"You: \")\n    print(ask(question))",
                          "input = input(\"You: \")\n    print(ask(input))"), "'str' object is not callable"),
    ("python-slip", *slip(f'{FUNCTION}def main():\n    question = input("You: ")\n    print(ask(question))\nmain()\n',
                          "question = input(\"You: \")\n    print(ask(question))",
                          "input = input(\"You: \")\n    print(ask(input))"), "cannot access local variable|referenced before"),
    ("wrong-argument", *slip(FUNCTION + 'print(ask(prompt="Hi"))\n' + RESPONSE, 'input="Hi"', "input=input"),
     "not JSON serializable"),
    ("wrong-argument", *slip(FUNCTION + 'questions = ["Why?"]\nfor i in range(len(questions)):\n    '
                             'print(ask(questions[i]))\n', "questions[i]", "i"), "expected text"),
    ("typo", *slip(f'import os\n{OPENAI.replace("()", """(api_key=os.environ["OPENAI_API_KEY"])""")}{CHAT}',
                   'os.environ["OPENAI_API_KEY"]', 'os.environ("OPENAI_API_KEY")'), "not callable"),
    ("typo", *slip(f'import os\n{OPENAI.replace("()", """(api_key=os.environ.get("OPENAI_API_KEY"))""")}{CHAT}',
                   'os.environ.get("OPENAI_API_KEY")', 'os.environ.get["OPENAI_API_KEY"]'), "not subscriptable"),
    ("typo", *slip(f'import os\n{OPENAI.replace("()", """(api_key=os.getenv("OPENAI_API_KEY"))""")}{CHAT}',
                   'os.getenv("OPENAI_API_KEY")', "os.getenv(OPENAI_API_KEY)"), "'OPENAI_API_KEY' is not defined"),
    ("broken-prompt", *slip(f'{FUNCTION}age = 5\nprint(ask("I am " + str(age)))\n', "str(age)", "age"),
     "can only concatenate str"),
    # what the service refuses
    ("wrong-message", *slip(ASK, '"content": "Hi"', '"content": ["Look:", "Hi"]'), "expected an object"),
    ("wrong-message", f"import base64\n{OPENAI}picture = base64.b64encode(b'x').decode()\n" + CHAT.replace(
        '"Hi"', '[{"type": "image_url", "image_url": {"url": picture}}]'),
     f"import base64\n{OPENAI}picture = base64.b64encode(b'x').decode()\n" + CHAT.replace(
        '"Hi"', '[{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{picture}"}}]'),
     "expected a valid URL"),
    ("wrong-message", OPENAI + "messages = []\nfor turn in range(2):\n    reply = client.chat.completions.create("
     'model="gpt-6-luna", messages=messages)\n    messages.append({"role": "user", "content": input()})\n',
     OPENAI + 'messages = []\nfor turn in range(2):\n    messages.append({"role": "user", "content": input()})\n'
     '    reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)\n', "empty list"),
    ("wrong-message", OPENAI + 'messages = []\nmessages.extend({"role": "user", "content": "Hi"})\n'
     'reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)\n',
     OPENAI + 'messages = []\nmessages.append({"role": "user", "content": "Hi"})\n'
     'reply = client.chat.completions.create(model="gpt-6-luna", messages=messages)\n', "expected an object"),
    ("old-setting", *slip(OPENAI + CHAT.replace("gpt-6-luna", "gpt-4.1").replace("model=", "temperature=1, model="),
                          "temperature=1", "temperature=5"), "Expected a value <= 2"),
]
