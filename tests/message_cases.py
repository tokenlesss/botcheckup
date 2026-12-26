"""Messages that an AI service refuses, each before and after the fix.

test_messages.py looks whether botcheckup finds the one before and leaves the one after alone. test_lessons_run.py runs
both with the real packages.
"""

START = {
    "openai": "from openai import OpenAI\nclient = OpenAI()\nquestion = 'Hi'\n"
              "def ask(messages):\n    return client.chat.completions.create(model='gpt-6-luna', messages=messages)\n",
    "anthropic": "import anthropic\nclient = anthropic.Anthropic()\nquestion = 'Hi'\n",
    "gemini": "from google import genai\nfrom google.genai import types\nclient = genai.Client()\nquestion = 'Hi'\n",
}
OPENAI = "client.chat.completions.create(model='gpt-6-luna', messages=MESSAGES)"
CLAUDE = "client.messages.create(model='claude-sonnet-5-6', max_tokens=4000, messages=MESSAGES)"
GEMINI = "client.models.generate_content(model='gemini-3.6-flash', contents=MESSAGES)"
USER = "{'role': 'user', 'content': question}"
PARTS = "{'role': 'user', 'parts': [{'text': question}]}"


def talk(call: str, *before: str) -> str:
    return "\n".join(before) + "\n" + call.replace("MESSAGES", "messages")


CASES = [  # the service, before, after, and what the code before stops with
    ("openai", OPENAI.replace("MESSAGES", "question"), OPENAI.replace("MESSAGES", f"[{USER}]"), "expected a list"),
    ("openai", OPENAI.replace("MESSAGES", USER), OPENAI.replace("MESSAGES", f"[{USER}]"), "expected a list"),
    ("openai", OPENAI.replace("MESSAGES", "[question]"), OPENAI.replace("MESSAGES", f"[{USER}]"), "expected an object"),
    ("openai", talk(OPENAI, f"message = {USER}", "messages = message"), talk(OPENAI, f"messages = [{USER}]"), "expected a list"),
    ("openai", talk(OPENAI, "messages = []", "messages.append({'role': 'human', 'content': question})"),
     talk(OPENAI, "messages = []", f"messages.append({USER})"), "expected one of"),
    ("openai", talk(OPENAI, f"messages = [{USER}]", "messages += [{'role': 'bot', 'content': 'Hello'}, " + USER + "]"),
     talk(OPENAI, f"messages = [{USER}]", "messages += [{'role': 'assistant', 'content': 'Hello'}, " + USER + "]"), "expected one of"),
    ("openai", OPENAI.replace("MESSAGES", "[{'role': 'User', 'content': question}]"), OPENAI.replace("MESSAGES", f"[{USER}]"),
     "expected one of"),
    ("openai", OPENAI.replace("MESSAGES", "[{'role': 'user', 'text': question}]"), OPENAI.replace("MESSAGES", f"[{USER}]"),
     "Field required"),
    ("anthropic", CLAUDE.replace("MESSAGES", "'What is ' + question"), CLAUDE.replace("MESSAGES", f"[{USER}]"), "expected a list"),
    ("anthropic", CLAUDE.replace("MESSAGES", "[{'role': 'system', 'content': 'Be kind.'}, " + USER + "]"),
     CLAUDE.replace("MESSAGES", f"[{USER}], system='Be kind.'"), "can't come first"),
    ("anthropic", talk(CLAUDE, f"messages = [{USER}]", "messages.insert(0, {'role': 'system', 'content': 'Be kind.'})"),
     CLAUDE.replace("MESSAGES", f"[{USER}], system='Be kind.'"), "can't come first"),
    ("anthropic", CLAUDE.replace("MESSAGES", "[{'role': 'developer', 'content': 'Be kind.'}, " + USER + "]"),
     CLAUDE.replace("MESSAGES", f"[{USER}], system='Be kind.'"), "expected one of"),
    ("gemini", GEMINI.replace("MESSAGES", f"[{USER}]"), GEMINI.replace("MESSAGES", f"[{PARTS}]"), "Extra inputs are not permitted"),
    ("gemini", GEMINI.replace("MESSAGES", "[{'role': 'user', 'parts': [question]}]"), GEMINI.replace("MESSAGES", f"[{PARTS}]"),
     "Input should be a valid dictionary"),
    ("gemini", GEMINI.replace("MESSAGES", "[{'role': 'user', 'parts': question}]"), GEMINI.replace("MESSAGES", f"[{PARTS}]"),
     "Input should be a valid list"),
    ("gemini", GEMINI.replace("MESSAGES", f"[{PARTS}, " + "{'role': 'assistant', 'parts': [{'text': 'Hello'}]}, " + PARTS + "]"),
     GEMINI.replace("MESSAGES", f"[{PARTS}, " + "{'role': 'model', 'parts': [{'text': 'Hello'}]}, " + PARTS + "]"), "valid role"),
]
