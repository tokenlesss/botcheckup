"""Old ways to set up and call an AI package, each before and after the fix.

test_clients.py looks whether botcheckup finds the one before and leaves the one after alone. test_lessons_run.py runs
both with the real packages.
"""

OPENAI = "client.chat.completions.create(model='gpt-6-luna', messages=[{'role': 'user', 'content': 'Hi'}])"
CLAUDE = "client.messages.create(model='claude-sonnet-5-6', max_tokens=4000, messages=[{'role': 'user', 'content': 'Hi'}])"
HTTPX = "The `{}` package doesn't take `{}` any more"

CASES = [  # before, after, what the code before stops with, and the title of the finding
    ("import anthropic, httpx\nclient = anthropic.Anthropic(timeout=httpx.Timeout(60.0, connect=5.0))\n" + CLAUDE,
     "import anthropic\nclient = anthropic.Anthropic(timeout=60)\n" + CLAUDE,
     "uses `httpx2`", HTTPX.format("anthropic", "httpx.Timeout")),
    ("import anthropic, httpx\nclient = anthropic.Anthropic(http_client=httpx.Client())\n" + CLAUDE,
     "import anthropic, httpx2\nclient = anthropic.Anthropic(http_client=httpx2.Client())\n" + CLAUDE,
     "uses `httpx2`", HTTPX.format("anthropic", "httpx.Client")),
    ("import anthropic, httpx\nclient = anthropic.Anthropic()\n" + CLAUDE[:-1] + ", timeout=httpx.Timeout(60.0))",
     "import anthropic, httpx2\nclient = anthropic.Anthropic()\n" + CLAUDE[:-1] + ", timeout=httpx2.Timeout(60.0))",
     "uses `httpx2`", HTTPX.format("anthropic", "httpx.Timeout")),
    ("from httpx import Timeout\nfrom openai import OpenAI\nclient = OpenAI(timeout=Timeout(60.0, connect=5.0))\n" + OPENAI,
     "import httpx2\nfrom openai import OpenAI\nclient = OpenAI(timeout=httpx2.Timeout(60.0, connect=5.0))\n" + OPENAI,
     "Invalid timeout", HTTPX.format("openai", "httpx.Timeout")),
    ("from anthropic import AI_PROMPT, HUMAN_PROMPT, Anthropic\nclient = Anthropic()\n" + CLAUDE,
     "from anthropic import Anthropic\nclient = Anthropic()\n" + CLAUDE,
     "cannot import name", "`HUMAN_PROMPT` is no longer in the Anthropic package"),
    ("from openai import OpenAI\nclient = OpenAI()\nstore = client.beta.vector_stores.create(name='notes')",
     "from openai import OpenAI\nclient = OpenAI()\nstores = client.vector_stores\n" + OPENAI,
     "no attribute 'vector_stores'", "`vector_stores` is no longer in `beta`"),
]
