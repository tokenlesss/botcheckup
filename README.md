# botcheckup

A checkup for the AI agent you wrote. One command reads your code, finds the mistakes that break it or run up a bill, and explains each fix in plain words.

<video src="https://github.com/user-attachments/assets/34f1629b-7418-415f-bc59-4622c096e8e2" controls width="720">
  <a href="https://github.com/user-attachments/assets/34f1629b-7418-415f-bc59-4622c096e8e2"><img src="https://raw.githubusercontent.com/tokenlesss/botcheckup/main/docs/video.png" alt="Watch the video, 44 seconds: botcheckup checks an agent's code and explains what is wrong with it." width="720"></a>
</video>

```
uv tool install botcheckup
botcheckup
```

No `uv` yet? [Get it here](https://docs.astral.sh/uv/getting-started/installation/), it's one line. Or run `pip install botcheckup` inside your project's virtual environment. On many Macs, `pip install` outside of one ends in an error.

Run it in your project's folder. It never runs your code, sends it anywhere or calls an AI model, so it's free and needs no key. It only changes your code when you say `--fix`.

## What you see

```
botcheckup read 1 file and found 1 agent loop and 2 tools.

agent.py

  BREAKS  Tool `read_file` and its code disagree (tool-mismatch)
          line 11: "name": "read_file",
          The model is told to send `path`, but `read_file()` takes `filename` (agent.py,
          line 31). Python raises a TypeError when the model uses it.
          Fix: Use the same names in both places. For example, rename `path` in the tool
          to match the function.

  COSTS   This loop has no step limit (endless-loop)
          line 42: while True:
          It only ends when the model decides to stop. A confused model can go round all
          night, and you pay for every step.
          Fix: Replace it with `for step in range(20):` and add an `else:` after the
          loop that says the agent ran out of steps. Pick a number that suits the job.
```

That's part of the result for [`examples/sick_agent.py`](https://github.com/tokenlesss/botcheckup/blob/main/examples/sick_agent.py). The fixed version is [next to it](https://github.com/tokenlesss/botcheckup/blob/main/examples/healthy_agent.py).

## See how to fix it

```
botcheckup explain tool-mismatch
```

This shows the mistake with the code before and after the fix. [All of them are on one page](https://github.com/tokenlesss/botcheckup/blob/main/docs/mistakes.md) too. Most of the ones that break an agent are tested as whole agents, with the real packages and a pretend AI service: the code before fails, the code after gets to the end.

## Let botcheckup fix it

```
botcheckup --diff
botcheckup --fix
```

Some mistakes have one certain fix, such as a missing `await`, a missing `f` in front of a prompt, a setting that got another name, or a package that isn't in `requirements.txt`. `--diff` shows these changes, and `--fix` makes them. Before it keeps a change, it checks that the mistake is gone and that nothing new is wrong. What needs a decision of yours, it leaves alone.

## Let your coding agent fix it

```
botcheckup --for-agent
```

This prints the same findings as instructions for Claude Code, Codex, Cursor or any other coding agent. To have it check its own work, add this line to your `CLAUDE.md` or `AGENTS.md`:

```
After you change agent code, run `uvx botcheckup` and fix what it reports.
```

## What it checks

It knows 72 kinds of mistakes.

### These break your agent

| Rule | What it finds |
| --- | --- |
| `tool-mismatch` | A tool's definition and its Python function disagree on the arguments |
| `tool-without-code` | A tool is offered to the model, but nothing runs it |
| `refused-tool` | A tool is made or called in a way that its framework refuses |
| `wrong-tool-shape` | A tool or its result is written in a way that this AI service refuses |
| `wrong-message` | A message is written in a way that this AI service refuses, such as with the role `bot`, or a `.jpg` picture that's called `image/png` |
| `wrong-argument` | An AI call or a framework lacks something it needs, or gets something it doesn't take, such as a whole file where its id belongs, or a LangGraph memory without a `thread_id` |
| `wrong-reply` | A reply is read in a way that works elsewhere, but not here, or goes to a browser as it is |
| `wrong-word` | The reason a reply stopped is compared with a word of another AI service |
| `text-arguments` | The model's arguments are used as a dict while they're text, or the other way |
| `only-first-tool` | The model asks for several tools and only one gets an answer |
| `reply-not-saved` | Tool results are sent without the model's request before them |
| `reply-saved-twice` | The model's message is saved again for every tool call in it |
| `rebuilt-call` | Gemini's tool request is written out again, without its signature |
| `missing-tool-id` | A tool result doesn't say which call it answers |
| `result-not-text` | A tool result is the wrong kind of value, such as a dict where only text will do |
| `lost-answer` | A tool's answer never reaches the model, such as when it's printed and not returned, or only a part of a table does |
| `tool-crash` | One failing tool call ends the whole run |
| `memory-wiped` | The conversation is reset while it's still going on, such as in a Streamlit app, which runs again after every click. Or a message is never added to it |
| `broken-prompt` | A prompt isn't filled in the way you meant, such as `"Summarise {text}"` without the `f` in front, `"I am " + 5`, or `prompt.replace(...)` that nobody keeps |
| `unused-prompt` | The instructions for the model are written down, but never sent |
| `long-text` | A long text goes to Ollama, which reads about 3,000 words unless you set more |
| `wrong-search` | A search in your own texts takes the ones that fit worst, uses two embedding models, or never reaches the model |
| `same-name` | A file has the same name as a package, such as `openai.py`, so Python takes the wrong one |
| `stops-too-soon` | The agent stops at the first text, while the model still wants to use a tool |
| `used-up-stream` | A stream is read a second time, when nothing is left in it |
| `long-answer` | `max_tokens` is higher than the model can write, or so high that Claude's package only takes it with `stream` |
| `broken-import` | A file imports something of your own that isn't there, or two files need each other first |
| `wrong-package-list` | `requirements.txt` lacks a package that your code imports, or asks for the wrong one, such as `telegram`, or `openai==1.40.0`, which breaks with today's `httpx` |
| `no-return` | The answer never comes back, because a function forgets its `return`, or because of `answer = print(...)` |
| `too-early` | Something runs or is read at the wrong moment, such as `Thread(target=ask())`, a batch that isn't done yet, or a mail server that gets the password before `starttls()` |
| `python-slip` | A small rule of Python gets in the way, such as a missing `global` or `self`, `input = input()`, `history=None` and then `history.append(...)`, or a reply that's used after the error that skipped it |
| `text-as-number` | An answer is compared or added up as a number, and it's text |
| `wrong-thread` | A tool uses an SQLite database that was opened in another thread |
| `not-saved` | A change to a database is never saved |
| `chat-app-limit` | Discord, Telegram or Slack refuses the answer, because it's too long, too late or has an unpaired `*`, or a Discord bot never sees the question |
| `first-block-text` | The code assumes a reply starts with text |
| `empty-text` | The code takes for granted that there's text, such as in the last piece of a stream |
| `no-tool-calls` | The code takes for granted that the model asks for a tool |
| `always-true` | A question in the code always gets the same answer, such as `if answer == "exit" or "quit"`, or `if DEBUG` when it's the text `"False"` |
| `letter-by-letter` | A text is used as a list, such as `for name in answer:`, so the code goes through its letters |
| `unread-file` | The model gets only the address of a page or the name of a file, only the last page of a PDF, or nothing from a file that was read or closed before |
| `old-reply` | A loop keeps looking at the first reply |
| `missing-await` | Something async is never awaited, so it never runs |
| `second-run` | Something works the first time and stops the next time, such as `os.mkdir("answers")` or a table that's there already |
| `run-inside-async` | `asyncio.run`, `run_sync` or Telegram's `run_polling` is used in an async function or a notebook |
| `other-model` | The code asks an AI service for a model of another one, such as Claude from OpenAI, or leaves out whose model it is |
| `gone-model` | The code asks for a model that no longer exists, such as `dall-e-3` |
| `late-key` | `load_dotenv()` comes after the code that needs the key, or never runs, or the key has another name in `.env` |
| `bare-request` | A web request to OpenAI or Claude, sent without their package, lacks something they need |
| `old-setting` | The model refuses a setting, or needs one that is missing, such as `reasoning_effort="none"` for tools with GPT-6 Luna |
| `typo` | A command, a setting, a class or a model is misspelled, such as `client.chat.completion`, `message=[...]`, `from openai import OpenAi` or `claude-sonnet-5.6` |
| `old-code` | The command doesn't exist, or no longer does, such as `openai.ChatCompletion`, `from langchain.chat_models import ChatOpenAI`, `from llama_index import VectorStoreIndex`, `st.experimental_rerun()` or `gr.ChatInterface(chat, type="messages")` |

### These cost money

| Rule | What it finds |
| --- | --- |
| `endless-loop` | The loop has no limit on steps, Ctrl+C can't stop it, or a Discord bot answers itself |
| `lost-work` | Answers you paid for are overwritten, or gone after one error |
| `asks-again` | The model is asked the same thing again, such as after every click in a Streamlit app |
| `whole-page` | A tool sends the whole code of a web page to the model, on every step |

### These are risky

| Rule | What it finds |
| --- | --- |
| `keys-in-git` | A `.env` file with your keys is in Git, or about to be |
| `key-in-code` | A secret key is written in the code |
| `leaving-model` | A model will be switched off within 90 days |
| `shared-memory` | Different people end up in the same conversation |
| `loose-json` | A reply is read as JSON, though the model may put words or marks around it |
| `exact-answer` | The code counts on the exact words of a reply, such as `if answer == "yes"`, or `re.search(...).group(1)` without a look whether it's there |
| `no-date` | A tool wants a date, and nothing tells the model what day it is today |
| `everyone-waits` | In a bot or web app, one slow answer makes everyone else wait |
| `runs-anything` | The model can run any command, delete any file or empty your database |
| `emoji-crash` | An answer goes into a file without `encoding="utf-8"`, so an emoji in it stops the program on Windows |
| `tool-can-hang` | A tool can wait forever |

### These are tips

| Rule | What it finds |
| --- | --- |
| `no-memory` | A chat forgets every question as soon as it's answered |
| `vague-tool` | A tool's description is missing or too short |
| `old-package` | A package is used that its maker no longer supports, or that has another name now, such as `PyPDF2` |
| `hidden-error` | When an AI call fails, nothing says why |
| `cut-off-reply` | Nothing checks whether a reply was cut off |

Tutorials and coding assistants often use models and commands that have since been removed. The list of models comes from [OpenAI](https://developers.openai.com/api/docs/deprecations), [Anthropic](https://platform.claude.com/docs/en/about-claude/model-deprecations) and [Google](https://ai.google.dev/gemini-api/docs/deprecations), as of December 2026 (October for Google), so keep botcheckup up to date. It leaves models on Azure, Amazon Bedrock and Google Cloud alone, because those set their own dates.

To skip one on purpose, put `# botcheckup: ignore[rule-name]` on that line. The name is in brackets after each finding.

## In a script or a build

The command exits with 0 when nothing needs fixing, 1 when something does, and 2 when the checkup couldn't be done. Tips don't count as problems. `--json` prints the result as JSON.

```python
import botcheckup

report = botcheckup.check("my_agent/")
for finding in report.findings:
    print(finding.file, finding.line, finding.title)
```

To see the findings next to the code of a pull request on GitHub, add a file `.github/workflows/botcheckup.yml`:

```yaml
name: botcheckup
on: [pull_request]
permissions:
  contents: read
jobs:
  botcheckup:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - run: pipx run botcheckup --github
```

To run it before every commit with [pre-commit](https://pre-commit.com), add this to `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: https://github.com/tokenlesss/botcheckup
    rev: 0.2.0
    hooks:
      - id: botcheckup
```

## Usage counts are off

You can let botcheckup count how often its checks find something. It's off until you say yes to `botcheckup usage on`. The counts hold fixed names and whole numbers, never your code, file names or an ID. There is nowhere to send them yet, so they stay on your computer.

```
botcheckup usage       # see what would be counted
botcheckup usage on
botcheckup usage off   # deletes the counts too
```

## Good to know

- It's made for loops you write yourself with the Anthropic, OpenAI, Gemini or Ollama packages, LiteLLM or LangChain.
- With the Claude Agent SDK, OpenAI Agents SDK, Pydantic AI, CrewAI, Google's agent kit (ADK) and other frameworks, it checks your tools, your models and how you start the agent. The framework runs the loop.
- With MCP servers and clients, it checks your tools and finds code from before version 2 of the `mcp` package.
- It reads `.py` files and notebooks. It skips tests and virtual environments.
- It also looks at `requirements.txt`, and whether Git takes your `.env` file along. It never shows what's in there.
- It stays quiet when it isn't sure, so a clean result doesn't prove your agent works. Run it and see.
- It can be wrong. If a finding makes no sense, please [open an issue](https://github.com/tokenlesss/botcheckup/issues) with the code.

This is an early version, so rules and output may still change. MIT licence.

## Disclaimer

botcheckup comes as is, without any warranty. You use it at your own risk. As far as the law allows, its author isn't liable for any damage or loss that comes from using it. The full terms are in the [LICENSE](https://github.com/tokenlesss/botcheckup/blob/main/LICENSE) file.
