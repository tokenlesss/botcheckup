# For coding agents

botcheckup reads Python code that calls AI models in a loop and reports mistakes. It never runs the code.

- Check a project: `uvx botcheckup path/` (or `botcheckup path/` when installed).
- Get instructions to follow: `uvx botcheckup --for-agent path/`.
- Let it make the changes that are certain: `uvx botcheckup --fix path/`. To only see them: `uvx botcheckup --diff path/`.
- See one mistake with the code before and after the fix: `uvx botcheckup explain rule-name`.
- Get data: `uvx botcheckup --json path/`. Exit code 0 is fine, 1 means something needs fixing, 2 means a file couldn't be read.
- Check each finding against the code before you change anything. If it's wrong, put `# botcheckup: ignore[rule-name]` on the line and tell the user why.
- `botcheckup usage on` is for the person to run. Don't turn it on for them.

## Working on botcheckup itself

- `src/botcheckup/_project.py` finds and parses files, `_facts.py` works out what the code is, `_rules.py` and `_mixups.py` hold the checks, `_across.py` follows code from file to file, `_around.py` reads `requirements.txt`, `.env` and `.gitignore`, `_repair.py` makes the changes for `--fix`, `_report.py` writes the result.
- `src/botcheckup/_models.py` lists models with the day they stop. Copy IDs and dates from the pages it names, never from memory.
- A rule must stay quiet when it can't tell. Each one needs a test with code it catches and code it leaves alone, in `tests/test_rules.py`.
- `_lessons.py` holds the code before and after for `botcheckup explain`. After a change there, run `python -m botcheckup._lessons > docs/mistakes.md`.
- `uv run --group packages pytest tests/test_lessons_run.py` runs the lessons as whole agents, with the real AI packages and a pretend service. It needs no key and costs nothing.
- Write findings for someone new to agents: what goes wrong, then what to do. No jargon.
- Before you finish: `uv run pytest`, `uv run mypy`, `uv run ruff check`.
