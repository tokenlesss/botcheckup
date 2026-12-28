# Changelog

## 0.2.0 (2026-12-29)

- Finds lines from older tutorials that stop with today's packages, and says what to write now. Tried with the real packages of December 2026: Mistral (`from mistralai import Mistral`), LlamaIndex (`from llama_index import VectorStoreIndex`, `ServiceContext`, `ReActAgent.from_tools`), ElevenLabs, smolagents (`HfApiModel`), CrewAI's tools, Hugging Face, Pinecone, Weaviate, DSPy, Agno, Streamlit (`st.experimental_rerun`, `st.cache`), YouTube transcripts, MoviePy, PyPDF2, Deepgram and python-telegram-bot. It stays quiet when your project asks for an older version.
- Knows what changed in Gradio 6: settings it doesn't take any more, such as `type="messages"`, and a chat that's still handled in pairs. `for question, answer in history` gives no error there, but the model only gets the words "role" and "content".
- Finds what goes missing around a file: a file that is read after its `with` block, a second `read()` that gives nothing, and `text = page.extract_text()` in a loop, which keeps only the last page.
- Finds more small rules of Python that get in the way: `history=None` and then `history.append(...)`, a reply that is used after the `except` that skipped it, `pool.map(...)[0]`, `if DEBUG:` when it's the text `"False"`, `prompt.replace(...)` on a line of its own, and one value in `args=(...)` without its comma.
- Finds values that are nearly right: a whole file or reply where its id belongs, a kind of picture that Claude doesn't know (`image/jpg`) or that doesn't fit the file, `json.dumps(reply)`, `check.flagged` for OpenAI's moderation, two embeddings multiplied with `*`, the whole conversation that a `transformers` pipeline gives back, and a form for the answer that isn't closed (`additionalProperties`).
- Finds a stream that a FastAPI app returns as it is, `re.search(...).group(1)` on a reply that may look different, a `schedule` that nothing keeps running, and a mail server that gets the password too early or on the wrong port.
- Fixed a false alarm: `box.submit(answer, ...)` in a Gradio page isn't a thread pool, so it no longer says that nobody picks up the answers.

## 0.1.0 (2026-12-26)

First release.
