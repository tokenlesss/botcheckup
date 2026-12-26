"""A pretend AI service on this computer. It refuses what the real ones refuse, going by their documentation.

It asks for the first tool twice in one reply, and says "All done." once both requests are answered.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

GONE = {"gpt-3.5-turbo", "dall-e-3"}


class Refused(Exception):
    pass


PARTS = {  # what a message can have in it
    "claude": {"text", "image", "document", "tool_use", "tool_result", "thinking"},
    "chat": {"text", "image_url", "input_audio", "file"},
    "responses": {"input_text", "input_image", "input_file", "output_text"},
}


def check_parts(service: str, content: Any) -> None:
    for part in content if isinstance(content, list) else []:
        if not isinstance(part, dict):
            raise Refused("Invalid type for 'content[0]': expected an object, but got a string instead")
        if part.get("type") not in PARTS[service]:
            raise Refused(f"Invalid value: '{part.get('type')}'. Supported values are: {sorted(PARTS[service])}")
        picture = part.get("image_url")
        if service == "chat" and isinstance(picture, str):
            raise Refused("Invalid type for 'image_url': expected an object, but got a string instead")
        if service == "responses" and isinstance(picture, dict):
            raise Refused("Invalid type for 'image_url': expected an image URL, but got an object instead")
        if "base64,b'" in str(picture):
            raise Refused("Invalid base64 image_url")
        address = picture.get("url") if isinstance(picture, dict) else picture
        if address is not None and not str(address).startswith(("https://", "http://", "data:image/")):
            raise Refused("Invalid image_url: expected a valid URL, but got a value with an invalid format")


def check_tool_choice(choice: Any, *words: str) -> None:
    if isinstance(choice, str) and choice not in words:
        raise Refused(f"tool_choice: expected an object or one of {words}")


def check_dict(request: dict[str, Any], *settings: str) -> None:
    for setting in settings:
        if not isinstance(request.get(setting, {}), dict):
            raise Refused(f"{setting}: expected an object")


def check_tools(request: dict[str, Any]) -> None:
    if not isinstance(request.get("tools", []), list):
        raise Refused("Invalid type for 'tools': expected a list of tools, but got a string instead")


def check_schema(schema: Any, service: str, strict: bool) -> None:
    if not isinstance(schema, dict):
        return
    kind = schema.get("type")
    if isinstance(kind, str) and kind not in ("string", "number", "integer", "boolean", "array", "object", "null"):
        raise Refused(f"Invalid schema: '{kind}' is not valid under any of the given schemas")
    if kind == "array" and "items" not in schema and service == "openai":
        raise Refused("Invalid schema: array schema missing items")
    if kind == "object" and strict:
        if schema.get("additionalProperties") is not False:
            raise Refused("Invalid schema: 'additionalProperties' is required to be supplied and to be false")
        if service == "openai" and set(schema.get("required", [])) != set(schema.get("properties", {})):
            raise Refused("Invalid schema: 'required' has to include every key in properties")
    for inside in [*schema.get("properties", {}).values(), schema.get("items")]:
        check_schema(inside, service, strict)


def check_messages(messages: Any, *roles: str) -> None:
    if not isinstance(messages, list):
        raise Refused("messages: expected a list of messages")
    for message in messages:
        if not isinstance(message, dict):
            raise Refused("messages.0: expected an object")
        if message.get("role") not in roles:
            raise Refused(f"messages.0.role: expected one of {roles}")
        if not {"content", "tool_calls"} & set(message):
            raise Refused("messages.0.content: Field required")
        if message["role"] != "tool" and isinstance(message.get("content"), dict):
            raise Refused("messages.0.content: expected text or a list")
        if isinstance(message.get("content"), (int, float)):
            raise Refused("messages.0.content: expected text or a list, but got an integer instead")
        if "stop_reason" in message:
            raise Refused("messages.0.stop_reason: Extra inputs are not permitted")


def claude(request: dict[str, Any]) -> dict[str, Any]:
    if not request["model"].startswith("claude"):
        raise Refused("this model does not exist")
    if {"temperature", "top_p", "top_k"} & set(request):
        raise Refused("this model doesn't take sampling settings")
    check_tools(request)
    if any("input_schema" not in tool for tool in request.get("tools", [])):
        raise Refused("tools.0.custom.input_schema: Field required")
    for tool in request.get("tools", []):
        if tool["input_schema"].get("type") != "object":
            raise Refused("tools.0.custom.input_schema.type: Field required")
        check_schema(tool["input_schema"], "claude", tool.get("strict", False))
    check_dict(request, "thinking", "output_config")
    if "max_tokens" not in request:
        raise Refused("max_tokens: Field required")
    check_messages(request["messages"], "user", "assistant", "system")
    if request["messages"][-1]["role"] == "assistant" and request["model"] != "claude-haiku-4-5":
        raise Refused("This model does not support assistant message prefill. The conversation must end with a user message.")
    if request["messages"][0]["role"] == "system":
        raise Refused("messages.0: a system message can't come first")
    check_tool_choice(request.get("tool_choice"))
    asked: set[str] = set()
    answered: set[str] = set()
    for message in request["messages"]:
        parts = message["content"]
        if isinstance(parts, str):
            parts = [{"type": "text", "text": parts}]
        check_parts("claude", parts)
        results = [part for part in parts if part["type"] == "tool_result"]
        if not all(isinstance(result.get("content", ""), (str, list)) for result in results):
            raise Refused("the content of a tool_result must be text or a list")
        answered = {result["tool_use_id"] for result in results}
        if answered - asked:
            raise Refused("tool_result without the tool_use it answers")
        if len(answered) < len(results):
            raise Refused("each tool_use must have a single result")
        if asked - answered:
            raise Refused("tool_use without a tool_result right after it")
        asked = {part["id"] for part in parts if part["type"] == "tool_use"}
    if asked:
        raise Refused("tool_use without a tool_result right after it")
    content: list[dict[str, Any]] = [{"type": "thinking", "thinking": "", "signature": "signed"}]
    rounds = str(request["messages"]).count("tool_use_id") // 2
    wants_tool = bool(request.get("tools")) and (not answered or "twice" in str(request["messages"][0]) and rounds < 2)
    if wants_tool:
        tool = request["tools"][0]
        given = {name: "Oslo" for name in tool["input_schema"].get("properties", {})}
        content += [{"type": "tool_use", "id": f"call_{rounds * 2 + n}", "name": tool["name"], "input": given}
                    for n in (1, 2)]
    else:
        content.append({"type": "text", "text": "All done."})
    return {
        "id": "msg_1", "type": "message", "role": "assistant", "model": request["model"], "content": content,
        "stop_reason": "tool_use" if wants_tool else "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def openai(request: dict[str, Any]) -> dict[str, Any]:
    if request["model"] in GONE or request["model"].startswith(("claude", "gemini")):
        raise Refused("this model does not exist")
    if request.get("temperature", 1) > 2:
        raise Refused("Invalid 'temperature': decimal above maximum value. Expected a value <= 2")
    check_tools(request)
    if any(tool.get("type") != "function" or "function" not in tool for tool in request.get("tools", [])):
        raise Refused("missing tools[0].function")
    for tool in request.get("tools", []):
        schema = tool["function"].get("parameters", {})
        if schema and schema.get("type") != "object":
            raise Refused("Invalid schema: schema must be a JSON Schema of 'type: \"object\"', got 'type: None'")
        check_schema(schema, "openai", tool["function"].get("strict", False))
    check_dict(request, "response_format")
    if "max_tokens" in request:
        raise Refused("Unsupported parameter: 'max_tokens' is not supported with this model")
    if isinstance(request.get("max_completion_tokens"), str):
        raise Refused("Invalid type for 'max_completion_tokens': expected an integer, but got a string instead.")
    if request["model"].startswith("gpt-6") and request.get("reasoning_effort") != "none":
        if request.get("tools"):
            raise Refused("Function tools with reasoning_effort are not supported for this model in /v1/chat/completions")
        if request.get("temperature", 1) != 1:
            raise Refused("Unsupported value: 'temperature' does not support this value with this model")
    check_messages(request["messages"], "system", "developer", "user", "assistant", "tool", "function")
    if not request["messages"]:
        raise Refused("messages is an empty list")
    check_tool_choice(request.get("tool_choice"), "auto", "none", "required")
    if request.get("response_format", {}).get("type") == "json_object" and "json" not in str(request["messages"]).lower():
        raise Refused("'messages' must contain the word 'json' in some form, to use 'response_format' of type 'json_object'.")
    for message in request["messages"]:
        check_parts("chat", message.get("content"))
        if message["role"] in ("system", "user") and message.get("content") is None:
            raise Refused("Invalid value for 'content': expected a string, got null.")
    open_calls: set[str] = set()
    for message in request["messages"]:
        if message["role"] == "tool":
            if "tool_call_id" not in message:
                raise Refused("missing tool_call_id")
            if not isinstance(message["content"], (str, list)):
                raise Refused("the content of a tool message must be text or a list")
            if message["tool_call_id"] not in open_calls:
                raise Refused("tool message without the tool call it answers")
            open_calls.remove(message["tool_call_id"])
        elif open_calls:
            raise Refused("tool call without an answer right after it")
        else:
            open_calls = {call["id"] for call in message.get("tool_calls") or []}
    if open_calls:
        raise Refused("tool call without an answer right after it")
    reply: dict[str, Any] = {"role": "assistant", "content": "All done."}
    if "JSON" in str(request["messages"][-1].get("content")):
        person = '{"name": "Sam", "age": 40}'
        only_json = request.get("response_format", {}).get("type") == "json_object"
        reply["content"] = person if only_json else f"```json\n{person}\n```"
    hello = "Hello" in str(request["messages"][-1].get("content"))  # no tool needed for that
    wants_tool = bool(request.get("tools")) and request["messages"][-1]["role"] != "tool" and not hello
    if wants_tool:
        tool = request["tools"][0]["function"]
        call = {"name": tool["name"], "arguments": json.dumps(dict.fromkeys(tool["parameters"]["properties"], "Oslo"))}
        reply = {"role": "assistant", "content": None}
        reply["tool_calls"] = [{"id": f"call_{n}", "type": "function", "function": call} for n in (1, 2)]
    choice = {"index": 0, "message": reply, "finish_reason": "tool_calls" if wants_tool else "stop"}
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    return {
        "id": "chat_1", "object": "chat.completion", "created": 1, "model": request["model"], "choices": [choice],
        "usage": usage,
    }


def responses(request: dict[str, Any]) -> dict[str, Any]:
    """OpenAI's newer way."""
    check_dict(request, "reasoning", "text")
    check_tool_choice(request.get("tool_choice"), "auto", "none", "required")
    for message in request["input"] if isinstance(request["input"], list) else []:
        check_parts("responses", message.get("content"))
    text = {"type": "output_text", "text": "All done.", "annotations": []}
    return {
        "id": "resp_1", "object": "response", "created_at": 1, "model": request["model"], "status": "completed",
        "output": [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [text]}],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2,
                  "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}},
    }


def pictures(request: dict[str, Any]) -> dict[str, Any]:
    if request["model"] in GONE:
        raise Refused("this model does not exist")
    if "response_format" in request:
        raise Refused("Unknown parameter: 'response_format'.")
    return {"created": 1, "data": [{"b64_json": "YSBwaWN0dXJl"}]}


def speech(request: dict[str, Any]) -> dict[str, Any]:
    return {}


def words(request: dict[str, Any]) -> dict[str, Any]:
    """What somebody says in a recording. The package sends that as a form, and not as JSON."""
    return {"text": "Hello there."}


def gemini(request: dict[str, Any]) -> dict[str, Any]:
    calls = answers = 0
    for turn in request["contents"]:
        if turn.get("role", "user") not in ("user", "model"):
            raise Refused("Please use a valid role: user, model.")
        answers = sum("functionResponse" in part for part in turn["parts"])
        if answers != calls:
            raise Refused("each function call needs one function response in the next turn")
        asked = [part for part in turn["parts"] if "functionCall" in part]
        if asked and "thoughtSignature" not in asked[0]:
            raise Refused("function call without its thought signature")
        calls = len(asked)
    parts: list[dict[str, Any]] = [{"text": "All done."}]
    if request.get("tools") and not answers:
        tool = request["tools"][0]["functionDeclarations"][0]
        call = {"name": tool["name"], "args": dict.fromkeys(tool["parameters"]["properties"], "Oslo")}
        parts = [{"functionCall": call, "thoughtSignature": "c2lnbmVk"}, {"functionCall": call}]
    return {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}]}


def in_pieces(reply: dict[str, Any]) -> bytes:
    """An OpenAI reply as a stream. The last piece has no text."""
    message = reply["choices"][0]["message"]
    text = message["content"] or ""
    deltas: list[dict[str, Any]] = [{"role": "assistant", "content": ""}, {"content": text[:4]}, {"content": text[4:]}, {}]
    if calls := message.get("tool_calls"):
        given = calls[0]["function"]["arguments"]
        start = {"index": 0, **calls[0], "function": {**calls[0]["function"], "arguments": given[:5]}}
        deltas = [{"tool_calls": [start]}, {"tool_calls": [{"index": 0, "function": {"arguments": given[5:]}}]}, {}]
    choices = [{"index": 0, "delta": delta, "finish_reason": None if delta else "stop"} for delta in deltas]
    pieces = [{**reply, "object": "chat.completion.chunk", "choices": [choice]} for choice in choices]
    return "".join(f"data: {piece}\n\n" for piece in [*map(json.dumps, pieces), "[DONE]"]).encode()


def claude_in_pieces(reply: dict[str, Any]) -> bytes:
    """Claude's reply as a stream: it thinks first, and then comes the text or a tool request."""
    events: list[dict[str, Any]] = [{"type": "message_start", "message": {**reply, "content": [], "stop_reason": None}}]
    for number, part in enumerate(reply["content"]):
        empty, deltas = {
            "thinking": ({"thinking": "", "signature": ""}, [{"type": "signature_delta", "signature": "signed"}]),
            "text": ({"text": ""}, [{"type": "text_delta", "text": "All "}, {"type": "text_delta", "text": "done."}]),
            "tool_use": ({"input": {}}, [
                {"type": "input_json_delta", "partial_json": piece} for piece in ('{"city": ', '"Oslo"}')
            ]),
        }[part["type"]]
        events.append({"type": "content_block_start", "index": number, "content_block": {**part, **empty}})
        events += [{"type": "content_block_delta", "index": number, "delta": delta} for delta in deltas]
        events.append({"type": "content_block_stop", "index": number})
    end = {"stop_reason": reply["stop_reason"], "stop_sequence": None}
    events += [{"type": "message_delta", "delta": end, "usage": reply["usage"]}, {"type": "message_stop"}]
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


class Service(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{self.server_port}"
        self.requests = 0
        self.last: dict[str, Any] = {}
        threading.Thread(target=self.serve_forever, args=[0.01], daemon=True).start()

    def handle_error(self, request: Any, client_address: Any) -> None:
        """A client that hangs up is fine. Writing about it from a thread can crash Python when it's about to end."""
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    server: Service

    def log_message(self, *_: Any) -> None:
        pass

    def check_headers(self, claudes: bool, geminis: bool) -> None:
        bearer = self.headers.get("Authorization", "").startswith("Bearer ")
        if not (bearer or geminis or claudes and "x-api-key" in self.headers):
            raise PermissionError
        if claudes and "anthropic-version" not in self.headers:
            raise Refused("anthropic-version: header is required")
        if "json" not in self.headers.get("Content-Type", "") and not self.path.endswith("/transcriptions"):
            raise Refused("We could not parse the JSON body of your request.")

    def do_POST(self) -> None:
        self.server.requests += 1
        body = self.rfile.read(int(self.headers["Content-Length"]))
        request: dict[str, Any] = json.loads(body) if body.startswith(b"{") else {}
        self.server.last = request
        reply = claude if self.path.endswith("/messages") else openai if "/completions" in self.path else (
            responses if self.path.endswith("/responses") else pictures if "/images/" in self.path else
            words if self.path.endswith("/transcriptions") else speech if self.path.endswith("/speech") else gemini
        )
        try:
            self.check_headers(claudes=reply is claude, geminis=reply is gemini)
            status, answer = 200, reply(request)
        except PermissionError:
            status, answer = 401, {"error": {"type": "authentication_error", "message": "You didn't provide an API key."}}
        except Refused as error:
            status, answer = 400, {"error": {"type": "invalid_request_error", "message": str(error)}}
        body, kind = json.dumps(answer).encode(), "application/json"
        if status == 200 and reply is speech:
            body, kind = b"sound", "audio/mpeg"
        if status == 200 and request.get("stream"):
            body, kind = (claude_in_pieces if reply is claude else in_pieces)(answer), "text/event-stream"
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
