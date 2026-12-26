"""Checks for MCP servers and clients: code from before version 2 of the `mcp` package, and what it refuses."""

from __future__ import annotations

import ast
import re

from ._changes import wrap
from ._facts import FUNCTIONS, Facts, const_str, dotted, origin
from ._kits import _has_a_plan_b
from ._project import FunctionNode, Module
from ._rules import Found, more

_SINCE = "That changed in version 2 of the `mcp` package."
_KEEP = 'Or stay with the old version: `pip install "mcp<2"`.'
_HANDLERS = {
    "list_tools", "call_tool", "list_resources", "read_resource", "list_resource_templates", "subscribe_resource",
    "list_prompts", "get_prompt", "set_logging_level", "completion", "progress_notification",
}
_NEW_NAMES = {
    "inputSchema": "input_schema", "outputSchema": "output_schema", "isError": "is_error", "nextCursor": "next_cursor",
    "structuredContent": "structured_content", "mimeType": "mime_type", "serverInfo": "server_info",
    "protocolVersion": "protocol_version",
}
_FOR_RUN = {
    "host", "port", "sse_path", "message_path", "streamable_http_path", "json_response", "stateless_http",
    "event_store", "transport_security",
}


@more("old-code")
def old_mcp_import(facts: Facts) -> Found:
    """from mcp.server.fastmcp import FastMCP, and other names that version 2 has under another name."""
    if facts.project.pins_old("mcp", before=2):
        return
    for module in facts.project.modules:
        told = False
        known = {alias.name for node in module.of(ast.ImportFrom) for alias in node.names}
        if known & {"MCPServer", "MCPError", "streamable_http_client"}:
            continue  # it knows the new version, and maybe both
        for node in module.of(ast.ImportFrom):
            source = node.module or ""
            if node.level or source.split(".")[0] != "mcp" or _has_a_plan_b(module, node):
                continue
            names = {alias.name for alias in node.names}
            if source == "mcp.server.fastmcp" or source.startswith("mcp.server.fastmcp.") or (
                source == "mcp.server" and "FastMCP" in names
            ):
                if told:
                    continue
                told = True
                new = source.replace("fastmcp", "mcpserver")
                wanted = ", ".join(sorted(name.replace("FastMCP", "MCPServer") for name in names))
                for_run = next((
                    k.arg for call in module.of(ast.Call) if dotted(call.func).split(".")[-1] == "FastMCP"
                    for k in call.keywords if k.arg in _FOR_RUN
                ), None)
                yield (
                    module, node, f"`{source}` is gone" if source != "mcp.server" else "`FastMCP` has another name now",
                    f"{_SINCE} With the current version, this import stops with an error.",
                    f"Write `from {new} import {wanted}`"
                    + (", and `MCPServer` where it says `FastMCP`" if "FastMCP" in names else "")
                    + (f". `{for_run}` then goes to `run()`. " if for_run else ". ") + _KEEP,
                )
            elif "streamablehttp_client" in names:
                yield (
                    module, node, "`streamablehttp_client` has another name now",
                    f"{_SINCE} With the current version, this import stops with an error.",
                    "Use `streamable_http_client`. It gives you two things and not three: `as (read, write)`. " + _KEEP,
                )
            elif "McpError" in names:
                yield (
                    module, node, "`McpError` has another name now",
                    f"{_SINCE} With the current version, this import stops with an error.",
                    f"Write `from mcp import MCPError`. {_KEEP}",
                )


@more("old-code")
def old_mcp_names(facts: Facts) -> Found:
    """@server.list_tools() on the plain Server, and tool.inputSchema."""
    if facts.project.pins_old("mcp", before=2):
        return
    for module in facts.project.modules:
        if "mcp" not in module.imports:
            continue
        servers = _made_by(module, "Server")
        for function in module.of(*FUNCTIONS):
            used = next((
                d for d in function.decorator_list if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute)
                and d.func.attr in _HANDLERS and dotted(d.func.value) in servers
            ), None)
            if used is not None:
                yield (
                    module, used, f"`Server` has no `{dotted(used.func).split('.')[-1]}` any more",
                    f"{_SINCE} With the current version, Python stops here with an AttributeError.",
                    "The easy way: make the server with `MCPServer`, from `mcp.server`, and put `@server.tool()` above "
                    f"each tool. {_KEEP}",
                )
                break
        calls = {n.func.attr for n in module.of(ast.Call) if isinstance(n.func, ast.Attribute)}
        if not calls & {"list_tools", "call_tool", "read_resource", "list_resources"}:
            continue
        reads = [n for n in module.of(ast.Attribute) if isinstance(n.ctx, ast.Load)]
        knows_both = {n.attr for n in reads} & set(_NEW_NAMES.values()) or any(
            dotted(n.func) in ("hasattr", "getattr") and len(n.args) > 1 and const_str(n.args[1]) in _NEW_NAMES
            for n in module.of(ast.Call)
        )
        old = next((n for n in reads if n.attr in _NEW_NAMES and not _has_a_plan_b(module, n)), None)
        if old is not None and not knows_both:
            yield (
                module, old, f"`{old.attr}` is called `{_NEW_NAMES[old.attr]}` now",
                f"{_SINCE} With the current version, Python stops here with an AttributeError.",
                f"Write `{ast.unparse(old.value)}.{_NEW_NAMES[old.attr]}`. {_KEEP}",
            )


@more("refused-tool")
def mcp_tool_without_brackets(facts: Facts) -> Found:
    """@mcp.tool, where the `mcp` package wants @mcp.tool()."""
    for module in facts.project.modules:
        servers = _made_by(module, "MCPServer", "FastMCP")
        for function in module.of(*FUNCTIONS) if servers else ():
            for decorator in function.decorator_list:
                if isinstance(decorator, ast.Attribute) and decorator.attr in ("tool", "prompt", "resource"):
                    if dotted(decorator.value) in servers:
                        inside = f'"notes://{function.name}"' if decorator.attr == "resource" else ""
                        yield (
                            module, decorator, f"`@{dotted(decorator)}` needs brackets",
                            "The `mcp` package stops here with a TypeError without them.",
                            f"Write `@{dotted(decorator)}({inside})`.",
                            wrap(module, decorator, "", f"({inside})"),
                        )


@more("wrong-argument")
def mcp_settings(facts: Facts) -> Found:
    """MCPServer("x", port=8000), and a resource whose address and function don't match."""
    for module in facts.project.modules:
        if "mcp" not in module.imports:
            continue
        for call in module.of(ast.Call):
            maker = origin(module, call.func)
            if not maker.startswith("mcp.server") or not maker.endswith(".MCPServer"):
                continue
            if wrong := next((k for k in call.keywords if k.arg in _FOR_RUN), None):
                parent = module.parents.get(call)
                name = dotted(parent.targets[0]) if isinstance(parent, ast.Assign) else "mcp"
                yield (
                    module, wrong, f"`MCPServer` doesn't take `{wrong.arg}`",
                    "It's for the moment the server starts. Python stops here with a TypeError.",
                    f'Give it to `run`: `{name}.run(transport="streamable-http", '
                    f"{wrong.arg}={ast.unparse(wrong.value)})`.",
                )
        servers = _made_by(module, "MCPServer", "FastMCP")
        for function in module.of(*FUNCTIONS) if servers else ():
            for decorator in function.decorator_list:
                if isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Attribute) and decorator.args:
                    if decorator.func.attr == "resource" and dotted(decorator.func.value) in servers:
                        yield from _address(module, function, decorator)


def _address(module: Module, function: FunctionNode, decorator: ast.Call) -> Found:
    address = const_str(decorator.args[0])
    spec = function.args
    if address is None or spec.vararg or spec.kwarg or module.class_of(function):
        return
    asked = {name.strip("*") for part in re.findall(r"\{[+#./;?&]?([^{}]*)\}", address) for name in part.split(",")}
    takes = [*spec.posonlyargs, *spec.args, *spec.kwonlyargs]
    own = {a.arg for a in takes if a.annotation and re.search("Context|Annotated", ast.unparse(a.annotation))}
    free = {a.arg for a in takes[len(takes) - len(spec.kwonlyargs) - len(spec.defaults):]}
    names = {a.arg for a in takes}
    unknown, missing = asked - names, names - asked - own - free - {"ctx", "context"}
    if unknown or missing:
        name = min(unknown or missing)
        yield (
            module, decorator, f"`{address}` and `{function.name}` don't match",
            f"`{name}` is in {'the address' if unknown else 'the function'} only. What's between {{ and }} in the "
            "address goes to the function, so the names must be the same. The `mcp` package stops here with an error.",
            f"Write `def {function.name}({', '.join(sorted(asked))}):`." if unknown else
            f'Write `"{address.rstrip("/")}/{{{name}}}"`, or take `{name}` out of the function.',
        )


def _made_by(module: Module, *classes: str) -> set[str]:
    """The names of the servers in a file that are made with these classes of the `mcp` package."""
    if "mcp" not in module.imports:
        return set()
    return {
        dotted(target)
        for node in module.of(ast.Assign) if isinstance(node.value, ast.Call)
        and re.fullmatch(rf"mcp\.server(\.\w+)*\.({'|'.join(classes)})", origin(module, node.value.func))
        for target in node.targets
    }
