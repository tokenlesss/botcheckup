"""Works out what the code is: its AI calls, tools, handlers and loops."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field

from ._project import FunctionNode, Module, Project, children

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)

# The end of the call, and the API it belongs to.
_MODEL_CALLS = {
    ("chat", "completions", "create"): "chat",
    ("chat", "completions", "parse"): "chat",
    ("chat", "completions", "stream"): "chat",
    ("responses", "create"): "responses",
    ("responses", "parse"): "responses",
    ("responses", "stream"): "responses",
    ("messages", "create"): "anthropic",
    ("messages", "stream"): "anthropic",
    ("messages", "parse"): "anthropic",
    ("litellm", "completion"): "chat",
    ("litellm", "acompletion"): "chat",
    ("ChatCompletion", "create"): "chat",  # before openai 1.0
    ("ChatCompletion", "acreate"): "chat",
    ("models", "generate_content"): "gemini",
    ("models", "generate_content_stream"): "gemini",
}
# Packages that run the agent's loop themselves.
FRAMEWORKS = {
    "agents", "agno", "autogen", "autogen_agentchat", "claude_agent_sdk", "crewai", "google_adk", "langchain",
    "langgraph", "llama_index", "pydantic_ai", "smolagents", "strands",
}
_MAKES_AGENT = re.compile(r"^(\w*Agent|create_(\w+_)?agent|ClaudeSDKClient)$")
_CHAT_MODEL = re.compile(r"^(Chat[A-Z]\w*|init_chat_model|bind_tools)$")  # LangChain
# How code names what the model asked for: block.input, call.function.arguments, args ...
_TOOL_NAME = re.compile(r"(^|[._])(block|function|call|tool_use|tc|fc)\.name$")
_CALL = re.compile(r"(^|[._])(call|fc|fn|function_call)$")
_LANGCHAIN_CALL = re.compile(r"(^|_)(call|tc|t|c)$")
_TOOL_INPUT = re.compile(
    r"^(input|inputs|arguments|args|kwargs|params|parameters|tool_(input|inputs|args|arguments|params)|"
    r"(function|fn|func|call|block)_(input|args|arguments))$"
)


def dotted(node: ast.AST) -> str:
    """``client.messages.create`` for that expression, or "" when it isn't a plain chain."""
    if isinstance(node, ast.Name):
        return node.id
    if not isinstance(node, ast.Attribute):
        return "()" if isinstance(node, ast.Call) else ""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Call):  # client.with_options(...).messages.create
        parts.append("()")
    elif isinstance(node, ast.Name):
        parts.append(node.id)
    else:
        return ""
    return ".".join(reversed(parts))


def const_str(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def dict_items(node: ast.Dict) -> dict[str, ast.expr]:
    return {k: v for key, v in zip(node.keys, node.values) if (k := const_str(key)) is not None}


def has_spread(node: ast.Dict) -> bool:
    return any(key is None for key in node.keys)


def keyword(call: ast.Call, *names: str) -> ast.expr | None:
    return next((k.value for k in call.keywords if k.arg in names), None)


def walk_here(node: ast.AST) -> list[ast.AST]:
    """Every node inside, in reading order, without going into functions and classes defined there."""
    known: list[ast.AST] | None = getattr(node, "_botcheckup_nodes", None)
    if known is None:
        known, stack = [], children(node)[::-1]
        while stack:
            item = stack.pop()
            known.append(item)
            if not isinstance(item, (*FUNCTIONS, ast.ClassDef, ast.Lambda)):
                stack.extend(children(item)[::-1])
        if isinstance(node, (*FUNCTIONS, ast.Module)):  # asked for many times
            setattr(node, "_botcheckup_nodes", known)
    return known


def names_in(node: ast.AST) -> set[str]:
    found = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    return found | {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}


def unwrap(node: ast.AST) -> ast.AST:
    return node.value if isinstance(node, ast.Await) else node


def is_tool_input(node: ast.AST) -> bool:
    """True for block.input, call.function.arguments, tool_args and the like."""
    if isinstance(node, ast.Attribute):
        if node.attr == "args":  # Gemini's call.args, but not args.args
            return bool(_CALL.search(dotted(node.value)))
        return node.attr in ("input", "arguments")
    if isinstance(node, ast.Name):
        return bool(_TOOL_INPUT.match(node.id))
    if isinstance(node, ast.Subscript):
        if const_str(node.slice) == "args":  # LangChain's call["args"]
            return isinstance(node.value, ast.Name) and bool(_LANGCHAIN_CALL.search(node.value.id))
        return const_str(node.slice) in ("input", "arguments")
    if isinstance(node, ast.Call):  # json.loads(call.function.arguments)
        return dotted(node.func).endswith("loads") and bool(node.args) and is_tool_input(node.args[0])
    return False


def _is_answer(call: ast.Call) -> bool:
    """types.Part.from_function_response(...) for Gemini, ToolMessage(...) for Azure and LangChain, and the like."""
    return dotted(call.func).split(".")[-1] in ("from_function_response", "FunctionResponse") or (
        keyword(call, "tool_call_id") is not None and keyword(call, "content") is not None
    )


@dataclass
class Tool:
    """A tool the model is told about."""

    name: str
    module: Module
    node: ast.AST  # the dict, the FunctionDeclaration(...) call, or the function itself
    description: str | None
    properties: dict[str, ast.expr] | None = None  # None when it can't be read
    required: set[str] | None = None
    function: FunctionNode | None = None  # set when the function itself is the tool
    description_known: bool = True
    takes_dict: bool = False  # Claude Agent SDK: the function gets one dict and returns {"content": [...]}

    @property
    def where(self) -> ast.AST:
        """The place to point at: the line with the tool's name."""
        if self.function:
            return self.node
        inside = dict_items(self.node) if isinstance(self.node, ast.Dict) else fields(self.node) or {}
        return inside.get("name", self.node)


@dataclass
class Dispatch:
    """A dict from tool name to function."""

    name: str
    module: Module
    node: ast.Dict
    handlers: Mapping[str, ast.expr]
    is_open: bool  # other entries may be added elsewhere
    asked: bool = False  # no tool has a name from it, but the model's tool name is looked up in it


@dataclass(frozen=True)
class Loop:
    """A loop that calls a model."""

    module: Module
    node: ast.While | ast.For | ast.AsyncFor
    scope: ast.AST


@dataclass
class Facts:
    project: Project
    functions: dict[str, list[tuple[Module, FunctionNode]]] = field(default_factory=dict)  # not in a class
    methods: dict[tuple[ast.ClassDef, str], FunctionNode] = field(default_factory=dict)
    model_calls: dict[ast.Call, tuple[Module, str]] = field(default_factory=dict)
    indirect_calls: set[ast.Call] = field(default_factory=set)  # self.llm.chat(messages, tools) and the like
    tools: list[Tool] = field(default_factory=list)
    dispatches: list[Dispatch] = field(default_factory=list)
    result_dicts: dict[ast.Dict, Module] = field(default_factory=dict)
    answers: dict[ast.AST, Module] = field(default_factory=dict)  # these, and the ones that are not dicts
    strings: dict[str, int] = field(default_factory=dict)
    branches: dict[str, list[tuple[Module, list[ast.stmt]]]] = field(default_factory=dict)  # if name == "x": ...
    finds_by_name: bool = False  # getattr() and the like are used, so a function may be found at run time
    agents: int = 0  # made with a framework
    loops: list[Loop] | None = None
    kinds: dict[ast.AST, str | None] = field(default_factory=dict)  # which part of a reply something is
    async_tools: set[ast.AST] | None = None  # filled in when asked for
    callers: set[ast.AST] = field(default_factory=set)  # functions that end up calling a model
    web_requests: dict[ast.Call, tuple[Module, str]] = field(default_factory=dict)  # calls without the maker's package
    unfinished: list[str] = field(default_factory=list)  # checks that stopped halfway, because of a mistake in them

    # ---- functions ----

    def resolve(self, module: Module, func: ast.AST) -> tuple[Module, FunctionNode] | None:
        """The project function a call goes to, if there is exactly one it can be."""
        if isinstance(func, ast.Name):
            found = self.functions.get(func.id, [])
            if found and _is_parameter(module, func):
                return None
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if func.value.id in ("self", "cls"):
                owner = module.class_of(func)
                method = self.methods.get((owner, func.attr)) if owner else None
                return (module, method) if method else None
            found = [f for f in self.functions.get(func.attr, []) if f[0].name.endswith(f"{func.value.id}.py")]
        else:
            return None
        found = [f for f in found if f[0] is module] or found
        return found[0] if len(found) == 1 else None

    def calls_model(self, module: Module, node: ast.AST) -> bool:
        """Does running this node call an AI model, directly or through a function of the project?

        What a `for` loop goes through doesn't count: that runs once, before the loop."""
        once = set(ast.walk(node.iter)) if isinstance(node, (ast.For, ast.AsyncFor)) else ()
        for item in walk_here(node):
            if isinstance(item, ast.Call) and item not in once:
                if item in self.model_calls:
                    return True
                if (target := self.resolve(module, item.func)) and target[1] in self.callers:
                    return True
        return False

    def find_callers(self) -> None:
        """Fill in ``callers``, up to three functions away from the AI call."""
        calls: dict[str, list[tuple[Module, ast.Call]]] = {}
        for module in self.project.modules:
            for call in module.of(ast.Call):
                name = call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "attr", "")
                calls.setdefault(name, []).append((module, call))
        near = [(module, call) for call, (module, _) in self.model_calls.items()]
        for _ in range(4):
            maybe = {(module, module.scope_of(call)) for module, call in near}
            new = {f for m, f in maybe if isinstance(f, FUNCTIONS) and f not in self.callers and self.calls_model(m, f)}
            if not new:
                return
            self.callers |= new
            near = [place for name in {f.name for f in new} for place in calls.get(name, [])]

    def reply_source(self, module: Module, node: ast.AST, depth: int = 3) -> tuple[ast.Call, str] | None:
        """The AI call this expression comes from: directly, by name, or through a function."""
        node = unwrap(node)
        if isinstance(node, ast.Call):
            if node in self.model_calls:
                return node, self.model_calls[node][1]
            if dotted(node.func).endswith("get_final_message") and depth:
                scope = module.scope_of(node)
                for call, (owner, api) in self.model_calls.items():
                    if owner is module and module.scope_of(call) is scope:
                        return call, api
            if depth and (target := self.resolve(module, node.func)):
                for item in walk_here(target[1]):
                    if isinstance(item, ast.Return) and item.value is not None:
                        if source := self.reply_source(target[0], item.value, depth - 1):
                            return source
        elif isinstance(node, ast.Name) and depth:
            for value in assigned(module.scope_of(node), node.id):
                if source := self.reply_source(module, value, depth - 1):
                    return source
        return None

    # ---- tools ----

    def handler(self, tool: Tool) -> tuple[Module, FunctionNode | ast.Lambda, Dispatch | None] | None:
        """The function that does a tool's work."""
        if tool.function is not None:
            return tool.module, tool.function, None
        for dispatch in self.dispatches:
            if (value := dispatch.handlers.get(tool.name)) is not None:
                if isinstance(value, ast.Lambda):
                    return dispatch.module, value, dispatch
                target = self.resolve(dispatch.module, value)
                return (*target, dispatch) if target else None
        found = self.functions.get(tool.name, [])
        return (*found[0], None) if len(found) == 1 else None

    def tool_functions(self) -> Iterator[tuple[str, Module, FunctionNode]]:
        """Every project function that the model can trigger."""
        seen: set[ast.AST] = set()
        for tool in self.tools:
            found = self.handler(tool)
            if found and isinstance(found[1], FUNCTIONS) and found[1] not in seen:
                seen.add(found[1])
                yield tool.name, found[0], found[1]

    def dispatch_called(self, module: Module, func: ast.AST, depth: int = 2) -> Dispatch | None:
        """The dispatch dict behind HANDLERS[name](...), HANDLERS.get(name)(...) or a name for either."""
        target: ast.AST | None = None
        if isinstance(func, ast.Subscript):
            target = func.value
        elif isinstance(func, ast.Call) and isinstance(func.func, ast.Attribute) and func.func.attr == "get":
            target = func.func.value
        elif isinstance(func, ast.Name) and depth:
            for value in assigned(module.scope_of(func), func.id):
                if found := self.dispatch_called(module, value, depth - 1):
                    return found
        if target is not None:
            name = dotted(target).split(".")[-1]
            for dispatch in self.dispatches:
                if dispatch.name == name or dispatch.node is target:
                    return dispatch
        return None


    def looked_up_on_self(self, module: Module, func: ast.AST) -> ast.ClassDef | None:
        """The class behind getattr(self, name)(...) or a name for it, when the name isn't known beforehand."""
        values = assigned(module.scope_of(func), func.id) if isinstance(func, ast.Name) else [func]
        for value in values:
            if isinstance(value, ast.Call) and dotted(value.func) == "getattr" and len(value.args) >= 2:
                if dotted(value.args[0]) == "self" and isinstance(value.args[1], (ast.Name, ast.Attribute)):
                    return module.class_of(func)
        return None


def assigned(scope: ast.AST, name: str) -> list[ast.expr]:
    """Every value given to a name inside a scope."""
    known: dict[str, list[ast.expr]] | None = getattr(scope, "_botcheckup_values", None)
    if known is None:
        known = {}
        for node in walk_here(scope):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    if isinstance(target, ast.Name):
                        known.setdefault(target.id, []).append(node.value)
        setattr(scope, "_botcheckup_values", known)
    return known.get(name, [])


def _is_parameter(module: Module, name: ast.Name) -> bool:
    """def run(tool): tool() doesn't call a function `tool` of the project."""
    return any(
        name.id in {a.arg for a in ast.walk(outer.args) if isinstance(a, ast.arg)}
        for outer in module.ancestors(name) if isinstance(outer, (*FUNCTIONS, ast.Lambda))
    )


def opened_by(module: Module, file: ast.expr) -> ast.expr:
    """What a name for a file stands for, as in `with open(...) as file` and `file = open(...)`, or the same again."""
    if not isinstance(file, ast.Name):
        return file
    scope = module.scope_of(file)
    made = [
        item.context_expr for block in walk_here(scope) if isinstance(block, (ast.With, ast.AsyncWith))
        and block.lineno <= file.lineno <= (block.end_lineno or 0) for item in block.items
        if isinstance(item.optional_vars, ast.Name) and item.optional_vars.id == file.id
    ] or assigned(scope, file.id)
    return made[0] if len(made) == 1 else file


_CONVERSATION = re.compile(r"(messages|history|conversation)$")
_TOOL_LIST = re.compile(r"(^|_)tools?(_schemas?|_definitions?|_specs?)?$", re.I)


def _own_way_to_call(call: ast.Call) -> bool:
    """self.llm.chat(messages, tools): a function of the project's own, or of another package, that calls a model."""
    given = {dotted(a).split(".")[-1] for a in call.args} | {k.arg or "" for k in call.keywords}
    return any(_CONVERSATION.search(g) for g in given) and any(_TOOL_LIST.search(g) for g in given)


def uses_langchain(module: Module) -> bool:
    return any(name.startswith(("langchain", "langgraph")) for name in module.imports)


def made_by(module: Module, node: ast.AST) -> list[str]:
    """What makes this object: the names of the calls, for a call itself or for a name or attribute set to one."""
    if isinstance(node, ast.Call):
        return [node.func.attr if isinstance(node.func, ast.Attribute) else dotted(node.func)]
    if not (name := dotted(node)):
        return []
    values = [a.value for a in module.of(ast.Assign) if name in [dotted(t) for t in a.targets]]
    return [maker for v in values for maker in (made_by(module, v) if isinstance(v, ast.Call) else [""])]


def origin(module: Module, node: ast.AST | None) -> str:
    """Where a name comes from, by the imports of the file: "langchain.tools.tool" for `tool`, or "" when unclear."""
    first, _, rest = dotted(node).partition(".") if node is not None else ("", "", "")
    if module.origins is None:
        module.origins = {}
        for named in module.of(ast.ImportFrom):
            for alias in named.names if not named.level else ():
                module.origins.setdefault(alias.asname or alias.name, f"{named.module}.{alias.name}")
        for plain in module.of(ast.Import):
            for alias in plain.names:
                name = alias.name.split(".")[0]
                module.origins.setdefault(alias.asname or name, alias.name if alias.asname else name)
    start = module.origins.get(first, "")
    return f"{start}.{rest}" if start and rest else start


def tool_kit(module: Module, function: FunctionNode) -> tuple[str, ast.expr] | None:
    """The framework whose decorator makes this function a tool, and that decorator."""
    for decorator in function.decorator_list:
        func = decorator.func if isinstance(decorator, ast.Call) else decorator
        name = dotted(func).split(".")[-1]
        if name in ("tool", "tool_plain") and isinstance(func, ast.Attribute) and "pydantic_ai" in module.imports:
            if made_by(module, func.value) == ["Agent"]:
                return "pydantic_ai", decorator
        if name in ("tool", "function_tool") and (source := origin(module, func)):
            return source.split(".")[0].replace("langchain_core", "langchain"), decorator
    return None


def _is_langchain_model(func: ast.AST, module: Module) -> bool:
    """llm.invoke or llm_with_tools.invoke, but not chain.invoke, graph.invoke or tool.invoke."""
    if not uses_langchain(module) or not isinstance(func, ast.Attribute):
        return False
    makers = made_by(module, func.value)
    return bool(makers) and all(_CHAT_MODEL.match(maker) for maker in makers)


def _makes_agent(call: ast.Call, module: Module) -> bool:
    name = dotted(call.func).split(".")[-1]
    return bool(module.imports & FRAMEWORKS) and bool(_MAKES_AGENT.match(name)) or (
        name == "query" and "claude_agent_sdk" in module.imports and keyword(call, "prompt") is not None
    )


def _api_of(call: ast.Call, module: Module) -> str | None:
    chain = dotted(call.func).split(".")
    if chain[-1:] in (["completion"], ["acompletion"]) and "litellm" in module.imports:
        return "chat"
    if "ollama" in module.imports and chain[-1:] == ["chat"] and chain != ["self", "chat"]:
        if keyword(call, "messages") or keyword(call, "model") or any(k.arg is None for k in call.keywords):
            return "ollama"
    if chain[-1] in ("invoke", "ainvoke", "stream", "astream") and _is_langchain_model(call.func, module):
        return "langchain"
    if "google" in module.imports:
        if chain[-1] in ("generate_content", "generate_content_async"):
            return "gemini"  # the first Gemini package too: genai.GenerativeModel(...).generate_content(...)
        if chain[-1] in ("send_message", "send_message_stream") and re.search(r"chat|convo", "".join(chain[-2:-1])):
            return "gemini"
    for ending, api in _MODEL_CALLS.items():
        if tuple(chain[-len(ending):]) == ending:
            if ending[0] != "messages":
                return api
            # Twilio and others have messages.create too. Theirs takes no model.
            spread = any(k.arg is None for k in call.keywords)
            if keyword(call, "model") or (keyword(call, "messages") and "threads" not in chain) or (
                spread and "anthropic" in module.imports
            ):
                return api
    return None


_ADDRESSES = {
    "OpenAI": re.compile(r"https://api\.openai\.com/v1/(chat/completions|responses)/?"),
    "Claude": re.compile(r"https://api\.anthropic\.com/v1/messages/?"),
}


def web_request(call: ast.Call, module: Module) -> str | None:
    """The service behind requests.post("https://api.openai.com/v1/responses", ...)."""
    if dotted(call.func).split(".")[-1] != "post":
        return None
    address = call.args[0] if call.args else keyword(call, "url")
    if isinstance(address, ast.Name):
        found = assigned(module.scope_of(call), address.id) or assigned(module.tree, address.id)
        address = found[0] if len(found) == 1 else None
    text = const_str(address) or ""
    return next((service for service, form in _ADDRESSES.items() if form.fullmatch(text)), None)


def fields(node: ast.AST) -> dict[str, ast.expr] | None:
    """The parts of {"name": ...} or Something(name=...), or None when some can't be seen."""
    if isinstance(node, ast.Dict) and not has_spread(node):
        return dict_items(node)
    if isinstance(node, ast.Call) and all(k.arg for k in node.keywords):
        return {k.arg: k.value for k in node.keywords if k.arg}
    return None


def _tool_from(node: ast.Dict | ast.Call, module: Module) -> Tool | None:
    items = dict_items(node) if isinstance(node, ast.Dict) else fields(node) or {}
    names = ("input_schema", "parameters", "inputSchema", "parameters_json_schema")
    schema = next((items[k] for k in names if k in items), None)
    name = const_str(items.get("name"))
    if name is None or schema is None or " " in name.strip():
        return None
    if "parameters" in items and isinstance(schema, ast.Dict) and schema.keys and not (
        has_spread(schema) or {"type", "properties", "$ref"} & set(dict_items(schema))
    ):
        return None  # "parameters" of something else, such as a search index
    properties: dict[str, ast.expr] | None = None
    required: set[str] | None = None
    if (inside := fields(schema)) is not None:
        props = inside.get("properties")
        if isinstance(props, ast.Dict) and not has_spread(props):
            properties = dict_items(props)
            needed = inside.get("required")
            if needed is None:
                required = set()
            elif isinstance(needed, (ast.List, ast.Tuple)):
                required = {s for e in needed.elts if (s := const_str(e)) is not None}
    words = items.get("description")
    text = const_str(words)
    whole = not (isinstance(node, ast.Dict) and has_spread(node))
    return Tool(name, module, node, text, properties, required,
                description_known=whole and (words is None or text is not None))


_DECORATORS = {"tool", "tool_plain", "beta_tool", "beta_async_tool", "function_tool"}


def _tool_from_function(node: FunctionNode, module: Module) -> Tool | None:
    for decorator in node.decorator_list:
        call = decorator if isinstance(decorator, ast.Call) else None
        if dotted(call.func if call else decorator).split(".")[-1] in _DECORATORS:
            if call and len(call.args) >= 2 and "claude_agent_sdk" in module.imports:
                return _claude_sdk_tool(node, module, *call.args[:3])
            words = ast.get_docstring(node)
            known = True
            if call and (given := keyword(call, "description", "description_override")) is not None:
                words, known = const_str(given), const_str(given) is not None
            elif call and not words and keyword(call, "args_schema") is not None:
                known = False  # LangChain takes the one of the schema
            return Tool(node.name, module, node, words, function=node, description_known=known)
    return None


def _claude_sdk_tool(
    node: FunctionNode, module: Module, name: ast.expr, words: ast.expr, schema: ast.expr | None = None
) -> Tool:
    """@tool("add", "Add two numbers", {"a": float, "b": float}), or with a JSON schema as the third."""
    properties = None
    if isinstance(schema, ast.Dict) and not has_spread(schema):
        properties = dict_items(schema)
        if const_str(properties.get("type")) == "object" or isinstance(properties.get("properties"), ast.Dict):
            inside = properties.get("properties")
            properties = dict_items(inside) if isinstance(inside, ast.Dict) and not has_spread(inside) else None
    text = const_str(words)
    return Tool(const_str(name) or node.name, module, node, text, properties, function=node,
                description_known=text is not None, takes_dict=True)


# Frameworks that take plain functions as tools: Agent(..., tools=[get_weather]).
_TAKES_FUNCTIONS = re.compile(
    r"pydantic_ai\.Agent|langchain\.agents\.create_agent|langgraph\.prebuilt\.create_react_agent|"
    r"google\.adk(\.\w+)*\.(Llm)?Agent"
)
# What makes a tool out of a function: Tool(name="Add", func=add, description="...").
_WRAPS_FUNCTION = re.compile(
    r"(langchain(_core|_classic)?|crewai|pydantic_ai|google\.adk)(\.\w+)*\.\w*Tool(\.from_function)?"
)


def _given_functions(facts: Facts) -> list[Tool]:
    """Plain functions that are used as tools: tools=[get_weather], or Tool(func=get_weather)."""
    found: dict[ast.AST, Tool] = {}
    known = {tool.function for tool in facts.tools}

    def add(module: Module, item: ast.AST | None, words: ast.expr | None = None) -> None:
        target = facts.resolve(module, item) if isinstance(item, ast.Name) else None
        if target and target[1] not in known:
            owner, function = target
            text = ast.get_docstring(function) if words is None else const_str(words)
            found[function] = Tool(function.name, owner, function, text, function=function,
                                   description_known=words is None or text is not None)

    for module in facts.project.modules:
        kits = module.imports & {"langchain", "langchain_core", "langgraph", "crewai", "pydantic_ai", "google_adk"}
        for call in module.of(ast.Call):
            config = None
            if call in facts.model_calls:
                if facts.model_calls[call][1] not in ("gemini", "ollama"):
                    continue
                config = keyword(call, "config")
            elif not kits:
                continue
            elif isinstance(call.func, ast.Attribute) and call.func.attr == "bind_tools":
                config = None
            elif _WRAPS_FUNCTION.fullmatch(made := origin(module, call.func)):
                add(module, keyword(call, "func", "function") or (call.args[0] if call.args else None),
                    keyword(call, "description"))
                continue
            elif not _TAKES_FUNCTIONS.fullmatch(made):
                continue
            tools = keyword(call, "tools") or (fields(config) or {} if config else {}).get("tools")
            if tools is None and call not in facts.model_calls:  # create_agent(model, [add]), bind_tools([add])
                tools = next((a for a in call.args[:2] if isinstance(a, (ast.List, ast.Name))), None)
            lists = assigned(module.scope_of(call), tools.id) + assigned(module.tree, tools.id) if isinstance(
                tools, ast.Name) else [tools]
            for item in (e for given in lists if isinstance(given, ast.List) for e in given.elts):
                add(module, item)
    return list(found.values())


def _is_result_dict(node: ast.Dict) -> bool:
    items = dict_items(node)
    kind = const_str(items.get("type"))
    if kind in ("tool_result", "function_call_output"):
        return bool({"content", "output", "tool_use_id", "call_id"} & set(items))
    return const_str(items.get("role")) == "tool" and "content" in items


def gather(project: Project) -> Facts:
    facts = Facts(project)
    dicts: list[tuple[Module, ast.Dict]] = []
    for module in project.modules:
        kinds = (*FUNCTIONS, ast.Call, ast.If, ast.match_case, ast.Dict, ast.Constant)
        for node in module.of(*kinds):
            if isinstance(node, FUNCTIONS):
                if owner := module.class_of(node):
                    facts.methods[owner, node.name] = node
                else:
                    facts.functions.setdefault(node.name, []).append((module, node))
                if tool := _tool_from_function(node, module):
                    facts.tools.append(tool)
            elif isinstance(node, ast.Call):
                facts.agents += _makes_agent(node, module)
                if api := _api_of(node, module):
                    facts.model_calls[node] = (module, api)
                elif service := web_request(node, module):
                    facts.web_requests[node] = (module, service)
                elif _own_way_to_call(node):
                    facts.indirect_calls.add(node)
                elif dotted(node.func).endswith("FunctionDeclaration"):
                    if tool := _tool_from(node, module):
                        facts.tools.append(tool)
                elif _is_answer(node):
                    facts.answers[node] = module
                elif dotted(node.func) in ("getattr", "globals", "importlib.import_module"):
                    facts.finds_by_name = True
            elif isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
                if len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq):
                    for side in (node.test.left, node.test.comparators[0]):
                        if (text := const_str(side)) is not None:
                            facts.branches.setdefault(text, []).append((module, node.body))
            elif isinstance(node, ast.match_case) and isinstance(node.pattern, ast.MatchValue):
                if (text := const_str(node.pattern.value)) is not None:
                    facts.branches.setdefault(text, []).append((module, node.body))
            elif isinstance(node, ast.Dict):
                if tool := _tool_from(node, module):
                    facts.tools.append(tool)
                elif _is_result_dict(node):
                    facts.result_dicts[node] = facts.answers[node] = module
                else:
                    dicts.append((module, node))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                facts.strings[node.value] = facts.strings.get(node.value, 0) + 1
    _find_answering_functions(facts)
    facts.tools += _given_functions(facts)
    names = {tool.name for tool in facts.tools}
    for module, node in dicts:
        if dispatch := _dispatch(module, node, names):
            facts.dispatches.append(dispatch)
    facts.find_callers()
    return facts


def _looked_up_by_tool_name(module: Module, table: str) -> bool:
    """Is it used as TABLE[block.name], TABLE[call.function.name] or TABLE.get(...) with one of these?"""
    for node in module.of(ast.Subscript, ast.Call):
        if isinstance(node, ast.Subscript):
            owner, key = node.value, node.slice
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
            owner, key = node.func.value, node.args[0]
        else:
            continue
        if dotted(owner).split(".")[-1] == table and _TOOL_NAME.search(dotted(key)):
            return True
    return False


def _find_answering_functions(facts: Facts) -> None:
    """A call to a function that returns a tool result counts as one: results.append(run_tool(block))."""
    names: dict[str, set[ast.AST]] = {}
    for answer, module in list(facts.answers.items()):
        scope = module.scope_of(answer)
        if isinstance(module.parents.get(answer), ast.Return) and isinstance(scope, FUNCTIONS):
            names.setdefault(scope.name, set()).add(scope)
    for module in facts.project.modules if names else ():
        for call in module.of(ast.Call):
            if dotted(call.func).split(".")[-1] in names and call not in facts.model_calls:
                target = facts.resolve(module, call.func)
                if target and target[1] in names[target[1].name]:
                    facts.answers[call] = module


def _dispatch(module: Module, node: ast.Dict, tool_names: Iterable[str]) -> Dispatch | None:
    items = dict_items(node)
    handlers = {k: v for k, v in items.items() if isinstance(v, (ast.Name, ast.Attribute, ast.Lambda))}
    if not handlers or len(handlers) < len(items):
        return None
    parent = module.parents.get(node)
    name = ""
    if isinstance(parent, ast.Assign) and len(parent.targets) == 1:
        name = dotted(parent.targets[0]).split(".")[-1]
    elif isinstance(parent, ast.AnnAssign):
        name = dotted(parent.target).split(".")[-1]
    known = bool(set(handlers) & set(tool_names))
    asked = not known and name != "" and _looked_up_by_tool_name(module, name)
    if not known and not asked:
        return None
    grows = has_spread(node) or any(
        isinstance(n, ast.Call) and name and dotted(n.func).endswith(f"{name}.update")
        or isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and name
        and dotted(n.value).split(".")[-1] == name
        for n in module.of(ast.Call, ast.Subscript)
    )
    return Dispatch(name, module, node, handlers, grows, asked)
