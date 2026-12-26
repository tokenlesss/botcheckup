"""Checks for a search in your own texts: what's found, which is the best, and whether it reaches the model."""

from __future__ import annotations

import ast
import re

from ._changes import wrap
from ._facts import Facts, assigned, const_str, dotted, keyword, origin, walk_here
from ._project import Module
from ._rules import Found, more, rule

_ALIKE = re.compile(r"(^|[._])(dot|inner|cos\w*|\w*simil\w*)$", re.I)
_FAR = re.compile(r"dist|\bnorm|1 - |1\.0 - |spatial", re.I)


@rule("wrong-search", "breaks", "A search in your own texts stops, finds the wrong ones, or is never used.")
def lists_in_a_list(facts: Facts) -> Found:
    """"\\n".join(found["documents"]), where Chroma gives a list for each question."""
    for module in facts.project.modules:
        if "chromadb" not in module.imports:
            continue
        for node in module.of(ast.Subscript):
            field = const_str(node.slice)
            if field not in ("documents", "metadatas") or not isinstance(node.value, ast.Name):
                continue
            found = assigned(module.scope_of(node), node.value.id)
            if len(found) != 1 or not isinstance(found[0], ast.Call) or not dotted(found[0].func).endswith(".query"):
                continue
            around = module.parents.get(node)
            if isinstance(around, ast.comprehension) and isinstance(around.target, ast.Name):
                parts = module.parents.get(around)
                same = isinstance(parts, (ast.ListComp, ast.GeneratorExp)) and (
                    dotted(parts.elt) == around.target.id and len(parts.generators) == 1
                )
                around = module.parents.get(parts) if same and parts is not None else None
            if isinstance(around, ast.Call) and isinstance(around.func, ast.Attribute) and around.func.attr == "join":
                written = ast.unparse(node)
                yield (
                    module, node, f"`{written}` is a list of lists",
                    "Chroma gives a list of texts for each question that you ask, also when there's only one question. "
                    "Python stops here with a TypeError.",
                    f"Take the list for your first question: `{written}[0]`.",
                    wrap(module, node, "", "[0]"),
                )


@more("wrong-search")
def two_embedding_models(facts: Facts) -> Found:
    """The texts are embedded with one model, and the question with another."""
    for module in dict.fromkeys(m for m, _ in facts.model_calls.values()):
        used: dict[str, ast.expr] = {}
        count = 0
        for call in module.of(ast.Call):
            if dotted(call.func).endswith("embeddings.create") and (model := keyword(call, "model")) is not None:
                values = assigned(module.scope_of(call), model.id) or assigned(module.tree, model.id) if (
                    isinstance(model, ast.Name)
                ) else [model]
                count += 1
                if len(values) == 1 and (name := const_str(values[0])):
                    used.setdefault(name, model)
        if count == len(used) == 2:
            one, other = used
            yield (
                module, used[other], "The texts and the question use different embedding models",
                f"Numbers from `{one}` and `{other}` can't be compared. You get an error, or texts that have nothing "
                "to do with the question.",
                f"Use the same model in both places, such as `{one}`, and make the numbers for your texts again if "
                "you saved them.",
            )


@more("wrong-search")
def worst_first(facts: Facts) -> Found:
    """np.argsort(scores)[:3] and sorted(texts, key=similarity)[:3] take the texts that are least alike."""
    for module in facts.project.modules if facts.model_calls or facts.agents else ():
        for cut in module.of(ast.Subscript):
            if not isinstance(cut.slice, ast.Slice) or cut.slice.lower or cut.slice.step or not cut.slice.upper:
                continue
            if isinstance(cut.slice.upper, ast.UnaryOp) or not isinstance(cut.value, ast.Call):
                continue
            call, scope = cut.value, module.scope_of(cut)
            many = ast.unparse(cut.slice.upper)
            if dotted(call.func) in ("np.argsort", "numpy.argsort") and len(call.args) == 1 and (
                not call.keywords and _says_how_alike(module, scope, call.args[0])
            ):
                fix = f"`{ast.unparse(call)}[::-1][:{many}]`"
            elif dotted(call.func) == "sorted" and keyword(call, "reverse") is None and (
                isinstance(key := keyword(call, "key"), ast.Lambda) and _says_how_alike(module, scope, key.body)
            ):
                fix = f"`sorted(..., reverse=True)[:{many}]`"
            else:
                continue
            yield (
                module, cut, "This takes the texts that fit worst",
                "It sorts from low to high, and a high score means that two texts are alike. So the model gets the "
                "texts that have the least to do with the question.",
                f"Turn it around: {fix}.",
            )


def _says_how_alike(module: Module, scope: ast.AST, node: ast.AST, depth: int = 2) -> bool:
    """Is this a score that's high for texts that are alike, such as np.dot(a, b)?"""
    if isinstance(node, ast.Name):
        values = assigned(scope, node.id)
        return len(values) == 1 and depth > 0 and _says_how_alike(module, scope, values[0], depth - 1)
    if _FAR.search(ast.unparse(node)) or any(isinstance(n, ast.USub) for n in ast.walk(node)):
        return False
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        node = node.elt
    while isinstance(node, (ast.Subscript, ast.Attribute)):  # cosine_similarity([q], vectors)[0]
        node = node.value
    if isinstance(node, ast.Call) and dotted(node.func) in ("np.array", "numpy.array", "float") and node.args:
        return _says_how_alike(module, scope, node.args[0], depth)
    if isinstance(node, ast.BinOp):
        return isinstance(node.op, ast.MatMult)
    return isinstance(node, ast.Call) and bool(_ALIKE.search(dotted(node.func))) and not (
        _FAR.search(origin(module, node.func))
    )


_FOUND = re.compile(r"context|chunks|passages|snippets|documents|docs", re.I)
_LOOKS = re.compile(r"(^|\.)(query|similarity_search\w*|search\w*|retrieve\w*|get_relevant\w*|join)$")


@more("wrong-search")
def never_used(facts: Facts) -> Found:
    """context = search(question), and then only the question is sent."""
    for call, (module, _) in facts.model_calls.items():
        scope = module.scope_of(call)
        read = {n.id for n in module.of(ast.Name) if isinstance(n.ctx, ast.Load)}
        for node in walk_here(scope):
            name = dotted(node.targets[0]) if isinstance(node, ast.Assign) else ""
            if not isinstance(node, ast.Assign) or name in read or "." in name or not _FOUND.search(name):
                continue
            if node.lineno < call.lineno and isinstance(node.value, ast.Call) and (
                _LOOKS.search(dotted(node.value.func) or getattr(node.value.func, "attr", ""))
            ) and not (isinstance(scope, ast.Module) and any("__all__" == n.id for n in module.of(ast.Name))):
                yield (
                    module, node, f"The model never gets to see `{name}`",
                    "You look it up, but it isn't in what you send. So the model answers from memory, or makes "
                    "something up.",
                    f'Put it in the prompt: `f"Use only this:\\n{{{name}}}\\n\\nQuestion: {{question}}"`.',
                )
                return
