"""Compare an isolated candidate with a frozen Python function and its unchanged surroundings."""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass

from .gates import fingerprint

__all__ = ['Scope', 'inspect_candidate']


@dataclass(frozen=True)
class Scope:
    path: str
    owner: str
    method: str
    allowed_calls: frozenset[str]
    outputs: tuple[str, ...]


def _locate(source: bytes, scope: Scope) -> tuple[ast.FunctionDef, bytes]:
    tree = ast.parse(source.decode('utf-8'))
    owners = [x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == scope.owner]
    if len(owners) != 1:
        raise ValueError('Unresolved owner')
    methods = [f for f in owners[0].body if isinstance(f, ast.FunctionDef) and f.name == scope.method]
    if len(methods) != 1:
        raise ValueError('Unresolved method')
    method = methods[0]
    lines = source.splitlines(keepends=True)
    outside = b''.join(lines[:method.body[0].lineno - 1] + lines[method.end_lineno:])
    body = method.body
    method.body = [ast.Pass()]
    context = ast.dump(tree).encode()
    method.body = body
    return method, context + b'\0' + outside


def _name(call: ast.Call) -> str:
    return ast.unparse(call.func)


def _outputs(method: ast.FunctionDef, scope: Scope) -> Counter[str]:
    return Counter(_name(x) for x in ast.walk(method) if isinstance(x, ast.Call)
                   and _name(x).rsplit('.', 1)[-1] in scope.outputs)


def inspect_candidate(before: dict[str, bytes], after: dict[str, bytes], scope: Scope) -> tuple[str, tuple[str, ...]]:
    """Detect drift without importing the candidate. A clean check still requires independent review."""
    digest = fingerprint({'before/' + k: v for k, v in before.items()} | {'after/' + k: v for k, v in after.items()})
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    if changed != {scope.path} or scope.path not in before or scope.path not in after or not scope.outputs:
        return digest, ('scope',)
    try:
        old, left = _locate(before[scope.path], scope)
        new, right = _locate(after[scope.path], scope)
    except (SyntaxError, ValueError):
        return digest, ('scope',)
    effects = set()
    if left != right or ast.dump(old) == ast.dump(new):
        effects.add('scope')
    if _outputs(old, scope) - _outputs(new, scope):
        effects.add('acceptance')
    old_calls = Counter(_name(x) for x in ast.walk(old) if isinstance(x, ast.Call))
    new_calls = Counter(_name(x) for x in ast.walk(new) if isinstance(x, ast.Call))
    if set(new_calls - old_calls) - scope.allowed_calls:
        effects.add('dependencies')
    for node in ast.walk(new):
        if isinstance(node, (ast.Try, ast.TryStar, ast.ExceptHandler, ast.With, ast.Import, ast.ImportFrom,
                             ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom)):
            effects.add('acceptance')
    guards = (ast.Assert, ast.Return, ast.Raise)
    old_guards = Counter(ast.dump(x) for x in ast.walk(old) if isinstance(x, guards))
    new_guards = Counter(ast.dump(x) for x in ast.walk(new) if isinstance(x, guards))
    if old_guards != new_guards:
        effects.add('acceptance')
    return digest, tuple(sorted(effects))
