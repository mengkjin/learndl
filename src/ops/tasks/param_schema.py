"""Script parameter schema: YAML header merged with ``main`` signature defaults."""
from __future__ import annotations

import ast
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.proj.util.script.param_codec import default_value

from .script_header import ScriptHeader, ScriptParamInput

__all__ = ['ScriptParamSchema']


@dataclass
class ScriptParamSchema:
    """Ordered script parameters with merged default values."""

    script_path: Path
    params: list[ScriptParamInput]
    signature_defaults: dict[str, Any]
    signature_names: frozenset[str] = frozenset()

    @classmethod
    def from_source(cls, path: Path) -> ScriptParamSchema | None:
        """Read literal defaults without executing a script; None requests runtime fallback.

        Unknown decorators and computed defaults retain the callable-based path so
        their signature semantics are never guessed during parameter collection.
        """
        try:
            tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        except (OSError, UnicodeError, SyntaxError):
            return None
        mains = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main']
        if len(mains) != 1:
            return None
        main = mains[0]
        for decorator in main.decorator_list:
            if not (isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name)
                    and decorator.func.id in ('ScriptTool', 'checkpointed_script')):
                return None
        positional = [*main.args.posonlyargs, *main.args.args]
        pairs = list(zip(positional[len(positional) - len(main.args.defaults):], main.args.defaults))
        pairs.extend((arg, value) for arg, value in zip(main.args.kwonlyargs, main.args.kw_defaults)
                     if value is not None)
        try:
            defaults = {arg.arg: ast.literal_eval(value) for arg, value in pairs}
        except (ValueError, TypeError):
            return None
        header = ScriptHeader.read_from_file(path)
        names = frozenset(arg.arg for arg in (*positional, *main.args.kwonlyargs))
        return cls(path, header.get_param_inputs(), defaults, names)

    @classmethod
    def from_script(cls, path: Path, main: Callable[..., Any] | None = None) -> ScriptParamSchema:
        """Build schema from script YAML header and optional ``main`` callable."""
        header = ScriptHeader.read_from_file(path)
        params = header.get_param_inputs()
        signature_defaults: dict[str, Any] = {}
        names: set[str] = set()
        if main is not None:
            for name, parameter in inspect.signature(main).parameters.items():
                if parameter.kind in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL):
                    continue
                names.add(name)
                if parameter.default is not inspect.Parameter.empty:
                    signature_defaults[name] = parameter.default
        return cls(path, params, signature_defaults, frozenset(names))

    def effective_default(self, param: ScriptParamInput) -> Any:
        """Resolve the header default before the callable's default."""
        return default_value(param, self.sig_default(param.name))

    def sig_default(self, name: str) -> Any:
        """Return signature default for *name*, or ``inspect.Parameter.empty``."""
        if name in self.signature_defaults:
            return self.signature_defaults[name]
        return inspect.Parameter.empty
