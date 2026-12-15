"""Inspect explicit keyword names without loading endpoint metadata."""
from __future__ import annotations

import inspect
from typing import Any

__all__ = ['explicit_signature_parameters', 'filter_kwargs_explicit_only']


def explicit_signature_parameters(sig : inspect.Signature) -> dict[str , inspect.Parameter]:
    """Drop VAR_POSITIONAL and VAR_KEYWORD parameters (``*args`` / ``**kwargs``)."""
    return {
        n: p
        for n , p in sig.parameters.items()
        if p.kind not in (inspect.Parameter.VAR_POSITIONAL , inspect.Parameter.VAR_KEYWORD)
    }

def filter_kwargs_explicit_only(sig : inspect.Signature , kwargs : dict[str, Any]) -> dict[str, Any]:
    """Keep only keys that map to explicit (non var-*) parameters."""
    explicit = explicit_signature_parameters(sig)
    return {k: v for k , v in kwargs.items() if k in explicit}
