"""Validate final-input expressions and model references without opening a build."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Self

import numpy as np

from src.res.algo import AlgoModule
from src.shared.numeric.linear import linear_weights

__all__ = ['FinalSourceSpec', 'final_weights', 'parse_model_source']

_REFERENCE = re.compile(
    r'(?:(st)@)?(?:(nn|boost)@)?([A-Za-z][A-Za-z0-9_]*)@'
    r'([A-Za-z0-9_][A-Za-z0-9_.-]*)(?:@([1-9][0-9]*))?'
    r'(?:@(0|[1-9][0-9]*)@(best|last|swalast|swabest))?'
)


def parse_model_source(reference: str):
    """module@name[@directory_index][@model_num@submodel]; defaults are 1, 0, best."""
    match = _REFERENCE.fullmatch(reference) if isinstance(reference, str) else None
    if match is None:
        raise ValueError(f'Invalid model source {reference!r}; expected '
                         'module@model_name[@directory_index][@model_num@submodel] '
                         '(directory_index >= 1, default 1; model_num >= 0, default 0; '
                         'submodel best/last/swalast/swabest, default best)')
    short_test, declared_type, module, name, index, number, submodel = match.groups()
    number = number or '0'
    submodel = submodel or 'best'
    module_type = AlgoModule.module_type(module, raise_error=False)
    if module_type not in ('nn', 'boost') or (declared_type and declared_type != module_type):
        raise ValueError(f'Invalid or mismatched source model module: {reference}')
    return short_test, module_type, module, name, int(index or 1), int(number), submodel


def final_weights(value, size: int) -> np.ndarray:
    if not (isinstance(value, str) and value == 'equal') and not isinstance(value, (list, tuple)):
        raise ValueError('input.final.weights must be equal or a numeric vector')
    return linear_weights(value, size)


@dataclass(frozen=True)
class FinalSourceSpec:
    kind: str
    reference: str
    column: str | None = None

    @property
    def expression(self):
        return f'{self.kind}@{self.reference}' + (f'@{self.column}' if self.column else '')

    @classmethod
    def parse(cls, text: str) -> Self:
        if not isinstance(text, str) or '@' not in text:
            raise ValueError(f'Invalid final source: {text!r}')
        kind, reference = text.split('@', 1)
        if kind not in ('pred', 'factor', 'model_pred') or not reference:
            raise ValueError(f'Invalid final source: {text!r}')
        column = None
        if kind == 'model_pred':
            parts = reference.rsplit('@', 1)
            if len(parts) == 2 and re.fullmatch(r'pred\.\d+', parts[1]):
                reference, column = parts
            parse_model_source(reference)  # syntax only; resolve files when loading
        elif not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]*' if kind == 'pred' else r'[A-Za-z0-9_][A-Za-z0-9_.-]*', reference):
            raise ValueError(f'Invalid {kind} name: {reference}')
        return cls(kind, reference, column)
