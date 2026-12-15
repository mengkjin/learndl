"""Compatibility import for saved DirectCall launch commands."""
from __future__ import annotations

from importlib import import_module
import sys

from src.api.cli.launcher import DirectCallHub as DirectCallHub

__all__ = ['DirectCallHub']

sys.modules[__name__] = import_module('src.api.cli.launcher')
