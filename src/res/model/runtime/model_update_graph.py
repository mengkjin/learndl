"""Compatibility alias for src.res.model.workflow.model_update_graph."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.workflow.model_update_graph import (
        UpdateGraph as UpdateGraph,
        scan_graph as scan_graph,
        collect_dependencies as collect_dependencies,
        resolve_dependencies as resolve_dependencies,
        dependency_roots as dependency_roots,
    )

from src.res.model.workflow import model_update_graph as _implementation

__all__ = ['UpdateGraph', 'scan_graph', 'collect_dependencies', 'resolve_dependencies', 'dependency_roots']

sys.modules[__name__] = _implementation
