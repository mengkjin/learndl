# coding: utf-8
# author: Learndl
# date: 2026-12-29
# description: Normalize host-local business tables to explicit columns.
# content: Inventory, back up, migrate and verify legacy business tables.
# email: False
# mode: os
"""Apply and verify the host's physical business table migration."""
from __future__ import annotations

from src.ops.version_patch import Context, load_patch_support
from src.proj.env import PATH

__all__ = ['apply', 'verify']


def apply(ctx: Context) -> None:
    load_patch_support('0.8.20', 'flat_tables', root=ctx.root).apply(PATH.data, ctx)


def verify(ctx: Context) -> bool:
    return load_patch_support('0.8.20', 'flat_tables', root=ctx.root).verify(PATH.data, ctx)
