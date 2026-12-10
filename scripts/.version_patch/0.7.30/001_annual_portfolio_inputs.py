# coding: utf-8
# author: Release maintainer
# date: 2026-12-10
# description: Build annual portfolio inputs and remove retired snapshots
# content: Publish and verify the replacement from local daily data, then remove the old shared cache.
# email: False
# mode: os

from __future__ import annotations

import shutil

from src.proj import Logger, PATH
from src.res.factor.fmp import annual_inputs


def _legacy():
    return PATH.interim / 'training_analysis_snapshot'


def _verified():
    try:
        return annual_inputs.verify()
    except (OSError, ValueError):
        return False


def apply(ctx):
    legacy = _legacy()
    if legacy.is_symlink():
        raise ValueError(f'Refusing to remove a linked legacy snapshot directory: {legacy}')
    if not annual_inputs.available_dates():
        if legacy.exists():
            raise ValueError('Daily data is unavailable. Restore access before migrating the legacy snapshot.')
        Logger.info('Annual portfolio input migration skipped: no local daily data or legacy snapshot')
        return

    Logger.info('Building and verifying annual portfolio inputs from local daily data')
    if not _verified():
        annual_inputs.rebuild()
        if not _verified():
            raise ValueError('Annual portfolio input verification failed; legacy snapshot preserved')

    if legacy.exists():
        Logger.info(f'Removing retired shared analysis snapshots: {legacy}')
        shutil.rmtree(legacy)
    Logger.info('Annual portfolio inputs verified and legacy snapshots removed')


def verify(ctx):
    return not _legacy().exists() and _verified()
