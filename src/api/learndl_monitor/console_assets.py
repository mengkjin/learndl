"""Extend shared monitor URLs with the console and archive pages' own assets."""
from __future__ import annotations

from pathlib import Path

from src.api.web.page_assets import PAGE_ASSETS

__all__ = ['CONSOLE_ASSETS']

_ROOT = Path(__file__).parent
CONSOLE_ASSETS = {
    **PAGE_ASSETS,
    '/monitor-pdf-reader.mjs': (_ROOT / 'pdf_reader.mjs', 'text/javascript'),
    '/monitor-compare-view.js': (_ROOT / 'compare_view.js', 'text/javascript'),
    '/monitor-compare-view.css': (_ROOT / 'compare_view.css', 'text/css'),
    '/monitor-storage-view.js': (_ROOT / 'storage_view.js', 'text/javascript'),
    '/monitor-archive-instances.js': (_ROOT / 'archive/instances.js', 'text/javascript'),
    '/monitor-archive-remote-research.js': (_ROOT / 'archive/remote_research.js', 'text/javascript'),
    '/monitor-archive-project-status.js': (_ROOT / 'archive/project_status.js', 'text/javascript'),
    '/monitor-archive-watchdog-pause.js': (_ROOT / 'archive/watchdog_pause.js', 'text/javascript'),
    '/monitor-archive-watchdog-status.js': (_ROOT / 'archive/watchdog_status.js', 'text/javascript'),
    '/monitor-archive-settings.js': (_ROOT / 'archive/settings.js', 'text/javascript'),
    '/monitor-project-archive.js': (_ROOT / 'project_archive.js', 'text/javascript'),
    '/monitor-artifact-library.js': (_ROOT / 'artifact_library.js', 'text/javascript'),
    '/monitor-artifact-library.css': (_ROOT / 'artifact_library.css', 'text/css'),
}
