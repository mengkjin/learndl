"""Shared browser assets and tab icon for Learndl Monitor services."""
from __future__ import annotations

from functools import cache
from http.server import BaseHTTPRequestHandler
from io import BytesIO
from pathlib import Path

__all__ = ['PAGE_ASSETS', 'monitor_favicon', 'serve_page_asset']

_FAVICON_PATH = '/monitor-favicon.png'
PAGE_ASSETS = {
    _FAVICON_PATH: ('icon.png', 'image/png'),
    '/monitor-service-restart.js': ('service_restart.js', 'text/javascript'),
    '/monitor-navigation.js': ('navigation.js', 'text/javascript'),
    '/monitor-panel-resize.js': ('panel_resize.js', 'text/javascript'),
    '/monitor-warnings.js': ('warning_bar.js', 'text/javascript'),
    '/monitor-toolbar.css': ('toolbar.css', 'text/css'),
    '/monitor-pdf-reader.mjs': ('pdf_reader.mjs', 'text/javascript'),
    '/monitor-compare-view.js': ('compare_view.js', 'text/javascript'),
    '/monitor-compare-view.css': ('compare_view.css', 'text/css'),
    '/monitor-storage-view.js': ('storage_view.js', 'text/javascript'),
    '/monitor-archive-instances.js': ('archive/instances.js', 'text/javascript'),
    '/monitor-archive-remote-research.js': ('archive/remote_research.js', 'text/javascript'),
    '/monitor-archive-project-status.js': ('archive/project_status.js', 'text/javascript'),
    '/monitor-archive-watchdog-pause.js': ('archive/watchdog_pause.js', 'text/javascript'),
    '/monitor-archive-watchdog-status.js': ('archive/watchdog_status.js', 'text/javascript'),
    '/monitor-archive-settings.js': ('archive/settings.js', 'text/javascript'),
    '/monitor-project-archive.js': ('project_archive.js', 'text/javascript'),
    '/monitor-artifact-library.js': ('artifact_library.js', 'text/javascript'),
    '/monitor-artifact-library.css': ('artifact_library.css', 'text/css'),
}


@cache
def monitor_favicon() -> bytes:
    """Encode the existing Learndl icon at browser-tab size."""
    from PIL import Image
    from src.proj.env.path import PATH

    size = 64
    with Image.open(PATH.template / 'img' / PAGE_ASSETS[_FAVICON_PATH][0]) as source:
        source.thumbnail((size, size), Image.Resampling.LANCZOS)
        icon = Image.new('RGBA', (size, size))
        icon.paste(source, ((size - source.width) // 2, (size - source.height) // 2))
    with BytesIO() as output:
        icon.save(output, format='PNG', optimize=True)
        return output.getvalue()


def serve_page_asset(handler: BaseHTTPRequestHandler, path: str) -> None:
    filename, mime = PAGE_ASSETS[path]
    favicon = path == _FAVICON_PATH
    content = monitor_favicon() if favicon else (Path(__file__).parent / filename).read_bytes()
    handler.send_response(200)
    handler.send_header('Content-Type', mime if favicon else mime + '; charset=utf-8')
    handler.send_header('Content-Length', str(len(content)))
    handler.send_header('Cache-Control', 'no-store')
    handler.end_headers()
    handler.wfile.write(content)
