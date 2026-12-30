"""Shared browser assets and tab icon for Learndl Monitor services."""
from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from http.server import BaseHTTPRequestHandler
from io import BytesIO
from pathlib import Path

__all__ = ['PAGE_ASSETS', 'PANEL_RESIZE', 'monitor_favicon', 'serve_page_asset']

_ROOT = Path(__file__).parent
_FAVICON_PATH = '/monitor-favicon.png'
PANEL_RESIZE = _ROOT / 'panel_resize.js'
PAGE_ASSETS = {
    _FAVICON_PATH: (Path('icon.png'), 'image/png'),
    '/monitor-service-restart.js': (_ROOT / 'service_restart.js', 'text/javascript'),
    '/monitor-navigation.js': (_ROOT / 'navigation.js', 'text/javascript'),
    '/monitor-panel-resize.js': (PANEL_RESIZE, 'text/javascript'),
    '/monitor-warnings.js': (_ROOT / 'warning_bar.js', 'text/javascript'),
    '/monitor-toolbar.css': (_ROOT / 'toolbar.css', 'text/css'),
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


def serve_page_asset(
    handler: BaseHTTPRequestHandler, path: str, assets: Mapping[str, tuple[Path, str]] = PAGE_ASSETS,
) -> None:
    """Serve only explicitly registered asset URLs and reload their bytes on each request."""
    filename, mime = assets[path]
    favicon = path == _FAVICON_PATH
    content = monitor_favicon() if favicon else filename.read_bytes()
    handler.send_response(200)
    handler.send_header('Content-Type', mime if favicon else mime + '; charset=utf-8')
    handler.send_header('Content-Length', str(len(content)))
    handler.send_header('Cache-Control', 'no-store')
    handler.end_headers()
    handler.wfile.write(content)
