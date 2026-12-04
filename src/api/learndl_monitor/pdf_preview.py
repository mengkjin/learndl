"""Serve the pinned, offline PDF.js distribution to the model preview page."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler
from pathlib import Path
from zipfile import ZipFile

__all__ = ['serve_pdf_asset']

_PACKAGE = Path(__file__).with_name('pdfjs-5.7.284.zip')
_TYPES = {'.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm'}


def serve_pdf_asset(handler: BaseHTTPRequestHandler, member: str) -> None:
    with ZipFile(_PACKAGE) as bundle:
        try:
            content = bundle.read(member)
        except KeyError:
            handler.send_error(404)
            return
    handler.send_response(200)
    handler.send_header('Content-Type', _TYPES.get(Path(member).suffix, 'application/octet-stream'))
    handler.send_header('Content-Length', str(len(content)))
    handler.send_header('X-Content-Type-Options', 'nosniff')
    handler.send_header('Cache-Control', 'private, max-age=86400')
    handler.end_headers()
    handler.wfile.write(content)
