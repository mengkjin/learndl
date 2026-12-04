"""Check fresh-browser console entry and same-origin authentication boundaries."""
from __future__ import annotations

from io import BytesIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.api.learndl_monitor import __main__ as console

__all__ = []


class ConsoleEntryTest(unittest.TestCase):
    def test_archive_entry_stop_page_and_authenticated_bridge(self):
        handlers = []

        class Server:
            def __init__(self, address, handler):
                handlers.append(handler)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def serve_forever(self):
                pass

        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(console, 'STATE', Path(temporary)), \
                patch.object(console, 'ThreadingHTTPServer', Server), \
                patch.object(console, 'Manager') as manager, \
                patch.object(console.secrets, 'token_urlsafe', return_value='fresh-token'), \
                patch('sys.argv', ['monitor', '--serve']):
            console.main()

        def request(path, headers):
            handler = object.__new__(handlers[0])
            handler.path = path
            handler.headers = headers
            handler.wfile = BytesIO()
            handler.send_response = MagicMock()
            handler.send_header = MagicMock()
            handler.end_headers = MagicMock()
            handler.send_error = MagicMock()
            handler.do_GET()
            return handler

        local = {'Host': '127.0.0.1:8500'}
        manager.return_value.snapshot.return_value = {'state': 'running'}
        request('/?lang=en', local).send_header.assert_any_call('Location', 'http://127.0.0.1:8505/?lang=en')
        request('/?recovery=1&lang=en', local).send_header.assert_any_call('Location', 'http://127.0.0.1:8505/?lang=en')
        manager.return_value.snapshot.side_effect = [{'state': 'stopped'}, {'state': 'unavailable', 'error': '<broken>'}]
        failure = request('/?lang=en', local)
        failure.send_response.assert_called_once_with(503)
        self.assertIn(b'Project Archive could not start.', failure.wfile.getvalue())
        self.assertIn(b'&lt;broken&gt;', failure.wfile.getvalue())
        manager.return_value.submit.assert_called_once_with('experiments', 'start', None)
        manager.return_value.snapshot.side_effect = [{'state': 'stopped'}, {'state': 'running'}]
        forwarded = {**local, 'X-Forwarded-Host': 'mac.example.ts.net', 'X-Forwarded-Proto': 'https'}
        connecting = request('/?lang=en', forwarded)
        connecting.send_response.assert_called_once_with(200)
        self.assertIn(b'https://mac.example.ts.net:8505/?lang=en', connecting.wfile.getvalue())
        self.assertIn(b'data-wait-route="true"', connecting.wfile.getvalue())

        manager.return_value.submit.reset_mock()
        manager.return_value.snapshot.side_effect = None
        identity = {'pid': 871, 'created': 1234.125}
        manager.return_value.snapshot.return_value = {**identity, 'state': 'starting'}
        startup = request('/?lang=en', local).wfile.getvalue()
        self.assertIn(b'href="/?lang=en&amp;recovery=1"', startup)
        self.assertIn(b'http-equiv="refresh"', startup)
        for state, url in [('starting', '/?recovery=1&lang=en'), ('unavailable', '/?lang=en')]:
            with self.subTest(state=state):
                manager.return_value.snapshot.return_value = {**identity, 'state': state}
                recovery = request(url, local).wfile.getvalue()
                self.assertIn(b'button id="recover-archive" data-pid="871" data-created="1234.125"', recovery)
                self.assertIn(b'data-token="fresh-token"', recovery)
                self.assertNotIn(b'http-equiv="refresh"', recovery)
                guest = request(url, forwarded).wfile.getvalue()
                self.assertNotIn(b'button id="recover-archive"', guest)
                self.assertNotIn(b'fresh-token', guest)
        manager.return_value.submit.assert_not_called()
        manager.return_value.snapshot.side_effect = [{'state': 'stopping'}, {'state': 'stopped'}]
        waiting = request('/stopped?lang=en', local)
        self.assertIn(b'http-equiv="refresh"', waiting.wfile.getvalue())
        stopped = request('/stopped?lang=en', local)
        stopped.send_response.assert_called_once_with(200)
        self.assertIn(b'Project Archive has stopped.', stopped.wfile.getvalue())
        self.assertIn(b'href="/?lang=en"', stopped.wfile.getvalue())
        self.assertNotIn(b'http-equiv="refresh"', stopped.wfile.getvalue())
        self.assertNotIn(b'console-catalog', stopped.wfile.getvalue())
        manager.return_value.submit.assert_not_called()

        bridge = request('/service-restart', local)
        bridge.send_response.assert_called_once_with(200)
        self.assertIn(b'content="fresh-token"', bridge.wfile.getvalue())
        bridge.send_header.assert_any_call('Cache-Control', 'no-store')
        wrong_host = request('/', {'Host': 'attacker.example:8500'})
        wrong_host.send_error.assert_called_once_with(403)
        wrong_origin = request('/', {'Host': '127.0.0.1:8500', 'Origin': 'http://attacker.example'})
        wrong_origin.send_error.assert_called_once_with(403)
        missing_token = request('/api/services', {'Host': '127.0.0.1:8500'})
        missing_token.send_response.assert_called_once_with(403)
        self.assertIn(b'Session expired', missing_token.wfile.getvalue())


if __name__ == '__main__':
    unittest.main()
