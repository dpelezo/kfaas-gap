"""Dry-run branch only: a stand-in model on localhost, so the paid path runs without spending."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ANSWER = json.dumps({"answer": "dry run", "document_ids": []})


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        reply = {
            "choices": [{"message": {"content": ANSWER}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": len(body) // 4, "completion_tokens": 5, "cost": 0.0},
            "model": "stand-in",
            "provider": "localhost",
        }
        raw = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format, *args):
        pass


ThreadingHTTPServer(("127.0.0.1", 9099), Handler).serve_forever()
