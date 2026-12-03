"""HTTP API for ServeGate, built on http.server only.

Endpoints:
  POST /v1/run                      {client_id, task, text}
  GET  /v1/clients/{id}/usage
  GET  /audit  (?client_id=...)
  GET  /health
"""
from __future__ import annotations

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from .gateway import Gateway, GatewayError, BudgetExhaustedError, GuardrailError

_USAGE_RE = re.compile(r"^/v1/clients/([^/]+)/usage$")


def make_handler(gateway: Gateway):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep test output clean
            pass

        def _send(self, status: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                return self._send(200, {
                    "status": "ok",
                    "providers": sorted(gateway.providers),
                    "tasks": sorted(gateway._routes),
                })
            if parsed.path == "/audit":
                qs = parse_qs(parsed.query)
                entries = gateway.audit
                if "client_id" in qs:
                    cid = qs["client_id"][0]
                    entries = [e for e in entries if e["client_id"] == cid]
                return self._send(200, {"count": len(entries),
                                        "entries": entries})
            m = _USAGE_RE.match(parsed.path)
            if m:
                return self._send(200, gateway.usage(m.group(1)))
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/v1/run":
                return self._send(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, json.JSONDecodeError):
                return self._send(400, {"error": "invalid JSON body"})
            text = payload.get("text", payload.get("input", ""))
            try:
                result = gateway.run(payload.get("client_id", ""),
                                     payload.get("task", ""), text)
            except BudgetExhaustedError as exc:
                return self._send(429, {"error": str(exc), "reason": "budget_exhausted"})
            except GuardrailError as exc:
                return self._send(400, {"error": str(exc), "reason": "guardrail"})
            except GatewayError as exc:
                return self._send(exc.status, {"error": str(exc)})
            return self._send(200, result)

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8080,
          gateway: Gateway | None = None) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(gateway or Gateway()))


if __name__ == "__main__":
    srv = serve()
    print(f"ServeGate listening on http://{srv.server_address[0]}:{srv.server_address[1]}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
