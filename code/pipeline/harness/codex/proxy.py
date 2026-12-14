#!/usr/bin/env python3
"""Local OpenRouter inject proxy: pin official providers + stable session_id.

Codex points at http://127.0.0.1:<port>/api/v1
This proxy forwards to https://openrouter.ai/api/v1 via mihomo (7897 by default),
injecting provider.only / allow_fallbacks and session_id into JSON bodies.

Optional per-model `cache_control` in provider_pins.json (Anthropic needs this
explicitly; other models omit it and are unchanged).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS_PATH = HERE / "provider_pins.json"
EFFORT_BY_KEY_PATH = HERE / "effort_by_key.json"
UPSTREAM = "https://openrouter.ai"


def load_pins() -> dict:
    return json.loads(PINS_PATH.read_text())


def load_effort_by_key() -> dict[str, str]:
    if not EFFORT_BY_KEY_PATH.is_file():
        return {}
    try:
        data = json.loads(EFFORT_BY_KEY_PATH.read_text())
    except json.JSONDecodeError:
        return {}
    raw = data.get("prefixes") or {}
    return {str(k).lower(): str(v).lower() for k, v in raw.items()}


def effort_from_auth(headers: dict, effort_map: dict[str, str]) -> str | None:
    """Map Authorization bearer key prefix → reasoning effort (medium/low/...)."""
    auth = headers.get("Authorization") or headers.get("authorization") or ""
    if not auth.lower().startswith("bearer "):
        return None
    token = auth.split(None, 1)[1].strip()
    # sk-or-v1-<hex>...
    core = token
    if core.startswith("sk-or-v1-"):
        core = core[len("sk-or-v1-") :]
    for n in (16, 12, 8):
        if len(core) >= n and core[:n].lower() in effort_map:
            return effort_map[core[:n].lower()]
    return None


def pin_for_model(pins: dict, model: str | None) -> dict | None:
    if not model:
        return None
    models = pins.get("models") or {}
    # exact short name or full slug
    if model in models:
        return models[model]
    for short, cfg in models.items():
        if cfg.get("slug") == model:
            return cfg
    return None


class Handler(BaseHTTPRequestHandler):
    pins: dict = {}
    effort_by_key: dict[str, str] = {}
    upstream_proxy: str | None = None
    api_key_fallback: str | None = None

    def log_message(self, fmt: str, *args) -> None:  # quieter
        sys.stderr.write("[or-proxy] " + (fmt % args) + "\n")

    def _read_body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n > 0 else b""

    def _forward(self, method: str) -> None:
        path = self.path
        body = self._read_body() if method in ("POST", "PUT", "PATCH") else b""
        headers = {
            k: v
            for k, v in self.headers.items()
            if k.lower() not in ("host", "content-length", "transfer-encoding", "connection")
        }
        if "Authorization" not in headers and self.api_key_fallback:
            headers["Authorization"] = f"Bearer {self.api_key_fallback}"

        if body and self.headers.get("Content-Type", "").startswith("application/json"):
            try:
                payload = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                model = payload.get("model")
                cfg = pin_for_model(self.pins, model)
                defaults = self.pins.get("defaults") or {}
                if cfg:
                    only = cfg.get("only") or []
                    payload["provider"] = {
                        "only": only,
                        "allow_fallbacks": bool(defaults.get("allow_fallbacks", False)),
                    }
                    # Prefer client-provided session; else derive from env + model.
                    if not payload.get("session_id"):
                        case = os.environ.get("WHITEBOX_CASE", "nocase")
                        mode = os.environ.get("WHITEBOX_MODE", "agent")
                        short = next(
                            (k for k, v in (self.pins.get("models") or {}).items() if v.get("slug") == model or k == model),
                            model or "model",
                        )
                        payload["session_id"] = f"wb-{short}-{mode}-{case}"[:256]
                    # Reasoning effort (certainty order):
                    # 1) API-key prefix map (effort_by_key.json) — forces medium/low slots
                    # 2) already in body from Codex
                    # 3) per-model pin / defaults (usually high)
                    forced = effort_from_auth(headers, self.effort_by_key)
                    if forced:
                        payload["reasoning"] = {"effort": forced}
                    elif "reasoning" not in payload:
                        effort = cfg.get("reasoning_effort") or defaults.get("reasoning_effort")
                        if effort:
                            payload["reasoning"] = {"effort": effort}
                    # Anthropic prompt cache: only when model pin sets cache_control
                    # (e.g. claude-opus-5.5). Do not invent a default for other models.
                    if cfg.get("cache_control") is not None and "cache_control" not in payload:
                        payload["cache_control"] = cfg["cache_control"]
                    body = json.dumps(payload).encode("utf-8")
                    headers["Content-Type"] = "application/json"
                    if forced or payload.get("reasoning"):
                        eff = (payload.get("reasoning") or {}).get("effort")
                        sys.stderr.write(
                            f"[or-proxy] model={model} reasoning.effort={eff}"
                            f"{' (forced-by-key)' if forced else ''}\n"
                        )

        url = UPSTREAM + path
        handlers = []
        if self.upstream_proxy:
            handlers.append(
                urllib.request.ProxyHandler(
                    {"http": self.upstream_proxy, "https": self.upstream_proxy}
                )
            )
        opener = urllib.request.build_opener(*handlers)
        req = urllib.request.Request(url, data=body if method != "GET" else None, headers=headers, method=method)
        try:
            with opener.open(req, timeout=600) as resp:
                data = resp.read()
                self.send_response(resp.status)
                for k, v in resp.headers.items():
                    lk = k.lower()
                    if lk in ("transfer-encoding", "connection", "content-encoding"):
                        continue
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        except urllib.error.HTTPError as e:
            data = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as e:  # noqa: BLE001
            msg = json.dumps({"error": {"message": f"proxy_forward_failed: {type(e).__name__}: {e}"}}).encode()
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)

    def do_GET(self) -> None:  # noqa: N802
        self._forward("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._forward("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._forward("PUT")

    def do_DELETE(self) -> None:  # noqa: N802
        self._forward("DELETE")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._forward("OPTIONS")


def wait_port(host: str, port: int, timeout: float = 15.0) -> bool:
    import time

    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with socket.create_connection((host, port), 0.5):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--pins", type=Path, default=PINS_PATH)
    ap.add_argument(
        "--upstream-proxy",
        default=os.environ.get("HTTPS_PROXY")
        or os.environ.get("HTTP_PROXY")
        or "http://127.0.0.1:7897",
    )
    args = ap.parse_args()

    Handler.pins = json.loads(args.pins.read_text())
    Handler.effort_by_key = load_effort_by_key()
    Handler.upstream_proxy = args.upstream_proxy
    Handler.api_key_fallback = os.environ.get("OPENROUTER_API_KEY")

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(
        json.dumps(
            {
                "event": "openrouter_proxy_start",
                "listen": f"http://{args.host}:{args.port}",
                "upstream": UPSTREAM,
                "via_proxy": args.upstream_proxy,
                "pins": str(args.pins),
                "effort_by_key": Handler.effort_by_key,
            }
        ),
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
