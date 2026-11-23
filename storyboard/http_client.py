"""Small HTTPS client for provider APIs (JSON and multipart), built on urllib."""
from __future__ import annotations

import json
import uuid
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

USER_AGENT = "ScriptBox/1.0"


class HttpError(RuntimeError):
    def __init__(self, status: int, message: str, body: bytes = b""):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.body = body

    def json(self) -> dict[str, Any]:
        try:
            value = json.loads(self.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {}
        return value if isinstance(value, dict) else {}


@dataclass
class HttpResponse:
    status: int
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)

    def json(self) -> dict[str, Any]:
        value = json.loads(self.body.decode("utf-8")) if self.body else {}
        return value if isinstance(value, dict) else {"data": value}


@dataclass
class FilePart:
    field: str
    filename: str
    content_type: str
    data: bytes


def encode_multipart(fields: dict[str, Any], files: list[FilePart]) -> tuple[bytes, str]:
    boundary = "----scriptbox" + uuid.uuid4().hex
    out = bytearray()
    for name, value in fields.items():
        if value is None:
            continue
        text = json.dumps(value) if isinstance(value, (dict, list)) else (
            ("true" if value else "false") if isinstance(value, bool) else str(value)
        )
        out += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n".encode()
        out += text.encode("utf-8") + b"\r\n"
    for part in files:
        safe_name = part.filename.replace('"', "").replace("\r", "").replace("\n", "")
        out += (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{part.field}\"; "
            f"filename=\"{safe_name}\"\r\nContent-Type: {part.content_type}\r\n\r\n"
        ).encode()
        out += part.data + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def _require_https(url: str) -> None:
    if urlparse(url).scheme != "https":
        raise ValueError("Provider URLs must use https.")


def send(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 120.0,
    max_bytes: int = 512 * 1024 * 1024,
) -> HttpResponse:
    """One HTTPS request; raises HttpError on non-2xx. Tests patch this function."""
    _require_https(url)
    req = urllib.request.Request(url, data=body, method=method.upper())
    req.add_header("User-Agent", USER_AGENT)
    for key, value in (headers or {}).items():
        req.add_header(key, value)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - https enforced above
            data = resp.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise HttpError(resp.status, "response too large")
            return HttpResponse(resp.status, data, {k.lower(): v for k, v in resp.headers.items()})
    except urllib.error.HTTPError as exc:
        payload = exc.read(65536) if exc.fp else b""
        raise HttpError(exc.code, exc.reason or "request failed", payload) from None
    except urllib.error.URLError as exc:
        raise HttpError(0, f"network error: {exc.reason}") from None


def request_json(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    hdrs = {"Accept": "application/json", **(headers or {})}
    body = None
    if payload is not None:
        hdrs["Content-Type"] = "application/json"
        body = json.dumps(payload).encode("utf-8")
    return send(method, url, headers=hdrs, body=body, timeout=timeout).json()


def request_multipart(
    url: str,
    *,
    fields: dict[str, Any],
    files: list[FilePart],
    headers: dict[str, str] | None = None,
    timeout: float = 300.0,
) -> HttpResponse:
    body, content_type = encode_multipart(fields, files)
    hdrs = {**(headers or {}), "Content-Type": content_type}
    return send("POST", url, headers=hdrs, body=body, timeout=timeout)
