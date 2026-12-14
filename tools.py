"""The agent's two tools.

Both raise on failure on purpose: the exception is what the wrapper in
telemetry.tool_span() turns into an error-status span. A tool that quietly
returned {"ok": false} would leave the Sentry Tool Errors widget empty.

Code written 2026-12-11 during the DEV x Sentry Agent Tracing Challenge entry
period, by AI agents, under the owner's direction.
"""

import json
import os
import re
import time

import httpx

UA = "deadlink-doctor/0.1 (+https://github.com/Miniswarm/sentry-entry-deadlink-doctor)"
TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)
REPORT_DIR = "reports"


class HTTPStatus(Exception):
    """A 4xx/5xx response. Raised so the span carries status=error + the code."""

    def __init__(self, status, url):
        super(HTTPStatus, self).__init__("HTTP %s for %s" % (status, url))
        self.status = int(status)
        self.url = url


def fetch_url(url, timeout_s=None, include_text=False, max_body_chars=0):
    """Fetch one URL and return a small dict.

    timeout_s=None means no timeout of our own (httpx default 5 s would still
    apply, so v0 passes 30.0 explicitly). include_text=True is the v0 mistake:
    up to max_body_chars of raw HTML goes back to the model.
    """
    t0 = time.monotonic()
    kwargs = {"follow_redirects": True, "headers": {"User-Agent": UA}}
    kwargs["timeout"] = 30.0 if timeout_s is None else float(timeout_s)
    with httpx.Client(**kwargs) as client:
        resp = client.get(url)
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    body = resp.text or ""
    if resp.status_code >= 400:
        raise HTTPStatus(resp.status_code, url)
    match = TITLE_RE.search(body)
    out = {
        "status": int(resp.status_code),
        "elapsed_ms": elapsed_ms,
        "title": (match.group(1).strip()[:120] if match else ""),
        "bytes": len(body.encode("utf-8", "ignore")),
    }
    if include_text and max_body_chars:
        out["text"] = body[: int(max_body_chars)]
    return out


def write_report(path, rows):
    """Write the audit ledger as JSON under reports/."""
    os.makedirs(REPORT_DIR, exist_ok=True)
    name = os.path.basename(str(path or "report.json")) or "report.json"
    full = os.path.join(REPORT_DIR, name)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rows": rows,
    }
    with open(full, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return {"ok": True, "path": full, "rows": len(rows)}