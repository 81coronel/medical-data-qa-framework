# -*- coding: utf-8 -*-
"""Reference client for a source-grounded QA service.

Usage:
    python client.py "your question" [--public]

Configuration is read from environment variables — no secrets in the repo:
    QA_ENDPOINT   base URL of the QA service
    QA_TOKEN      (optional) token for the internal view

With --public, the client requests the P-only (public) view and does NOT send
any token. Without it, the token is sent to request the full view — only do
this against a service you are authorized to query at that level.

Output: answer + list of contributing sources (traceability).
"""
import json
import os
import sys
import urllib.parse
import urllib.request

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    public = "--public" in sys.argv
    if not args:
        print(__doc__)
        return 1

    endpoint = os.environ.get("QA_ENDPOINT", "").rstrip("/")
    token = os.environ.get("QA_TOKEN", "")
    if not endpoint:
        print("!! QA_ENDPOINT is not set. See the usage note above.")
        return 2

    question = " ".join(args)
    url = endpoint + "/api/ask?q=" + urllib.parse.quote(question)
    if not public and token:
        url += "&token=" + urllib.parse.quote(token)

    try:
        with urllib.request.urlopen(url, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print("!! Request failed: %s" % str(exc)[:160])
        print("   Check QA_ENDPOINT and that the service is reachable.")
        return 3

    print("[mode] %s%s" % (data.get("mode", "?"), " (public view)" if public else ""))
    print("[answer] %s" % (data.get("answer") or "").strip())
    hits = data.get("hits") or []
    if hits:
        print("[sources]")
        for hit in hits:
            kind = hit.get("kind", "?")
            vis = hit.get("vis", "?")
            title = (hit.get("title") or "")[:72]
            print("  - [%s|%s] %s" % (kind, vis, title))
    return 0


if __name__ == "__main__":
    sys.exit(main())
