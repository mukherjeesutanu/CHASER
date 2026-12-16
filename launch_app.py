#!/usr/bin/env python3
"""Launch the CholHotspot-pLM interactive Web App."""

import argparse
import os
import sys
import threading
import time
import webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import uvicorn


def main():
    ap = argparse.ArgumentParser(description="Launch CHASER Web Interface (CHolesterol Affinity Site Estimation from Representations)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; use 0.0.0.0 for LAN)")
    ap.add_argument("--port", type=int, default=7860, help="Port (default: 7860)")
    ap.add_argument("--open", action="store_true", help="Automatically open default web browser")
    args = ap.parse_args()

    url = f"http://{ '127.0.0.1' if args.host == '0.0.0.0' else args.host }:{args.port}"
    print(f"\n  CHASER Web App running at: {url}\n")
    if args.open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run("app.server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
