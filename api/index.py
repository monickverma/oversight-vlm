"""Vercel serverless entrypoint for the OversightVLM FastAPI dashboard."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"

for _p in (str(ROOT_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from web.server import app  # noqa: E402

if os.environ.get("VERCEL"):
    app.state.reviews_path = Path("/tmp/review_notes.jsonl")
