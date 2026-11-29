"""Convenience entry point so `uvicorn app.main:app --reload` works from the repo root."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src/ and repo root are in sys.path regardless of how uvicorn is invoked
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from backend.main import app, create_app

__all__ = ["app", "create_app"]
