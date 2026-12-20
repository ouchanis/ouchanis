"""Append-only JSONL event log for dashboards and post-hoc analysis."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


class JsonlEventLogger:
    """Writes one JSON object per line. Safe no-op when path is None."""

    def __init__(self, path: Path | None):
        self.path = path
        self._f: Any = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(path, "w", encoding="utf-8")

    def emit(self, level: str, event: str, **data: Any) -> None:
        if self._f is None:
            return
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": level,
            "event": event,
            **data,
        }
        self._f.write(json.dumps(rec, default=str) + "\n")
        self._f.flush()

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None

    def __enter__(self) -> JsonlEventLogger:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows
