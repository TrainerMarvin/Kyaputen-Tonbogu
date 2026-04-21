from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any


class DailyJsonLogger:
    def __init__(self, log_dir: str) -> None:
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

    def log(self, payload: dict[str, Any]) -> None:
        now = datetime.now(tz=timezone.utc)
        file_path = self._log_dir / f"{now.strftime('%Y-%m-%d')}.jsonl"
        row = {"logged_at": now.isoformat(), **payload}
        with self._lock:
            with file_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
