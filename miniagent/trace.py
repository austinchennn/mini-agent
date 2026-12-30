"""执行 trace：每个事件一行 JSON，既留在内存里随结果返回，也追加写到文件。"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path


class Tracer:
    def __init__(self, path: Path | None = None) -> None:
        self.trace_id = uuid.uuid4().hex[:8]  # 一次 run 一个 id，用来在文件里把同一次请求的事件串起来
        self.events: list[dict] = []
        self._path = path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **fields) -> None:
        record = {"ts": round(time.time(), 3), "trace_id": self.trace_id, "event": event, **fields}
        self.events.append(record)
        if self._path is not None:
            # 每条事件立刻追加落盘：就算后面崩了，崩之前发生过什么也查得到。
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
