"""Session：一个对话窗口的全部状态；SessionStore：按 user/session 隔离并落盘。"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

# 只允许字母数字（含中文）、下划线、连字符：id 会拼进文件路径，必须挡住 "../" 这类路径穿越。
_ID_PATTERN = re.compile(r"^[\w-]{1,64}$")


@dataclass
class Message:
    """对话历史里的一条记录。存的是结构化事实，发给 LLM 时再由 ContextManager 渲染成文本。"""

    kind: str  # user | tool_call | tool_result | final
    turn: int  # 属于第几轮用户提问；压缩时按轮切分，保证 tool_call 和 tool_result 不被拆开
    content: str = ""  # user 的输入 / tool_result 的结果 / final 的回答
    thought: str = ""  # tool_call、final 时模型的思考
    tool: str = ""  # tool_call、tool_result 的工具名
    args: dict = field(default_factory=dict)  # tool_call 的参数
    ok: bool = True  # tool_result 是否成功


@dataclass
class Session:
    user_id: str
    session_id: str
    messages: list[Message] = field(default_factory=list)
    summary: str = ""  # 被压缩掉的早期对话的摘要
    state: dict = field(default_factory=dict)  # 工具的会话级数据，如 todos
    turn: int = 0  # 已进行的用户轮数
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def add(self, message: Message) -> None:
        self.messages.append(message)

    @classmethod
    def from_dict(cls, data: dict) -> "Session":
        data = dict(data)
        data["messages"] = [Message(**m) for m in data["messages"]]
        return cls(**data)


class SessionStore:
    """一个 session 一个 JSON 文件：<root>/sessions/<user_id>/<session_id>.json

    每次请求都从磁盘读、结束时写回，进程内不缓存 Session 对象。
    这样进程重启后可以直接接着聊，也不存在"内存和磁盘谁是最新"的问题。
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._locks: dict[tuple[str, str], threading.Lock] = {}
        self._locks_guard = threading.Lock()

    @staticmethod
    def check_id(value: str) -> str:
        if not _ID_PATTERN.match(value):
            raise ValueError(f"非法 id {value!r}：只能包含字母、数字、下划线、连字符，长度 1-64")
        return value

    def _path(self, user_id: str, session_id: str) -> Path:
        return self.root / "sessions" / self.check_id(user_id) / f"{self.check_id(session_id)}.json"

    def trace_path(self, user_id: str, session_id: str) -> Path:
        return self.root / "traces" / self.check_id(user_id) / f"{self.check_id(session_id)}.jsonl"

    def lock(self, user_id: str, session_id: str) -> threading.Lock:
        """每个 session 一把锁：同一窗口的并发请求串行执行，不同窗口互不阻塞。

        _locks_guard 保护"查字典、没有就创建"这一步，否则两个线程可能各建一把锁。
        """
        key = (user_id, session_id)
        with self._locks_guard:
            return self._locks.setdefault(key, threading.Lock())

    def load_or_create(self, user_id: str, session_id: str) -> Session:
        path = self._path(user_id, session_id)
        if not path.exists():
            return Session(user_id=user_id, session_id=session_id)
        with open(path, encoding="utf-8") as f:
            return Session.from_dict(json.load(f))

    def save(self, session: Session) -> None:
        session.updated_at = time.time()
        path = self._path(session.user_id, session.session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # 先写临时文件再 rename：rename 是原子的，写到一半崩溃也不会留下半个 JSON。
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(asdict(session), f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)

    def list_sessions(self, user_id: str) -> list[str]:
        directory = self.root / "sessions" / self.check_id(user_id)
        return sorted(p.stem for p in directory.glob("*.json")) if directory.exists() else []
