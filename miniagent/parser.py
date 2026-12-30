"""LLM 输出解析：从原始文本里提取 思考过程 + （工具调用 | 最终答案）。

协议（每次输出一个 JSON 对象）：
    {"thought": "...", "action": "tool",  "tool": "<名称>", "args": {...}}
    {"thought": "...", "action": "final", "answer": "..."}
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field


class ParseError(Exception):
    """输出不符合协议。消息会回给 LLM 让它重写，所以要写清楚错在哪。"""


@dataclass
class ParsedOutput:
    thought: str
    answer: str | None = None  # 不为 None 表示最终答案
    tool: str | None = None  # 不为 None 表示工具调用
    args: dict = field(default_factory=dict)

    @property
    def is_final(self) -> bool:
        return self.answer is not None


def _find_action_object(text: str) -> dict | None:
    """在文本里找第一个带 action 字段的 JSON 对象。

    模型常见的不守规矩：外面包 ```json 代码块、前后加解释文字。
    所以不直接 json.loads 整段，而是从每个 "{" 位置尝试 raw_decode（它只解析一个值，
    并且正确处理字符串里的花括号和转义）。
    """
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and "action" in obj:
            return obj
        start = text.find("{", start + 1)
    return None


def parse_llm_output(text: str) -> ParsedOutput:
    text = text.strip()
    if not text:
        raise ParseError("输出为空")

    # 完全没有 JSON 的纯文本：当作模型直接回答了用户。比起逼它重写一遍更省一次调用。
    if "{" not in text:
        return ParsedOutput(thought="", answer=text)

    obj = _find_action_object(text)
    if obj is None:
        raise ParseError("没有找到带 action 字段的合法 JSON 对象")

    thought = str(obj.get("thought", ""))
    action = obj["action"]

    if action == "final":
        answer = obj.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ParseError('action 为 final 时，answer 必须是非空字符串')
        return ParsedOutput(thought=thought, answer=answer)

    if action == "tool":
        tool = obj.get("tool")
        if not isinstance(tool, str) or not tool:
            raise ParseError('action 为 tool 时，tool 必须是工具名字符串')
        args = obj.get("args", {})
        if not isinstance(args, dict):
            raise ParseError("args 必须是 JSON 对象")
        return ParsedOutput(thought=thought, tool=tool, args=args)

    raise ParseError(f'action 只能是 "tool" 或 "final"，收到 {action!r}')
