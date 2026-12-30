"""Context 管理：决定每次调用 LLM 时放什么、怎么放，以及过长时怎么压缩。"""
from __future__ import annotations

import json

from .llm import LLMClient, LLMError
from .session import Message, Session
from .tools import ToolRegistry

SYSTEM_PROMPT = """你是一个可以调用工具的助手。每次回复必须且只能输出一个 JSON 对象，不要输出其他文字，也不要用代码块包裹。

需要调用工具时输出：
{"thought": "为什么需要这个工具", "action": "tool", "tool": "<工具名>", "args": {<参数>}}

可以直接回答用户时输出：
{"thought": "为什么现在可以回答", "action": "final", "answer": "<给用户的回答>"}

规则：
1. 一次只调用一个工具。工具结果会在下一条消息里以"[工具结果]"开头给你。
2. 闲聊、或者根据已有对话就能回答的追问，直接回答，不要调用工具。
3. 算术必须用 calculator，不要心算；需要外部信息时用对应工具，不要编造。
4. 工具失败时，根据错误信息修正参数再试，或者如实告诉用户；不要原样重复同一个调用。
5. args 必须符合该工具的参数 Schema。

可用工具：
"""

SUMMARY_PROMPT = (
    "你负责压缩对话历史。把【已有摘要】和【新增对话】合并成一份不超过 300 字的中文摘要，"
    "保留：用户的目标和偏好、已确认的事实和数字、关键的工具结果、还没完成的事项。只输出摘要正文。"
)


def clip(text: str, limit: int) -> str:
    """截断过长文本，并明确告诉模型被截断了，避免它把残缺内容当成完整结果。"""
    if len(text) <= limit:
        return text
    return text[:limit] + f"…[已截断，原文共 {len(text)} 字符]"


class ContextManager:
    def __init__(
        self,
        registry: ToolRegistry,
        llm: LLMClient,
        max_context_chars: int = 12000,
        keep_recent_turns: int = 4,
        max_summary_chars: int = 1200,
    ) -> None:
        self.llm = llm
        self.max_context_chars = max_context_chars  # 用字符数近似 token 数，不引入 tokenizer 依赖
        self.keep_recent_turns = keep_recent_turns  # 压缩时至少原样保留最近几轮
        self.max_summary_chars = max_summary_chars
        # 工具清单在进程生命周期内不变，只渲染一次：system prompt 前缀每次完全一致，对 KV cache 友好。
        self._static_prompt = SYSTEM_PROMPT + json.dumps(registry.specs(), ensure_ascii=False, indent=2)

    # ---------- 组装 ----------

    def build(self, session: Session) -> list[dict]:
        """组装发给 LLM 的 messages。顺序：静态 prompt+工具 → 摘要 → 历史消息（越靠后越新）。"""
        system = self._static_prompt
        if session.summary:
            system += "\n\n更早对话的摘要（原始消息已省略）：\n" + session.summary
        messages = [{"role": "system", "content": system}]
        messages += [self._render(m, session.turn) for m in session.messages]
        return messages

    @staticmethod
    def _render(m: Message, current_turn: int) -> dict:
        if m.kind == "user":
            return {"role": "user", "content": m.content}
        if m.kind == "tool_result":
            status = "成功" if m.ok else "失败"
            return {"role": "user", "content": f"[工具结果] {m.tool} {status}：\n{m.content}"}
        # 助手消息按协议原样渲染成 JSON：历史本身就是格式示例，模型更不容易跑偏。
        body: dict = {}
        # 思考过程只在"当前这一轮"保留：它是推进本轮多步推理的草稿；
        # 一轮结束后结论已体现在工具结果和最终回答里，再带着只是浪费 token。
        if m.thought and m.turn == current_turn:
            body["thought"] = m.thought
        if m.kind == "tool_call":
            body.update(action="tool", tool=m.tool, args=m.args)
        else:
            body.update(action="final", answer=m.content)
        return {"role": "assistant", "content": json.dumps(body, ensure_ascii=False)}

    def size(self, session: Session) -> int:
        return sum(len(m["content"]) for m in self.build(session))

    # ---------- 压缩 ----------

    def maybe_compress(self, session: Session) -> dict | None:
        """超出预算时，把较早的轮次折叠进 session.summary。返回压缩信息（用于 trace），没压缩返回 None。"""
        before = self.size(session)
        if before <= self.max_context_chars:
            return None
        turns = sorted({m.turn for m in session.messages})
        if len(turns) <= self.keep_recent_turns:
            return None  # 只剩最近几轮了，没有可折叠的旧消息
        cutoff = turns[-self.keep_recent_turns]  # 轮号 >= cutoff 的原样保留
        old = [m for m in session.messages if m.turn < cutoff]
        session.summary, method = self._summarize(session.summary, old)
        session.messages = [m for m in session.messages if m.turn >= cutoff]
        return {"method": method, "dropped": len(old), "before": before, "after": self.size(session)}

    def _summarize(self, previous: str, old: list[Message]) -> tuple[str, str]:
        transcript = "\n".join(self._transcript_line(m) for m in old)
        try:
            summary = self.llm.complete(
                [
                    {"role": "system", "content": SUMMARY_PROMPT},
                    {"role": "user", "content": f"【已有摘要】\n{previous or '（无）'}\n\n【新增对话】\n{transcript}"},
                ]
            ).strip()
            if summary:
                return clip(summary, self.max_summary_chars), "llm"
        except LLMError:
            pass
        # 降级：摘要模型不可用时，机械地保留每轮的"用户问了什么 / 助手答了什么"。
        # 压缩失败不能阻塞对话；[-max:] 保证摘要自身不会无限增长（丢最旧的）。
        lines = [self._transcript_line(m)[:100] for m in old if m.kind in ("user", "final")]
        return "\n".join([previous, *lines]).strip()[-self.max_summary_chars :], "fallback"

    @staticmethod
    def _transcript_line(m: Message) -> str:
        if m.kind == "user":
            return f"用户：{m.content}"
        if m.kind == "tool_call":
            return f"助手调用 {m.tool}：{json.dumps(m.args, ensure_ascii=False)}"
        if m.kind == "tool_result":
            return f"{m.tool} 返回（{'成功' if m.ok else '失败'}）：{m.content}"
        return f"助手：{m.content}"
