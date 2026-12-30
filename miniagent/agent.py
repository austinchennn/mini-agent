"""Agent Runtime：接收输入 → LLM 决策 → 调工具 → 回填结果 → 继续或结束。"""
from __future__ import annotations

import time
from dataclasses import dataclass

from .context import ContextManager, clip
from .llm import LLMClient, LLMError
from .parser import ParsedOutput, ParseError, parse_llm_output
from .session import Message, SessionStore
from .tools import ToolContext, ToolRegistry
from .trace import Tracer


@dataclass
class RunResult:
    answer: str
    steps: int  # 本轮调用了几次 LLM
    stopped: str  # final | max_steps | llm_error
    trace: list[dict]


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        store: SessionStore,
        context: ContextManager | None = None,
        max_steps: int = 8,
        max_tool_result_chars: int = 1500,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.store = store
        self.context = context or ContextManager(registry, llm)
        self.max_steps = max_steps  # 单轮最多调用几次 LLM，防止模型在工具里无限打转
        self.max_tool_result_chars = max_tool_result_chars

    def run(self, user_id: str, session_id: str, user_input: str) -> RunResult:
        # 整轮持有 session 锁：读 session → 多步循环 → 写回 是一个不可交叉的临界区。
        with self.store.lock(user_id, session_id):
            session = self.store.load_or_create(user_id, session_id)
            tracer = Tracer(self.store.trace_path(user_id, session_id))

            # 压缩放在一轮开始前做，轮内不动历史：轮内的上下文只追加，前缀保持稳定。
            compressed = self.context.maybe_compress(session)
            if compressed:
                tracer.log("compress", **compressed)

            session.turn += 1
            turn = session.turn
            session.add(Message(kind="user", turn=turn, content=user_input))
            tracer.log("user_input", turn=turn, content=user_input)

            tool_ctx = ToolContext(user_id, session_id, session.state)
            scratch: list[dict] = []  # 格式纠错用的临时对话，只在本轮有效，不写进历史
            answer, thought, stopped = "", "", "max_steps"
            step = 0
            while step < self.max_steps:
                step += 1
                try:
                    raw = self._call_llm(self.context.build(session) + scratch, tracer, step)
                except LLMError as e:
                    tracer.log("llm_error", step=step, error=str(e))
                    answer, stopped = "抱歉，模型服务暂时不可用，请稍后再试。", "llm_error"
                    break

                try:
                    parsed = parse_llm_output(raw)
                except ParseError as e:
                    tracer.log("parse_error", step=step, error=str(e))
                    # 把错误原因回给模型让它重写。这也消耗一步，所以格式错误的重试次数天然有上限。
                    scratch += [
                        {"role": "assistant", "content": raw or "（空）"},
                        {"role": "user", "content": f"你的上一条输出不符合协议：{e}。请重新只输出一个 JSON 对象。"},
                    ]
                    continue
                scratch = []  # 已经回到正轨，纠错对话不再需要

                if parsed.is_final:
                    answer, thought, stopped = parsed.answer, parsed.thought, "final"
                    break
                self._run_tool(parsed, session, tool_ctx, tracer, step)

            if stopped == "max_steps":
                tracer.log("max_steps_reached", max_steps=self.max_steps)
                answer = self._force_final(session, tracer, step + 1)

            # 不论哪种结束方式，这一轮都以一条 final 收尾：历史始终是"完整的轮"，下一轮可以安全地接着聊。
            session.add(Message(kind="final", turn=turn, content=answer, thought=thought))
            tracer.log("final", turn=turn, stopped=stopped, steps=step, answer=answer)
            self.store.save(session)
            return RunResult(answer, step, stopped, tracer.events)

    def _call_llm(self, messages: list[dict], tracer: Tracer, step: int) -> str:
        started = time.perf_counter()
        raw = self.llm.complete(messages)
        tracer.log(
            "llm_call",
            step=step,
            duration_ms=round((time.perf_counter() - started) * 1000),
            n_messages=len(messages),
            prompt_chars=sum(len(m["content"]) for m in messages),
            output=raw,
        )
        return raw

    def _run_tool(self, parsed: ParsedOutput, session, tool_ctx: ToolContext, tracer: Tracer, step: int) -> None:
        started = time.perf_counter()
        result = self.registry.execute(parsed.tool, parsed.args, tool_ctx)
        # 结果在入库时就截断（而不是每次组装时截）：历史里的内容一旦写入就不再变化。
        content = clip(result.content, self.max_tool_result_chars)
        session.add(
            Message(kind="tool_call", turn=session.turn, thought=parsed.thought, tool=parsed.tool, args=parsed.args)
        )
        session.add(Message(kind="tool_result", turn=session.turn, tool=parsed.tool, content=content, ok=result.ok))
        tracer.log(
            "tool_call",
            step=step,
            thought=parsed.thought,
            tool=parsed.tool,
            args=parsed.args,
            ok=result.ok,
            attempts=result.attempts,
            duration_ms=round((time.perf_counter() - started) * 1000),
            result=content,
        )

    def _force_final(self, session, tracer: Tracer, step: int) -> str:
        """步数用完后再给模型一次机会：只许总结，不许再调工具。还不行就返回固定兜底话术。"""
        nudge = {"role": "user", "content": "已达到本轮最大步数。请基于以上已有信息直接给出最终回答（action 必须为 final）。"}
        try:
            parsed = parse_llm_output(self._call_llm(self.context.build(session) + [nudge], tracer, step))
            if parsed.is_final:
                return parsed.answer
        except (LLMError, ParseError) as e:
            tracer.log("force_final_failed", error=str(e))
        return "抱歉，这个问题我在限定步数内没能完成，请把问题拆小一点或换个问法再试。"
