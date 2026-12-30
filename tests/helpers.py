"""测试公共工具：构造协议格式的 LLM 输出，以及带临时目录的 Agent。"""
from __future__ import annotations

import json
import tempfile
import unittest

from miniagent import Agent, ContextManager, ScriptedLLM, SessionStore, build_default_registry


def tool_call(tool: str, args: dict, thought: str = "需要工具") -> str:
    return json.dumps({"thought": thought, "action": "tool", "tool": tool, "args": args}, ensure_ascii=False)


def final(answer: str, thought: str = "可以回答了") -> str:
    return json.dumps({"thought": thought, "action": "final", "answer": answer}, ensure_ascii=False)


class AgentTestCase(unittest.TestCase):
    """每个用例一个独立的临时数据目录，用例之间互不污染。"""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data_dir = tmp.name
        self.store = SessionStore(self.data_dir)

    def make_agent(self, script: list, **options) -> tuple[Agent, ScriptedLLM]:
        llm = ScriptedLLM(script)
        registry = options.pop("registry", None) or build_default_registry()
        context_options = options.pop("context", None)
        context = ContextManager(registry, llm, **context_options) if context_options else None
        return Agent(llm, registry, self.store, context=context, **options), llm
