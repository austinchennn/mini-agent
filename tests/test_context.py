import unittest

from miniagent import LLMError

from .helpers import AgentTestCase, final, tool_call

# 很小的预算，几轮对话就会触发压缩
SMALL = {"max_context_chars": 1600, "keep_recent_turns": 2}


class CompressionTest(AgentTestCase):
    def _chat(self, agent, n: int) -> None:
        for i in range(1, n + 1):
            agent.run("alice", "s1", f"第{i}个问题：" + "啰嗦" * 60)

    def test_no_compression_under_budget(self):
        # 默认预算 12000 字符；轮数已超过 keep_recent_turns，但总长度没超，所以不该压缩
        agent, llm = self.make_agent([final(f"答{i}") for i in range(1, 7)])
        self._chat(agent, 6)
        session = self.store.load_or_create("alice", "s1")
        self.assertLess(agent.context.size(session), agent.context.max_context_chars)
        self.assertEqual(session.summary, "")
        self.assertEqual(len(session.messages), 12)
        self.assertEqual(len(llm.calls), 6)  # 没有额外的摘要调用

    def test_old_turns_are_folded_into_summary(self):
        script = [final("答1"), final("答2"), final("答3"), "SUMMARY: 用户连续问了几个啰嗦的问题", final("答4")]
        agent, llm = self.make_agent(script, context=SMALL)
        self._chat(agent, 4)
        session = self.store.load_or_create("alice", "s1")

        # 第 4 轮开始前触发压缩：第 1 轮折叠进摘要，最近 2 轮（2、3）原样保留，再加上新的第 4 轮
        self.assertEqual(session.summary, "SUMMARY: 用户连续问了几个啰嗦的问题")
        self.assertEqual(sorted({m.turn for m in session.messages}), [2, 3, 4])

        # 摘要调用拿到的是被折叠的旧对话
        summary_call = llm.calls[3]
        self.assertIn("第1个问题", summary_call[1]["content"])
        self.assertNotIn("第2个问题", summary_call[1]["content"])

        # 之后的主调用：摘要放在 system 消息里，旧原文不再出现
        main_call = llm.calls[4]
        self.assertIn("SUMMARY: 用户连续问了几个啰嗦的问题", main_call[0]["content"])
        rest = "\n".join(m["content"] for m in main_call[1:])
        self.assertNotIn("第1个问题", rest)
        self.assertIn("第2个问题", rest)
        self.assertIn("第4个问题", rest)

    def test_compression_is_recorded_in_trace(self):
        agent, _ = self.make_agent([final("答1"), final("答2"), final("答3"), "摘要", final("答4")], context=SMALL)
        self._chat(agent, 3)
        result = agent.run("alice", "s1", "第4个问题：" + "啰嗦" * 60)
        event = result.trace[0]
        self.assertEqual(event["event"], "compress")
        self.assertEqual(event["method"], "llm")
        self.assertEqual(event["dropped"], 2)  # 第 1 轮的 user + final
        self.assertLess(event["after"], event["before"])

    def test_fallback_summary_when_summarizer_fails(self):
        script = [final("答1"), final("答2"), final("答3"), LLMError("HTTP 500"), final("答4")]
        agent, _ = self.make_agent(script, context=SMALL)
        self._chat(agent, 3)
        result = agent.run("alice", "s1", "第4个问题：" + "啰嗦" * 60)

        self.assertEqual(result.answer, "答4")  # 摘要失败不影响正常对话
        self.assertEqual(result.trace[0]["method"], "fallback")
        session = self.store.load_or_create("alice", "s1")
        self.assertIn("用户：第1个问题", session.summary)
        self.assertIn("助手：答1", session.summary)
        self.assertEqual(sorted({m.turn for m in session.messages}), [2, 3, 4])

    def test_summary_accumulates_across_compressions(self):
        script = [
            final("答1"), final("答2"), final("答3"),
            lambda messages: "摘要v1",
            final("答4"),
            # 第 5 轮前再次压缩：必须把已有摘要交给摘要模型，否则第 1 轮的信息就永久丢了
            lambda messages: "摘要v2（基于：" + ("含v1" if "摘要v1" in messages[1]["content"] else "缺v1") + "）",
            final("答5"),
        ]
        agent, _ = self.make_agent(script, context=SMALL)
        self._chat(agent, 5)
        session = self.store.load_or_create("alice", "s1")
        self.assertEqual(session.summary, "摘要v2（基于：含v1）")
        self.assertEqual(sorted({m.turn for m in session.messages}), [3, 4, 5])

    def test_tool_call_and_result_are_never_split(self):
        script = [
            tool_call("weather", {"city": "广州"}), final("广州多云"),
            tool_call("weather", {"city": "北京"}), final("北京晴"),
            tool_call("weather", {"city": "上海"}), final("上海小雨"),
            "摘要：问过广州天气",
            final("好的"),
        ]
        agent, _ = self.make_agent(script, context={"max_context_chars": 1500, "keep_recent_turns": 2})
        for city in ["广州", "北京", "上海"]:
            agent.run("alice", "s1", f"{city}天气如何？" + "啰嗦" * 40)
        agent.run("alice", "s1", "谢谢")
        session = self.store.load_or_create("alice", "s1")
        kinds = [(m.turn, m.kind) for m in session.messages]
        # 保留下来的每一轮都是完整的 user → tool_call → tool_result → final
        self.assertEqual(
            kinds,
            [(2, "user"), (2, "tool_call"), (2, "tool_result"), (2, "final"),
             (3, "user"), (3, "tool_call"), (3, "tool_result"), (3, "final"),
             (4, "user"), (4, "final")],
        )

    def test_recent_turns_are_kept_even_if_over_budget(self):
        agent, llm = self.make_agent([final("答1"), final("答2")], context={"max_context_chars": 10, "keep_recent_turns": 2})
        self._chat(agent, 2)
        session = self.store.load_or_create("alice", "s1")
        self.assertEqual(session.summary, "")
        self.assertEqual(len(session.messages), 4)


if __name__ == "__main__":
    unittest.main()
