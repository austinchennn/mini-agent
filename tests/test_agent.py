import json
import unittest

from miniagent import LLMError, Tool, ToolRegistry

from .helpers import AgentTestCase, final, tool_call


class LoopTest(AgentTestCase):
    def test_direct_reply_without_tool(self):
        agent, llm = self.make_agent([final("你好！")])
        result = agent.run("alice", "s1", "你好")
        self.assertEqual(result.answer, "你好！")
        self.assertEqual((result.steps, result.stopped), (1, "final"))
        self.assertEqual(len(llm.calls), 1)
        self.assertNotIn("tool_call", [e["event"] for e in result.trace])

    def test_single_tool_then_answer(self):
        agent, llm = self.make_agent([tool_call("calculator", {"expression": "12 * 12"}), final("12 乘 12 等于 144")])
        result = agent.run("alice", "s1", "12 乘 12 是多少")
        self.assertEqual(result.answer, "12 乘 12 等于 144")
        self.assertEqual(result.steps, 2)
        # 第二次调用 LLM 时，工具结果已经回填进 context
        self.assertEqual(llm.calls[1][-1], {"role": "user", "content": "[工具结果] calculator 成功：\n144"})

    def test_multi_tool_chain(self):
        agent, llm = self.make_agent(
            [
                tool_call("weather", {"city": "广州"}),
                tool_call("todo", {"action": "add", "text": "广州多云 22 度，带件外套"}),
                final("广州今天多云 22 度，已帮你记下待办。"),
            ]
        )
        result = agent.run("alice", "s1", "查下广州天气，然后记个待办提醒我穿什么")
        self.assertEqual(result.steps, 3)
        tools_used = [e["tool"] for e in result.trace if e["event"] == "tool_call"]
        self.assertEqual(tools_used, ["weather", "todo"])
        session = self.store.load_or_create("alice", "s1")
        self.assertEqual(session.state["todos"][0]["text"], "广州多云 22 度，带件外套")

    def test_system_prompt_contains_tool_schemas(self):
        agent, llm = self.make_agent([final("ok")])
        agent.run("alice", "s1", "hi")
        system = llm.calls[0][0]
        self.assertEqual(system["role"], "system")
        for name in ["calculator", "search", "weather", "todo"]:
            self.assertIn(f'"name": "{name}"', system["content"])
        self.assertIn('"required"', system["content"])


class ErrorHandlingTest(AgentTestCase):
    def test_unknown_tool_is_reported_back_and_recovered(self):
        agent, llm = self.make_agent([tool_call("translate", {"text": "hi"}), final("我没有翻译工具，直接告诉你：你好")])
        result = agent.run("alice", "s1", "翻译 hi")
        self.assertEqual(result.stopped, "final")
        self.assertIn("未知工具 translate", llm.calls[1][-1]["content"])

    def test_invalid_args_are_reported_back_and_fixed(self):
        agent, llm = self.make_agent(
            [tool_call("calculator", {"expr": "1+1"}), tool_call("calculator", {"expression": "1+1"}), final("2")]
        )
        result = agent.run("alice", "s1", "1+1")
        self.assertEqual(result.answer, "2")
        self.assertIn("缺少必填参数 expression", llm.calls[1][-1]["content"])
        self.assertEqual([e["ok"] for e in result.trace if e["event"] == "tool_call"], [False, True])

    def test_tool_exception_does_not_crash_the_loop(self):
        registry = ToolRegistry()
        registry.register(Tool("boom", "总是失败", {"type": "object", "properties": {}}, lambda a, c: 1 / 0))
        agent, llm = self.make_agent([tool_call("boom", {}), final("工具出错了，暂时查不到")], registry=registry)
        result = agent.run("alice", "s1", "试试")
        self.assertEqual(result.stopped, "final")
        self.assertIn("ZeroDivisionError", llm.calls[1][-1]["content"])

    def test_malformed_output_gets_one_correction_round(self):
        agent, llm = self.make_agent(['{"thought": "忘了写 action"}', final("好了")])
        result = agent.run("alice", "s1", "hi")
        self.assertEqual(result.answer, "好了")
        self.assertEqual(result.steps, 2)
        # 纠错提示出现在第二次调用里……
        self.assertIn("不符合协议", llm.calls[1][-1]["content"])
        # ……但不会写进持久化的历史
        session = self.store.load_or_create("alice", "s1")
        self.assertEqual([m.kind for m in session.messages], ["user", "final"])
        self.assertIn("parse_error", [e["event"] for e in result.trace])

    def test_max_steps_forces_a_final_answer(self):
        loop_forever = [tool_call("calculator", {"expression": "1+1"})] * 3
        agent, llm = self.make_agent(loop_forever + [final("根据已有结果，答案是 2")], max_steps=3)
        result = agent.run("alice", "s1", "1+1")
        self.assertEqual(result.stopped, "max_steps")
        self.assertEqual(result.answer, "根据已有结果，答案是 2")
        self.assertEqual(len(llm.calls), 4)  # 3 步 + 1 次强制收尾
        self.assertIn("最大步数", llm.calls[3][-1]["content"])

    def test_max_steps_fallback_when_model_still_wants_tools(self):
        agent, _ = self.make_agent([tool_call("calculator", {"expression": "1+1"})] * 3, max_steps=2)
        result = agent.run("alice", "s1", "1+1")
        self.assertEqual(result.stopped, "max_steps")
        self.assertIn("限定步数内没能完成", result.answer)

    def test_llm_failure_returns_friendly_message_and_keeps_history_well_formed(self):
        agent, _ = self.make_agent([tool_call("todo", {"action": "add", "text": "带伞"}), LLMError("HTTP 503")])
        result = agent.run("alice", "s1", "记个待办：带伞")
        self.assertEqual(result.stopped, "llm_error")
        self.assertIn("模型服务暂时不可用", result.answer)
        session = self.store.load_or_create("alice", "s1")
        # 已经执行过的工具调用如实保留，并且这一轮仍以 final 收尾
        self.assertEqual([m.kind for m in session.messages], ["user", "tool_call", "tool_result", "final"])
        self.assertEqual(len(session.state["todos"]), 1)

    def test_long_tool_result_is_truncated(self):
        registry = ToolRegistry()
        registry.register(Tool("dump", "返回大量文本", {"type": "object", "properties": {}}, lambda a, c: "x" * 5000))
        agent, llm = self.make_agent([tool_call("dump", {}), final("ok")], registry=registry, max_tool_result_chars=100)
        agent.run("alice", "s1", "go")
        observation = llm.calls[1][-1]["content"]
        self.assertLess(len(observation), 200)
        self.assertIn("已截断，原文共 5000 字符", observation)


class FollowUpTest(AgentTestCase):
    def test_pure_conversation_follow_up(self):
        agent, llm = self.make_agent([final("记住了，你叫小明。"), final("你叫小明。")])
        agent.run("alice", "s1", "我叫小明")
        agent.run("alice", "s1", "我叫什么？")
        second_call = llm.calls[1]
        self.assertEqual([m["role"] for m in second_call], ["system", "user", "assistant", "user"])
        self.assertEqual(second_call[1]["content"], "我叫小明")
        self.assertEqual(second_call[3]["content"], "我叫什么？")

    def test_follow_up_can_reuse_earlier_tool_result(self):
        agent, llm = self.make_agent(
            [tool_call("weather", {"city": "广州"}), final("广州多云，22 度。"), final("不用带伞，是多云不是雨天。")]
        )
        agent.run("alice", "s1", "广州天气怎么样")
        result = agent.run("alice", "s1", "那需要带伞吗")
        self.assertEqual(result.steps, 1)  # 没有再调工具
        history = "\n".join(m["content"] for m in llm.calls[2])
        self.assertIn("[工具结果] weather 成功", history)  # 上一轮的工具结果仍在 context 里
        self.assertIn('"condition": "多云"', history)

    def test_follow_up_with_new_tool_call(self):
        agent, llm = self.make_agent(
            [
                tool_call("weather", {"city": "广州"}),
                final("广州 22 度。"),
                tool_call("weather", {"city": "北京"}),
                tool_call("calculator", {"expression": "22 - (-2)"}),
                final("广州比北京高 24 度。"),
            ]
        )
        agent.run("alice", "s1", "广州多少度")
        result = agent.run("alice", "s1", "比北京高多少")
        self.assertEqual(result.answer, "广州比北京高 24 度。")
        self.assertEqual([e["tool"] for e in result.trace if e["event"] == "tool_call"], ["weather", "calculator"])

    def test_thought_kept_within_turn_but_dropped_from_past_turns(self):
        agent, llm = self.make_agent(
            [tool_call("calculator", {"expression": "2*3"}, thought="THOUGHT-A"), final("6", thought="THOUGHT-B"), final("ok")]
        )
        agent.run("alice", "s1", "2*3")
        agent.run("alice", "s1", "谢谢")
        same_turn = "\n".join(m["content"] for m in llm.calls[1])
        next_turn = "\n".join(m["content"] for m in llm.calls[2])
        self.assertIn("THOUGHT-A", same_turn)
        self.assertNotIn("THOUGHT-A", next_turn)
        self.assertNotIn("THOUGHT-B", next_turn)
        # 但动作和结果都还在
        self.assertIn('"tool": "calculator"', next_turn)
        self.assertIn('"answer": "6"', next_turn)


class TraceTest(AgentTestCase):
    def test_trace_events_in_order_and_persisted(self):
        agent, _ = self.make_agent([tool_call("calculator", {"expression": "1+1"}), final("2")])
        result = agent.run("alice", "s1", "1+1")
        self.assertEqual(
            [e["event"] for e in result.trace], ["user_input", "llm_call", "tool_call", "llm_call", "final"]
        )
        tool_event = result.trace[2]
        self.assertEqual((tool_event["tool"], tool_event["args"], tool_event["ok"]), ("calculator", {"expression": "1+1"}, True))
        self.assertEqual(tool_event["result"], "2")
        self.assertIn("duration_ms", tool_event)
        self.assertEqual(len({e["trace_id"] for e in result.trace}), 1)

        with open(self.store.trace_path("alice", "s1"), encoding="utf-8") as f:
            on_disk = [json.loads(line) for line in f]
        self.assertEqual(on_disk, result.trace)

    def test_each_run_gets_its_own_trace_id_in_same_file(self):
        agent, _ = self.make_agent([final("a"), final("b")])
        first = agent.run("alice", "s1", "1")
        second = agent.run("alice", "s1", "2")
        self.assertNotEqual(first.trace[0]["trace_id"], second.trace[0]["trace_id"])
        with open(self.store.trace_path("alice", "s1"), encoding="utf-8") as f:
            self.assertEqual(len(f.readlines()), len(first.trace) + len(second.trace))


if __name__ == "__main__":
    unittest.main()
