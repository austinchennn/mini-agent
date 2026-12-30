import threading
import time
import unittest

from miniagent import Agent, ScriptedLLM, SessionStore, build_default_registry

from .helpers import AgentTestCase, final, tool_call


class SessionIsolationTest(AgentTestCase):
    def test_two_windows_of_same_user_are_independent(self):
        """题目场景：窗口 1 查天气记待办，窗口 2 写周报记待办，交替进行互不影响。"""
        agent, llm = self.make_agent(
            [
                # 窗口 1，第 1 轮
                tool_call("weather", {"city": "广州"}),
                tool_call("todo", {"action": "add", "text": "带外套"}),
                final("广州多云，已记待办。"),
                # 窗口 2，第 1 轮
                tool_call("todo", {"action": "add", "text": "写周报"}),
                final("已记待办：写周报。"),
                # 回到窗口 1，第 2 轮
                tool_call("todo", {"action": "list"}),
                final("窗口 1 只有一条待办：带外套。"),
            ]
        )
        agent.run("alice", "win1", "查广州天气并记待办")
        agent.run("alice", "win2", "帮我记个待办：写周报")
        agent.run("alice", "win1", "我有哪些待办")

        win1 = self.store.load_or_create("alice", "win1")
        win2 = self.store.load_or_create("alice", "win2")
        self.assertEqual([t["text"] for t in win1.state["todos"]], ["带外套"])
        self.assertEqual([t["text"] for t in win2.state["todos"]], ["写周报"])
        self.assertEqual(win1.turn, 2)
        self.assertEqual(win2.turn, 1)

        # 窗口 2 的 context 里没有窗口 1 的任何内容
        win2_context = "\n".join(m["content"] for m in llm.calls[3][1:])
        self.assertNotIn("广州", win2_context)
        # 回到窗口 1 时，context 里有窗口 1 的历史、没有窗口 2 的
        win1_context = "\n".join(m["content"] for m in llm.calls[5][1:])
        self.assertIn("查广州天气并记待办", win1_context)
        self.assertNotIn("写周报", win1_context)

    def test_same_session_id_under_different_users_is_isolated(self):
        agent, llm = self.make_agent([final("好的 alice"), final("好的 bob")])
        agent.run("alice", "main", "我是 alice")
        agent.run("bob", "main", "我是 bob")
        self.assertNotIn("alice", "\n".join(m["content"] for m in llm.calls[1][1:]))
        self.assertEqual(self.store.list_sessions("alice"), ["main"])
        self.assertEqual(self.store.list_sessions("bob"), ["main"])

    def test_session_survives_process_restart(self):
        agent, _ = self.make_agent([tool_call("todo", {"action": "add", "text": "带伞"}), final("已记下")])
        agent.run("alice", "s1", "记个待办：带伞")

        # 模拟重启：全新的 store / registry / agent，只共享磁盘目录
        llm = ScriptedLLM([final("你之前让我记了：带伞")])
        restarted = Agent(llm, build_default_registry(), SessionStore(self.data_dir))
        restarted.run("alice", "s1", "我之前让你记了什么")

        context = "\n".join(m["content"] for m in llm.calls[0])
        self.assertIn("记个待办：带伞", context)
        session = SessionStore(self.data_dir).load_or_create("alice", "s1")
        self.assertEqual(session.turn, 2)
        self.assertEqual(session.state["todos"][0]["text"], "带伞")

    def test_illegal_ids_are_rejected(self):
        agent, llm = self.make_agent([final("x")])
        for user_id, session_id in [("alice", "../../etc/passwd"), ("../bob", "s1"), ("alice", ""), ("alice", "a/b")]:
            with self.subTest(user_id=user_id, session_id=session_id), self.assertRaises(ValueError):
                agent.run(user_id, session_id, "hi")
        self.assertEqual(llm.calls, [])

    def test_concurrent_requests_on_one_session_are_serialized(self):
        """两个线程同时打同一个窗口：如果没有 session 锁，后写回的会覆盖先写回的，丢一轮。"""

        def slow_reply(messages):
            time.sleep(0.05)  # 拉长临界区，让竞争必然发生
            return final("收到")

        agent, _ = self.make_agent([slow_reply] * 8)
        threads = [threading.Thread(target=agent.run, args=("alice", "s1", f"消息{i}")) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        session = self.store.load_or_create("alice", "s1")
        self.assertEqual(session.turn, 8)
        self.assertEqual([m.kind for m in session.messages], ["user", "final"] * 8)
        self.assertEqual({m.content for m in session.messages if m.kind == "user"}, {f"消息{i}" for i in range(8)})


if __name__ == "__main__":
    unittest.main()
