"""命令行入口：python -m miniagent --user alice --session s1"""
from __future__ import annotations

import argparse
import sys

from . import Agent, LLMError, OpenAICompatLLM, SessionStore, build_default_registry

HELP = "命令：/switch <session> 切换或新建窗口 | /sessions 列出窗口 | /trace 显示上一轮步骤 | /exit 退出"


def print_trace(events: list[dict]) -> None:
    for e in events:
        if e["event"] == "tool_call":
            status = "ok" if e["ok"] else "失败"
            print(f"  [step {e['step']}] {e['tool']}({e['args']}) -> {status}: {e['result'][:120]}")
        elif e["event"] in ("parse_error", "llm_error", "compress", "max_steps_reached"):
            detail = {k: v for k, v in e.items() if k not in ("ts", "trace_id", "event")}
            print(f"  [{e['event']}] {detail}")


def main() -> int:
    parser = argparse.ArgumentParser(prog="miniagent", description="最小可用 Agent")
    parser.add_argument("--user", default="default", help="用户 id")
    parser.add_argument("--session", default="default", help="会话（窗口）id")
    parser.add_argument("--data-dir", default="data", help="session 和 trace 的存放目录")
    parser.add_argument("--verbose", action="store_true", help="每轮都打印工具调用步骤")
    args = parser.parse_args()

    try:
        llm = OpenAICompatLLM()
    except LLMError as e:
        print(e, file=sys.stderr)
        return 1

    store = SessionStore(args.data_dir)
    agent = Agent(llm, build_default_registry(), store)
    try:
        store.check_id(args.user)
        session_id = store.check_id(args.session)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    last_trace: list[dict] = []
    print(f"用户 {args.user}，窗口 {session_id}。{HELP}")

    while True:
        try:
            text = input(f"[{session_id}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text == "/exit":
            return 0
        if text == "/sessions":
            print(store.list_sessions(args.user) or "（还没有保存过的窗口）")
            continue
        if text == "/trace":
            print_trace(last_trace)
            continue
        if text.startswith("/switch"):
            parts = text.split()
            if len(parts) != 2:
                print("用法：/switch <session>")
                continue
            try:
                session_id = store.check_id(parts[1])
                print(f"已切换到窗口 {session_id}")
            except ValueError as e:
                print(e)
            continue
        result = agent.run(args.user, session_id, text)
        last_trace = result.trace
        if args.verbose:
            print_trace(result.trace)
        print(result.answer)


if __name__ == "__main__":
    sys.exit(main())
