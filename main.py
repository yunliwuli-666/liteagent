import argparse
import datetime
import os
import sys

from agent.llm import build_llm, PROTOCOL_PROMPT
from agent.memory import SessionContext, SessionStore
from agent.runtime import AgentRuntime
from agent.tools import TodoStore, build_default_registry

BASE = os.path.dirname(os.path.abspath(__file__))
TODOS_DIR = os.path.join(BASE, "sessions", "todos")
SESSIONS_DIR = os.path.join(BASE, "sessions")
DOCS_DIR = os.path.join(BASE, "docs")


def build_runtime(session_id: str, llm_mode: str, verbose: bool) -> AgentRuntime:
    """装配一个 session 的完整 Runtime。Todo 状态按 session 隔离。"""
    today = datetime.date.today().strftime("%Y-%m-%d")   # 动态注入当前日期, 避免硬编码过期
    system_prompt = (
        f"你是一个最小可用 Agent（助手小助）。当前日期: {today}。\n"
        "你可以使用以下工具，基于参数 Schema 自主决策是否调用:\n"
        "{tools}\n\n" + PROTOCOL_PROMPT
    )
    store = SessionStore(SESSIONS_DIR)
    session = store.load(session_id)
    if session is None:
        session = SessionContext(session_id, system_prompt)
    registry = build_default_registry(TodoStore(TODOS_DIR), session_id, DOCS_DIR)
    llm = build_llm(use_mock=(llm_mode == "mock"))
    return AgentRuntime(llm, registry, session, store, verbose=verbose)


def main():
    ap = argparse.ArgumentParser(description="最小可用 Agent CLI")
    ap.add_argument("--session-id", default="default")
    ap.add_argument("--llm", choices=["mock", "api"], default="mock")
    ap.add_argument("--quiet", action="store_true", help="不打印每步 trace")
    args = ap.parse_args()

    rt = build_runtime(args.session_id, args.llm, verbose=not args.quiet)
    resumed = "恢复" if rt.session.history else "新建"
    print(f"== 会话[{args.session_id}] {resumed} | LLM={args.llm} | 工具: {', '.join(rt.registry.names())} ==")
    print("输入消息开始对话（/exit 退出, /trace 看日志, /sessions 看所有窗口）")

    while True:
        try:
            user = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break
        if not user:
            continue
        if user == "/exit":
            print("bye")
            break
        if user == "/trace":
            print(rt.last_trace.render() if rt.last_trace else "尚无记录")
            continue
        if user == "/sessions":
            print("已有窗口:", ", ".join(rt.store.list_sessions()) or "无")
            continue
        if user.startswith("/switch"):
            parts = user.split(maxsplit=1)
            if len(parts) < 2:
                print("用法: /switch <session_id>")
                continue
            args.session_id = parts[1].strip()
            rt = build_runtime(args.session_id, args.llm, verbose=not args.quiet)
            print(f"== 已切换到会话[{args.session_id}] ==")
            continue

        reply = rt.run(user)
        print(f"\nAgent> {reply}")


if __name__ == "__main__":
    sys.exit(main())
