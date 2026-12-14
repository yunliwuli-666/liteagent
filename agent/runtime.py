import datetime
from typing import List, Optional

from .llm import BaseLLM, LLMError
from .memory import SessionContext, SessionStore
from .parser import parse
from .tools import ToolRegistry


class TraceLogger:

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.records: List[str] = []

    def log(self, step: int, kind: str, detail: str = "") -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] step{step} {kind}: {detail}"
        self.records.append(line)

    def render(self) -> str:
        return "\n".join(self.records) if self.records else "(无记录)"


class AgentRuntime:
    def __init__(self, llm: BaseLLM, registry: ToolRegistry,
                 session: SessionContext, store: Optional[SessionStore] = None,
                 max_steps: int = 6, verbose: bool = True):
        self.llm = llm
        self.registry = registry
        self.session = session
        self.store = store
        self.max_steps = max_steps
        self.verbose = verbose
        self.last_trace: Optional[TraceLogger] = None

    def _print(self, text: str) -> None:
        if self.verbose:
            print(text)

    def run(self, user_input: str) -> str:
        """处理一轮用户输入，返回最终回复文本。"""
        trace = TraceLogger(self.session.session_id)
        self.last_trace = trace
        self.session.add_user(user_input)
        trace.log(0, "user_input", user_input)

        final: Optional[str] = None
        for step in range(1, self.max_steps + 1):
            messages = self.session.build_messages()
            trace.log(step, "llm_request", f"messages={len(messages)}")

            # ---- LLM 调用（异常兜底，不污染对话历史）----
            try:
                raw = self.llm.chat(messages)
            except LLMError as e:
                trace.log(step, "llm_error", str(e))
                final = ("抱歉，模型服务暂时不可用（" + str(e)[:60] +
                         "），请稍后重试。你刚才的消息没有进入对话历史，直接重发即可。")
                self._print(f"  [异常] {e}")
                break

            parsed = parse(raw)
            trace.log(step, "parsed", f"thought={parsed.thought[:40]} "
                                      f"action={parsed.action} final={bool(parsed.final)}")

            if parsed.is_final:
                self.session.add_assistant(raw if parsed.thought else "FINAL: " + parsed.final)
                final = parsed.final
                break

            if parsed.is_action:
                if parsed.json_error:
                    self._print(f"  [格式警告] ACTION_INPUT JSON 非法: {parsed.json_error}")
                self.session.add_assistant(raw)
                result = self.registry.execute(parsed.action, parsed.action_input)
                trace.log(step, "tool_result", f"{parsed.action} -> {result[:80]}")
                self._print(f"  [工具] {parsed.action}({parsed.action_input}) -> {result[:60]}")
                self.session.add_observation(result)
                continue

            # ---- 既无 FINAL 也无 ACTION: 格式错误，回喂自纠 ----
            trace.log(step, "format_error", raw[:60])
            self.session.add_observation(
                "FormatError: 你的输出不符合协议，必须包含 'FINAL:' 或 'ACTION:'+"
                "'ACTION_INPUT:'，请重新按格式输出。")

        if final is None:
            final = ("抱歉，连续多轮工具调用后仍未得出结论（已达最大步数"
                     f"{self.max_steps}），为防死循环我先停下了。你可以换个说法重试。")
            trace.log(self.max_steps, "max_steps_reached", "")
            self.session.add_assistant("THOUGHT: 达到最大步数保护\nFINAL: " + final)

        if self.store is not None:
            try:
                self.store.save(self.session)
            except Exception as e:                     # 落盘失败不影响本轮回复
                trace.log(0, "save_error", str(e))
        return final
