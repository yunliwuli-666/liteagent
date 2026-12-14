from dataclasses import dataclass, field
import json
from typing import Dict, Optional


@dataclass
class ParsedLLMOutput:
    thought: str = ""
    action: Optional[str] = None
    action_input: Dict = field(default_factory=dict)
    final: Optional[str] = None
    json_error: Optional[str] = None   # ACTION_INPUT 解析失败原因
    raw: str = ""

    @property
    def is_final(self) -> bool:
        return self.final is not None

    @property
    def is_action(self) -> bool:
        return self.action is not None and self.final is None


def _strip_fence(line: str) -> str:
    line = line.strip()
    if line.startswith("```"):
        return ""
    return line


def parse(text: str) -> ParsedLLMOutput:
    """把 LLM 原始输出解析为结构化对象。永不抛异常。"""
    out = ParsedLLMOutput(raw=text)
    current_key = None
    final_lines, thought_lines = [], []

    for raw_line in text.splitlines():
        line = _strip_fence(raw_line)
        if not line:
            continue
        upper = line.upper()
        if upper.startswith("THOUGHT:"):
            current_key = "thought"
            thought_lines.append(line[len("THOUGHT:"):].strip())
        elif upper.startswith("FINAL:"):
            current_key = "final"
            final_lines.append(line[len("FINAL:"):].strip())
        elif upper.startswith("ACTION:"):
            current_key = "action"
            out.action = line[len("ACTION:"):].strip().lower() or None
        elif upper.startswith("ACTION_INPUT:"):
            current_key = "action_input"
            payload = line[len("ACTION_INPUT:"):].strip()
            try:
                out.action_input = json.loads(payload) if payload else {}
                if not isinstance(out.action_input, dict):
                    raise ValueError("action_input 必须是 JSON 对象")
            except (json.JSONDecodeError, ValueError) as e:
                out.action_input = {}
                out.json_error = str(e)
        elif current_key in ("final", "thought"):
            # 多行 final/thought 的续行
            (final_lines if current_key == "final" else thought_lines).append(line.strip())

    out.thought = " ".join(x for x in thought_lines if x)
    if final_lines:
        out.final = "\n".join(x for x in final_lines if x) or None
    return out
