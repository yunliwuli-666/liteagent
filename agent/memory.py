import json
import os
import re
from typing import Dict, List, Tuple

Msg = Tuple[str, str]  # (role, content)


def summarize_rounds(rounds: List[List[Msg]]) -> str:

    lines = []
    for r in rounds:
        parts = []
        for role, content in r:
            if role == "user":
                parts.append("用户问:" + re.sub(r"\s+", " ", content)[:30])
            elif role == "assistant":
                if "ACTION:" in content:
                    action = content.split("ACTION:", 1)[1].split("\n")[0].strip()
                    parts.append(f"Agent调用工具[{action}]")
                elif "FINAL:" in content:
                    ans = content.split("FINAL:", 1)[1].strip()[:30]
                    parts.append("Agent答:" + re.sub(r"\s+", " ", ans))
        lines.append("(" + "；".join(parts) + ")" if parts else "(空轮)")
    return "\n".join(lines)


class SessionContext:
    def __init__(self, session_id: str, system_prompt: str,
                 max_rounds: int = 12, keep_rounds: int = 6):
        self.session_id = session_id
        self.system_prompt = system_prompt
        self.max_rounds = max_rounds        # 超过则触发压缩
        self.keep_rounds = min(keep_rounds, max_rounds)
        self.history: List[Msg] = []

    def add_user(self, text: str) -> None:
        self.history.append(("user", text))

    def add_assistant(self, text: str) -> None:
        self.history.append(("assistant", text))

    def add_observation(self, text: str) -> None:
        self.history.append(("observation", text))

    def _split_rounds(self) -> List[List[Msg]]:
        rounds, cur = [], []
        for role, content in self.history:
            if role == "user" and cur:      # 新的 user 输入开启新一轮
                rounds.append(cur)
                cur = []
            cur.append((role, content))
        if cur:
            rounds.append(cur)
        return rounds

    def build_messages(self) -> List[Dict[str, str]]:
        msgs = [{"role": "system", "content": self.system_prompt}]
        rounds = self._split_rounds()
        if len(rounds) > self.max_rounds:
            old, keep = rounds[:-self.keep_rounds], rounds[-self.keep_rounds:]
            msgs.append({"role": "system",
                         "content": "【历史对话摘要】此前轮次:\n" + summarize_rounds(old)})
            flat = [m for r in keep for m in r]
        else:
            flat = [m for r in rounds for m in r]
        for role, content in flat:
            if role == "user":
                msgs.append({"role": "user", "content": content})
            elif role == "assistant":
                msgs.append({"role": "assistant", "content": content})
            else:
                msgs.append({"role": "user", "content": "Observation: " + content})
        return msgs

    def to_dict(self) -> Dict:
        return {"session_id": self.session_id, "system_prompt": self.system_prompt,
                "max_rounds": self.max_rounds, "keep_rounds": self.keep_rounds,
                "history": self.history}

    @classmethod
    def from_dict(cls, data: Dict) -> "SessionContext":
        s = cls(data["session_id"], data["system_prompt"],
                data.get("max_rounds", 12), data.get("keep_rounds", 6))
        s.history = [tuple(m) for m in data["history"]]
        return s


class SessionStore:
    """session 落盘: sessions/<session_id>.json（文件名做安全校验）。"""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def _path(self, session_id: str) -> str:
        if not re.fullmatch(r"[\w\u4e00-\u9fa5-]{1,50}", session_id):
            raise ValueError(f"非法 session_id: {session_id!r}")
        return os.path.join(self.data_dir, f"session_{session_id}.json")

    def save(self, session: SessionContext) -> None:
        with open(self._path(session.session_id), "w", encoding="utf-8") as f:
            json.dump(session.to_dict(), f, ensure_ascii=False, indent=2)

    def load(self, session_id: str) -> SessionContext:
        path = self._path(session_id)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            return SessionContext.from_dict(json.load(f))

    def list_sessions(self) -> List[str]:
        names = []
        for f in os.listdir(self.data_dir):
            m = re.match(r"session_(.+)\.json$", f)
            if m:
                names.append(m.group(1))
        return sorted(names)
