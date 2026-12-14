import json
import os
import re
import urllib.request
from typing import List, Dict

PROTOCOL_PROMPT = """你必须严格按以下两种格式之一输出，不要输出其他内容:

格式A(需要调用工具):
THOUGHT: <简述你的推理>
ACTION: <工具名>
ACTION_INPUT: <仅一行合法JSON参数>

格式A执行后你会收到 Observation 结果，可继续调用工具或给出最终答案。

格式B(给出最终答案):
THOUGHT: <简述你的推理>
FINAL: <给用户的完整回答>
"""


class LLMError(Exception):
    pass


class BaseLLM:
    def chat(self, messages: List[Dict[str, str]]) -> str:
        raise NotImplementedError

    def summarize(self, text: str) -> str:
        """压缩历史时调用；Mock 返回模板摘要，真实模型用自身生成摘要。"""
        return text[:100] + "..."


class OpenAICompatibleLLM(BaseLLM):
    """标准库实现，避免引入 SDK 依赖；POST {base_url}/chat/completions"""

    def __init__(self, api_key: str, base_url: str, model: str,
                 temperature: float = 0.3, timeout: int = 60):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout

    @classmethod
    def from_env(cls, env_path: str = None):
        """从 .env 读取配置（简易解析，避免额外依赖）。"""
        env = {}
        path = env_path or os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), ".env")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        env[k.strip()] = v.strip()
        api_key = env.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        base_url = env.get("OPENAI_BASE_URL") or os.getenv(
            "OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        model = env.get("MODEL") or os.getenv("MODEL", "qwen-plus")
        if not api_key:
            raise LLMError("缺少 OPENAI_API_KEY（.env 或环境变量）")
        return cls(api_key, base_url, model)

    def chat(self, messages: List[Dict[str, str]]) -> str:
        body = json.dumps({"model": self.model, "messages": messages,
                           "temperature": self.temperature}).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise LLMError(f"API HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:200]}")
        except Exception as e:
            raise LLMError(f"API 调用失败: {type(e).__name__}: {e}")
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise LLMError(f"API 响应格式异常: {e}")


class MockLLM(BaseLLM):

    CITIES = ["北京", "上海", "广州", "深圳", "杭州", "成都", "长春", "武汉", "西安"]
    DATES = ["大后天", "后天", "明天", "今天"]

    def chat(self, messages: List[Dict[str, str]]) -> str:
        # 状态还原: 观察序列 / 真实用户输入 / 历史最终回答
        user_msgs, observations, finals = [], [], []
        for m in messages:
            if m["role"] == "user":
                if m["content"].startswith("Observation:"):
                    observations.append(m["content"][len("Observation:"):].strip())
                else:
                    user_msgs.append(m["content"])
            elif m["role"] == "assistant" and "FINAL:" in m["content"]:
                finals.append(m["content"].split("FINAL:", 1)[1].strip())

        last = messages[-1]["content"] if messages else ""

        # ====== 收尾轮: 最后一条消息是工具观察 -> 整理结果给最终答案 ======
        if last.startswith("Observation:"):
            obs = last[len("Observation:"):].strip()
            if obs.startswith("已添加「"):
                item = obs.split("「")[1].split("」")[0]
                return ("THOUGHT: 待办已添加成功，告知用户\n"
                        f"FINAL: 已把「{item}」记进待办列表了，还有其他安排吗？")
            if obs.startswith("当前待办"):
                if "(空)" in obs or "0条" in obs:
                    return "THOUGHT: 待办为空，如实告知\nFINAL: 你这个窗口的待办列表目前是空的。"
                items = obs.replace("当前待办共", "").split(": ", 1)[-1]
                return ("THOUGHT: 把待办整理成回答\nFINAL: 你当前窗口的待办如下：\n"
                        + "\n".join(f"{i + 1}. {x.strip()}"
                                    for i, x in enumerate(items.split(" | "))))
            if obs.startswith("[搜索]"):
                body = obs[len("[搜索]"):].strip()
                return f"THOUGHT: 搜索完成，整理结果\nFINAL: 帮你查到了：{body}"
            if obs.startswith("[") and "内容如下" in obs:
                qa = next((ln for ln in obs.splitlines() if ln.startswith("Q:")), "相关内容")
                return f"THOUGHT: 文档读取完成，提炼要点\nFINAL: 从文档里帮你找到了：{qa[:60]}"
            if "=" in obs and re.match(r"^[\d\s().+\-*/%]+=", obs):
                return f"THOUGHT: 计算完成\nFINAL: 计算结果是 {obs.split('=')[-1].strip()}"
            if obs.startswith(("北京", "上海", "广州", "深圳", "杭州", "成都",
                               "长春", "武汉", "西安", "暂无城市")):
                return f"THOUGHT: 天气查询完成，整理结果\nFINAL: 查到了：{obs}"
            return f"THOUGHT: 得到工具结果，总结回复\nFINAL: 根据查询结果：{obs[:60]}"

        current = user_msgs[-1] if user_msgs else ""

        if finals and "哪个城市" in finals[-1] and len(current) <= 8:
            date = next((d for d in self.DATES if d in current), "今天")
            city = current
            for d in self.DATES:
                city = city.replace(d, "")
            city = city.strip(" 的请问查看一下我想，。")
            if city:
                return (f"THOUGHT: 用户补充了城市, 结合上一轮反问继续查询\n"
                        f"ACTION: weather\nACTION_INPUT: {{\"city\": \"{city}\", \"date\": \"{date}\"}}")

        if any(k in current for k in ("记一下", "记个", "帮我记", "添加待办", "记个待办", "待办里加", "记个事项")):
            m = re.search(r"(?:记一下|记个|帮我记|添加待办|待办里加|记个待办|记个事项)(.+)", current)
            content = (m.group(1) if m else "").strip(" ：:，。,") or "待办事项"
            return (f"THOUGHT: 用户要记待办，调用 todo 工具\n"
                    f"ACTION: todo\nACTION_INPUT: {{\"action\": \"add\", \"content\": \"{content}\"}}")

        date_in_input = next((d for d in self.DATES if d in current), None)
        city = next((c for c in self.CITIES if c in current), None)
        if city is None:

            m = re.search(r"(?:查(?:询)?(?:一)?下?|看看|看下|了解)"
                          r"([\u4e00-\u9fa5A-Za-z]{2,10}?)(?:的)?"
                          r"(?:今天|明天|后天|大后天)?(?:天气|气温|温度|下雨)", current)
            if m:
                city = m.group(1).strip("的请帮我想")
        if city is None and date_in_input:
            # 任意城市提取2: 城市+日期, 如"乌鲁木齐明天呢"
            m2 = re.search(r"([\u4e00-\u9fa5A-Za-z]{2,10}?)(?:的)?(?:今天|明天|后天|大后天)", current)
            if m2:
                city = m2.group(1).strip("的请帮我想")
        if any(k in current for k in ("天气", "气温", "下雨", "温度")) or \
                (current.startswith(("那", "再")) and any(c in current for c in self.CITIES)) or \
                (date_in_input and (city or (len(current) <= 6 and self._city_from(observations)))):
            if city is None:

                city = self._city_from(observations)
            if city is None:
                return "THOUGHT: 缺少城市信息，直接询问\nFINAL: 请问你想查哪个城市的天气？"
            date = date_in_input
            if date is None and observations:
                date = next((d for d in self.DATES for o in observations
                             if d in o and city in o), None)
            date = date or "今天"
            return (f"THOUGHT: 用户要查天气，调用 weather 工具\n"
                    f"ACTION: weather\nACTION_INPUT: {{\"city\": \"{city}\", \"date\": \"{date}\"}}")

        if any(k in current for k in ("文档", "faq", "FAQ")):
            return ("THOUGHT: 查本地知识文档\n"
                    "ACTION: read_docs\nACTION_INPUT: {\"filename\": \"产品FAQ.txt\"}")

        if any(k in current for k in ("待办", "安排")) and any(k in current for k in ("看", "查", "哪些", "有什么", "列表", "我的")):
            return "THOUGHT: 用户想看待办列表\nACTION: todo\nACTION_INPUT: {\"action\": \"list\"}"

        if "周报" in current:
            return "THOUGHT: 写周报前先取本窗口待办作为素材\nACTION: todo\nACTION_INPUT: {\"action\": \"list\"}"

        if re.search(r"\d[\d\s().+\-*/%]*[\+\-\*/%]+[\d\s().+\-*/%]*\d", current):
            expr = "".join(re.findall(r"[\d\s().+\-*/%]+", current))
            return (f"THOUGHT: 需要精确计算，调用 calculator\n"
                    f"ACTION: calculator\nACTION_INPUT: {{\"expression\": \"{expr.strip()}\"}}")

        if any(k in current for k in ("搜一下", "搜索", "查一下资料", "查查")):
            m = re.search(r"(?:搜一下|搜索|查一下资料|查查)(.+)", current)
            q = (m.group(1) if m else current).strip(" ：:，。,")
            return (f"THOUGHT: 需要外部资料，调用 search\n"
                    f"ACTION: search\nACTION_INPUT: {{\"query\": \"{q}\"}}")

        # --- 3) 纯对话追问：引用上文最终回答 ---
        if any(k in current for k in ("刚才", "上面", "之前", "再说一遍", "你说了什么", "继续说")) and finals:
            return (f"THOUGHT: 追问上文，从对话历史引用\n"
                    f"FINAL: 我刚才说的是：{finals[-1][:80]}")

        # --- 4) 闲聊兜底 ---
        if any(k in current for k in ("你好", "在吗", "hi", "hello")):
            return "THOUGHT: 问候语，直接回复\nFINAL: 你好！我是你的助手，可以帮你查天气、记待办、算数或搜资料。"
        return (f"THOUGHT: 无需工具的普通对话\n"
                f"FINAL: 收到：「{current[:40]}」。目前我可以帮你查天气、记待办、算数和搜资料，需要哪个？")

    @staticmethod
    def _city_from(observations) -> str:
        for o in reversed(observations):
            if "天气" in o:
                for c in MockLLM.CITIES:
                    if o.startswith(c):
                        return c
                m = re.match(r"([\u4e00-\u9fa5A-Za-z]{1,10}?)(今天|明天|后天|大后天)天气", o)
                if m:                              # 未收录城市也能被后续追问复用
                    return m.group(1)
        return None


def build_llm(use_mock: bool = True) -> BaseLLM:

    if use_mock:
        return MockLLM()
    return OpenAICompatibleLLM.from_env()
