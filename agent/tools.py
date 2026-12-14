import ast
import datetime
import html
import json
import operator
import os
import random
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List


@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict
    handler: Callable[[Dict], str]


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"工具重复注册: {tool.name}")
        if not callable(tool.handler):
            raise TypeError(f"工具 {tool.name} 的 handler 不可调用")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"未注册的工具: {name}")
        return self._tools[name]

    def names(self) -> List[str]:
        return list(self._tools.keys())

    def execute(self, name: str, args: Dict) -> str:
        """统一执行入口：工具抛出的任何异常都转为错误文本观察，交给 LLM 处理。"""
        try:
            tool = self.get(name)
        except KeyError as e:
            return f"Error: {e}"
        try:
            return str(tool.handler(args or {}))
        except Exception as e:
            return f"Error: 工具 {name} 执行失败 - {type(e).__name__}: {e}"

    def schemas_prompt(self) -> str:
        """把全部工具渲染成给 LLM 看的说明文本（名称/描述/参数Schema/示例）。"""
        lines = []
        for t in self._tools.values():
            params = json.dumps(t.parameters, ensure_ascii=False)
            lines.append(
                f"- {t.name}: {t.description}\n  参数Schema: {params}"
            )
        return "\n".join(lines)

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg, ast.UAdd: operator.pos, ast.FloorDiv: operator.floordiv}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"不支持的表达式元素: {ast.dump(node)[:60]}")


def calculator_handler(args: Dict) -> str:
    expr = str(args.get("expression", "")).strip()
    if not expr:
        raise ValueError("缺少 expression 参数")
    result = _safe_eval(ast.parse(expr, mode="eval"))
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return f"{expr} = {result}"


class TodoStore:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self._cache: Dict[str, List[str]] = {}

    def _path(self, session_id: str) -> str:
        return os.path.join(self.data_dir, f"todos_{session_id}.json")

    def list(self, session_id: str) -> List[str]:
        if session_id not in self._cache:
            if os.path.exists(self._path(session_id)):
                with open(self._path(session_id), encoding="utf-8") as f:
                    self._cache[session_id] = json.load(f)
            else:
                self._cache[session_id] = []
        return self._cache[session_id]

    def add(self, session_id: str, content: str) -> List[str]:
        items = self.list(session_id)
        items.append(content)
        self._save(session_id)
        return items

    def remove(self, session_id: str, index: int) -> List[str]:
        items = self.list(session_id)
        if not 0 <= index < len(items):
            raise IndexError(f"待办序号越界: {index}，当前共 {len(items)} 条")
        items.pop(index)
        self._save(session_id)
        return items

    def _save(self, session_id: str) -> None:
        with open(self._path(session_id), "w", encoding="utf-8") as f:
            json.dump(self._cache[session_id], f, ensure_ascii=False, indent=2)


def make_todo_tool(store: TodoStore, session_id: str) -> Tool:
    def handler(args: Dict) -> str:
        action = str(args.get("action", "")).strip().lower()
        if action == "add":
            content = str(args.get("content", "")).strip()
            if not content:
                raise ValueError("add 需要 content 参数")
            return f"已添加「{content}」。当前待办: " + " | ".join(store.add(session_id, content))
        if action == "list":
            items = store.list(session_id)
            return "当前待办共{}条: {}".format(len(items), " | ".join(items) or "(空)")
        if action == "remove":
            return "已删除。当前待办: " + " | ".join(
                store.remove(session_id, int(args.get("index", -1))))
        raise ValueError(f"不支持的操作: {action}（可用: add/list/remove）")

    return Tool(
        name="todo",
        description="管理本会话的待办事项，支持添加(add)、查看(list)、删除(remove)",
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "list", "remove"],
                           "description": "操作类型"},
                "content": {"type": "string", "description": "add 时的待办内容"},
                "index": {"type": "integer", "description": "remove 时的序号(从0开始)"},
            },
            "required": ["action"],
        },
        handler=handler,
    )


# ---------------- weather: Open-Meteo 真实数据源 + 季节 mock 降级 ----------------
_CITIES = {
    "北京": (39.9042, 116.4074), "上海": (31.2304, 121.4737),
    "广州": (23.1291, 113.2644), "深圳": (22.5431, 114.0579),
    "杭州": (30.2741, 120.1551), "成都": (30.5728, 104.0668),
    "长春": (43.8171, 125.3235), "武汉": (30.5928, 114.3055),
    "西安": (34.3416, 108.9398), "吉林": (43.8465, 126.5608),
}                                   # (纬度, 经度) 表内城市零歧义直查; 键同时供意图识别
_DATE_SHIFT = {"今天": 0, "明天": 1, "后天": 2, "大后天": 3}
_NORTH_CITIES = {"北京", "长春", "西安", "天津", "吉林", "哈尔滨", "沈阳", "乌鲁木齐",
                 "济南", "石家庄", "太原", "兰州", "郑州", "大连", "呼和浩特", "银川", "西宁"}

# WMO weather code -> 中文
_WMO_CODE = {0: "晴", 1: "基本晴", 2: "局部多云", 3: "阴", 45: "雾", 48: "雾凇",
             51: "毛毛雨", 53: "毛毛雨", 55: "浓毛毛雨", 56: "冻毛毛雨", 57: "冻毛毛雨",
             61: "小雨", 63: "中雨", 65: "大雨", 66: "冻雨", 67: "冻雨",
             71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒",
             80: "阵雨", 81: "中阵雨", 82: "强阵雨", 85: "阵雪", 86: "阵雪",
             95: "雷阵雨", 96: "雷阵雨伴冰雹", 99: "雷阵雨伴冰雹"}


def _geocode(city: str):
    """Open-Meteo geocoding: 城市名 -> (lat, lon)。原名结果太弱(人口<10万)时加'市'重查, 避免同名小地名。"""
    def best(name):
        url = ("https://geocoding-api.open-meteo.com/v1/search?name="
               + urllib.parse.quote(name) + "&count=5&language=zh&format=json")
        with urllib.request.urlopen(url, timeout=5) as r:
            results = json.loads(r.read().decode("utf-8")).get("results") or []
        if not results:
            return None
        # 中文语境优先中国 + 人口加权(把"吉林里"这种同名村庄排掉)
        return max(results, key=lambda x: (x.get("population") or 0)
                   + (10 ** 10 if x.get("country_code") == "CN" else 0))

    top = best(city)
    if top is None:
        return None
    if (top.get("population") or 0) < 100_000 and not city.endswith("市"):
        retry = best(city + "市")
        if retry is not None:
            tops = [retry, top]
            top = max(tops, key=lambda x: (x.get("population") or 0)
                      + (10 ** 10 if x.get("country_code") == "CN" else 0))
    return top["latitude"], top["longitude"]


def _real_weather(city: str, date: str):
    """Open-Meteo 真实天气; 拿不到返回 None(交由降级)。"""
    coords = _CITIES.get(city) or _geocode(city)
    if coords is None:
        return None
    lat, lon = coords
    idx = _DATE_SHIFT.get(date, 0)
    url = (f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
           f"&daily=temperature_2m_max,temperature_2m_min,weather_code"
           f"&timezone=auto&forecast_days=4")
    with urllib.request.urlopen(url, timeout=5) as r:
        daily = json.loads(r.read().decode("utf-8")).get("daily")
    if not daily:
        return None
    codes = daily["weather_code"]
    i = min(idx, len(codes) - 1)
    sky = _WMO_CODE.get(codes[i], "多云")
    tmin = round(daily["temperature_2m_min"][i])
    tmax = round(daily["temperature_2m_max"][i])
    return f"{city}{date}天气: {sky}, {tmin}~{tmax}℃"


def _season_profile(city: str):
    """按真实月份返回 (温度区间, 天气池)——mock 数据也要符合季节常识, 否则演示露怯。"""
    month = datetime.date.today().month
    north = city in _NORTH_CITIES
    if month in (12, 1, 2):                        # 冬: 北方零下+雪, 南方湿冷
        return ((-14, -2), ("晴", "多云", "阴", "小雪", "中雪")) if north \
            else ((5, 12), ("阴", "小雨", "多云", "晴"))
    if month in (3, 4, 5):                         # 春
        return ((2, 15), ("晴", "多云", "阴", "大风")) if north \
            else ((14, 22), ("小雨", "阴", "多云", "晴"))
    if month in (6, 7, 8):                         # 夏: 雷阵雨
        return ((20, 32), ("晴", "多云", "雷阵雨")) if north \
            else ((26, 35), ("晴", "多云", "小雨", "雷阵雨"))
    return ((8, 18), ("晴", "多云", "阴", "小雨"))  # 秋


def _weather_for(city: str, date: str) -> str:
    """降级 mock: 季节合理 + 同一天内可复现(测试稳定), 隔天自然变化。"""
    (lo, hi), sky_pool = _season_profile(city)
    shift = _DATE_SHIFT.get(date, 0)
    today = datetime.date.today()
    rng = random.Random(f"{city}{date}{today:%Y%m%d}")
    temp = rng.randint(lo, hi) + shift
    sky = sky_pool[(shift + len(city)) % len(sky_pool)]
    return f"{city}{date}天气: {sky}, {temp}~{temp + 4}℃"


def weather_handler(args: Dict) -> str:
    city = str(args.get("city", "")).strip()
    date = str(args.get("date", "今天")).strip()
    if not city:
        raise ValueError("缺少 city 参数")
    try:
        result = _real_weather(city, date)     # 优先真实数据源(Open-Meteo, 免费无Key)
        if result:
            return result
    except Exception:
        pass                                   # 网络异常/服务不可达 -> 降级季节 mock
    return _weather_for(city, date)


def _real_search(query: str):
    """Bing 网页搜索(免Key, 标准库): 解析结果块, 返回前3条 "标题 | 摘要 (链接)"; 失败返回 None(交由降级)。"""
    url = ("https://www.bing.com/search?q=" + urllib.parse.quote(query)
           + "&count=10&setlang=zh-CN")
    req = urllib.request.Request(url, headers={
        # 反爬关键: 浏览器 UA + 中文语言头, 缺了会被 302 到验证页
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
        "Accept-Language": "zh-CN,zh;q=0.9",
    })
    with urllib.request.urlopen(req, timeout=6) as r:
        page = r.read().decode("utf-8", "ignore")
    items = []
    for b in re.findall(r'<li class="b_algo".*?</li>', page, re.S):
        head = re.search(r'<h2[^>]*><a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', b, re.S)
        if not head:
            continue
        title = html.unescape(re.sub("<[^>]+>", "", head.group(2))).strip()
        link = html.unescape(head.group(1))
        cap = re.search(r'<p[^>]*>(.*?)</p>', b, re.S)
        snippet = html.unescape(re.sub("<[^>]+>", "", cap.group(1))).strip()[:120] if cap else ""
        items.append(f"{title} | {snippet} ({link})")
        if len(items) >= 3:
            break
    return items or None


def search_handler(args: Dict) -> str:
    """真实搜索优先(Bing, 免费无Key), 失败降级确定性 mock(离线可演示/测试)。"""
    query = str(args.get("query", "")).strip()
    if not query:
        raise ValueError("缺少 query 参数")
    try:
        items = _real_search(query)
        if items:
            return "[搜索] 关于「" + query + "」:\n" + \
                "\n".join(f"{i + 1}. {x}" for i, x in enumerate(items))
    except Exception:
        pass                                   # 网络异常/HTML改版 -> 降级 mock
    return (f"[搜索] 关于「{query}」(离线模拟): "
            f"共找到 3 条结果，主要内容围绕 {query} 的定义、应用场景与常见问题。"
            f"(生产环境替换为真实搜索 API 即可)")


def make_read_docs_tool(docs_dir: str) -> Tool:
    """读取指定目录下的文本文档（限制目录内访问，防路径穿越）。"""
    docs_dir = os.path.abspath(docs_dir)

    def handler(args: Dict) -> str:
        filename = str(args.get("filename", "")).strip()
        if not filename:
            raise ValueError("缺少 filename 参数")
        path = os.path.abspath(os.path.join(docs_dir, filename))
        if not path.startswith(docs_dir + os.sep):
            raise ValueError("不允许访问目录之外的文件")
        if not os.path.exists(path):
            return f"Error: 文档不存在: {filename}（可用: {', '.join(os.listdir(docs_dir)) or '无'}）"
        with open(path, encoding="utf-8") as f:
            text = f.read()
        return f"[{filename}] 内容如下:\n{text[:800]}"

    return Tool(
        name="read_docs",
        description="读取本地知识文档的内容（仅限 docs 目录内的 txt/md 文件）",
        parameters={
            "type": "object",
            "properties": {"filename": {"type": "string", "description": "文档文件名"}},
            "required": ["filename"],
        },
        handler=handler,
    )


def build_default_registry(todo_store: TodoStore, session_id: str,
                           docs_dir: str = None) -> ToolRegistry:
    """组装默认工具集。"""
    reg = ToolRegistry()
    reg.register(make_todo_tool(todo_store, session_id))
    reg.register(Tool(
        name="calculator",
        description="计算数学表达式，支持 + - * / % ** 和括号",
        parameters={"type": "object",
                    "properties": {"expression": {"type": "string",
                                                  "description": "如 (3+4)*2"}},
                    "required": ["expression"]},
        handler=calculator_handler,
    ))
    reg.register(Tool(
        name="weather",
        description="查询指定城市今天/明天/后天的天气",
        parameters={"type": "object",
                    "properties": {"city": {"type": "string", "description": "城市名"},
                                   "date": {"type": "string", "enum": list(_DATE_SHIFT),
                                            "description": "默认今天"}},
                    "required": ["city"]},
        handler=weather_handler,
    ))
    reg.register(Tool(
        name="search",
        description="联网搜索资料（Bing 真实搜索，离线自动降级为模拟结果）",
        parameters={"type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"]},
        handler=search_handler,
    ))
    if docs_dir and os.path.isdir(docs_dir):
        reg.register(make_read_docs_tool(docs_dir))
    return reg
