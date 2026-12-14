"""最小可用 Agent 全功能测试。

覆盖: 工具注册机制 / 五个工具 / 输出解析 / ReAct 循环 / session 隔离与持久化 /
纯对话与带工具追问 / 上下文压缩 / 异常兜底 / max_steps 保护 / 执行 trace。
全部基于 MockLLM + 本地工具, 不联网, 秒级跑完。
运行: python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.llm import MockLLM, LLMError
from agent.memory import SessionContext, SessionStore, summarize_rounds
from agent.parser import parse
from agent.runtime import AgentRuntime
from agent.tools import (TodoStore, Tool, ToolRegistry, build_default_registry,
                         calculator_handler, weather_handler, _weather_for,
                         _real_weather, _real_search)


def make_runtime(session_id: str, tmpdir: str, llm=None, max_steps: int = 6):
    sstore = SessionStore(os.path.join(tmpdir, "sessions"))
    session = sstore.load(session_id) or SessionContext(session_id, "你是助手")
    registry = build_default_registry(TodoStore(os.path.join(tmpdir, "todos")), session_id)
    return AgentRuntime(llm or MockLLM(), registry, session, sstore,
                        max_steps=max_steps, verbose=False)


def offline_weather():
    """测试提速: 短路真实天气 API, 强制走降级 mock 路径。"""
    return mock.patch("agent.tools._real_weather", return_value=None)


def offline_search():
    """测试提速: 短路真实搜索, 强制走降级 mock 路径。"""
    return mock.patch("agent.tools._real_search", return_value=None)


class TestToolRegistry(unittest.TestCase):
    def test_register_and_schema(self):
        reg = ToolRegistry()
        reg.register(Tool("demo", "演示工具",
                          {"type": "object", "properties": {"a": {"type": "string"}}},
                          lambda a: "ok"))
        self.assertIn("demo", reg.names())
        prompt = reg.schemas_prompt()
        self.assertIn("demo", prompt)
        self.assertIn("演示工具", prompt)
        self.assertIn("Schema", prompt)          # 注册机制包含名称/描述/参数Schema

    def test_duplicate_register_raises(self):
        reg = ToolRegistry()
        tool = Tool("dup", "d", {}, lambda a: "")
        reg.register(tool)
        with self.assertRaises(ValueError):
            reg.register(tool)

    def test_execute_unknown_tool_is_error_observation(self):
        reg = ToolRegistry()
        self.assertTrue(reg.execute("nope", {}).startswith("Error"))

    def test_execute_tool_exception_becomes_error_text(self):
        reg = ToolRegistry()
        reg.register(Tool("boom", "会抛异常", {}, lambda a: 1 / 0))
        out = reg.execute("boom", {})
        self.assertIn("Error", out)
        self.assertIn("ZeroDivisionError", out)


class TestTools(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_weather(self):
        """降级路径(离线, 快): 真实API被短路, 断言季节 mock 格式与复现性"""
        with offline_weather():
            self.assertIn("北京今天天气", weather_handler({"city": "北京"}))
            self.assertIn("明天", weather_handler({"city": "上海", "date": "明天"}))
            self.assertIn("月球今天天气", weather_handler({"city": "月球"}))
            self.assertEqual(_weather_for("月球", "今天"), _weather_for("月球", "今天"))

    def test_weather_real_api_smoke(self):
        """真实数据源冒烟(联网): Open-Meteo 可达时验证; 无网自动跳过"""
        try:
            reply = _real_weather("北京", "今天")
        except Exception:
            self.skipTest("无网络, 跳过真实天气冒烟")
        self.assertIsNotNone(reply)
        self.assertIn("北京今天天气", reply)

    def test_todo_session_isolation_and_persist(self):
        s1, s2 = TodoStore(self.dir), TodoStore(self.dir)
        s1.add("win1", "任务A")
        s1.add("win1", "任务B")
        s2.add("win2", "任务C")
        self.assertEqual(s1.list("win1"), ["任务A", "任务B"])
        self.assertEqual(s2.list("win2"), ["任务C"])       # 窗口2 不受窗口1 影响
        # 重新实例化(模拟重启)后从磁盘恢复
        s3 = TodoStore(self.dir)
        self.assertEqual(s3.list("win1"), ["任务A", "任务B"])
        s3.remove("win1", 0)
        self.assertEqual(s3.list("win1"), ["任务B"])

    def test_default_registry_has_required_tools(self):
        reg = build_default_registry(TodoStore(self.dir), "s1")
        for name in ("todo", "calculator", "weather", "search"):
            self.assertIn(name, reg.names())
        self.assertEqual(len(reg.names()), 4)  # docs 目录不存在时不注册 read_docs


class TestParser(unittest.TestCase):
    def test_parse_action(self):
        p = parse("THOUGHT: 需要查天气\nACTION: weather\nACTION_INPUT: {\"city\": \"北京\"}")
        self.assertEqual(p.action, "weather")
        self.assertEqual(p.action_input, {"city": "北京"})
        self.assertEqual(p.thought, "需要查天气，调用".replace("，调用", "") or "需要查天气")
        self.assertFalse(p.is_final)

    def test_parse_final_multiline(self):
        p = parse("THOUGHT: 好了\nFINAL: 第一行\n第二行")
        self.assertTrue(p.is_final)
        self.assertIn("第一行", p.final)
        self.assertIn("第二行", p.final)

    def test_parse_bad_json(self):
        p = parse("ACTION: todo\nACTION_INPUT: {action: add}")   # 非法JSON
        self.assertEqual(p.action, "todo")
        self.assertEqual(p.action_input, {})
        self.assertIsNotNone(p.json_error)

    def test_parse_markdown_fence_tolerated(self):
        p = parse("```json\nACTION: calculator\nACTION_INPUT: {\"expression\": \"1+1\"}\n```")
        self.assertEqual(p.action_input, {"expression": "1+1"})


class TestMemory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_messages_mapping(self):
        s = SessionContext("t", "sys")
        s.add_user("你好")
        s.add_assistant("THOUGHT: q\nFINAL: 你好呀")
        s.add_observation("工具结果X")
        s.add_assistant("THOUGHT: r\nFINAL: 结论")
        msgs = s.build_messages()
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[-1]["content"], "THOUGHT: r\nFINAL: 结论")
        self.assertTrue(any(m["content"] == "Observation: 工具结果X" for m in msgs))

    def test_compression(self):
        s = SessionContext("t", "sys", max_rounds=4, keep_rounds=2)
        for i in range(10):                     # 10 轮对话
            s.add_user(f"问题{i}")
            s.add_assistant(f"THOUGHT: x\nFINAL: 答案{i}")
        msgs = s.build_messages()
        joined = "\n".join(m["content"] for m in msgs)
        self.assertIn("【历史对话摘要】", joined)     # 旧轮次被压缩成摘要
        self.assertIn("问题7", joined)              # 最近轮次保留
        self.assertNotIn("问题1\n", joined)         # 最旧轮次不再以原文出现
        self.assertLess(len(msgs), 22)              # 消息数明显少于全量

    def test_summarize_rounds_content(self):
        s = SessionContext("t", "sys")
        s.add_user("北京天气怎么样")
        s.add_assistant("THOUGHT: t\nACTION: weather\nACTION_INPUT: {}")
        text = summarize_rounds(s._split_rounds())
        self.assertIn("北京天气", text)
        self.assertIn("weather", text)

    def test_session_persist_roundtrip(self):
        store = SessionStore(self.dir)
        s = SessionContext("u1", "sys")
        s.add_user("hi")
        s.add_assistant("FINAL: hello")
        store.save(s)
        s2 = store.load("u1")
        self.assertEqual(s2.history, s.history)
        self.assertIn("u1", store.list_sessions())


class _AlwaysActionLLM:
    """死循环模拟: 永远要求调工具。"""
    def chat(self, messages):
        return "THOUGHT: 继续\nACTION: calculator\nACTION_INPUT: {\"expression\": \"1+1\"}"


class _BrokenLLM:
    def chat(self, messages):
        raise LLMError("模拟 API 宕机")


class TestRuntimeLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    # --- Step one~four 完整循环: 输入 -> 工具决策 -> 观察 -> 最终回复 ---
    def test_weather_loop(self):
        with offline_weather():
            rt = make_runtime("w1", self.dir)
            reply = rt.run("北京天气怎么样")
            self.assertIn("北京今天天气", reply)
            self.assertIn("weather", rt.last_trace.render())          # trace 记录了工具调用
            roles = [r for r, _ in rt.session.history]
            self.assertIn("observation", roles)                       # 工具结果进入上下文

    def test_calculator_loop(self):
        rt = make_runtime("w1", self.dir)
        reply = rt.run("帮我算一下 (3+4)*2 等于多少")
        self.assertIn("14", reply)

    def test_todo_add_and_query(self):
        rt = make_runtime("w1", self.dir)
        self.assertIn("已把", rt.run("记一下明天上午十点开产品评审会"))
        reply = rt.run("我的待办有哪些")
        self.assertIn("产品评审会", reply)

    def test_search_and_docs(self):
        with offline_search():                                   # 离线确定性
            rt = make_runtime("w1", self.dir)
            self.assertIn("离线模拟", rt.run("搜一下 Agent 框架对比"))   # 降级路径
        docs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
        rt2 = make_runtime("w2", self.dir)
        rt2.registry.register(
            __import__("agent.tools", fromlist=["make_read_docs_tool"]).make_read_docs_tool(docs_dir))
        self.assertIn("退货流程", rt2.run("帮我查一下产品FAQ文档"))

    def test_search_real_api_smoke(self):
        """真实搜索冒烟(联网): Bing 可达时验证真实结果; 无网自动跳过"""
        try:
            items = _real_search("Python 编程语言")
        except Exception:
            self.skipTest("无网络, 跳过真实搜索冒烟")
        self.assertIsNotNone(items)
        self.assertEqual(len(items), 3)                          # Bing 解析出前3条
        self.assertIn(" | ", items[0])                           # 标题|摘要 格式

    # --- session 管理: 双窗口互不干扰 ---
    def test_session_isolation(self):
        rt1 = make_runtime("win1", self.dir)
        rt2 = make_runtime("win2", self.dir)
        rt1.run("记一下窗口一的任务")
        rt2.run("记一下窗口二的任务")
        self.assertIn("窗口一的任务", rt1.run("我的待办有哪些"))
        self.assertNotIn("窗口一的任务", rt2.run("我的待办有哪些"))
        # 窗口1 继续聊, 上下文独立恢复
        rt1_again = make_runtime("win1", self.dir)                 # 模拟重新打开窗口1
        self.assertIn("窗口一的任务", rt1_again.run("我的待办有哪些"))

    # --- 追问: 纯对话追问 + 带工具的追问 ---
    def test_pure_followup(self):
        rt = make_runtime("w1", self.dir)
        first = rt.run("你好")
        second = rt.run("你刚才说了什么")
        self.assertIn("我刚才说的是", second)
        self.assertIn(first[:10], second)                          # 记住了上一轮状态

    def test_tool_followup(self):
        with offline_weather():
            rt = make_runtime("w1", self.dir)
            self.assertIn("北京", rt.run("北京天气怎么样"))
            self.assertIn("上海", rt.run("那上海呢"))                   # 复用对话里的意图
            self.assertIn("明天", rt.run("明天呢"))                     # 无城市, 从上文恢复城市

    def test_todo_add_not_blocked_by_keyword(self):
        """回归: '记一下周三交周报' 必须走 todo add, 不能被'周报'规则抢跑成 list"""
        rt = make_runtime("w1", self.dir)
        reply = rt.run("记一下周三交周报")
        self.assertIn("周三交周报", reply)
        # 换个新窗口写周报 -> 该窗口待办为空
        rt2 = make_runtime("w2", self.dir)
        self.assertIn("空", rt2.run("帮我写周报"))

    def test_bare_date_followup_reuses_city(self):
        """回归: '明天呢' 纯日期短句应从上文天气 Observation 恢复城市"""
        with offline_weather():
            rt = make_runtime("w1", self.dir)
            self.assertIn("北京", rt.run("北京天气怎么样"))
            self.assertIn("北京明天天气", rt.run("明天呢"))

    # --- 异常与保护 ---
    def test_max_steps_guard(self):
        rt = make_runtime("w1", self.dir, llm=_AlwaysActionLLM(), max_steps=3)
        reply = rt.run("开始")
        self.assertIn("最大步数", reply)

    def test_calculator_simple_expression(self):
        """回归: '1+1' 最短表达式必须触发 calculator(旧正则至少要4字符, 最简式漏配)"""
        rt = make_runtime("w1", self.dir)
        self.assertIn("2", rt.run("1+1"))
        self.assertIn("2", rt.run("1+1等于"))

    def test_weather_clarification_followup(self):
        """回归: 反问城市后用户补答'吉林', 应接回查询且未收录城市可查可追问"""
        with offline_weather():
            rt = make_runtime("w1", self.dir)
            self.assertIn("哪个城市", rt.run("天气怎么样"))      # 无城市 -> 模型反问
            self.assertIn("吉林今天天气", rt.run("吉林"))         # 澄清续答 -> 接回查询
            self.assertIn("吉林明天天气", rt.run("明天呢"))       # 新城市也能被后续追问复用

    def test_weather_arbitrary_city_direct_query(self):
        """回归: '查询吉林天气' 未收录城市应一轮直查, 不该反问"""
        with offline_weather():
            rt = make_runtime("w1", self.dir)
            self.assertIn("吉林今天天气", rt.run("查询吉林天气"))
            self.assertIn("乌鲁木齐明天天气", rt.run("查一下乌鲁木齐的明天天气"))

    def test_llm_error_fallback(self):
        rt = make_runtime("w1", self.dir, llm=_BrokenLLM())
        n_before = len(rt.session.history)
        reply = rt.run("在吗")
        self.assertIn("模型服务暂时不可用", reply)
        self.assertEqual(len(rt.session.history), n_before + 1)    # 只多了用户输入, 兜底不污染历史

    def test_trace_records_every_step(self):
        rt = make_runtime("w1", self.dir)
        rt.run("北京天气怎么样")
        text = rt.last_trace.render()
        for key in ("user_input", "llm_request", "tool_result", "parsed"):
            self.assertIn(key, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
