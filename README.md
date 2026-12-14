# mini-agent — 从零实现的最小可用 Agent

不依赖任何 Agent 框架（langgraph / openhands 等），只用 Python 标准库实现：基本循环、工具注册与调用、LLM 输出解析、session 管理、context 压缩、异常处理、trace 日志、32 个单元测试。

## 快速运行

```bash
# 内置 MockLLM，无需 API Key，开箱即用
python3 main.py --session-id userA_window1

# 交互示例
你> 查一下北京天气
Agent> 查到了：北京今天天气: 晴, -5~3℃        # Open-Meteo 真实数据，每日更新
你> 记一下周三交周报
Agent> 已把「周三交周报」记进待办列表了，还有其他安排吗？
你> 明天呢
Agent> 查到了：北京明天天气: 多云, -3~2℃      # 从上下文召回城市，自动追问日期语义
你> /trace          # 查看本会话工具调用 trace
你> /sessions       # 列出所有历史 session
你> /exit
```

```bash
# 跑测试（32 个用例，约 3 秒）
python3 -m unittest tests.test_agent -v

# 接真模型（OpenAI 兼容协议）：项目根目录建 .env
#   OPENAI_API_KEY=sk-xxx
#   OPENAI_BASE_URL=https://xxx/v1
#   MODEL=qwen-plus
python3 main.py --llm api --session-id s1
```

## 1. 架构总览

```
main.py                     CLI 入口（REPL + /trace /sessions /switch 命令）
agent/
  ├── runtime.py            AgentRuntime：核心循环 + TraceLogger
  ├── llm.py                LLM 抽象：OpenAICompatibleLLM（真模型）/ MockLLM（确定性模拟）
  ├── parser.py             LLM 输出解析器
  ├── tools.py              Tool / ToolRegistry / todo·calculator·weather·search·read_docs
  └── memory.py             SessionContext（context 构建+压缩）/ SessionStore（持久化）
docs/
  ├── AI_PROMPT.md          Prompt 设计说明（system/协议/Schema/观察契约）
  ├── PROBLEM_LOG.md        问题解决记录（10 个真实 bug 的现象/根因/修复/教训）
  └── 产品FAQ.txt           read_docs 工具的示例知识文档
tests/test_agent.py          32 个单元测试
LICENSE / .gitignore         MIT 协议、发布配置
```

一次 `run("北京天气怎么样")` 的数据流：

```
用户输入
  → memory.build_messages()   # 历史 + 工具观察 → 模型消息序列（超限自动压缩）
  → llm.chat(messages)        # 返回结构化文本
  → parser.parse()            # 拆出 thought / action+input / final
  ├─ FINAL → 写入历史 → 返回给用户，结束
  └─ ACTION → registry.execute() → Observation
              → 写入历史 → 回到 llm.chat()（循环，直到 FINAL 或 max_steps）
  全程 trace.log() 记录每一步
```

## 2. 基本循环（runtime.py）

```python
def run(self, user_input):
    self.memory.add_user(user_input)
    for step in range(self.max_steps):              # 死循环保护：最多 6 步
        messages = self.memory.build_messages()
        try:
            raw = self.llm.chat(messages)
        except LLMError:                            # 模型故障：兜底回复，不污染历史
            return "（模型服务暂时不可用，请稍后再试）"
        parsed = parse(raw)
        if parsed.is_final:                         # 出口 1：最终答案
            self.memory.add_assistant(raw); return parsed.final
        if parsed.is_action:                        # 调工具 → 观察 → 继续循环
            obs = self.registry.execute(parsed.action, parsed.action_input)
            self.memory.add_observation(obs); continue
        self.memory.add_observation(FORMAT_HINT)    # 格式错误 → 回喂自纠
    return "（已达最大步数…）"                        # 出口 2：步数保护
```

三个出口：`FINAL` 正常结束、`LLMError` 降级兜底、`max_steps` 死循环保护——任何异常路径都会给用户一个明确回复，不会静默挂掉。

## 3. 工具注册机制（tools.py）

每个工具 = 名称 + 描述 + 参数 Schema + handler，注册后自动渲染成 prompt 里的工具清单，LLM 基于 Schema 自主决策：

```python
Tool(
  name="weather",
  description="查询城市天气预报",
  parameters={"type": "object", "properties": {
      "city": {"type": "string", "description": "城市名，如：北京"},
      "date": {"type": "string", "description": "今天/明天/后天", "default": "今天"}},
    "required": ["city"]},
  handler=lambda args: ...
)
```

内置 5 个工具：`todo`（**必做**，list/add/remove，按 session 隔离 + JSON 落盘）、`calculator`（AST 白名单求值，不用 eval）、`weather`（**真实数据源 Open-Meteo**，免费无 Key；内置 10 城坐标表防同名歧义，表外城市 geocoding+人口排序；网络不可用自动降级季节 mock）、`search`（**真实搜索 Bing 网页版**，免 Key、免 SDK；解析结果块取前 3 条标题/摘要/链接，网络异常或改版自动降级 mock）、`read_docs`（读本地文档，带路径穿越防护）。新工具只需写一个 `Tool` 注册进去，循环和解析零改动。

## 4. LLM 输出解析（parser.py）

采用结构化文本协议（不依赖 function calling，解析逻辑自实现，可适配任意模型）：

```
格式A（需要工具）              格式B（直接回答）
THOUGHT: 思考过程              THOUGHT: 思考过程
ACTION: 工具名                 FINAL: 最终答案
ACTION_INPUT: {"key": "v"}
```

解析器容错策略：剥离 markdown 代码围栏、key 大小写不敏感、JSON 解析失败不抛异常（记 `json_error`，把格式提示回喂给模型让它自纠）、多行 final/thought 支持续行。

## 5. Session 管理（memory.py）

- 每个 session 独立 `SessionContext`：窗口1、窗口2 的历史互不可见——用户 A 在窗口1 记的待办，窗口2 查不到。
- `SessionStore` 落盘到 `sessions/<session_id>.json`，随时回来接着聊：重启进程后历史、待办全部恢复（session_id 用正则校验防路径注入）。
- todo 数据同样按 session 隔离落盘（`sessions/todos/todos_<sid>.json`）。

## 6. Context 管理：Memory 的放置方式与召回时机

这是本题的核心设计判断。我把进入模型 context 的信息分成四类，**区别对待**：

| 信息 | 是否进 context | 理由 |
|---|---|---|
| 用户输入 | 全量保留 | 对话的锚点，砍掉会答非所问 |
| Agent 最终回答 | 保留（超限时压缩成一行摘要） | 纯对话追问"你刚才说了什么"必须能回上 |
| 工具 Observation | 进，但以 `Observation:` 前缀标记 | 是带工具追问的依据（"北京→那上海呢→明天呢"靠它恢复城市和日期）；它是中间产物，价值随轮次衰减，压缩时优先裁 |
| 工具原始 Schema | 每轮只渲染一份放在 system 区 | 固定信息不随轮次膨胀 |

**具体策略（memory.py）：**

1. **按"轮"而非按"条"管理**：以 user 消息开启新轮，一轮 = 用户输入 + N 次(工具观察+模型决策) + 最终回答。
2. **滑动窗口 + 压缩**：超过 `max_rounds=12` 轮时，只保留最近 `keep_rounds=6` 轮原文；被挤出的旧轮压缩成一行摘要（`(用户问:X；调用工具[y]；答:Z)`），以 system 消息插在上下文最前面——**丢细节、留骨架**，保证"三天前问过什么"这类问题仍可答。
3. **工具观察降级**：observation 在历史里映射为 `user: "Observation: ..."`，压缩轮次时旧观察只保留工具名，不保留全文。

**为什么这样分？** 用户输入和最终回答是"对话事实"，丢了直接答错；observation 是"执行过程"，最新一条对后续决策有指导价值（追问复用），旧的只剩审计价值，所以它是最先被压缩的对象。这套取舍在真实场景里的对应做法就是：短期窗口放原文，长期记忆放摘要/向量检索——本项目实现的是前者并给后者留了接口（`summarize_rounds` 可替换成 LLM 摘要）。

### 放置方式（写入侧）：每类信息有固定位置

| 信息 | 放置位置 | 形态 |
|---|---|---|
| system prompt + 工具 Schema | `messages[0]`（system 区） | 每轮由 `build_messages()` 重建，固定一份，不随轮次膨胀 |
| 压缩摘要（旧轮骨架） | 紧随主 system 的第二条 system 消息 | 常驻：`(用户问:X；调用工具[y]；答:Z)` |
| 近 6 轮原文（用户输入/回答/观察） | 对话区 user/assistant 交替 | 全文；observation 以 `Observation:` 前缀标记 |
| session 历史 / 待办状态 | `sessions/<sid>.json` / `todos_<sid>.json` | 全量落盘，进程重启完整恢复 |

### 召回时机（读取侧）：按触发消息类型，从固定位置取回

召回不是主动检索，而是**对话状态驱动的定点取回**——什么消息进来，决定去哪取什么：

| 触发消息 | 召回内容 | 召回来源 | 代码位置 |
|---|---|---|---|
| 带工具追问："那上海呢""明天呢" | 上次的城市/日期参数 | 最近一条 weather Observation（正则提取） | `llm.py _city_from` |
| 纯对话追问："你刚才说了什么" | 上次最终回答 | 最近一条 assistant FINAL（截断 80 字） | `llm.py finals[-1]` |
| 澄清补答：反问"哪个城市"后用户答"吉林" | 上轮反问意图 + 拼接补答 | `finals[-1]` 含"哪个城市"的续答分支 | `llm.py` 决策轮首分支 |
| 跨轮旧事："我之前问过什么" | 旧轮骨架 | `messages[1]` 的压缩摘要 | `memory.py summarize_rounds` |
| 重启恢复 | 全部历史 + 待办 | JSON 落盘 | `memory.py SessionStore.load` |

**真模型与 MockLLM 的差异正好说明这套设计**：真模型靠注意力"看到"上下文里的信息——只要**放置位置正确，召回自动发生**；MockLLM 没有注意力，每条召回都必须显式编码（`_city_from`、`finals[-1]`）。所以上表就是一份"上下文召回的可执行说明书"：换真模型（`--llm api`）时放置逻辑零改动，召回质量由模型注意力接管。

## 7. 异常处理矩阵

| 异常 | 处理 | 用户看到 |
|---|---|---|
| LLM 网络/服务故障 | 捕获 `LLMError`，兜底回复，**不写入历史**（避免污染上下文） | "模型服务暂时不可用，请稍后再试" |
| 工具抛异常 | Registry 统一捕获 → 转成 `Error: ...` 观察 | 观察进入历史，Agent 可据此换方案重试 |
| 工具名不存在 | 转成错误观察 | 同上 |
| LLM 输出格式错误 | 格式提示回喂，给模型自纠机会 | 无感自纠；连续错由 max_steps 兜底 |
| 死循环（永远 ACTION） | `max_steps=6` 硬保护 | "已达最大步数"说明 |
| 落盘失败 | `store.save()` 静默捕获 | 不影响当轮回复，只是重启后丢历史 |

## 8. Trace 日志

`TraceLogger` 记录每次 run 的每一步：`user_input → llm_call → parsed(action/final) → tool_call → tool_result → final`，支持 `/trace` 命令实时查看。作用：调试 Agent 决策、面试时展示可观测性设计。测试里断言 trace 包含 tool_call/tool_result 关键步骤。

## 9. 测试（tests/test_agent.py，32 例全绿，约 3 秒）

| 测试类 | 覆盖 |
|---|---|
| TestToolRegistry | 注册/schema 渲染/重复注册报错/未知工具转错误观察/工具异常转错误文本 |
| TestTools | calculator(含除零)、weather、search、todo 三窗口隔离+落盘恢复+remove、默认注册表 |
| TestParser | action 解析/多行 final/非法 JSON 不炸/markdown 围栏容错 |
| TestMemory | observation 映射、压缩断言(旧轮摘要化、问题原文被挤出)、summarize_rounds、session 持久化 roundtrip |
| TestRuntimeLoop | 天气/计算/todo/搜索+文档完整循环、**双窗口隔离**、**会话恢复**、**纯对话追问**、**带工具追问(城市/日期复用)**、澄清续答、任意城市直查、max_steps 保护、LLM 故障兜底、trace 完整性、5 条回归用例(规则抢跑/裸日期追问/1+1/澄清补答/记待办不被抢跑) |

设计原则：单元测试全部离线——MockLLM 确定性模拟 + 真实数据源 `mock.patch` 短路（`offline_weather`/`offline_search`），毫秒级完成、断言具体结果；另设天气/搜索两条**联网冒烟用例**验证真实链路（无网自动跳过）。

## 11. 项目文档

- [docs/AI_PROMPT.md](docs/AI_PROMPT.md)——Prompt 设计说明：system 角色层 / 输出协议层 / 工具 Schema 层 / 观察文本契约 / 自纠回喂
- [docs/PROBLEM_LOG.md](docs/PROBLEM_LOG.md)——问题解决记录：开发中 10 个真实 bug 的现象、根因、修复与教训（规则优先级、降级链、消歧、测试隔离的由来）

## 10. 已知边界（诚实说明）

- MockLLM 是关键词规则模拟，验证的是 **Runtime 的循环/解析/记忆/容错链路**，不代表真实模型的决策质量；接真模型只需换 `--llm api`，Runtime 零改动。
- `search` 优先真实数据源 Bing 网页版（免 Key；依赖结果页 HTML 结构，改版或网络异常时降级为确定性 mock——真实与降级的观察文本前缀统一为 `[搜索]`，LLM 收尾轮无感知）；`weather` 优先真实数据源 Open-Meteo（免费无 Key，日级数据每天更新），网络异常/不可达时降级为按**真实月份+南北方**生成的季节 mock（同一天内固定种子可复现，隔天变化）——测试用 mock 短路保证离线快速，另有两条联网冒烟用例（天气/搜索，无网自动跳过）。
- 压缩摘要是模板拼接，不是 LLM 摘要——真实升级路径已在 `summarize_rounds` 留出接口。
