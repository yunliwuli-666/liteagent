# AI Prompt 设计说明

本项目的 Prompt 体系分三层：**system 角色层 → 输出协议层 → 工具 Schema 层**。全部 prompt 都是纯文本、随消息组装（`memory.build_messages()`）动态进入模型 context，不依赖 function calling 等模型侧特性。

```
messages[0]  system  = 角色设定 + 当前日期 + 工具清单(Schema 渲染) + 输出协议(PROTOCOL_PROMPT)
messages[1+] system  = 压缩摘要(仅当轮次超限时出现, 见 README §6)
messages[2+] 对话区   = user / assistant(结构化决策原文) / user("Observation: ...")
```

---

## 1. System Prompt（main.py 构造）

```text
你是一个最小可用 Agent（助手小助）。当前日期: {今天}.
你可以使用以下工具，基于参数 Schema 自主决策是否调用:
{tools}

<PROTOCOL_PROMPT 全文, 见下节>
```

设计意图：

- **身份 + 能力边界**：一句话告诉模型"你是谁、靠什么工具干活"，让模型知道决策空间是"调工具或直答"，而不是自由发挥。
- **当前日期动态注入**：weather 等工具的"今天/明天"语义依赖真实日期；日期在 `build_runtime()` 里用 `datetime.date.today()` 每次启动生成，避免硬编码过期。
- **{tools} 占位符**：由 `ToolRegistry.schemas_prompt()` 渲染——每注册一个新工具，这里自动多一段 Schema，prompt 与注册表永远一致，不存在"prompt 写死工具清单"的漂移问题。

## 2. 输出协议 PROTOCOL_PROMPT（llm.py）

```text
你必须严格按以下两种格式之一输出，不要输出其他内容:

格式A(需要调用工具):
THOUGHT: <简述你的推理>
ACTION: <工具名>
ACTION_INPUT: <仅一行合法JSON参数>

格式A执行后你会收到 Observation 结果，可继续调用工具或给出最终答案。

格式B(给出最终答案):
THOUGHT: <简述你的推理>
FINAL: <给用户的完整回答>
```

设计意图与取舍：

- **结构化文本协议，而非 function calling**：模型无关（任意 OpenAI 兼容模型都能遵守）、解析逻辑完全自控（`parser.py`）、格式错误可以"回喂自纠"而不是直接报错。代价是解析器要自己做容错（markdown 围栏、大小写、非法 JSON），这是 parser.py 的职责。
- **ACTION_INPUT 强制单行 JSON**：降低多行解析歧义；`parser` 对非法 JSON 不抛异常，而是记 `json_error` 并回喂格式提示，让模型下一步自纠。
- **"你会收到 Observation 结果"**：提前告诉模型工具结果的回传形态，真模型收到 `Observation:` 消息即知道进入收尾阶段。

## 3. 工具 Schema 渲染（ToolRegistry.schemas_prompt）

每个注册工具渲染成一段：

```text
- weather: 查询指定城市今天/明天/后天的天气
  参数Schema: {"type": "object", "properties": {"city": {"type": "string", ...}, "date": {...}}, "required": ["city"]}
```

`description` 与参数 `description` 是模型决策的主要依据（如 `date` 的 enum 枚举"今天/明天/后天/大后天"直接约束了模型输出合法值），所以新增工具时把 Schema 描述写清楚，比在 system prompt 里加规则更有效。

## 4. 观察文本契约（工具 → 模型）

工具 Observation 是"半结构化数据"，模型靠前缀识别类型并整理成回答。本项目约定如下（MockLLM 的收尾分支按此逐条实现，见 `llm.py`）：

| 前缀/格式 | 工具 | 模型收尾行为 |
|---|---|---|
| `已添加「X」。当前待办: ...` | todo add | 提取条目名告知用户 |
| `当前待办共N条: a \| b` / `(空)` | todo list | 编号列表 / 如实告知为空 |
| `[搜索] 关于「Q」:\n1. 标题 \| 摘要 (链接)` | search（真实与降级统一前缀） | 转述前 3 条结果 |
| `[文件名] 内容如下:\n...` | read_docs | 提炼第一条 Q/A 要点 |
| `<算式> = <结果>` | calculator | 报出结果值 |
| `城市+日期+天气: 天况, 温度区间` | weather | 转述天气 |
| `Error: ...` | 任意工具异常 | 视为观察，换方案或告知失败 |
| `FormatError: 你的输出不符合协议...` | runtime 自纠 | 重新按协议输出 |

这个契约表是 prompt 体系与工具体系的"接缝"：修改任何工具的返回格式前，先核对这张表——MockLLM 收尾分支与真模型的整理行为都依赖它。

## 5. FormatError 自纠回喂（runtime.py）

当模型输出既无 `FINAL:` 也无 `ACTION:` 时，runtime 不重试调用，而是把错误提示作为 Observation 回灌：

```text
FormatError: 你的输出不符合协议，必须包含 'FINAL:' 或 'ACTION:'+'ACTION_INPUT:'，请重新按格式输出。
```

模型下一轮看到自己的违规输出 + 明确的格式要求，通常一次就能自纠；连续失败由 `max_steps` 兜底。这比"内部重试"便宜且对真模型更有效——它把纠错决策交还给模型本身。
