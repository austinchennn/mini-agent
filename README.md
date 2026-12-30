# mini-agent

从零实现的最小可用 Agent。运行时**只用 Python 标准库**，没有使用任何 Agent 框架；Agent Runtime（循环、工具注册、输出解析、session、context、trace）全部自己实现，约 1000 行。

## 运行方式

需要 Python 3.10+，无需安装任何依赖。

```bash
python3 -m unittest discover -s tests -t .
```

测试用脚本化的假 LLM 和本地假 HTTP 服务，**不需要 API key、不访问外网**。

对话需要一个 OpenAI 兼容的接口，密钥只从环境变量读取（仓库里没有任何密钥，`.env` 已被 gitignore）：

```bash
export LLM_API_KEY=...   LLM_MODEL=...   LLM_BASE_URL=...   # BASE_URL 可选
python3 -m miniagent --user alice --session win1 --verbose
```

交互命令：`/switch <session>` 切换或新建窗口，`/sessions` 列出窗口，`/trace` 查看上一轮的工具调用，`/exit` 退出。退出后用同样的 `--user/--session` 再启动即可接着聊。

## 系统设计

```
miniagent/
  agent.py          主循环 Agent.run()
  parser.py         LLM 输出解析（思考 / 工具调用 / 最终答案）
  tools.py          Tool、ToolRegistry、参数 Schema 校验、超时与重试
  builtin_tools.py  calculator / search(mock) / weather(mock) / todo
  context.py        组装 context、压缩
  session.py        Session 数据结构与落盘、session 锁
  llm.py            OpenAI 兼容客户端（urllib）、测试用 ScriptedLLM
  trace.py          JSONL 执行日志
```

### 主循环

`Agent.run(user_id, session_id, user_input)` 处理一轮用户输入：

1. 拿 session 锁，从磁盘加载 session；如 context 超预算，先压缩。
2. 把用户输入追加到历史。
3. 循环（最多 `max_steps` 次，默认 8）：
   - 组装 context，调用 LLM；
   - 解析输出。解析失败 → 把错误原因回给模型重写（消耗一步）；
   - 是最终答案 → 结束；是工具调用 → 执行工具，把调用和结果追加到历史，继续循环。
4. 步数用完 → 再调一次 LLM，要求只基于已有信息作答；仍不行则返回固定兜底话术。
5. 追加一条 final，保存 session。

无论正常结束、步数用完还是 LLM 挂掉，每一轮都以一条 final 收尾，所以历史永远由完整的轮组成。

### 输出协议与解析

没有用厂商的原生 function calling，而是自定义文本协议，原因：题目要求自己实现解析；且这样对任何能输出文本的模型都可用。

```json
{"thought": "...", "action": "tool",  "tool": "weather", "args": {"city": "广州"}}
{"thought": "...", "action": "final", "answer": "..."}
```

解析器的容错：

- 模型在 JSON 外包代码块或加解释文字 → 从每个 `{` 位置尝试 `raw_decode`，取第一个带 `action` 的对象。
- 完全没有 JSON 的纯文本 → 视为直接回答。
- 其他不合协议的情况 → `ParseError`，错误消息会回给模型。

代价是不如原生 function calling 稳定（依赖模型守格式），所以才需要上面的纠错回路。

### 工具

每个工具 = 名称 + 描述 + 参数 JSON Schema + 函数 + `idempotent` 标记 + 超时。Schema 被渲染进 system prompt 供 LLM 决策，同时用于执行前的参数校验（实现了 type / enum / required / properties / items 子集）。

`ToolRegistry.execute` 把所有失败（未知工具、参数不合法、工具抛异常、超时）都收敛成 `ToolResult(ok=False, 错误信息)` 回给 LLM，不会让异常打断主循环。

超时重试只对声明了 `idempotent=True` 的工具做（calculator / search / weather）。`todo` 的 add 不是幂等的，超时后不重试，并在错误信息里提示"操作可能已生效"。

calculator 用 AST 白名单求值，不使用 `eval`。

### Session

- 一个 session 一个文件：`data/sessions/<user_id>/<session_id>.json`，包含历史消息、摘要、工具状态（todos）、轮数。
- 每次请求从磁盘读、结束时原子写回（临时文件 + rename），进程内不缓存，所以重启后可直接接着聊。
- todo 数据放在 `session.state` 里，因此天然按窗口隔离：窗口 1 和窗口 2 的待办互不可见。
- 每个 session 一把锁，同一窗口的并发请求串行执行；不同窗口互不阻塞。
- `user_id` / `session_id` 会拼进路径，用正则限制字符集，防止路径穿越。

### Memory：召回时机与放置方式

这里的 memory 分三层，召回方式不同：

| 层 | 内容 | 召回时机 | 放在 context 的哪里 |
|----|------|----------|---------------------|
| 短期：最近几轮原始消息 | 用户输入、工具调用、工具结果、最终回答 | **每次**调用 LLM 时全量带上 | system 之后，按时间顺序，越新越靠后 |
| 中期：摘要 | 被压缩掉的旧轮次的摘要 | **每次**调用 LLM 时带上 | system 消息的末尾（静态 prompt 和工具清单之后） |
| 会话状态：todos | 结构化数据，存在 `session.state` | **按需**：模型调用 `todo list` 时才进入 context | 作为工具结果，出现在当前轮的末尾 |

放置顺序是"越稳定越靠前"：

```
[system]  静态指令 + 工具 Schema      ← 进程内永不变
          更早对话的摘要               ← 只在压缩时变
[user / assistant / user ...]  历史   ← 只追加
[user]    本次输入或最新工具结果       ← 每步都变
```

这样做有两个考虑：模型对末尾内容更敏感，最新的输入和工具结果放在最后；前缀稳定，推理侧的 KV cache / prompt cache 能命中更长的前缀。

为了保持前缀稳定，还做了这几件事：

- 工具清单只渲染一次，按注册顺序输出。
- 工具结果在**写入历史时**截断（默认 1500 字符），而不是每次组装时截断。
- 压缩只在一轮开始前做，轮内历史只追加不修改。

待办没有常驻 context，是因为它可能很长，而且大多数轮次用不到；需要时模型通过工具取，取到的是最新值。

### 哪些信息进 context

| 信息 | 是否进 context | 理由 |
|------|----------------|------|
| 用户输入 | 是 | 追问的前提 |
| 工具调用（工具名 + 参数） | 是 | 模型需要知道结果是怎么来的，也避免重复调用 |
| 工具结果 | 是，超长截断 | "带着工具的追问"依赖它，例如查完天气后问"要带伞吗" |
| 最终回答 | 是 | 用户的追问常常指代它 |
| 思考过程 | **仅当前轮** | 它是推进本轮多步推理的草稿；一轮结束后结论已体现在工具结果和回答里 |
| 格式纠错对话 | 仅在纠错期间，且不入库 | 属于噪音，回到正轨后立即丢弃 |

思考过程跨轮丢弃的代价：新一轮开始时，上一轮那段的缓存前缀会失效一次（因为渲染结果变了）。换来的是之后每次调用都少带这些 token。

### 压缩

每轮开始前估算 context 大小（用字符数近似 token，默认预算 12000）。超出时：

1. 按"轮"切分，保留最近 `keep_recent_turns` 轮（默认 4）原文。按轮切保证一次工具调用和它的结果不会被拆开。
2. 更早的轮次连同已有摘要一起交给 LLM，合并成新的摘要。
3. 摘要调用失败时降级：机械保留每轮"用户问了什么 / 助手答了什么"的前 100 字。压缩失败不阻塞对话。

### 异常处理

| 情况 | 处理 |
|------|------|
| LLM 输出不合协议 | 错误原因回给模型重写，受 `max_steps` 限制 |
| 未知工具 / 参数不合法 / 工具抛异常 | 作为失败的工具结果回给模型，由它修正或告知用户 |
| 工具超时 | 幂等工具重试一次；非幂等不重试并提示 |
| 模型反复调工具不收敛 | `max_steps` 截断，强制总结 |
| LLM 接口 429 / 5xx / 网络错误 | 指数退避重试 2 次 |
| LLM 最终不可用 | 返回友好提示；已执行的工具调用如实保留在历史里 |
| 摘要失败 | 降级为机械摘要 |

### Trace

每次 `run` 生成一个 `trace_id`，事件逐条追加到 `data/traces/<user_id>/<session_id>.jsonl`，同时随 `RunResult.trace` 返回。事件类型：`compress`、`user_input`、`llm_call`（耗时、prompt 大小、原始输出）、`parse_error`、`tool_call`（思考、参数、是否成功、尝试次数、耗时、结果）、`llm_error`、`max_steps_reached`、`final`。

## 测试

共 70 个用例，对应题目要求：

| 文件 | 覆盖 |
|------|------|
| `test_agent.py` | 直接回复 / 单工具 / 多工具链；纯对话追问、复用旧工具结果的追问、带新工具的追问；各类异常恢复；最大步数；trace |
| `test_session.py` | 同一用户两个窗口交替对话互不影响；不同用户隔离；重启后恢复；非法 id；同一 session 并发请求 |
| `test_context.py` | 未超预算不压缩；旧轮次折叠进摘要；摘要累积；摘要失败降级；工具调用与结果不被拆开 |
| `test_parser.py` | 两种动作、代码块/前后缀容错、纯文本、各类非法输出 |
| `test_tools.py` | Schema 校验、注册、超时与幂等重试、calculator 安全性、各内置工具 |
| `test_llm.py` | 请求格式、429/5xx 重试、4xx 不重试、响应格式异常、网络失败 |

## 已知局限

- Python 无法强杀线程：工具超时后，原线程仍会跑完。对非幂等工具，这意味着副作用可能已经发生，目前只能如实告知模型。
- session 锁是进程内的。多进程 / 多机部署需要换成分布式锁，并把存储换成数据库。
- 字符数只是 token 数的粗略近似。
- 工具结果以 user 角色回填，没有针对工具结果里的提示注入做隔离。
- 没有检测"同一工具同样参数反复调用"，只靠 `max_steps` 兜底。
- 没有流式输出。

## AI 使用记录

见 [docs/ai-log.md](docs/ai-log.md)。
