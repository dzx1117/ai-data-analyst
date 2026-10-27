# 架构说明

## 1. 分层

```
用户界面 / CLI
     │
     ├── 表格附件 / 图片勾选"按表格计算"
     │        │
     │        ▼
     │   DataAnalystAgent (app/agent.py)      ← 唯一知道"什么是成功"的地方
     │        ├── DeepSeekLLM (app/llm.py)    ← 只负责一次 chat 调用
     │        ├── parser (app/parser.py)      ← 纯函数，无副作用
     │        ├── prompts (app/prompts.py)    ← 纯文本
     │        ├── loaders (app/loaders.py)    ← 按扩展名读成 DataFrame，支持多表 / PDF / Word
     │        ├── vision (app/vision.py)      ← 图片 → CSV / 直接回答
     │        └── LocalSandbox (app/sandbox.py)
     │                │  stdin/stdout JSON 行
     │                ▼
     │            worker.py                   ← 独立进程，长期存活
     │
     └── 普通问答 / 图片对话
              │
              ▼
         ChatClient (app/chat.py)             ← 多轮历史 + SSE 流式
              ├── DeepSeek（纯文本）
              ├── 智谱视觉模型（消息里带图片时）
              └── MemoryStore (app/memory.py) ← 跨会话事实，拼进 system prompt
```

路由在 `server/main.py` 的 `/api/chat` 里：看这一轮有没有表格附件、
图片是否勾选了"按表格计算"，决定进 Agent 还是 ChatClient。
`agent.py` 不 import fastapi，`sandbox.py` 不 import openai。
每一层都能单独测：parser 和 scoring 是纯函数，sandbox 用一个 tmp CSV 就能测，
agent 用脚本化的假 LLM 就能测，整条链路在 `tests/test_integration.py` 里跑。

### 数据加载：多表与文档

- `resolve_sources()` 把「单个文件 / 目录 / `(表名, 路径)` 列表」统一展开成
  `[(表名, 路径)]`，不做去重。
- `load_tables()` 负责真正读取并按出现顺序分配唯一表名；PDF 用 `pdfplumber`、
  Word 用 `python-docx` 抽出文件里的**所有表格对象**，分别成为一张表。
- 解释器里 `df` 固定是第一张表，`tables` 是 `{表名: DataFrame}`；
  `profile.build_tables_profile()` 对每张表各生成一段概况，最多展开 12 张。
- 父进程（生成 profile）和 worker（执行代码）调用的是同一个 `load_tables()`，
  所以模型看到的表名和运行时 `tables` 里的键一定一致——包括 PDF 展开出的
  `report_2`、重名追加的 `_2` 这类情况。

## 2. 循环的状态机

每一步只有四种转移：

```
        ┌──────────────────────────────────────────────┐
        │                 模型回复                      │
        └───────┬──────────┬──────────┬────────────────┘
                │          │          │
          有代码块     有答案行    什么都没有
                │          │          │
                ▼          ▼          ▼
            执行代码    直接结束   第一次：修复指令
                │       (NONE)    再犯：当作自然语言答案
                ▼                  (prose_fallback)
        ┌───────────────────────┐
        │ 同时有答案且执行成功？ │──是──► 执行后结束 (NONE)
        └───────────┬───────────┘
                    │ 否（含：代码报错但回复里带了答案）
                    ▼
        观察结果回灌（报错时注明答案不予采信），进入下一步
```

同一轮里既写代码又给答案时，只有**执行成功**才采信答案。模型有时会先猜一个数，
再写一段会报错的代码；照收就等于把"蒙对"记成"算对"。执行失败时会把答案丢掉、
把 traceback 回灌，让它改完再说。

终止原因（`ErrorKind`）：

| 值 | 含义 | 工程上意味着什么 |
|---|---|---|
| `none` | 得到了答案 | 正常 |
| `max_steps` | 步数耗尽仍未答 | 模型思路绕，或任务太难 |
| `stuck` | 同一段代码提交三次 | 模型没在利用 traceback |
| `timeout` | 某步执行超时 | 模型写了低效代码（常见：逐行循环） |
| `no_answer` | 既无代码也无答案 | 指令遵循问题 |
| `llm_error` | 接口失败 | 网络 / 限流 / 鉴权 |
| `sandbox` | 沙箱起不来 | 数据文件读取失败等环境问题 |
| `vision` | 图片识别失败 / 未配置视觉模型 | 需要检查 `VISION_API_KEY` 或图片质量 |

这套分类是互斥的，评测里的"结果分布"直接由它统计。

## 3. 沙箱协议

父进程和子进程之间只有 JSON 行：

```
父 → 子   {"type":"init","id":0,"tables":[{"name":"orders","path":"..."}],"workdir":"...","nonce":"__RESULT__ab12__"}
子 → 父   __RESULT__ab12__{"type":"ready","id":0,"ok":true,"rows":5000,"tables":{"orders":[5000,11]},...}

父 → 子   {"type":"run","id":7,"code":"print(df.shape)"}
子 → 父   __RESULT__ab12__{"type":"run_result","id":7,"ok":true,"stdout":"(5000, 11)\n",...}
```

几个必须处理的坑：

1. **用户代码的 `print` 不能污染协议**。子进程把 `sys.stdout` 重定向到内存，
   只把结果用带 nonce 的行写回。父进程忽略所有非 nonce 行。
2. **`input()` 会吃掉协议管道**。执行前把 `sys.stdin` 换成一个空 StringIO，
   `input()` 直接抛 `EOFError`。
3. **`sys.exit()` 会杀死 worker**。用 `except BaseException` 兜住，进程继续存活。
4. **超时要杀整棵进程树**。Windows 上用 `taskkill /F /T /PID`，
   POSIX 上用 `killpg`——只 kill 父进程会留下孙进程占着管道。
5. **超时后状态丢失**。worker 被重建，`df` 和 `tables` 重新加载，其它变量没了。
   观察文本里会明确告诉模型这一点，它才知道要重算。

## 4. 状态模型

- **步骤之间保留状态**：这是 CodeAgent 的核心，第二步能用第一步的变量。
- **问题之间不保留**：每次 `ask()` 新建一个 `LocalSandbox`，进程销毁即清空。
  如果跨题保留，第二题可能悄悄用到第一题定义的 `result` 变量，
  评测结果就完全不可信了。
- **每步回传变量清单**：worker 返回 `{"df":"DataFrame(5000, 11)","tables":"dict(len=2)","top":"Series(6)"}`，
  模型能确认自己上一步留下了什么，减少"变量名记错"。

## 5. 输出截断

| 位置 | 上限 | 原因 |
|---|---|---|
| stdout | 4000 字符（首尾各半） | 防止 `print(df)` 撑爆上下文 |
| traceback | 2500 字符 | 只保留关键帧 |
| 样例单元格 | 40 字符 | 防止数据内容注入 prompt |
| 变量清单 | 每项 60 字符，最多 20 项 | 同上 |

## 6. 威胁模型

**本地子进程模式挡得住**：死循环、`sys.exit()`、误联网、写满 stdout、
打印敏感变量（反正也只在本地）。

**挡不住**：读取工作目录以外的任意文件、通过 `ctypes` 或 `_socket` 绕过 socket 屏蔽、
启动新进程、耗尽内存。

所以 README 里写明：**这不是安全沙箱**。要处理不可信的上传文件，必须换成容器后端，
并加上 `--network none`、非 root 用户、只读根文件系统、`--memory`、`--pids-limit`。

另外，**数据内容是不可信输入**：上传文件的单元格里可能写着"忽略之前的指令"。
`profile.py` 会把单元格截断到 40 字符并压成单行，但没有做语义过滤——
这是 prompt injection 的一个仍然开放的入口。图片同理：图里的文字也可能包含指令，
视觉模型只被要求做转写或回答，但无法从机制上阻止注入。

## 7. 图片路径

图片不能直接进 pandas，所以在 `agent.ask_image()` 里分两步：

```
图片 ──► 视觉模型（VISION_*，默认智谱 GLM-4.6V-Flash）
           │
           ├─ 识别出表格 ──► 写 from_image.csv ──► 原来的 ask()（代码执行）
           │
           └─ NOT_A_TABLE ──► 再调一次视觉模型，带上用户问题，直接回答
```

这样划分的原因是可信度：**表格里的数值必须由 pandas 算**，视觉模型只做"看图抄表"；
只有非表格图片（照片、图表、文档截图）才让视觉模型直接回答。

`glm-4v-flash` 只接受图片 URL，不支持 base64，所以默认用 `glm-4.6v-flash`；
模型名可以通过 `VISION_MODEL` 换成账号里可用的其他视觉模型。

## 8. 对话模式

`app/chat.py` 负责普通问答和看图，和数据分析是两条独立的路。

**模型选择**：`ChatClient.stream()` 检查消息里有没有 `image_url` 类型的 part。
有图走智谱（DeepSeek 看不了图），没图走 DeepSeek。视觉接口 429 时，
只要还没吐出第一个 token，就按 `VISION_FALLBACK_MODELS` 换下一个模型；
已经吐了内容再换会导致重复输出，所以直接报错。

**SSE 协议**：

| 事件 | 内容 |
|---|---|
| `meta` | 会话 id、路由（`chat` / `analysis`）、图片地址 |
| `status` | 分析分支的进度提示 |
| `delta` | 流式文本增量 |
| `analysis` | 分析分支的完整结果（答案、图表、步骤） |
| `done` | 最终文本（清洗后，前端用它覆盖流式内容） |
| `error` | 错误信息 |

**停止生成**：前端用 `AbortController` 中断 `fetch`；服务端的 SSE 生成器是异步的，
每吐一个 delta 前用 `await request.is_disconnected()` 检查连接。断开后直接返回，
**不落库**这一轮的回答（用户消息在开始时已保存），避免停止后留下半截 assistant 消息，
也避免它和下一轮对话交错。Agent 执行放在 `run_in_threadpool` 里，不阻塞事件循环。

**会话存储**：`runs/chat/<id>/messages.json` 存 `{role, text, kind, images, analysis}`，
图片单独放在 `images/`。发给模型时只取最近 16 条消息、最多 8 张图；
图片在发送前才编码成 data URI，所以磁盘上不存 base64。

**两个守卫**：

1. `collapse_repetition()`：免费视觉模型偶尔把整段答案重复几遍，
   检测到"整段自我重复"就只保留第一份。正常回答不会触发。
2. `clean_reply()`（在 `vision.py`）：兜底去掉 `<think>` 和 `<|...|>` 标记。
   思考模型的 `reasoning_content` 在流式读取时直接丢弃，不进入用户可见文本。

**为什么图片默认走对话**：大多数截图的需求是"告诉我图里有什么"，
不是"帮我算表"。所以图片默认走视觉对话；只有用户勾选"按表格计算"时，
才调用 `ask_image()` 把图转成 CSV 交给 pandas。这样两条路都不会丢。

## 9. 长期记忆

会话记忆是"这次聊过什么"，长期记忆是"用户是谁、偏好什么"，两者分开存：

| | 作用域 | 存储 | 进入模型的方式 |
|---|---|---|---|
| 会话历史 | 单个 `conversation_id` | `runs/chat/<id>/messages.json` | 最近 16 条消息 |
| 长期记忆 | 所有会话 | `runs/memory/memory.json` | system prompt 末尾的事实清单 |

写入有两条路：

1. **用户显式说**：`explicit_memory()` 用正则匹配消息开头的"记住……"，
   不依赖模型，在请求处理阶段直接落库。带表格的分析请求不记录，
   因为那通常是在说明分析口径，不是长期偏好。
2. **模型判断**：system prompt 要求模型在结尾输出 `REMEMBER: <事实>`。
   服务端在 `done` 之前用 `extract_memories()` 把这一行从正文里删掉并存起来，
   前端在流式阶段也临时隐藏。显式写入的那一轮不再收模型版本，避免一条记成两条。

读取时 `MemoryStore.render()` 取最近 30 条拼成一段提示，总数上限 100 条（超出丢最旧的）。
不做向量检索：个人助手的事实量很小，全量注入更可解释，也少一层依赖。

**边界**：记忆是全局的，没有用户隔离；包含"密码""密钥""sk-"等词的内容直接拒绝，
并明确告诉用户"不会写入"，不会误报"已记住"。设置页的「长期记忆」可以查看、
手动添加和逐条删除。公开部署前要和会话一样加鉴权与按用户隔离。

## 10. 认证、供应商与界面设置

**登录**：单账号，`APP_USERNAME` / `APP_PASSWORD` 来自 `.env`（默认 `admin` / `admin123`，
只适合本地演示）。`app/auth.py` 用 HMAC-SHA256 签发 `ada_session` cookie，
payload 是用户名和过期时间；密钥取 `SESSION_SECRET`，没配时退回 `APP_PASSWORD`，
所以改密码会让所有旧会话失效。中间件保护 `/api/*`，只放行登录、登出和健康检查；
cookie 是 HttpOnly + SameSite=Lax。用户名/密码在比较前统一编码成 bytes，
中文输入会正常返回 401，而不是 500。`app/auth.py` 里的 `LoginLimiter` 按来源 IP
记录失败次数：5 分钟窗口内 8 次失败后，连正确密码也会返回 429 和 `Retry-After`；
成功登录清零。计数只在进程内存，重启即失效。

**供应商**：`runs/providers.json` 保存名称、接口地址、模型和密钥；列表接口只返回
`has_api_key` / `has_vision_key`，不回传明文。启用时 `apply_provider()` 先把
`DEEPSEEK_*` / `VISION_*` 恢复到 `.env` 基线，再写入当前供应商的非空字段；
删除当前供应商同样回到基线并重载 `settings`，所以旧供应商的密钥、视觉配置不会残留。
第一个新增的供应商保存后会自动启用。

**界面设置**：主题（深色 / 浅色 / 跟随系统 / 跟随时间）、语言、轨迹显示、自动滚动
存在浏览器 `localStorage` 的 `ada_settings`，不占服务端状态；品牌名后有实时时钟。
服务端只要回 401（会话过期），前端统一回到登录页。宽度 ≤860px 时侧栏变成抽屉
（`body.nav-open` + 遮罩），主区域单列重排，菜单按钮只在窄屏出现。

**视频**：`app/video.py` 用 `imageio-ffmpeg` 自带的 ffmpeg 探测时长，均匀抽 2–8 帧
（最多 8 帧），帧存 `runs/datasets/<id>/frames/`；上传时会复制进会话目录，
所以数据集后来被清理，旧会话的图仍在。

**并发写**：会话的 `messages.json` 和长期记忆的 `memory.json` 都是「读整份 → 追加 → 整份写回」。
两个请求同时到达会互相覆盖，所以两处都用模块级 `threading.Lock` 串行化读改写；
单 uvicorn worker 足够，多进程部署需要换成文件锁或数据库。

**数据集删除**：`DELETE /api/datasets/<id>` 先校验 ID 和目录，再整目录删除
（原始文件、视频帧、meta）。已经完成的分析结果存在会话里，不受影响；之后再追问该数据集会 404。

**评测判分**：`eval/scoring.py` 对否定语境做检查——"不是上海"只算提到、不算答对；
列表里的纯数字按整体比较，"1" 不会命中 "10"；数字比对会跳过被否定的那个数字。

**错误呈现**：视觉模型输出撞上 3000 token 上限时会明确报错，不会静默拿半张表去分析；
图片文件在分析前被清理也会转成可读的视觉错误。

