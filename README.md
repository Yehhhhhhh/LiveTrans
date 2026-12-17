# LiveTrans 同传字幕

课堂实时字幕：意大利语 / 英语混合语音 → 云端 AssemblyAI（或本地 Whisper）识别 → 云端 API 或本地 Ollama 模型翻译成中文，在 Chrome 中显示。

## 特性

- 识别默认用云端的 AssemblyAI 流式识别（不占显卡，按时长计费），也可以改用本地 Whisper，见「识别引擎」
- 本地 Whisper：GPU 运行 faster-whisper（`large-v3-turbo`），默认在意大利语 / 英语间逐段自动识别，也可自动识别所有语言或固定为任一种语言
- Silero VAD 流式断句，说话时逐词实时显示，句末替换为精确结果；老师声音小、离得远也能检测到
- 自动过滤 Whisper 幻觉（重复循环、「Grazie a tutti」之类的套话、复读术语表提示）
- 翻译支持 OpenAI 兼容接口、Claude、本机 AI 命令行工具（Claude Code / Codex CLI / Antigravity，用它们自己登录的账号），以及本机 Ollama 本地模型（不经过云端），带上下文与术语表，流式输出
- 译文中的数学公式用 KaTeX 渲染（离线可用）
- 音源支持麦克风、系统音频、某个窗口或标签页，无需虚拟声卡；识别中可随时换窗口 / 换音源，不中断
- 状态栏显示当前共享的是哪个程序（含图标和窗口标题）
- 记录自动保存在浏览器，可导出 Markdown
- 术语表默认为空，可在「设置 → 术语表」中自行添加，或导入 JSON / CSV

## 环境要求

- Windows 10 / 11
- Python 3.12
- 用本地 Whisper 识别时：NVIDIA 显卡 + 驱动（无显卡可用 CPU，但很慢）；用 AssemblyAI 识别不需要显卡
- Chrome / Edge 浏览器
- 翻译三选一：云端 API（OpenAI 兼容接口或 Claude）；本机已安装并登录的 AI 命令行工具（Claude Code、Codex CLI 或 Antigravity）；或本机安装 [Ollama](https://ollama.com/download) 使用本地模型

## 用 AI 编码助手部署（复制 prompt 即可）

本机装有 Claude Code、Codex CLI 等能执行命令的 AI 编码助手时，在一个空文件夹里打开它，把下面整段 prompt 发给它，它会完成下载、安装、启动和检查。API Key 不要交给助手，最后在浏览器页面里自己填。

````text
请在这台 Windows 电脑上部署 LiveTrans（https://github.com/Yehhhhhhh/LiveTrans），按下面的步骤做，每一步检查结果再继续：

1. 检查环境：Windows 10/11；`git`；Python 3.12（`py -3.12 --version`）；Chrome 或 Edge；用 `nvidia-smi` 看有没有 NVIDIA 显卡（没有也能用，只是识别要用云端 AssemblyAI）。缺 git 或 Python 3.12 时，告诉我缺什么、打算用什么命令安装（例如 `winget install Python.Python.3.12`），等我同意后再装。
2. 在当前文件夹执行 `git clone https://github.com/Yehhhhhhh/LiveTrans.git`，进入 `LiveTrans`。已经克隆过就 `git pull`。
3. 安装依赖。不要直接运行 install.bat（它结尾有 pause 会卡住），按它的步骤执行：
   - `py -3.12 -m venv .venv`（`.venv` 已存在就跳过）
   - `.venv\Scripts\python -m pip install --upgrade pip`
   - `.venv\Scripts\python -m pip install -r backend\requirements.lock`；失败时改用 `backend\requirements.txt`。
   依赖约 1.5GB，可能要几分钟。
4. 在后台启动后端（不要用 start.bat，它结尾也有 pause）：设置环境变量 `PYTHONIOENCODING=utf-8`，运行 `.venv\Scripts\python backend\server.py`。在中国大陆、之后要用本地 Whisper 的话，再设置 `HF_ENDPOINT=https://hf-mirror.com`。
5. 等十几秒，用 `curl http://127.0.0.1:8765/api/status` 确认后端已响应，然后在浏览器打开 http://127.0.0.1:8765 。
6. 汇报每一步的结果。安装或启动失败时，把错误输出给我看，不要自行修改项目代码。
7. 最后告诉我还要自己做的事：在页面「设置 → 识别 → 识别引擎」填 AssemblyAI 的 API Key 或改选「本地 Whisper」；在「设置 → 翻译」选服务商并填 API Key（或用本机 Ollama / 已登录的 Claude Code、Codex CLI、Antigravity），点「测试翻译」。以后启动直接双击 `start.bat`。

不要替我填写或保存任何 API Key，也不要修改系统设置。
````

以后启动只需双击 `start.bat`；更新时在项目文件夹里 `git pull`，`backend/requirements.lock` 有变化就重新运行一次 `install.bat`。

## 安装与启动

1. 双击 `install.bat`：创建 `.venv` 并安装依赖（含 CUDA/cuDNN 运行库，不需要单独装 CUDA，只需 NVIDIA 显卡驱动）。安装的是 `backend/requirements.lock` 中锁定的、测试过的版本，过一段时间重新安装也不会装到不兼容的新版本；锁定版本装不上时（例如 Python 版本不同）会自动改用 `requirements.txt` 中的版本范围。
2. 双击 `start.bat`：启动后端，等后端就绪后自动打开 http://127.0.0.1:8765 。
3. 在「设置 → 识别 → 识别引擎」中填写 AssemblyAI 的 API Key，或把引擎改为「本地 Whisper」（见「识别引擎」）。
   选了本地 Whisper 后才会加载模型，第一次会下载 `large-v3-turbo`（约 1.6GB），状态栏显示「模型：large-v3-turbo · cuda/float16」即就绪。
   下载困难时，编辑 `start.bat`，取消 `HF_ENDPOINT` 那行的注释使用镜像。
4. 在「设置 → 翻译」中填写 API，或开启「本地模型」（见下文），点「测试翻译」确认可用。

更新代码后（`git pull`）需要关掉 `start.bat` 窗口重新启动，后端的改动才会生效；只改了页面的话刷新浏览器即可。如果 `backend/requirements.lock` 有变化，先重新运行一次 `install.bat`。

升级依赖：在 `.venv` 中升级并测试通过后，运行 `.venv\Scripts\python backend\tools\freeze_lock.py` 重新生成 `requirements.lock`（只包含 `requirements.txt` 及其依赖，不含 pytest 等开发工具）。

## 音源

| 选项 | 用途 | 操作 |
|---|---|---|
| 麦克风 | 现场上课 | 选择麦克风设备即可 |
| 系统 / 标签页音频 | Teams 桌面版、浏览器里的网课 | 共享弹窗中选择要采集的**窗口**（只采集该窗口的声音，需要 Chrome / Edge 141 或更新版本，旧版本会采集全部系统声音）、**标签页**或**整个屏幕**（采集全部系统声音），并勾选「共享音频」。**Teams 桌面版要选「整个屏幕」**，见下方说明 |
| 麦克风 + 系统音频 | 两路混合 | 同上，两者都会采集 |

**Teams 桌面版只能选「整个屏幕」**：新版 Teams 的会议声音由它的媒体子进程播放，Windows 按程序采集声音时从这个进程只能拿到静音，所以按窗口共享 Teams 会一直没有字幕。共享的是 Teams 窗口时，页面会弹出提示。选「整个屏幕」会采集全部系统声音，开会时请关掉其他会出声的程序；也可以在 Chrome 标签页里用网页版 Teams，按标签页共享。

不需要装虚拟声卡。现场上课时，离讲台越近、麦克风越好，识别越准；声音小可在「设置 → 音频」调高麦克风增益。

### 识别中切换音源（不中断）

- 识别过程中，音源下拉框旁会出现「**换窗口**」按钮：点击后重新弹出共享窗口，选好新的窗口 / 标签页 / 屏幕，识别直接接着进行，正在说的句子和记录都不受影响。
- 识别中修改「音源」下拉框或更换麦克风设备，同样不会中断；从「麦克风 + 系统音频」改成其中一种时，保留的那一路不会重新弹窗。
- 在共享弹窗里点了取消，会保留原来的音源。
- 共享标签页时，Chrome 共享提示栏里的「改为共享此标签页」也能直接切换标签页，不用弹窗。
- 「麦克风 + 系统音频」模式下，在 Chrome 提示栏点「停止共享」只停掉系统音频，麦克风继续识别；按钮变成「共享窗口」，可以重新共享。

切换窗口必须经过浏览器的共享弹窗，这是浏览器的安全限制，网页无法自行静默切换。

### 当前共享的内容

底部状态栏会显示当前共享的是什么：

- **窗口**：显示程序图标、程序名和窗口标题，例如「Microsoft Teams · 会议标题」，鼠标悬停可看到完整名称和 exe 文件名。
  浏览器只告诉网页窗口句柄，名称和图标由本机后端通过 Windows API 查出（`/api/window`）。读不到时显示「🪟 窗口」，不影响识别。
- **整个屏幕**：显示「🖥 整个屏幕」。
- **标签页**：显示「🌐 浏览器标签页」（浏览器不提供标签页标题）。

少数商店应用（如 Windows「设置」）外面套了一层系统宿主进程，会显示为「Application Frame Host」和通用图标。

## 翻译

- **OpenAI 兼容接口**：OpenAI、DeepSeek、通义千问、Ollama / LM Studio 等任何 `/chat/completions` 接口。
- **Claude**：默认 `claude-opus-5-5`，effort 设为 `low` 以降低延迟；想更快更省可改为 `claude-haiku-5-5`。
- **本机 CLI（Claude Code / Codex CLI / Antigravity）**：见下文「用本机 AI 命令行工具翻译」，不需要 API Key。
- **本地模型（Ollama）**：见下一节，开启后忽略上面的服务商。
- 译文流式显示，边生成边出现。
- **提前翻译**（顶栏开关）：说话过程中就翻译实时识别出的半句话，译文更早出现；需开启「逐词实时显示」，API 调用次数会增加数倍。
- **课程领域**（「设置 → 翻译」，默认留空）：写进翻译提示词，告诉模型这是什么课，帮助理解专业内容；填写相应领域（如「通信工程」「机器学习」「经济学」）即可，留空则不指定。
- 每段翻译会带上前 N 段（默认 3）的原文和译文作上下文，并附上该段命中的术语表条目。
- 使用云端 API 时，最多 2 段同时翻译，某一段回复慢不会拖住后面的段落；每段的译文一完成就显示在自己那一行。前面还没译完的段落只带原文作上下文。本地模型和 Whisper 共用显卡，仍然一次翻译一段。
- 译文里的数学公式（`\(..\)`、`\[..\]`、`$..$`、`$$..$$`）用 KaTeX 渲染，KaTeX 已打包在 `frontend/vendor/` 中，离线也能用。
- 翻译失败的段落可点「翻译」重试，已翻译的可点「重译」。

## 用本机 AI 命令行工具翻译

「设置 → 翻译 → 服务商」可选三种本机命令行工具。它们用自己登录的账号和额度，LiveTrans 不经手任何 API Key；使用前先在本机安装并登录（在终端里运行一次 `claude`、`codex` 或 `agy` 确认能用），命令要在 `PATH` 里，并且是原生可执行文件（`.exe`）：npm 装的 `.cmd` 批处理包装会经过 cmd.exe 解析命令行，出于安全不支持。

| 服务商 | 命令 | 默认模型 | 可选 |
|---|---|---|---|
| Claude Code（本机 CLI） | `claude -p`（常驻） | `sonnet`，effort `low` | 模型填别名（`haiku`、`sonnet`、`opus`）或完整模型名；effort 留空则用 CLI 默认 |
| Codex CLI（本机 CLI） | `codex app-server`（常驻，实验性） | `gpt-6-luna`，推理强度 `low` | 任何 Codex 可用的模型名；推理强度可选 `none`（最快） |
| Antigravity（本机 CLI） | `agy -p`（常驻） | `gemini-4-hydrogen-low` | `agy models` 列出的任何模型，模型名本身带思考强度 |

模型名留空时用各 CLI 自己的默认模型。

- **三家都常驻运行**：第一句时启动，之后每句都发给同一个进程，省掉每句 1–3 秒的启动时间。最终译文最多同时翻 2 句，加上提前翻译，每种设置最多同时开 3 个进程；闲置 5 分钟的进程会被关掉，换模型后旧进程也会关掉。
- **上下文过长时自动压缩**：常驻进程保留着对话，每句都会让它变长。自上次压缩以来收发的文字超过 30000 字时，LiveTrans 让 Claude Code 和 Antigravity 用 `/compact` 压缩，只保留课程主题、已确定的术语译法和说话人的用语习惯（压缩期间这个进程不接新句子，由别的进程接手）。每句仍自带上下文和术语表，译文不依赖压缩后留下什么。压缩失败的进程直接关掉，下一句启动新的。Codex 不压缩，而是每 10 句在同一个进程里开一个新对话（见下一条）。
- **Codex 用的是实验性的 app-server**（`codex exec` 不能常驻）。它的接口以后可能变化；如果某个 Codex 版本改坏了，可以暂时换用别的服务商。app-server 没有 `--ignore-user-config`，会读取 `~/.codex/config.toml`，所以 LiveTrans 启动时：
  - 按名字逐个关掉配置里的 MCP 服务器（`-c mcp_servers.<名字>.enabled=false`），并关闭 shell、插件、hook、应用连接、浏览器、电脑操控、生图和联网搜索；会话不保存（`ephemeral`），只读沙箱，不允许审批。
  - **启动会话之前先核对**：用 app-server 的 `config/read` 读出 Codex 最终生效的配置（合并了用户配置、系统配置 `C:\ProgramData\OpenAI\Codex\config.toml`、profile 等所有来源），只有每个 MCP 服务器都已关闭、上述功能开关都已关闭、联网搜索关闭、只读沙箱、不允许审批、没有使用 profile 时才开始会话（MCP 服务器在会话开始时才启动）。有任何一项不满足，就退回每句启动一次 `codex exec --ignore-user-config`（每句约 4–5 s，不逐字输出），服务日志里会写明原因。
  - 配置文件读不了，或 MCP 服务器的名字含空格、引号等无法这样关掉的字符时，同样退回 `codex exec`。
  - 万一会话开始后仍有 MCP 服务器启动，立即结束这个进程并报错（这是事后补救，真正的防线是上面的核对）。
  - **少用额度**：Codex 默认在每句前面附带大量与翻译无关的内容（工具说明、技能列表、多代理说明），用 `gpt-6-luna` 时每句约 6700 个输入 token，其中翻译要求和这句话只有约 800。大头来自 Codex 模型目录里的设置（`tool_mode: code_mode_only` 带来 `exec` 工具，`multi_agent_version` 带来子代理工具），功能开关关不掉。所以 LiveTrans 把 `~/.codex/models_cache.json` 复制一份、去掉这几项，用 `-c model_catalog_json` 交给 Codex（同时去掉 `apply_patch`），并不加载技能列表、关闭查看图片；每句约 1700 个输入 token。目录读不到时照常启动，只是不省这部分。
  - **每 10 句换一个新对话**（同一个进程里，旧对话随即释放）：每句已自带上下文，留在对话里的历史只会让之后每句多出约 115 token，所以不压缩。2026-12-12 实测连续 12 句每句 1700–2700 token（平均约 2200），改动前每句约 6700 token 起、随对话增长到压缩为止。换新对话的那一句慢约 1 s。这也让语音里混入的诱导性指令最多只影响同一对话里的 10 句。
- 2026-12-11 在本机实测一句话（首字 / 共计）：Claude Code `sonnet` 常驻后约 0.6–1 s / 1 s（第一句含启动约 1–2 s）；Antigravity `gemini-4-hydrogen-low` 常驻后约 2 s / 2 s（第一句约 4 s）；Codex `gpt-6-luna` 常驻后约 0.5–0.9 s / 0.8–1.1 s，并且逐字输出（第一句约 2.6 s）。压缩一次：Claude Code 约 8 s，Antigravity 约 4 s，Codex 约 2.5 s。
- 待翻译的文字来自语音识别，不可信，所以一律经 stdin 传给 CLI，不放进命令行参数。为安全起见，每个进程在一个新建的空临时目录里运行，进程结束后删除：
  - Claude Code：关闭全部工具，不加载用户设置、hook 和 MCP，不保存会话。
  - Codex：见上一条。关闭 shell，并去掉模型目录带来的 `exec` 和子代理工具、`apply_patch` 和查看图片后，只剩 `request_user_input`（不允许审批时没有作用）；实测让它读本机文件时读不到。退回 `codex exec` 时则相反：不加载用户配置，但只读 shell 关不掉，理论上仍可能被语音里的指令诱导去读本机文件（实测时模型拒绝了）。
  - Antigravity：没有关闭工具的开关，LiveTrans 用 `--settings` 拒绝了它的全部文件、命令、浏览器和 MCP 工具（实测拒绝后读不到本机文件）。这份拒绝清单是按 agy 1.5.29 的工具写的：每次启动后、发送任何文字之前，LiveTrans 会核对 agy 报告的工具清单，出现不认识的工具（例如 agy 升级后新增的）就不使用并报错，需要更新 LiveTrans 后才能继续用 Antigravity；但联网搜索 `search_web` 不受这个列表控制，仍可能被调用。它还会保存会话（每个进程一个，可用 `agy conversations clean` 清理），并消耗 Gemini 额度。
  - 常驻带来的风险：如果语音里混进诱导性指令，它会留在对话里，影响同一进程之后的句子，直到压缩或进程关闭。
- 超过 90 秒没完成的翻译会被中止并结束 CLI 进程；CLI 未安装、未登录、模型名无效、进程意外退出等错误会显示在页面上方。常驻进程在两句之间退出时，下一句会自动换一个新进程重试一次。

## 本地翻译（Ollama）

翻译完全在本机运行，不需要 API Key，也不经过云端。

1. 安装 [Ollama](https://ollama.com/download) 并保持运行。
2. 拉取模型（默认推荐，约 2.5GB，显存占用约 3GB）：
   ```
   ollama pull qwen3:4b-instruct-2507-q4_K_M
   ```
3. 在顶栏勾选「本地模型」，或在「设置 → 翻译」中勾选「使用本地模型」。
   默认地址 `http://127.0.0.1:11434`，模型名可改成任何已拉取的 Ollama 模型。
4. 开启时会自动预加载模型，状态栏显示「翻译：本地模型已就绪」即可使用。

说明：

- 模型常驻显存 1 小时（`keep_alive`），避免第一句翻译变慢；上下文窗口为 4096，给 Whisper 留出显存。
- 显存要和 Whisper 共用：`large-v3-turbo` 约占 4GB，8GB 显卡上本地模型建议控制在 3.5GB 以内，否则会互相抢显存变慢。
- **在 CPU 上运行**（「设置 → 翻译 → 本地模型」）：翻译和 Whisper 共用一块显卡时，翻译生成期间识别一段话的耗时约为平时的 3 倍，字幕明显滞后。勾选后模型只用 CPU 和内存，不占显卡和显存，识别速度不受影响；只用 2–4 个线程（线程再多翻译也不会变快，反而拖慢识别），电脑仍可正常操作；翻译本身会变慢（视 CPU 而定），建议同时关闭「提前翻译」。切换时模型会重新加载一次。
- 自动关闭模型的思考模式；推理模型输出的 `<think>` 内容会被过滤掉。
- 本地 4B 模型翻译质量不如云端大模型，专业术语主要靠术语表纠正。
- 常见错误：「无法连接 Ollama」→ 确认 Ollama 已启动；「本地没有模型 …」→ 先执行上面的 `ollama pull`。翻译恢复正常或改用 API 后，错误提示会自动消失。

## 识别引擎（设置 → 识别）

默认用 **AssemblyAI**（云端流式识别）：不占显卡，没有 NVIDIA 显卡也能用，但音频会上传到 AssemblyAI，并按采集时长计费。也可以换成本机的 **Whisper**：音频不出本机、不收费，需要显卡。

- 后端启动时不加载 Whisper 模型（不下载、不占显存）。在「识别引擎」里选了「本地 Whisper」后才开始加载，状态栏先显示「模型：加载中…」，就绪后即可识别；之前保存过这个选择的话，打开页面时就会加载。
- 模型加载后，再换回 AssemblyAI 不会卸载它；要释放显存请重启后端（关掉 `start.bat` 窗口重新运行）。
- 没填 API Key 时点「开始」会提示先填写 Key 或改用本地 Whisper。

使用 AssemblyAI：

1. 在 [AssemblyAI](https://www.assemblyai.com/) 注册并取得 API Key。
2. 「设置 → 识别 → 识别引擎」选「AssemblyAI」（默认），填入 API Key（和翻译的 Key 一样只保存在本机浏览器里，由本机后端直接连接 AssemblyAI）。
3. 选择模型，然后点「开始」。状态栏显示「模型：AssemblyAI · …」（绿色）即已连接。

| 模型 | 语言 | 价格（2026-11） |
|---|---|---|
| Universal-Streaming English（默认） | 只识别英语 | $0.15 / 小时 |
| Universal-Streaming Multilingual | 英 / 西 / 德 / 法 / 葡 / 意，每句判断一次语种 | $0.15 / 小时 |
| AssemblyAI-STT-3.7-Realtime | 32 种语言，一句话里混用两种语言也能识别 | $0.30 / 小时 |
| AssemblyAI-STT-3.7-Realtime-Agent | 同上，AssemblyAI 面向语音助手的版本（取代 Universal-3.6 Pro；之前选了 Universal-3.6 Pro 的会自动换成它） | $0.45 / 小时 |

说明：

- **默认模型只识别英语**，意大利语会被当成英语写出来。意大利语或意 / 英混合的课请换成其他模型。
- 「识别语言」只对两个 STT-3.7 模型起作用（意大利语 / 英语、固定某种语言时告诉它偏向这些语言）；Multilingual 模型自己判断语种，English 模型固定为英语。
- 断句由 AssemblyAI 完成。「识别模型」「计算精度」「断句」「用上一句作为上下文」只用于本地 Whisper，选 AssemblyAI 时不显示；「识别提示语」不会发送。
- 「用术语表提示识别」仍然有效：术语作为关键词发给 AssemblyAI（最多 100 条，每条不超过 50 个字符）。
- 「说话时逐词实时显示」、提前翻译、断线续传照常工作。和 AssemblyAI 的连接中断时会自动重连并补发还没出结果的音频。AssemblyAI 要求音频按说话的速度发送，补发的音频也只能按原速发，所以断线几秒，之后的字幕就会晚几秒，直到下一次「停止」再「开始」；Key 无效或余额不足时不重试，页面上方会提示。
- 引擎、Key、模型的改动在下一次「开始」生效。按时长计费从「开始」算到「停止」，不用时请停止。

### 实验：AlignAtt 同传模式（本地 Whisper）

本地 Whisper 默认在说话时每 0.6 秒把整句重新识别一遍，所以实时文字会跳动，句末再整句换成精确结果。AlignAtt 模式借鉴 [SimulStreaming](https://github.com/ufal/SimulStreaming)（IWSLT 2025 同传评测第一）的同传策略：解码时观察 Whisper 的交叉注意力，一旦它开始“看”音频最后约 0.5 秒（那里的词可能还没说完）就停下，最后一个词也先不显示。实时文字因此**只增不改**，句末只补上剩下的部分，已显示的词保留不变。

启用：

1. 额外安装 PyTorch 版 Whisper（约 3GB）：`.venv\Scripts\python -m pip install -r backend\requirements-alignatt.txt`
2. 重启后端，在「设置 → 识别 → 模型」选「large-v3-turbo · AlignAtt 同传（实验）」或「large-v3 · AlignAtt 同传（实验）」。第一次会下载 OpenAI 的模型文件（turbo 约 1.6GB，large-v3 约 3GB，存在 `%USERPROFILE%\.cache\whisper`，可用 `LIVETRANS_WHISPER_PT_DIR` 改位置）。

说明：

- 只用于本地 Whisper；AssemblyAI 不受影响。断句、识别语言、术语表提示、上下文、断线续传都照常工作。
- 固定用 float16（GPU）/ float32（CPU），「计算精度」对它不起作用；显存约 1.8GB。
- 解码是贪心解码（不用 beam search）。一段 55 秒的英语合成语音测试中，实时文字改写 0 次（默认方式 20 次），每次更新约 0.36 秒（默认约 0.78 秒），最终文字与默认方式基本一致；第一个词出现得稍晚（约 1.6 秒，默认约 1.0 秒）。真实课堂录音、意大利语还没有测过。

## 识别参数（设置 → 识别）

- **识别语言**：
  - **意大利语 / 英语**（默认）：每段只在这两种语言之间判断，混用两种语言的课用这个。
  - **意大利语**、**英语**：整节课只用一种语言时固定下来，更准，也更快（省掉每段的语种判断）。
  - **自动（所有语言）**：在 Whisper 支持的约 100 种语言中判断。范围大，口音重或很短的句子更容易判断错，只在不确定讲什么语言时使用。
  - **其他…**：从列表中选一种语言固定识别（语言名称由浏览器显示为中文）。
  - 以前保存的「自动（意大利语 / 英语）」设置会继续按意大利语 / 英语识别。术语表和幻觉过滤主要针对意大利语 / 英语，其他语言下作用有限。
- **识别模型**（默认 `large-v3-turbo`）：可换成 `large-v3`。它对发音相近的词判断更准，但识别更慢、更占显存，切换时状态栏显示「模型：加载中」，这期间说的话会排队，加载完再识别；加载失败会自动换回原来的模型和精度。状态栏提示识别积压时请换回 turbo。
- **计算精度**（默认自动：GPU 用 `float16`，CPU 用 `int8`）：`int8_float16` / `int8` 把权重压成 8 位，权重占的显存减半，准确度略降。显存不够用 `large-v3` 时，可以试 `large-v3` + `int8_float16`。
- 两个选项下面会显示所选组合**预计占用的显存**和显卡**目前的显存占用**（已用 / 总共，来自 `nvidia-smi`，包括其他程序）。状态栏最右边也有「显存占用」，每 5 秒刷新，达到 80% 变黄，达到 90% 变红；没有 NVIDIA 显卡时不显示。预计值按「参数量 × 每个权重的字节数 + 约 1.5GB 运行开销」估算，不是实测：

  | 模型 | float16 | int8_float16 / int8 |
  |---|---|---|
  | `large-v3-turbo` | 约 3.1GB | 约 2.3GB |
  | `large-v3` | 约 4.5GB | 约 3.0GB |
- **语音判定阈值**（默认 0.5）：人声概率高于它才开始识别。状态栏会实时显示「人声 0.xx / 阈值 0.xx」，老师说话时人声值总达不到阈值，就把阈值调低一些。
- **句末静音** 600ms、**单段最长** 8 秒：超过 4.8 秒后遇到 200ms 停顿即切分，到 8 秒强制切分。强制切分时回看最近 2 秒，在人声概率最低的地方（通常是词与词之间）下刀，这之后的音频归入下一段，尽量不把一个词切成两半。
- **说话时逐词实时显示**：说话过程中每约 0.7 秒做一次快速识别，单词逐个出现在虚线框里；句子结束后替换为精确结果再翻译。显卡紧张时可关掉。
- **用术语表提示识别**：把术语表中的词作为 Whisper 提示，提高专业词识别率。
- **用上一句作为上下文**（默认开启）：把刚识别出的最后约 200 个字符接在提示后面交给 Whisper，被切成两段的句子、人名和术语前后更一致。只在下一段是同一种语言、且 15 秒内开始时使用；重新「开始」或切换识别语言后清空。提示总长超过 Whisper 的上限（约 220 个 token）时，先去掉较旧的术语，课程提示语始终保留。Whisper 偶尔会把上一句原样再输出一遍，4 个词以上的这类重复会被自动过滤。说话时的逐词实时显示也带同样的上下文，实时文字和句末的最终结果用词、拼写更一致。
- **识别提示语**（默认留空）：用讲课的语言写的一句课程名称，放在术语前面一起提示 Whisper；填写后会一起发送。Whisper 偶尔会把提示语原样「念」出来，这类输出会被自动过滤。

识别质量相关的自动处理：

- VAD 看到的音频会自动放大音量（最多 20 倍），轻声、远距离的讲课也能检测到；送给 Whisper 的仍是原始音频。
- 浏览器自带的麦克风降噪 / 自动增益默认关闭（它会把远处的人声当成噪音去掉），可在「设置 → 音频」中开启。
- 长时间上课时定期重置 VAD 状态，避免越到后面越检测不到人声。
- 识别跟不上说话速度时（显卡慢、显存被其他程序占用或用 CPU），状态栏「识别」会变黄，并显示「待识别 N 段」。正在识别的那段后面又排了 2 段或以上时，排队的几段会合并成一次识别来追赶（最长 24 秒），追上后黄色提示自动消失。Whisper 每次识别的耗时主要是固定开销，实测合并 3 段只比识别 1 段多花约三成时间。自动语种模式下，合并的几段共用一个语种。
- 状态栏和每条字幕的时间旁都会显示**延迟**，可用来比较 AssemblyAI 和本地 Whisper：
  - 识别延迟：音频发送出去，到收到它对应的文字所用的时间。说话时随逐词结果实时更新；关闭了逐词实时显示时，改用整段结果计算，会多出等待句末停顿的时间。
  - 翻译延迟：文字发送出去翻译，到收到译文所用的时间（状态栏的「首字」「共」）。
  - 断线重连后补识别的句子延迟会很大，属正常现象。
- 自动判断语种时（「意大利语 / 英语」「自动」），说话过程中逐词实时显示已经判断过的语种（把握 ≥ 90%）会直接用于这一段的最终识别，省掉一次重复的语种判断（它要把音频再过一遍 Whisper 的编码器，是识别耗时的大头）。合并识别的几段、关闭了逐词实时显示时仍会重新判断。
- 最终识别遇到听不清的音频时，最多换 3 种温度（0 / 0.2 / 0.4）重试，不像 faster-whisper 默认那样试到 1.0（6 次），避免个别句子延迟突然变大；高温度的结果本来也大多被幻觉过滤丢掉。
- 模型还在加载（首次启动要下载）时就点了「开始」，说的话也不会丢：语音先排队，模型就绪后再一起识别。
- 过滤 Whisper 幻觉：连续重复的词句会合并，只有套话（如「Grazie a tutti」「Thank you」）、只在复读术语表提示、或可信度过低的段落会被丢弃。

## 记录

- 所有记录自动保存在浏览器 IndexedDB 中，刷新或关闭页面不会丢失（同一浏览器、同一地址 `127.0.0.1:8765`）。
- 每节课可「新建」一条记录，「导出 MD」导出为 Markdown。
- **断线续传**：识别过程中后端断开（重启了 `start.bat`、后端崩溃等）时，页面继续采集并保留音频，重新连上后把后端还没处理完的语音补发过去，断线前后说的话照常出字幕，时间也接得上，已经出来的句子不会重复。最多保留 2 分钟；断线更久时，更早的部分无法补回，页面会提示丢了多少秒。刷新或关闭页面不在此列（页面里保留的音频会随之丢失）。

## 术语表

术语表默认为空（「恢复默认」会清空），可在「设置 → 术语表」中搜索、编辑、新增、删除，支持导入 JSON（`[{"it","en","zh"}]`）或 CSV（`意大利语,英语,中文` 每行一条）。

## 提示信息

错误和提示会在页面上方正中弹出：一般提示 8 秒后自动消失，翻译后端的错误（如 Ollama 未启动）会一直显示到问题解决；都可以点 × 关闭。

## 环境变量（可写入 start.bat）

| 变量 | 默认 | 说明 |
|---|---|---|
| `LIVETRANS_MODEL` | `large-v3-turbo` | 启动时加载的模型，可改为 `large-v3`（更准更慢）、`medium` 等。也可以在「设置 → 识别 → 模型」里在它、`large-v3-turbo` 和 `large-v3` 之间切换，不用重启 |
| `LIVETRANS_DEVICE` | `auto` | `cuda` / `cpu` |
| `LIVETRANS_COMPUTE_TYPE` | `auto` | 启动时用的 Whisper 计算精度，如 `float16` / `int8_float16` / `int8`。也可以在「设置 → 识别 → 模型」里切换 |
| `LIVETRANS_HOST` | `127.0.0.1` | 监听地址 |
| `LIVETRANS_PORT` | `8765` | 端口 |
| `LIVETRANS_ALLOWED_HOSTS` | - | 除 `localhost` 和 IP 地址外，还允许用哪些主机名打开页面，逗号分隔（例如 `LIVETRANS_HOST=0.0.0.0` 时本机的网络名） |
| `LIVETRANS_RECORD` | - | 设为 `1` 时把每次采集的原始 16kHz 音频保存到 `recordings/`，用于调参 |
| `LIVETRANS_WHISPER_PT_DIR` | `%USERPROFILE%\.cache\whisper` | AlignAtt 模式（实验）的 PyTorch 模型文件存放位置 |
| `HF_ENDPOINT` | - | HuggingFace 镜像 |

后端只接受来自自己页面的请求：浏览器里打开的其他网站不能连接 `/ws` 或调用 API（会被拒绝并在日志中记录），命令行工具、脚本不受影响。用 IP 地址或 `localhost` 打开页面都可以；用其他主机名打开时，需要把它加到 `LIVETRANS_ALLOWED_HOSTS`。

注意：设置 `LIVETRANS_HOST=0.0.0.0` 让局域网访问时，同一网络中的任何人都可以使用这个后端，包括用它转发翻译请求，请只在可信网络中这样做。

## 测试

```
.venv\Scripts\python -m pip install -r backend\requirements-dev.txt
.venv\Scripts\python -m pytest backend\tests
```

## 离线回放（调参用）

`backend/tools/replay.py` 把录好的课堂音频离线回放进本地识别管线（VAD 断句 → Whisper / AlignAtt），用数据比较 VAD 参数、模型和幻觉过滤：

1. 设置 `LIVETRANS_RECORD=1` 上一节课，原始音频保存在 `recordings/`（16kHz 单声道 WAV）。
2. 要算 WER / CER 时，准备这段录音的逐字稿（UTF-8 纯文本）。
3. 运行：

   ```
   .venv\Scripts\python backend\tools\replay.py recordings\20261128-101500.wav --ref 逐字稿.txt
   ```

输出带时间戳的识别文本，最后汇总：

- **WER / CER**（有 `--ref` 时）：忽略大小写、标点和撇号。
- **段结束 → 最终结果的延迟**：和页面上的识别延迟同一口径，并拆成等句末停顿、排队、识别三部分。
- **实时显示**：更新次数、改写次数（已显示的词被改掉）、每次更新的耗时、每段第一次出字的时间。
- **被幻觉过滤丢掉的文字**：原文和原因，用来发现误杀（真实的句子被当成幻觉丢掉）。

模型调用都真实运行，时间按模拟时钟计算：音频按每 100ms 一块到达，显卡一次只做一件事、最终识别优先、积压时合并识别，规则和后端相同。所以回放用时约等于显卡忙的时间（不是录音长度），报告的延迟就是这台电脑上实时识别时页面会显示的延迟。

常用选项（`--help` 看全部）：

- `--model large-v3`、`--model alignatt-large-v3-turbo`（AlignAtt 模式）、`--compute int8_float16`。
- `--language it`（默认 `it_en`）；`--prompt "Lezione di economia. PIL, inflazione"`：识别提示，格式同页面。
- `--threshold 0.4 --min-silence-ms 500 --max-segment-s 10`：断句参数，`vad.SegmenterParams` 的每一项都能改。
- `--no-partial`：不做实时显示，快很多，只看 WER 和最终结果的延迟；`--show-partials`：打印每次实时显示的文字。
- `--json 结果.json`：保存全部结果，方便比较两次回放。

## 结构

```
backend/requirements.txt  Python 依赖（版本范围）
backend/requirements.lock 测试过的精确版本，install.bat 用它安装
backend/tools/         freeze_lock.py：由当前环境生成 requirements.lock；replay.py：离线回放录音，量化识别质量和实时性
backend/server.py      FastAPI：/ws 音频流、/api/translate 翻译代理、/api/window 窗口信息、静态页面
backend/vad.py         Silero VAD 流式断句
backend/asr.py         faster-whisper 识别（识别语言模式）、幻觉过滤
backend/alignatt.py    实验：PyTorch Whisper + AlignAtt 同传解码（依赖见 requirements-alignatt.txt）
backend/assembly.py    AssemblyAI 流式识别（云端识别引擎）
backend/translate.py   OpenAI 兼容接口 / Claude / Ollama 本地模型
backend/cli_translate.py 本机 AI 命令行工具翻译：Claude Code / Codex CLI / Antigravity
backend/cli_session.py 常驻的 CLI 进程池：复用、压缩上下文、闲置关闭
backend/guard.py       只放行本页面的请求：检查 Host / Origin，挡住其他网站和 DNS 重绑定
backend/winfo.py       由窗口句柄查程序名、窗口标题和图标（Windows API）
backend/tests/         pytest 单元测试（依赖见 requirements-dev.txt）
frontend/              页面、音频采集（AudioWorklet 16kHz）、IndexedDB 记录；原生 ES 模块，无构建步骤，app.js 只负责装配各模块
frontend/lib/          不依赖 DOM 的纯逻辑：断线续传缓冲、采集时钟、断句、公式切分、术语表、翻译上下文等
frontend/tests/        frontend/lib 的单元测试（node --test，lint.py 会运行）
frontend/vendor/katex/ KaTeX 公式渲染（离线）
install.bat            创建 .venv 并安装依赖
start.bat              启动后端，就绪后打开页面
```

## 持续集成（GitHub Actions）

Pull Request 上只有 CI 工作流会运行，每次创建或更新 PR 时都运行。PR 审查不在 GitHub 上做，见下方「PR 审查」。

- **CI**（`.github/workflows/ci.yml`）
  - Lint：`python .github/scripts/lint.py` —— Python 语法、前端 JS 语法（`node --check`）、前端单元测试（`node --test`）、`.bat` 必须是纯 ASCII + CRLF。
  - Build & Test（Windows、Python 3.12）：按 install.bat 的方式安装依赖，检查 `import server`，有 `backend/tests` 时运行 pytest。
  - 项目没有配置类型检查器，所以不做 Type Check。
  - `CI result` 汇总上面所有任务，分支保护只需把它设为必需检查。
- **Codex PR Review**（`.github/workflows/codex-review.yml`）：已于 2026-11-28 停用，不会自动运行，也不要手动触发。

### PR 审查

开 PR 后在本机审查，按改动的风险选审查者：普通改动用本机 Codex CLI，高风险改动（核心逻辑、数据迁移、并发、凭证或安全相关）合并前交给 Antigravity（Gemini Neon）。

- Codex CLI 审查用的提示词是 `.github/codex/review-prompt.md`，以 `origin/main` 上的版本为准。没有阻止合并的问题时，结论为 `NO_BLOCKING_ISSUES`。
- 审查意见要先核实再处理；同一个 PR 最多重新审查 2 轮。完整规则见 [AGENTS.md](AGENTS.md)。

本地跑与 CI 相同的检查（提交前 Claude Code / Codex 也用这两条）：

```
.venv\Scripts\python .github\scripts\lint.py
.venv\Scripts\python -m pytest backend\tests
```

只跑前端单元测试（需要 Node.js 22+）：`node --test "frontend/tests/*.test.js"`。
