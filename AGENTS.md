# AGENTS.md

本文件是给在本仓库工作的 AI 编码代理（Claude Code、Codex 等）的规则，人工贡献者也适用。

## PR 审查：谁来审

GitHub 上的「Codex PR Review」工作流（`codex-review.yml`）已于 2026-11-28 手动停用，PR 不会自动审查，也不要用 `gh workflow run` 触发它。开 PR 后按改动的风险选审查者：

| 改动 | 审查者 |
|---|---|
| 普通改动（功能、界面、重构、测试、配置、文档等） | 本机 Codex CLI |
| 高风险改动（核心逻辑、数据迁移、并发、凭证或安全相关，例如 API key 的处理） | Antigravity（Gemini Neon），合并前对最终 diff 审一次 |

- Neon 额度紧张，派给它之前先问用户额度是否够。额度不够时降级：Codex 用 `high` 推理强度只做可核实的取证子任务，结论由主会话代理下；并向用户说明独立审查能力降级了，若独立审查是合并前提，明确说“独立审查尚未完成”。
- 无论哪个审查者给出“没问题”，都不算通过的依据：合并前主会话代理仍要自己过一遍最终 diff。
- 派生的子会话开 PR 时也照此审查，派活时要告诉它们。

## 用本机 Codex CLI 审查

- Claude Code 下用 skill `codex` 的 `codex-task.ps1 -Kind review`。
- 本项目用仓库自己的审查提示词，**不用** skill `codex` 里的通用审查模板：提示词取 `origin/main` 上的 `.github/codex/review-prompt.md`（在 Git Bash 里 `git show` 时加 `MSYS_NO_PATHCONV=1`），末尾追加 `Repository`、`BASE_SHA`（merge-base）、`HEAD_SHA`，以及标为 UNTRUSTED 的 PR 标题和描述；重新审查时附上上一轮的结果。
- 审查不在 PR 自己的 worktree 里运行时，要在提示词里注明“工作区不是 PR 的代码”，让它用 `git diff BASE...HEAD`、`git show HEAD:<路径>` 查看。
- **发给外部模型的材料先脱敏**：diff、PR 描述、附件里不能有真实的 API key、token、`.env` 内容或个人敏感数据；材料含敏感内容时先脱敏，再加 `-Isolated` 运行。

## 处理审查意见

审查结果里每条问题都标有严重程度。每条意见都要先回到代码里核实，确认是真问题再处理。

| 严重程度 | 怎么处理 |
|---|---|
| **Critical** | 核实后确认是真问题，必须修复。 |
| **High** | 核实后确认是真问题，必须修复。 |
| **Medium** | 非必要不修。默认不改代码，在汇报中列出并说明理由，由用户决定是否修复。 |

- 判断某条 Critical/High 是误报时，不要硬改，在汇报里写明依据，由用户决定。
- 汇报时说明审查提了几条、采纳了哪些、没采纳哪些（及原因）。
- 审查结论为 `NO_BLOCKING_ISSUES` 时，不要再为了审查改代码。合并前自己过 diff 时若发现真问题，向用户报告，由用户决定是否修改。
- 不要修复审查没有指出的“顺手问题”，不要因为审查意见去做重构或风格调整。
- 修复后照常跑本地检查（见 README 的“持续集成”一节）：
  - `.venv\Scripts\python .github\scripts\lint.py`
  - `.venv\Scripts\python -m pytest backend\tests`

## 重新审查的次数上限

开 PR 后的第一次审查不计入下面的轮数。

- **同一个 PR 最多重新审查 2 轮。** 汇报审查结果时写明这是第几轮。
- 2 轮用完后，不要再审查。把仍然存在的问题和你的判断汇报给用户，是否继续修改、再审查或合并由用户决定。
- 只有在修复了 Critical/High 问题之后才需要重新审查；只改了文档或 Medium 问题时不需要。

## 不允许的操作

- 未经用户明确同意，不要合并 PR，不要删除分支。
- 除非用户明确要求，不要修改 `.github/codex/review-prompt.md` 或 `.github/workflows/`，也不要跳过 PR 审查或绕过 CI；不要重新启用 `codex-review.yml` 工作流。
- `main` 有分支保护：所有改动都通过 PR 合并，并且 `CI result` 必须通过。
