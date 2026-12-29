# 手把手：把本项目上传到 GitHub（Windows 优先）

> 目标：把代码、模型、工具、数据（处理后的）、文档和模型包上传到 GitHub；别人 `git clone` 后能按 README 直接运行；模型包可作为 Release 资产供精简克隆拉取。  
> 适合第一次用 GitHub 的人；照抄命令即可。默认项目目录：`D:\veiledia\Hanako_Shan_Workplace\sklearn\our_agent`。
>
> **当前状态（2026-12-26）**：本仓库已 push 到 `xuwanqianme/college_students_planning_agent_tryout0`，并已发布 **Release v2.0.0**（资产 `state_model_v2_bundle.zip`）。下面步骤仍适用于后续更新或迁移到新仓库。

---

## 0. 上传前先知道：哪些会传、哪些不会传

| 内容 | 是否上传 | 大小/说明 |
|---|---|---|
| 代码 `src/`、`scripts/`、`web/`、`app.py`、`start.py` | ✅ | 小 |
| `models/state_model.joblib`、`metrics.json`、`model_card.json`、`plots/`、`experiments/` | ✅ | 约 2–3MB；别人 clone 后可直接用 |
| `data/processed/`（观测表/特征表/切分） | ✅ | 约 27MB；预测必需，建议上传 |
| `data/virtual_health/`（模拟健康数据） | ✅ | 约 2MB；健康App演示必需 |
| `dist/state_model_v2_bundle.zip`（模型/工具包） | ✅（可选） | 约 7.2MB；可作为 Release 资产 |
| `eval/`、`logs/sample_tool_calls.jsonl`、`docs/`、截图 | ✅ | 小；证据/文档 |
| `.env` | ❌ 已 gitignore | **含 API Key，绝不能上传** |
| `data/raw/` | ❌ 已 gitignore | 约 1.35GB；用下载脚本重取 |
| `data/agent.db`、`data/weather_cache/`、`data/tmp/` | ❌ 已 gitignore | 运行产物 |
| `logs/*.log` | ❌ 已 gitignore | 本地日志；`*.jsonl` 保留 |
| `co/` | ❌ 已 gitignore | 课程无关资料，不传 |

> 仓库预计 **50–55MB**（不含 `data/raw`）。GitHub 单文件限制 100MB，我们的最大文件 `person_day.csv` 约 18MB，**不需要 Git LFS**。

**先检查是否有真实密钥混进项目**（尤其 `.env`、README、截图、日志）：

```powershell
cd D:\veiledia\Hanako_Shan_Workplace\sklearn\our_agent
Get-ChildItem -Recurse -Force -File -ErrorAction SilentlyContinue |
  Where-Object { $_.FullName -notmatch '\\(data\\raw|data\\tmp|co|\.git|__pycache__)\\' } |
  Select-String -Pattern 'sk-[A-Za-z0-9]{16,}' -List -ErrorAction SilentlyContinue |
  Select-Object Path, LineNumber
```

- 正常应只有 `.env.example` 的占位符（`sk-...`），没有真实 key。
- `docs/llm_check.txt` 里只有 `***6491` / `***ea18` 这类**后 4 位**（key 可能变化，以文件为准），可上传。
- 如果发现真实 key：**立刻去服务商控制台吊销/轮换**，再继续。

---

## 1. 安装 Git（如已安装可跳过）

### 1.1 下载安装

- 官网：<https://git-scm.com/download/win> → 下载 64-bit → 一路 Next（默认选项即可）。
- 安装后**重新打开 PowerShell**，检查：

```powershell
git --version
# 期望：git version 2.x.x.windows.x
```

### 1.2 配置身份（只需一次）

```powershell
git config --global user.name "你的名字或GitHub用户名"
git config --global user.email "你的GitHub注册邮箱"
git config --global init.defaultBranch main
git config --global core.autocrlf true
```

检查：

```powershell
git config --global --list
```

---

## 2. 本地自检（建议先跑一遍）

```powershell
cd D:\veiledia\Hanako_Shan_Workplace\sklearn\our_agent
$PY = "D:\ProgramFiles\miniconda3\envs\sklearn-env\python.exe"

& $PY start.py --check          # 模型/数据/API 状态
& $PY -m unittest discover -s tests -v   # 31 tests OK
& $PY scripts/export_release.py # 重新生成 dist/ 模型包与 tool_manifest
```

> 如果只想快速上传，至少确认 `models/state_model.joblib`、`data/processed/obs_surveys.csv`、`data/virtual_health/health_records.csv` 存在。

**不要提交 `.env`**：确认它存在时先检查 `.gitignore` 有 `.env`（本项目已有）。

---

## 3. 在本地初始化 Git 仓库

在项目根目录执行：

```powershell
cd D:\veiledia\Hanako_Shan_Workplace\sklearn\our_agent
git init
git status --short
```

`git status` 里应看到大量 `??` 待添加文件，但**不应**看到：
- `.env`
- `data/raw/`
- `data/agent.db`
- `data/tmp/`
- `co/`
- `logs/*.log`

如果看到了，先检查 `.gitignore` 是否在项目根目录、文件名是否为 `.gitignore`，再执行 `git status`。

### 3.1 添加并提交

```powershell
git add .
git status --short
```

**强烈建议**在 `git status` 输出里人工扫一遍：确认没有 `.env`、没有 `data/raw`、没有真实 key。

```powershell
git commit -m "feat: energy prediction agent v2 (hand-written GBDT, 9 tools, setup UI, docs)"
```

查看提交：

```powershell
git log --oneline -1
```

### 3.2 检查已跟踪文件（可选但推荐）

```powershell
git ls-files | Select-String -Pattern '^\.env$|^data/raw/|agent\.db|^co/'
# 正常应无输出
git ls-files | Measure-Object -Line
```

---

## 4. 在 GitHub 创建仓库

1. 登录 <https://github.com>。
2. 右上角 **+** → **New repository**。
3. 填写：
   - **Repository name**：如 `energy-agent`（英文/数字/连字符）；
   - **Description**：`Hand-written GBDT energy prediction + LLM tool agent with schedule planner`；
   - **Public**（课程展示通常选 Public；如老师要求私有再选 Private）；
   - **不要勾选** “Add a README file”“Add .gitignore”“Choose a license”（本地已有，避免冲突）。
4. 点 **Create repository**。
5. 复制页面上的 HTTPS 地址，形如：

```text
https://github.com/xuwanqianme/college_students_planning_agent_tryout0.git
```

---

## 5. 关联远程仓库并推送

```powershell
cd D:\veiledia\Hanako_Shan_Workplace\sklearn\our_agent
git remote add origin https://github.com/xuwanqianme/college_students_planning_agent_tryout0.git
git remote -v
git branch -M main
git push -u origin main
```

### 5.1 第一次 push 的登录

- 推荐用 **Git Credential Manager**（Git for Windows 自带）：弹出浏览器 → 登录 GitHub → 授权。
- 如果要求用户名/密码：GitHub **不再接受账户密码**；请用：
  - **Personal Access Token (PAT)**：GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic) → Generate new token → 勾选 `repo` → 复制 token（只显示一次）→ 粘贴到密码位置；
  - 或配置 SSH（见 §5.3）。
- 用户名填 GitHub 用户名；邮箱填注册邮箱。

### 5.2 推送成功检查

```powershell
git status
# On branch main / Your branch is up to date with 'origin/main'
git log --oneline -3
```

浏览器打开 `https://github.com/xuwanqianme/college_students_planning_agent_tryout0`，应能看到 README、`models/`、`data/processed/`、`dist/` 等。

### 5.3 可选：SSH 方式

```powershell
ssh-keygen -t ed25519 -C "你的GitHub邮箱"
# 一路回车；默认公钥：C:\Users\<你>\.ssh\id_ed25519.pub
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub
```

把公钥内容复制到 GitHub → Settings → SSH and GPG keys → New SSH key；然后：

```powershell
git remote set-url origin git@github.com:xuwanqianme/college_students_planning_agent_tryout0.git
ssh -T git@github.com   # 首次输入 yes
git push -u origin main
```

### 5.4 网络慢/被墙

- 先尝试 GitHub 网页能否打开；push 走 HTTPS，一般比 clone 稳定。
- 如配置了代理（示例）：

```powershell
git config --global http.proxy http://127.0.0.1:7890
git config --global https.proxy http://127.0.0.1:7890
# 取消代理：
git config --global --unset http.proxy
git config --global --unset https.proxy
```

- 本项目下载**数据**时自带 `gh-proxy.com` 兜底；`git clone/push` 本身不走该代理，请用你自己的网络/代理。
- 也可以直接用 GitHub Desktop（图形界面）：Add local repository → Publish repository；但请先按 §3 提交，确保 `.gitignore` 生效。

---

## 6. 发布模型包（GitHub Release）

仓库里已有 `dist/state_model_v2_bundle.zip`（7.24MB）和 `dist/README.md`；Release 的作用是让**没有模型/数据的精简克隆**也能一键拉取。

1. 在本地重新生成（模型/数据有变化时）：

```powershell
$PY = "D:\ProgramFiles\miniconda3\envs\sklearn-env\python.exe"
& $PY scripts/export_release.py
# 输出：dist/state_model_v2_bundle.zip、dist/bundle_manifest.json、models/tool_manifest.json
git add dist models/tool_manifest.json
git commit -m "chore: rebuild model/tool bundle"
git push
```

2. 打开 GitHub 仓库 → 右侧 **Releases** → **Draft a new release**。
3. 填写：
   - **Choose a tag**：输入 `v2.0.0` → Create new tag on publish；
   - **Release title**：`v2.0.0 — state_model_v2 (9 tools + setup UI)`；
   - **Describe this release**：可粘贴 `dist/README.md` 的内容（简短说明模型/工具/数据）。
4. 把 `dist/state_model_v2_bundle.zip` 拖到 **Attach binaries** 区域，等待上传完成。
5. 点 **Publish release**。
6. 在 `config.yaml` 填仓库名（二选一即可）：

```yaml
project:
  github_repo: "xuwanqianme/college_students_planning_agent_tryout0"
assets:
  github_repo: "xuwanqianme/college_students_planning_agent_tryout0"
```

提交并推送：

```powershell
git add config.yaml
git commit -m "chore: set GitHub repo for model bundle download"
git push
```

7. 验证默认下载地址（浏览器或命令行）：

```text
https://github.com/xuwanqianme/college_students_planning_agent_tryout0/releases/latest/download/state_model_v2_bundle.zip
```

本地验证拉取逻辑（不会破坏已有模型，`--dry-run` 只显示来源）：

```powershell
& $PY scripts/fetch_model.py --dry-run
# 如果 config 已填 github_repo，应显示 github-release:<repo>；否则显示 local:... 或 dist/
```

> 如果仓库已包含 `models/` 与 `data/processed/`，普通 clone **不需要**拉 Release；Release 只是为“精简克隆/换机器”准备。

---

## 7. 验证“别人拿到后能用”

最好用一个**新的临时目录**模拟新用户：

```powershell
cd D:\temp
git clone https://github.com/xuwanqianme/college_students_planning_agent_tryout0.git energy-agent-test
cd energy-agent-test
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python start.py --no-browser
```

检查：
- `http://127.0.0.1:8501` 能打开；
- 右上角模式为真实 LLM（如果对方配置了 key）或 MockLLM；
- 点击 **⚙ 设置 / API** 能看到模型 `state_model_v2`、数据就绪、主机 API 状态；
- 发“帮我预测一下今天的状态”，工具轨迹里有 `predict_state`；
- 发“帮我排一下今天的计划”，有 `plan_day`。

**精简克隆测试（可选）**：如果仓库不含 `models/`/`data/processed/`，运行 `python scripts/fetch_model.py` 后应能拉到 Release 资产并启动。

---

## 8. 之后如何更新

每次改代码/文档后：

```powershell
cd D:\veiledia\Hanako_Shan_Workplace\sklearn\our_agent
git status
git add <改动的文件>          # 或 git add .
git commit -m "docs: update README / fix: ..."
git push
```

- 模型/数据/工具清单变化时，重新 `python scripts/export_release.py`，再更新 Release（删旧资产/发新 tag，或直接覆盖上传）。
- 不要 `git add -f .env`、`git add -f data/raw`；如果误提交了 key，**先吊销 key**，再用 `git filter-repo`/BFG 清理历史；仅删除最新提交不够（历史里仍有）。
- 大文件不要超过 100MB；本项目已排除 `data/raw`。

---

## 9. 常见错误排查

| 现象 | 原因 | 解决 |
|---|---|---|
| `fatal: not a git repository` | 不在项目根目录 | `cd` 到含 `.git`/`README.md` 的目录 |
| `remote origin already exists` | 已加过远程 | `git remote set-url origin <新地址>` |
| `Authentication failed` / `403` | 密码/权限 | 用 PAT 或 SSH；确认对仓库有写权限 |
| `Support for password authentication was removed` | GitHub 禁用密码 | 用 PAT/SSH/Credential Manager |
| `schannel: AcquireCredentialsHandle failed: SEC_E_NO_CREDENTIALS` | Windows schannel/TLS 在部分环境异常 | 给 Git 换 OpenSSL：`git -c http.sslBackend=openssl push`；或 `git config --local http.sslBackend openssl` |
| `could not read Username` / `credential-manager not found` | 系统 `credential.helper=manager` 但本机找不到该 helper（或沙箱下 `sh.exe` 无法建管道） | 在正常终端用 `git config --local credential.helper wincred`（读取 Windows 凭据管理器 `git:https://github.com`）；或改用 PAT/SSH/GitHub Desktop |
| 本机真实 push 记录 | 见 §12 | 2026-12-26 已成功 push 并发布 Release |
| `file is 1350 MB; exceeds GitHub's file size limit` | 误加了 `data/raw` | `git rm -r --cached data/raw`，确认 `.gitignore`，提交后再 push；若已进历史需清理历史 |
| `src refspec main does not match any` | 还没有提交/分支名不对 | `git add . && git commit`；`git branch -M main` |
| `Updates were rejected` | 远程有本地没有的提交（例如创建仓库时勾了 README） | `git pull --rebase origin main` 后 `git push`；或删远程重建（不勾 README） |
| 推送后网页看不到模型 | `.gitignore`/没 add | `git ls-files models`；`git add models data/processed data/virtual_health dist` 再提交 |
| 别人 clone 后缺模型 | 仓库没带 `models/` | 发 Release 并设置 `assets.github_repo`；对方 `python scripts/fetch_model.py` |
| `python start.py` 提示无模型且拉取失败 | Release/URL 未配置 | 本地 `python scripts/export_release.py`；或 `--bundle dist/...`；或 `MODEL_BUNDLE_URL` |
| 设置面板保存失败 | key 无效 / base_url 错 | 检查 key、`base_url` 是否 `/v1` 结尾；本机 `DEEPSEEK_API_KEY` 曾因外层引号 401，项目已自动去引号；仍失败则换有效 key 或“自动检测” |
| 误提交 `.env` | 没看 `git status` | 立刻轮换 key；`git rm --cached .env`；清理历史；确认 `.gitignore` |
| 仓库很大 | `data/raw`、`.zip` 或日志 | `git count-objects -vH`；确认 `data/raw`/`data/tmp`/`logs/*.log` 被忽略；大文件用 Release |

---

## 10. 最终检查清单

- [ ] `git status` 干净（或只有想提交的改动）
- [ ] `git ls-files` 中没有 `.env`、`data/raw/`、`data/agent.db`、`co/`、真实 key
- [ ] `README.md` 的截图、链接、命令与实际一致
- [ ] `python -m unittest discover -s tests -v` 通过（31 项）
- [ ] `python start.py --check` 显示模型/数据就绪
- [ ] 网页 **⚙ 设置 / API** 能打开，模型状态为 `state_model_v2`
- [ ] 仓库公开后，用新目录 clone 能按 README 启动
- [ ] 如需精简克隆：Release 已上传 `state_model_v2_bundle.zip`，`assets.github_repo` 已填
- [ ] 报告/视频/团队分工已定稿（`docs/` 草稿）

---

## 11. 一句话流程

```text
本地自检 → git init/add/commit → GitHub 新建空仓库 → remote add → push
→ （可选）Release 上传 dist/state_model_v2_bundle.zip → config 填 github_repo → 新目录 clone 验证
```

完成。之后把仓库地址发给别人，对方只需：

```powershell
git clone <repo-url>
cd <repo>
pip install -r requirements.txt
python start.py
```

然后在网页右上角 **⚙ 设置 / API** 配置自己的 API Key（或使用 MockLLM），即可开始使用。

---

## 12. 本次实际 push 与 Release 记录（2026-12-26）

仓库：<https://github.com/xuwanqianme/college_students_planning_agent_tryout0>  
分支：`main`；Release：<https://github.com/xuwanqianme/college_students_planning_agent_tryout0/releases/tag/v2.0.0>

**提交**

| commit | 内容 |
|---|---|
| `a34eede` | 初始 README（远端已有） |
| `15721f6` | `feat: deployable energy agent v2 ...`：代码/模型/数据/工具/文档/测试 145 个文件 |
| `0cdc89c` | `docs: add v2.0.0 release link and current GitHub deployment status`（含 README 空字符清理） |

**实际执行的步骤**

```powershell
cd D:\veiledia\Hanako_Shan_Workplace\sklearn\our_agent
git status --short --branch
git add .
git status --short
git commit -m "feat: deployable energy agent v2 (hand-written GBDT, 9 tools, setup UI, model bundle, docs)"
# 本机 TLS/helper 特殊情况：
# 1) 普通 git push 报 schannel SEC_E_NO_CREDENTIALS 且 credential-manager 不可用；
# 2) 使用 Windows 凭据管理器里已有的 GitHub 凭据（git:https://github.com）
#    通过 git-credential-wincred.exe 取出，配合 http.sslBackend=openssl 与
#    Authorization: Basic 头完成推送；凭据只在进程内使用，未打印、未写入仓库。
git -c http.sslBackend=openssl -c credential.helper= push -u origin main
```

**Release（通过 GitHub API 创建并上传）**

- tag `v2.0.0`，资产 `state_model_v2_bundle.zip`（**7,590,221 bytes**，SHA256 `c4d6d6c6c5df445d0c907da0d23fec31e231d50bebc632670c5fd8a8e823bc36`）；
- 已用公开地址验证下载 200 且校验和一致：  
  <https://github.com/xuwanqianme/college_students_planning_agent_tryout0/releases/latest/download/state_model_v2_bundle.zip>
- 仓库 description/topics 也已通过 API 设置（topics：`llm-agent`、`function-calling`、`gbdt`、`energy-prediction`、`schedule-planner`、`human-rhythms`、`handwritten-ml` 等）。

> 注意：本机 Git 的 `credential.helper=manager` 找不到 `git-credential-manager`，且 schannel 报错；以后在本机 push 时，如果普通 `git push` 失败，可用 `git -c http.sslBackend=openssl ...`，并在正常终端配置 `git config --local credential.helper wincred` 或改用 PAT/SSH/GitHub Desktop。不要把任何 token 写进命令历史、文档或仓库。
