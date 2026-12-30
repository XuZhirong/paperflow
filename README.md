# PaperFlow

把论文原文、中文译文、公式和图表放在同一张阅读桌上。PaperFlow 从 arXiv、DOI、公开论文链接或本地 PDF 开始，生成中英对照正文和可独立保存的双语 PDF。沿着原文读懂方法、记录笔记，再就一段文字或一个公式向 AI 追问。

[本地安装](#本地安装) · [给 AI 的安装手册](INSTALL_FOR_AI.md)

公开站可部署到你自己的域名，配置步骤见[部署指南](docs/deploy.md)。

### 交给 AI 安装

把下面五行复制给 Claude Code、Cursor、Codex 或 Antigravity。

```text
Install PaperFlow from https://github.com/XuZhirong/paperflow using INSTALL_FOR_AI.md.
Use the latest published release tag and its verified prebuilt frontend.
Install uv if needed, then run ./start.sh --check-only.
Start PaperFlow on 127.0.0.1:8765 and verify GET /api/health.
Report the working URL and leave model credentials for me to enter in Settings.
```

## 本地安装

在 macOS 或 Linux 上安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，再从 `XuZhirong/paperflow` 的 Releases 页面选最新已发布标签。用 `git clone --branch <release-tag> https://github.com/XuZhirong/paperflow.git` 克隆，进入仓库目录后启动。

```bash
./start.sh --open
```

首次启动会准备 Python 3.12、BabelDOC 0.8.2 和经过校验的前端包。发布标签自带校验值，无需 Docker、Node.js 或 GitHub CLI。从 `main` 构建前端时使用 Node.js 24 和 npm。默认地址是 `http://127.0.0.1:8765`。可用 `--port 8800` 换端口，或用 `--check-only` 只准备依赖。后台自启动见 [macOS LaunchAgent](INSTALL_FOR_AI.md#macos-launchagent)。

在设置中填入自己的 OpenAI 兼容 API 地址、Key 和模型。启用翻译、识图或伴读时，相应论文内容会发送到所选模型服务。浏览公开社区书库无需登录或配置模型。

## 阅读与共建

- **中英精读**。对照阅读、搜索和标注结构化正文，保留公式、图表和引用。可逐段重译，也可以切换到原版或双语 PDF。
- **AI 伴读**。用带原文定位的重点、解读和机制图理解方法，就论文、段落或公式追问，也可跨论文比较。
- **发现与导入**。从 arXiv、Hugging Face、alphaXiv 等来源找论文，或直接上传 PDF。社区已有的精读版可以按需导入本地书库。
- **社区共享**。通过 GitHub 授权投稿公开论文的精读版本。公开站可直接阅读已收录的内容，进度与笔记保存在浏览器，也可以导出备份。

## 架构

```mermaid
flowchart LR
    Local["本地工作台 · React"] --> API["FastAPI · SQLite"]
    API --> Babel["BabelDOC · 双语 PDF"]
    API --> Model["用户配置的模型服务"]
    API --> Data["公开数据 · Cloudflare R2 / CDN"]
    API --> Gateway["投稿网关 · Cloudflare Worker"]
    Gateway --> Library["paperflow-library · 投稿审核"]
    Library --> Data
    Pages["公开站 · Cloudflare Pages"] --> Data
    Pages --- Notes["IndexedDB · 笔记和进度"]
```

本地论文、笔记和任务产物默认存放在 `data/`，可用 `PAPERFLOW_DATA_DIR` 更改。可选设置见 [`.env.example`](.env.example)。环境变量需要在启动服务的 shell 中导出。

## 开发

```bash
uv sync --locked --python 3.12
uv run pytest -q -m 'not live'
(cd frontend && npm ci && npm run typecheck && npm test && npm run build)
(cd infra/gateway-worker && npm ci && npm run typecheck && npm test)
uv run python3 -m unittest discover -s infra/deploy -v
```

代码贡献、论文投稿及发布流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。安全问题请按 [SECURITY.md](SECURITY.md) 私下报告。

## 许可

PaperFlow 采用 [MIT + No Capture License 1.1](LICENSE)，SPDX 标识为 `LicenseRef-MITNC-1.1`。这是源代码可见许可（source-available），不属于 OSI 认可的开源许可。第三方组件和论文原文遵循各自许可。

学术内容下架请求请通过 GitHub 私下联系仓库维护者。
