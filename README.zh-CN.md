<div align="center">
  <br />
  <a href="https://paperflow.nowlab.app">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset=".github/assets/logo-light.svg" />
      <img src=".github/assets/logo-light.svg" alt="PaperFlow" width="276" />
    </picture>
  </a>

  <p>
    <strong>AI 原生中英双语论文精读工作台。</strong><br />
    把英文原文、中文精译、完整公式图表、双语对照 PDF 与上下文 AI 伴读放进同一张阅读桌。
  </p>

  <p>
    <strong><a href="https://paperflow.nowlab.app">免登录在线体验 ↗</a></strong> &nbsp;·&nbsp;
    <a href="./README.md">English</a> &nbsp;·&nbsp;
    <a href="#快速开始">30 秒本地安装</a> &nbsp;·&nbsp;
    <a href="https://github.com/XuZhirong/paperflow-library">社区精读库</a> &nbsp;·&nbsp;
    <a href="./docs/README.md">文档目录</a>
  </p>

  <br />

  <a href="https://paperflow.nowlab.app">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/hero-dark.webp" />
      <source media="(prefers-color-scheme: light)" srcset=".github/assets/hero-light.webp" />
      <img src=".github/assets/hero-light.webp" alt="PaperFlow 中英双语精读界面展示 DeepSeek-V4 原文、译文与右侧结构化解读" width="100%" />
    </picture>
  </a>

  <sub>点击预览图直接打开免登录公开站 <a href="https://paperflow.nowlab.app">paperflow.nowlab.app</a>，划线笔记与阅读进度保存在本地浏览器。</sub>
</div>

<br />

## 为什么做 PaperFlow

读前沿 AI 和系统论文时，我们总要在双栏 PDF、把公式翻乱的网页翻译和反复复制粘贴的聊天窗口之间来回切换。PaperFlow 从一篇 arXiv 链接、DOI 或本地 PDF 出发，直接还原成适合深度思考的双语精读体验。

| 阅读痛点 | 传统 PDF + 通用翻译 | PaperFlow |
| :--- | :--- | :--- |
| **排版与公式** | 双栏跳行、公式与表格错位 | 出版级流式中英对照，完整保留 KaTeX 公式、清晰图表与悬浮引文 |
| **双语对照 PDF** | 与笔记割裂、大文件加载缓慢 | 原版与双语对照 PDF 随论文一键切换，基于 HTTP Range 按页分片流式加载 |
| **AI 深度伴读** | 反复截段粘贴到外部对话框 | 选中任意段落或公式就地追问，配合结构化解读与交互式机制拆解图 |
| **重复解析成本** | 每位研究者都要重复花 Token 翻译同一篇名作 | 社区已收录论文 1 秒免费导入，新解析的公开论文一键共享回社区 |

---

## 核心体验一览

### 纸感叠卡书库与出版级双语精读

用 2.5D 水晶叠卡书库管理你的精读论文，机构标识、AI 校准评分、核心配图与阅读进度一目了然；点开即可进入带目录导航、重点高亮和全文检索的中英精读画布。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/feat-library-dark.webp" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/feat-library-light.webp" />
  <img src=".github/assets/feat-library-light.webp" alt="PaperFlow 2.5D 水晶叠卡书库展示精选 DeepSeek 系列论文" width="100%" />
</picture>

### 随时切回保留原版排版的双语对照 PDF

需要核对原始附录表格、原版页码或图表细节时，一键切换由 BabelDOC 生成的左右双语对照 PDF，完整保留论文原版版式并流畅缩放定位。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/feat-pdf-dark.webp" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/feat-pdf-light.webp" />
  <img src=".github/assets/feat-pdf-light.webp" alt="PaperFlow 左右对照双语 PDF 阅读视图" width="100%" />
</picture>

### 本地优先的 AI 精读工作台

在自己电脑运行 PaperFlow 并接入任意 OpenAI 兼容模型，即可解锁私有 PDF 解析、段落/公式上下文 AI 追问、自定义专业术语表、逐段重译与本地 SQLite 持久化笔记。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/feat-workbench-dark.webp" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/feat-workbench-light.webp" />
  <img src=".github/assets/feat-workbench-light.webp" alt="PaperFlow 本地 AI 工作台展示上下文助手与双语精读画布" width="100%" />
</picture>

---

## 快速开始

### 方式一：打开网页直接读（0 配置，免登录）

直接访问 **[paperflow.nowlab.app](https://paperflow.nowlab.app)** 即可开始精读社区已收录的双语论文。你的阅读进度、收藏、高亮与笔记保存在浏览器本地 IndexedDB，并支持随时导出 JSON 备份迁移到本地版。

### 方式二：30 秒本地部署（交给 AI 自动安装）

无需 Docker。把下面五行指令直接发给 **Claude Code、Codex、Cursor 或 Antigravity**，由 AI 自动完成环境准备、启动与健康检查：

```text
Install PaperFlow from https://github.com/XuZhirong/paperflow using INSTALL_FOR_AI.md.
Use the latest published release tag and its verified prebuilt frontend.
Install uv if needed, then run ./start.sh --check-only.
Start PaperFlow on 127.0.0.1:8765 and verify GET /api/health.
Report the working URL and leave model credentials for me to enter in Settings.
```

<details>
<summary>手动安装（macOS / Linux）</summary>

先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，克隆仓库后一条命令启动：

```bash
git clone https://github.com/XuZhirong/paperflow.git
cd paperflow
./start.sh --open
```

首次启动会自动准备 Python 3.12、BabelDOC 与前端构建产物，并打开 `http://127.0.0.1:8765`。随后在页面右上角 **设置** 中填入你自己的 OpenAI 兼容 API 地址、Key 和模型即可。macOS 开机自启动见 [`INSTALL_FOR_AI.md`](INSTALL_FOR_AI.md#macos-launchagent)。

</details>

### 公开体验站 vs. 本地完整工作台

| 能力 | 公开体验站 (`paperflow.nowlab.app`) | 本地工作台 (`127.0.0.1:8765`) |
| :--- | :---: | :---: |
| 中英双语精读、双语 PDF、高亮与笔记 | 支持（浏览器 IndexedDB + JSON 备份） | 支持（本地 SQLite 持久化） |
| 零登录、零 API Key 直接使用 | 支持 | 浏览社区库免配 Key |
| 导入自己的 arXiv / DOI / 私有 PDF | — | 支持 |
| 上下文 AI 追问、逐段重译与术语表 | — | 支持（自带 API Key） |
| 社区精读库 1 秒导入与一键投稿共享 | 在线直读 | 支持 |

---

## 社区精读库

好论文不该被重复解析。**[`XuZhirong/paperflow-library`](https://github.com/XuZhirong/paperflow-library)** 是驱动 `paperflow.nowlab.app` 的开放论文索引仓库：

- **1 秒免费导入**：在本地粘贴链接准备解析时，若社区库已有高质量精读版，可直接 1 秒免费拉取；你的所有个人笔记、划线和 AI 对话完全留在本地设备。
- **一键共建共享**：在本地读完一篇公开论文后，可一键分享提交 PR；经自动化完整性、隐私脱敏与 AI 语义双层审核合并后，会自动发布到公开站惠及所有读者。

---

## 文档与社区

- **[文档索引](docs/README.md)** — 系统架构说明、Cloudflare 自部署手册、AI 安装指南与本地开发指南
- **[社区精读库](https://github.com/XuZhirong/paperflow-library)** — 查看全部已收录论文或提交「论文求翻」
- **[参与贡献](CONTRIBUTING.md)** &nbsp;·&nbsp; **[安全策略](SECURITY.md)** &nbsp;·&nbsp; **[讨论区](https://github.com/XuZhirong/paperflow/discussions)**

## 许可协议

PaperFlow 采用 [MIT + No Capture License 1.1](LICENSE)（SPDX：`LicenseRef-MITNC-1.1`），属于源代码可见许可（source-available）。第三方组件及原始论文内容遵循其各自协议；如涉及学术内容下架请求，请通过 GitHub 私下联系维护者。
