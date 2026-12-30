<div align="center">
  <br />
  <a href="https://paperflow.nowlab.app">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset=".github/assets/logo-light.svg" />
      <img src=".github/assets/logo-light.svg" alt="PaperFlow" width="256" />
    </picture>
  </a>

  <h3>读英文论文，不必再和双栏 PDF 死磕。</h3>

  <p>
    中英双语精读 · 公式零乱码 · Tufte 边注 · 双栏对照 PDF · 本地 AI 问答
  </p>

  <p>
    <a href="https://paperflow.nowlab.app"><img src="https://img.shields.io/badge/免登录试读-paperflow.nowlab.app-B35442?style=flat-square&labelColor=23201D" alt="在线体验" /></a>
    <a href="https://github.com/chiron-xu/paperflow/releases/latest"><img src="https://img.shields.io/github/v/release/chiron-xu/paperflow?style=flat-square&color=4A453F&labelColor=23201D&label=Release" alt="最新版本" /></a>
    <a href="https://github.com/chiron-xu/paperflow/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/chiron-xu/paperflow/ci.yml?branch=main&style=flat-square&label=CI&labelColor=23201D" alt="CI 状态" /></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.1-5C5751?style=flat-square&labelColor=23201D" alt="开源协议" /></a>
    <a href="https://github.com/chiron-xu/paperflow/stargazers"><img src="https://img.shields.io/github/stars/chiron-xu/paperflow?style=flat-square&color=B35442&labelColor=23201D" alt="GitHub Stars" /></a>
  </p>

  <p>
    <strong><a href="https://paperflow.nowlab.app">直接在线读 ↗</a></strong> &nbsp;·&nbsp;
    <a href="#本地跑起来">30 秒本地部署</a> &nbsp;·&nbsp;
    <a href="https://github.com/chiron-xu/paperflow-library">社区论文库</a> &nbsp;·&nbsp;
    <a href="./docs/README.md">文档</a>
  </p>

  <br />

  <a href="https://paperflow.nowlab.app/?paper=arxiv_2606.19348">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/hero-dark.webp" />
      <source media="(prefers-color-scheme: light)" srcset=".github/assets/hero-light.webp" />
      <img src=".github/assets/hero-light.webp" alt="PaperFlow 双语精读实景：DeepSeek-V4 核心贡献卡片、完整 KaTeX 公式与右侧边注" width="100%" />
    </picture>
  </a>

  <sub>受够了双栏 PDF 来回滚、浏览器划词把公式翻成乱码？点上图直接打开 DeepSeek-V4 在线精读版。</sub>
</div>

<br />

## 长什么样

<table>
  <tr>
    <td width="50%" valign="top">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset=".github/assets/feat-library-dark.webp" />
        <source media="(prefers-color-scheme: light)" srcset=".github/assets/feat-library-light.webp" />
        <img src=".github/assets/feat-library-light.webp" alt="PaperFlow 2.5D 堆叠书库" width="100%" />
      </picture>
      <br />
      <strong>一眼挑出值得读的</strong><br />
      <sub>机构标、校准打分、正文原图预览直接摊在卡片上，不用再对着一堆 <code>2501.12948.pdf</code> 猜内容。</sub>
    </td>
    <td width="50%" valign="top">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset=".github/assets/feat-pdf-dark.webp" />
        <source media="(prefers-color-scheme: light)" srcset=".github/assets/feat-pdf-light.webp" />
        <img src=".github/assets/feat-pdf-light.webp" alt="原版排版双语对照 PDF" width="100%" />
      </picture>
      <br />
      <strong>要核对原排版？一键切双语 PDF</strong><br />
      <sub>接了 BabelDOC 生成原版+中文双栏对照 PDF，表格附录一毫不差，1 MiB 分片按页秒出。</sub>
    </td>
  </tr>
</table>

<br />

### 本地版：带上下文 AI 助手，私有论文不上云

填上你自己的模型 API（OpenAI 兼容都行），拖进 arXiv / DOI / 本地 PDF 自动精译。看不懂的公式和段落直接圈出来追问，所有高亮、笔记和私密论文全留在本地 SQLite。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/feat-workbench-dark.webp" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/feat-workbench-light.webp" />
  <img src=".github/assets/feat-workbench-light.webp" alt="PaperFlow 本地 AI 工作台与上下文追问助手" width="100%" />
</picture>

<br />

## 先白嫖着读（免登录，免配 Key）

点下面任意一篇直接进阅读器，划线、笔记和阅读进度存在浏览器本地 IndexedDB，随时导出 JSON 带走：

| 论文 | 年份 | arXiv | 入口 |
| :--- | :---: | :---: | :--- |
| **DeepSeek-V4**：百万上下文混合注意力与 mHC | 2026 | `2606.19348` | [**打开精读 ↗**](https://paperflow.nowlab.app/?paper=arxiv_2606.19348) |
| **DeepSeek-V3.2**：开源大模型新基线 | 2025 | `2512.02556` | [**打开精读 ↗**](https://paperflow.nowlab.app/?paper=arxiv_2512.02556) |
| **DeepSeek-R1**：强化学习激发推理能力 | 2025 | `2501.12948` | [**打开精读 ↗**](https://paperflow.nowlab.app/?paper=arxiv_2501.12948) |
| **DeepSeek-V3 技术报告** | 2024 | `2412.19437` | [**打开精读 ↗**](https://paperflow.nowlab.app/?paper=arxiv_2412.19437) |
| **DeepSeekMoE**：极致专家专门化 | 2024 | `2401.06066` | [**打开精读 ↗**](https://paperflow.nowlab.app/?paper=arxiv_2401.06066) |

<br />

## 本地跑起来

不折腾 Docker，正式版自带校验好的预构建前端包，连 Node 都不用装：

```bash
git clone --branch v0.1.0 --depth 1 https://github.com/chiron-xu/paperflow.git
cd paperflow
./start.sh --open
```

跑完自动打开 `http://127.0.0.1:8765`，进右上角 **设置** 填好自己的 API Key 就能解析新论文。

<details>
<summary><strong>懒得敲命令？把这 5 行丢给 Claude Code / Codex / Cursor 让它自己装</strong></summary>

```text
请按 https://github.com/chiron-xu/paperflow 中的 docs/install-for-ai.md 在本机安装 PaperFlow。
拉取最新正式 Release 标签并使用经校验的预构建前端包。
如缺少 uv 请自动安装，随后运行 ./start.sh --check-only 检查环境。
在 127.0.0.1:8765 启动服务并验证 GET /api/health 返回正常。
返回可访问地址，模型 API Key 留给我自己在设置页填写。
```

</details>

<details>
<summary><strong>在线版和本地版有什么区别？</strong></summary>

| 项 | 在线版 (`paperflow.nowlab.app`) | 本地版 (`127.0.0.1:8765`) |
| :--- | :---: | :---: |
| 双语精读、双语 PDF、划线与笔记 | 浏览器 IndexedDB + JSON 导出 | 本地 SQLite |
| 免登录、免配 API Key | 是 | 拉取社区论文免配 |
| 解析新 arXiv / DOI / 私有 PDF | — | 是（自带 API） |
| 段落与公式上下文 AI 问答、术语表 | — | 是 |
| 一键拉取 &amp; 投稿社区论文库 | 直接看 | 是 |

</details>

<br />

## 别让同一篇论文被全网花一万遍 Token 重翻

配套社区库 **[`chiron-xu/paperflow-library`](https://github.com/chiron-xu/paperflow-library)** 专门解决重复花钱解析的问题：

- **社区已有？1 秒白嫖导入**：粘贴 arXiv 链接时若社区库已有高质量成品，直接免费秒拉到本地，你的笔记和 AI 对话照旧只留在自己电脑里。
- **自己新翻的？一键 PR 共享**：公开论文点一下即可发起 GitHub PR，走完自动脱敏校验 + AI 质检后直接上线公开站。

<br />

---

<div align="center">
  <a href="./docs/README.md">文档</a> &nbsp;·&nbsp;
  <a href="./docs/architecture.md">架构</a> &nbsp;·&nbsp;
  <a href="./.github/CONTRIBUTING.md">参与贡献</a> &nbsp;·&nbsp;
  <a href="./.github/SECURITY.md">安全</a> &nbsp;·&nbsp;
  <a href="https://github.com/chiron-xu/paperflow/discussions">讨论区</a> &nbsp;·&nbsp;
  <a href="./LICENSE">MITNC-1.1</a>
</div>
