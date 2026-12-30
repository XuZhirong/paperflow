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
    <strong>AI-native bilingual academic paper reader &amp; local-first research workbench.</strong><br />
    Read English papers side-by-side in Chinese with intact LaTeX math, dual-column PDFs, and grounded AI insights.
  </p>

  <p>
    <strong><a href="https://paperflow.nowlab.app">Try Live Showcase (No Login) ↗</a></strong> &nbsp;·&nbsp;
    <a href="./README.zh-CN.md">简体中文</a> &nbsp;·&nbsp;
    <a href="#quick-start">30-Second Install</a> &nbsp;·&nbsp;
    <a href="https://github.com/XuZhirong/paperflow-library">Community Library</a> &nbsp;·&nbsp;
    <a href="./docs/README.md">Docs</a>
  </p>

  <br />

  <a href="https://paperflow.nowlab.app">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/hero-dark.webp" />
      <source media="(prefers-color-scheme: light)" srcset=".github/assets/hero-light.webp" />
      <img src=".github/assets/hero-light.webp" alt="PaperFlow bilingual reader displaying DeepSeek-V4 with synchronized Chinese translation and structured AI insights" width="100%" />
    </picture>
  </a>

  <sub>Click the preview to open the zero-login live showcase at <a href="https://paperflow.nowlab.app">paperflow.nowlab.app</a> — highlights and reading progress stay privately in your browser.</sub>
</div>

<br />

## Why PaperFlow

Reading frontier ML and systems papers in a second language usually means fighting two-column PDFs, broken equations in browser translators, and copy-pasting paragraphs into chat windows without context. PaperFlow turns any arXiv paper, DOI, or PDF into a clean bilingual monograph on one reading desk.

| Reading Workflow | Raw PDF + Generic Translator | PaperFlow |
| :--- | :--- | :--- |
| **Layout & Math** | Two-column jumps, mangled formulas, clipped tables | Reflowed editorial bilingual stream with intact KaTeX math, crisp figures, and clickable citations |
| **Dual-Column PDF** | Separate viewer, lost page position | Original and side-by-side Chinese PDF synced to the same paper, streamed on demand via HTTP Range |
| **AI Deep-Reads** | Blind copy-paste into external chat tabs | Grounded paragraph &amp; equation Q&amp;A, structured takeaways, and interactive mechanism diagrams |
| **Shared Effort** | Every researcher re-translates the same paper | Pull verified community editions in 1 second, or share yours back via one-click GitHub PR |

---

## Feature Tour

### Read bilingual papers without fighting PDF layouts

Browse your collection on a tactile stacked library deck with institution badges, calibrated AI ratings, and figure previews. Open any paper into a distraction-free bilingual reading canvas with table-of-contents navigation, hover citations, and full-text search.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/feat-library-dark.webp" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/feat-library-light.webp" />
  <img src=".github/assets/feat-library-light.webp" alt="PaperFlow 2.5D crystal stacked library deck showing curated DeepSeek papers" width="100%" />
</picture>

### Switch seamlessly to a layout-preserving bilingual PDF

Need the exact typesetting, appendix tables, or original pagination? Switch directly to the side-by-side bilingual PDF view powered by BabelDOC, preserving figures and math while streaming pages cleanly over Cloudflare R2.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/feat-pdf-dark.webp" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/feat-pdf-light.webp" />
  <img src=".github/assets/feat-pdf-light.webp" alt="PaperFlow dual-column bilingual PDF viewer rendering side-by-side English and Chinese pages" width="100%" />
</picture>

### Interrogate equations, methods, and claims in context

Run PaperFlow locally with your own OpenAI-compatible model to unlock grounded Q&amp;A on any selected paragraph or formula, structured editorial insights, custom terminology glossaries, and block-anchored reading notes saved in local SQLite.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/feat-workbench-dark.webp" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/feat-workbench-light.webp" />
  <img src=".github/assets/feat-workbench-light.webp" alt="PaperFlow local AI workbench with contextual assistant and bilingual reading canvas" width="100%" />
</picture>

---

## Quick Start

### Option 1 — Try online right now (0 seconds, no login)

Open **[paperflow.nowlab.app](https://paperflow.nowlab.app)** to read community-curated bilingual papers immediately. Reading progress, bookmarks, highlights, and notes are stored locally in your browser's IndexedDB and can be exported to JSON at any time.

### Option 2 — Run locally in 30 seconds (AI-native install)

PaperFlow requires **no Docker**. Paste these five lines into **Claude Code, Codex, Cursor, or Antigravity** and let your agent set up Python, BabelDOC, and the verified frontend automatically:

```text
Install PaperFlow from https://github.com/XuZhirong/paperflow using INSTALL_FOR_AI.md.
Use the latest published release tag and its verified prebuilt frontend.
Install uv if needed, then run ./start.sh --check-only.
Start PaperFlow on 127.0.0.1:8765 and verify GET /api/health.
Report the working URL and leave model credentials for me to enter in Settings.
```

<details>
<summary>Manual installation (macOS / Linux)</summary>

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), clone the repository, and launch:

```bash
git clone https://github.com/XuZhirong/paperflow.git
cd paperflow
./start.sh --open
```

The first launch prepares Python 3.12, BabelDOC, and the frontend automatically, then opens `http://127.0.0.1:8765`. Add your own OpenAI-compatible API endpoint, key, and model inside **Settings**. For background auto-start on macOS, see [`INSTALL_FOR_AI.md`](INSTALL_FOR_AI.md#macos-launchagent).

</details>

### Live Showcase vs. Local Workbench

| Capability | Live Showcase (`paperflow.nowlab.app`) | Local Workbench (`127.0.0.1:8765`) |
| :--- | :---: | :---: |
| Bilingual reading, Dual PDF, highlights &amp; notes | Yes (IndexedDB + JSON backup) | Yes (local SQLite) |
| Zero login, zero API key required | Yes | Optional for community reads |
| Import your own arXiv / DOI / private PDFs | — | Yes |
| Contextual AI Q&amp;A, re-translation &amp; custom glossary | — | Yes (BYO API key) |
| One-click free import from &amp; share to Community Library | Browse directly | Yes |

---

## Community Paper Library

Parsed papers shouldn't be locked on one machine. **[`XuZhirong/paperflow-library`](https://github.com/XuZhirong/paperflow-library)** is the companion open paper index powering `paperflow.nowlab.app`:

- **Browse or import in 1 second**: When a paper already has a verified community edition, local PaperFlow offers an instant free import while keeping all your personal notes and AI chats completely private.
- **Contribute in one click**: Share any public arXiv or DOI edition from local PaperFlow. Automated integrity, privacy, and semantic review gates verify every submission before it publishes to the live showcase.

---

## Documentation &amp; Community

- **[Documentation Index](docs/README.md)** — Architecture overview, self-hosting on Cloudflare, AI installer guide, and developer setup
- **[Community Paper Library](https://github.com/XuZhirong/paperflow-library)** — Browse curated editions or request a paper
- **[Contributing](CONTRIBUTING.md)** &nbsp;·&nbsp; **[Security Policy](SECURITY.md)** &nbsp;·&nbsp; **[Discussions](https://github.com/XuZhirong/paperflow/discussions)**

## License

PaperFlow is distributed under the [MIT + No Capture License 1.1](LICENSE) (`LicenseRef-MITNC-1.1`), a source-available license. Third-party components and underlying academic papers remain subject to their respective licenses. For content removal requests, please contact the repository maintainer privately via GitHub.
