# Architecture &amp; Developer Guide

## System Overview

PaperFlow splits cleanly into a **local-first workbench** and a **zero-backend public showcase** sharing the same React reading canvas and portable paper bundle format.

```mermaid
flowchart LR
    Local["Local Workbench · React"] --> API["FastAPI · SQLite"]
    API --> Babel["BabelDOC · Bilingual PDF"]
    API --> Model["User-Configured LLM / VLM"]
    API --> Data["Public CDN · Cloudflare R2"]
    API --> Gateway["Submission Gateway · Cloudflare Worker"]
    Gateway --> Library["paperflow-library · Dual-Layer Review"]
    Library --> Data
    Pages["Public Showcase · Cloudflare Pages"] --> Data
    Pages --- Notes["Browser IndexedDB · Notes &amp; Progress"]
```

## Repository Layout

| Path | Responsibility |
| --- | --- |
| `backend/` | FastAPI server, SQLite store, arXiv/PDF parsers, translation &amp; BabelDOC pipeline, community bundle exporter/importer |
| `frontend/` | React + Vite dual-mode UI (`local` workbench and `public` static showcase) |
| `infra/gateway-worker/` | Cloudflare Worker handling GitHub Device Flow presigned uploads, PR creation, and signed PR previews |
| `infra/deploy/` | Cloudflare Zone Cache Rule reconciler, R2 CORS policy, and S3 seed publisher |
| `scripts/` | Bootstrap CLI UI, release checksum verification, and macOS LaunchAgent helpers |
| `tests/` | Backend, parser, translator, community bundle, and bootstrap tests |

## Configuration

- Local papers, SQLite state, and artifacts are stored under `data/` by default (`PAPERFLOW_DATA_DIR` overrides this path).
- Optional runtime overrides (such as `PORT`, `PAPERFLOW_DATA_DIR`, `PAPERFLOW_COMMUNITY_SOURCE_URL`, `PAPERFLOW_COMMUNITY_GATEWAY_URL`, and `PAPERFLOW_GITHUB_OAUTH_CLIENT_ID`) can be exported in the shell before launching `./start.sh`.
- Model credentials are configured in the local UI **Settings** panel and never embedded in the public showcase build.

## Local Development &amp; Verification

```bash
# Backend tests (Python 3.12 via uv)
uv sync --locked --python 3.12
uv run pytest -q -m 'not live'

# Frontend typecheck, unit tests, and production build (Node.js 24)
(cd frontend && npm ci && npm run typecheck && npm test && npm run build)

# Submission Gateway Worker checks
(cd infra/gateway-worker && npm ci && npm run typecheck && npm test)

# Deploy tooling tests
uv run python3 -m unittest discover -s infra/deploy -v
```

For production Cloudflare Pages / R2 / Worker deployment steps, see [`deploy.md`](./deploy.md).
