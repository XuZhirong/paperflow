# Contributing to PaperFlow

Open code pull requests in [XuZhirong/paperflow](https://github.com/XuZhirong/paperflow). Share paper editions through the community submission flow, which opens a pull request in [XuZhirong/paperflow-library](https://github.com/XuZhirong/paperflow-library).

## Code changes

Use Python 3.12 through uv and Node.js 24 with npm. From the repository root:

```bash
uv sync --locked --python 3.12
./start.sh --rebuild --check-only
./start.sh
```

For hot reload, keep the backend on port 8765 and run `npm run dev` in `frontend/`. Vite proxies `/api` to the local backend.

| Area | Responsibility |
| --- | --- |
| `backend/` | FastAPI, SQLite, import and translation jobs, community export and import |
| `frontend/` | React reader and library in local and public modes |
| `infra/gateway-worker/` | Cloudflare Worker for community submission, preview and PDF downloads |
| `infra/deploy/` | Cloudflare and object storage setup and test tools |

Run the checks for the areas you change. Keep default tests offline and mark live network or model tests `live`. Use public fixtures and remove private library data, keys and tokens from reproductions.

```bash
uv run pytest -q -m 'not live'
(cd frontend && npm ci && npm run typecheck && npm test && VITE_APP_MODE=local npm run build)
(cd frontend && VITE_APP_MODE=public VITE_PUBLIC_DATA_URL=https://data.example.com/published \
  VITE_SUBMIT_GATEWAY_URL=https://gw.example.com npm run build)
(cd infra/gateway-worker && npm ci && npm run typecheck && npm test)
uv run python3 -m unittest discover -s infra/deploy -v
```

In the PR, describe the behavior change, how you verified it and any configuration it needs. Include screenshots when they help review a reader or library change.

## Share a paper

Choose a public paper with an arXiv ID or DOI whose license permits the material you plan to share. Review the translation, original and bilingual PDFs, and any AI insight or diagram. From the local app, use the paper's share action and complete GitHub Device Flow. The gateway creates the library PR and attributes it to your GitHub handle.

The library stores edition manifests in Git and keeps bundles in object storage. The PR checks the paper identity, existing editions, bundle integrity and allowed content before review and publication. Use the library PR for edition-specific corrections.

## Maintainer releases and public site

1. On the candidate branch, run the **Release** workflow manually with the intended tag. Download the `frontend-release` workflow artifact and commit its `release_checksums.json` to `scripts/release_checksums.json`.
2. Push the tag at the commit containing that pin. The tag run repeats CI and rebuilds the local bundle. It publishes the archive, `SHA256SUMS` and GitHub build provenance once the archive matches the pin. Repeat preparation if the frontend inputs change before tagging.

The **Public site** workflow deploys to the `paperflow-web` Cloudflare Pages project on production branch `main`. Set the repository variable `CLOUDFLARE_PAGES_PROJECT` to override the project name. For NowLab, set `PUBLIC_DATA_URL` to `https://paperflow-cdn.nowlab.app/file/nowlab-paperflow/published` and `SUBMIT_GATEWAY_URL` to `https://paperflow-api.nowlab.app` in repository variables. Set the `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` secrets with Pages access for that account. See the [deployment guide](docs/deploy.md) for domain and storage setup.
