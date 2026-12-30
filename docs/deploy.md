# Deploy PaperFlow on NowLab

PaperFlow shares the Cloudflare Free zone `nowlab.app` with other applications. Replace `<cloudflare-zone-id>` and `<cloudflare-account-id>` with the IDs shown in the Cloudflare dashboard.

| Role | Host | Resource |
| --- | --- | --- |
| Web | `paperflow.nowlab.app` | Cloudflare Pages project `paperflow-web` |
| API | `paperflow-api.nowlab.app` | Cloudflare Worker `paperflow-api` |
| CDN | `paperflow-cdn.nowlab.app` | Cloudflare R2 Custom Domain on bucket `nowlab-paperflow` |
| Optional development | `paperflow-dev.nowlab.app` | Development only |

Use only these first-level hosts. Leave the apex and the reserved names `www`, `api`, `cdn`, `auth`, `docs`, and `status` under zone governance. Full (strict) TLS, Always Use HTTPS, Bot Fight Mode, and other zone-wide settings belong to the platform. PaperFlow checks that SSL is already `strict` using a read-only request.

PaperFlow uses zero Transform Rules and one Cache Rule. Public catalog, bundle, asset, and PDF reads go directly through `https://paperflow-cdn.nowlab.app/published/...` backed by Cloudflare R2 and edge caching. The Worker handles submissions, authenticated previews, and explicit PDF downloads.

## 1. Cloudflare R2

Create the buckets in the NowLab account. Attach `paperflow-cdn.nowlab.app` under **Settings → Custom Domains** for `nowlab-paperflow`. R2 creates the DNS record as part of the attachment. Keep `r2.dev` disabled and paste [the public CORS policy](../infra/deploy/r2-public-cors.json) into the bucket's CORS editor. [R2 custom domains](https://developers.cloudflare.com/r2/buckets/public-buckets/#custom-domains), [R2 CORS](https://developers.cloudflare.com/r2/buckets/cors/)

Keep `nowlab-paperflow-staging` private with Custom Domains and `r2.dev` disabled. Expire objects under `staging/` and `preview-index/` after five days. Abort incomplete multipart uploads under `staging/` after one day. [R2 lifecycle rules](https://developers.cloudflare.com/r2/buckets/object-lifecycles/)

Use S3 endpoint `https://<cloudflare-account-id>.r2.cloudflarestorage.com` and region `auto`. Create bucket-scoped R2 API tokens with Object Read & Write permissions for these operations:

| Use | Bucket scope |
| --- | --- |
| Worker staging and library preview/cleanup | `nowlab-paperflow-staging` |
| Seed uploader | `nowlab-paperflow` |
| Library cross-bucket publisher | Both buckets |

## 2. Cloudflare Zone Cache Rule

Scope `CLOUDFLARE_API_TOKEN` to the NowLab zone with zone and SSL settings read access and Cache Rules edit access. Transform Rules edit access is required for obsolete-rule cleanup.

```sh
export CLOUDFLARE_ZONE_ID='<cloudflare-zone-id>'
export CLOUDFLARE_ACCOUNT_ID='<cloudflare-account-id>'
.venv/bin/python infra/deploy/setup_cloudflare_zone.py --dry-run
.venv/bin/python infra/deploy/setup_cloudflare_zone.py
```

The IDs can also be passed as `--zone-id` and `--account-id`. The dry run needs both IDs and runs without an API token.

The script checks the zone, account, and `Full (strict)` SSL mode read-only, then reconciles `paperflow_cache_json` (`[paperflow] Cache JSON on paperflow-cdn`):

```text
(http.host eq "paperflow-cdn.nowlab.app" and http.request.uri.path.extension eq "json")
```

The rule enables caching and respects the origin's edge and browser TTLs. Cleanup targets obsolete `paperflow_*` refs in the Transform and Cache phases. If the R2 bucket is attached to `paperflow-dev.nowlab.app`, pass that hostname with `--cdn-host` to move the single rule there.

## 3. Worker and GitHub

Create a GitHub OAuth App (`PaperFlow`) with Device Flow enabled (`PAPERFLOW_GITHUB_OAUTH_CLIENT_ID`). Create a GitHub App (`paperflow-submissions`) with repository Contents and Pull requests read/write access, Webhook disabled, installed only on `chiron-xu/paperflow-library`, and require the library's Layer 1 check on `main`.

From `infra/gateway-worker` with Node.js 22.12 or later, copy `wrangler.toml.example` to untracked `wrangler.toml`. Replace the account ID placeholder in both `account_id` and `S3_ENDPOINT`, fill in the `SUBMISSION_LIMITS` KV ID, GitHub App ID, and installation ID, and push the secrets.

```sh
cp wrangler.toml.example wrangler.toml
npm ci
npx wrangler secret put STAGING_S3_ACCESS_KEY_ID
npx wrangler secret put STAGING_S3_SECRET_ACCESS_KEY
npx wrangler secret put PREVIEW_HMAC_SECRET
npx wrangler secret put INTERNAL_CI_SECRET
npx wrangler secret put GITHUB_APP_PRIVATE_KEY < /path/to/github-app-private-key.pem
npx wrangler deploy
```

The template sets `PUBLIC_BUCKET_BASE_URL=https://paperflow-cdn.nowlab.app`, `STAGING_BUCKET=nowlab-paperflow-staging`, and the R2 `S3_ENDPOINT` and `S3_REGION`. Keep the Worker custom domain at `paperflow-api.nowlab.app` with `workers_dev = false`, `preview_urls = false`, and `ALLOWED_ORIGINS = "https://paperflow.nowlab.app"`. Presign defaults to 30 submissions per GitHub user, 60 per hashed Cloudflare client IP, and 1.5 GiB global staging bytes per UTC day (all configurable via `[vars]`).

In `chiron-xu/paperflow-library`, configure:
- Variables: `WORKER_ORIGIN=https://paperflow-api.nowlab.app`, `PUBLIC_SITE_ORIGIN=https://paperflow.nowlab.app`, `S3_ENDPOINT=https://<cloudflare-account-id>.r2.cloudflarestorage.com`, `S3_REGION=auto`, `SUBMISSION_APP_LOGIN=<app-slug>[bot]`, `AUTO_MERGE_ENABLED=false`
- Secrets: `WORKER_INTERNAL_SECRET`, `PREVIEW_HMAC_SECRET`, and scoped R2 S3 keys (`PREVIEW_S3_*`, `CLEANUP_S3_*`, `PUBLISH_S3_*`). For optional Cloudflare Workers AI review, set `REVIEW_LLM_BASE_URL=https://api.cloudflare.com/client/v4/accounts/<cloudflare-account-id>/ai/v1`, `REVIEW_LLM_API_KEY`, and `REVIEW_LLM_MODEL=@cf/meta/llama-3.3-70b-instruct-fp8-fast`.

## 4. Cloudflare Pages

Create the Pages project `paperflow-web` for production branch `main` and bind custom domain `paperflow.nowlab.app`.

Set GitHub repository variables on `chiron-xu/paperflow`:

| Variable | Value |
| --- | --- |
| `CLOUDFLARE_PAGES_PROJECT` | `paperflow-web` |
| `PUBLIC_DATA_URL` | `https://paperflow-cdn.nowlab.app/published` |
| `SUBMIT_GATEWAY_URL` | `https://paperflow-api.nowlab.app` |

Set repository secrets `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`. The `Public site` workflow builds `frontend/dist` with `VITE_APP_MODE=public` and deploys directly to `paperflow-web`.

## 5. Seed the Public Catalog

Export the papers intended for publication with `backend.community.seed_export --only ...`. Export `PUBLIC_S3_ACCESS_KEY_ID` and `PUBLIC_S3_SECRET_ACCESS_KEY` from the public bucket's R2 token. The uploader defaults to `PUBLIC_BUCKET=nowlab-paperflow`.

```sh
.venv/bin/python infra/deploy/seed_upload.py /path/to/seed /path/to/paperflow-library --dry-run
S3_ENDPOINT="https://${CLOUDFLARE_ACCOUNT_ID}.r2.cloudflarestorage.com" \
S3_REGION=auto \
.venv/bin/python infra/deploy/seed_upload.py /path/to/seed /path/to/paperflow-library --skip-existing
```

`published/catalog.json` uses `Cache-Control: public, max-age=300, stale-while-revalidate=600` and versioned edition assets use `public, max-age=31536000, immutable`.

## 6. Live Verification

1. Run the same HEAD request twice from one client. Check the catalog cache policy, the CORS header, and `cf-cache-status: HIT` on the second request.

   ```sh
   for attempt in 1 2; do
     curl -fsSI -H 'Origin: https://paperflow.nowlab.app' \
       'https://paperflow-cdn.nowlab.app/published/catalog.json'
   done
   ```

2. Check a versioned image or PDF on the CDN for the expected cache and CORS headers.
3. Check that the first 1024 bytes of a published PDF return `206 Partial Content` and `Content-Range`. Substitute an actual slug and revision.

   ```sh
   curl -fsS -D - -o /dev/null -H 'Origin: https://paperflow.nowlab.app' -H 'Range: bytes=0-1023' \
     'https://paperflow-cdn.nowlab.app/published/SLUG/REVISION/origin.pdf'
   ```
4. Check both submission preflights for `204` and `Access-Control-Allow-Origin: https://paperflow.nowlab.app`.

   ```sh
   for endpoint in presign pr; do
     curl -fsSi -X OPTIONS "https://paperflow-api.nowlab.app/api/submit/${endpoint}" \
       -H 'Origin: https://paperflow.nowlab.app' \
       -H 'Access-Control-Request-Method: POST' \
       -H 'Access-Control-Request-Headers: authorization,content-type'
   done
   ```

5. Open `https://paperflow.nowlab.app` in Chromium and read a published paper. Check the browser console and network panel for errors. On the Worker Metrics page, confirm zero requests attributable to public reads. Count preflights separately because they intentionally invoke the Worker.

   ```sh
   (cd infra/gateway-worker && npx wrangler tail paperflow-api --format pretty)
   ```

## 7. Rollback

1. Restore a previous R2-compatible deployment in Pages for `paperflow-web` or Worker Deployments for `paperflow-api`. Keep the custom domains and R2 bindings in place.
2. To withdraw the CDN, disconnect custom domain `paperflow-cdn.nowlab.app` from R2 bucket `nowlab-paperflow` and remove only Cache Rule ref `paperflow_cache_json`. Preserve all other zone records, rules, and zone-wide settings.
3. To roll back catalog publication, keep the edition objects referenced by the prior catalog. Re-upload that `published/catalog.json` with `public, max-age=300, stale-while-revalidate=600` and purge only `https://paperflow-cdn.nowlab.app/published/catalog.json`.
