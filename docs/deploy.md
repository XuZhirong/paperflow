# Deploy PaperFlow on NowLab

PaperFlow shares the Cloudflare Free zone `nowlab.app` with other applications. The zone ID is `dd3247ed1e4f935422dee05b0a3683a8` and the account ID is `46d21b8e596fa5c1b662926e734a5491`.

| Role | Host | Resource |
| --- | --- | --- |
| Web | `paperflow.nowlab.app` | Cloudflare Pages project `paperflow-web` |
| API | `paperflow-api.nowlab.app` | Cloudflare Worker `paperflow-api` |
| CDN | `paperflow-cdn.nowlab.app` | Proxied CNAME to the B2 Friendly host |
| Optional development | `paperflow-dev.nowlab.app` | Development only |

Use only these first-level hosts. Leave the apex and the reserved names `www`, `api`, `cdn`, `auth`, `docs`, and `status` under zone governance. Full (strict) TLS, Always Use HTTPS, Bot Fight Mode, and other zone-wide settings belong to the platform. PaperFlow checks that SSL is already `strict` using a read-only request.

PaperFlow uses zero Transform Rules and one Cache Rule. Include the full B2 path in `PUBLIC_DATA_URL` so public catalog, bundle, asset, and PDF reads go straight to the CDN. The Worker handles submissions, authenticated previews, and explicit PDF downloads.

## 1. Backblaze B2

Create two buckets in the same B2 account: public `nowlab-paperflow` and private `nowlab-paperflow-staging`. Record the public bucket's Friendly host, such as `f004.backblazeb2.com`, and the account's S3 endpoint and region.

From the repository root, use the B2 CLI with credentials authorized to update these two buckets.

```sh
b2 bucket update \
  --cors-rules "$(cat infra/deploy/b2-public-cors.json)" \
  --bucket-info "$(cat infra/deploy/b2-public-bucket-info.json)" \
  nowlab-paperflow allPublic
b2 bucket update \
  --lifecycle-rules "$(cat infra/deploy/b2-staging-lifecycle.json)" \
  nowlab-paperflow-staging allPrivate
```

The public bucket allows browser reads from any origin via `b2_download_file_by_name`. It permits `range`, `if-none-match`, and `origin`, exposes `accept-ranges`, `content-length`, `content-range`, and `etag`, and sets the CORS max age to 3600 seconds. Its Bucket Info is `{"cache-control": "public, max-age=86400"}`. The staging lifecycle hides objects under `staging/` and `preview-index/` after five days and deletes hidden versions one day later.

Create separate bucket-scoped keys for the Worker, seeder, preview gate, and publisher. Give each key the permissions needed for its own operations. Keep the staging bucket private.

## 2. Cloudflare CDN

Scope `CLOUDFLARE_API_TOKEN` to the NowLab zone. It needs zone and SSL settings read access, DNS and Cache Rules write access, and Transform Rules write access for removing obsolete PaperFlow rules. Use the Friendly host from B2 in both commands.

```sh
.venv/bin/python infra/deploy/setup_cloudflare_zone.py --b2-friendly-host f004.backblazeb2.com --dry-run
.venv/bin/python infra/deploy/setup_cloudflare_zone.py --b2-friendly-host f004.backblazeb2.com
```

The script verifies the zone, account, and current SSL mode before writing. It reconciles a proxied `paperflow-cdn.nowlab.app` CNAME to the Friendly host with automatic TTL (`1`) and comment `app:paperflow`. Resolve ownership conflicts with the platform owner before applying. If the optional development host is used as an alternate CDN, `--cdn-host paperflow-dev.nowlab.app` moves the single cache rule to that host. Keep the production hostname for production deployments.

The single enabled Cache Rule is `paperflow_cache_json`, described as `[paperflow] Cache JSON on paperflow-cdn`. Its expression is:

```text
(http.host eq "paperflow-cdn.nowlab.app" and http.request.uri.path.extension eq "json")
```

The action is `set_cache_settings` with `{"cache": true, "edge_ttl": {"mode": "respect_origin"}, "browser_ttl": {"mode": "respect_origin"}}`. The script reconciles individual rules. It removes only obsolete refs beginning with `paperflow_` in the Transform and Cache phases. Preserve rules owned by every other application. [Cloudflare Cache Rules settings](https://developers.cloudflare.com/cache/how-to/cache-rules/settings/)

## 3. Worker and GitHub

Use a GitHub OAuth App with Device Flow enabled and configure the local app's `PAPERFLOW_GITHUB_OAUTH_CLIENT_ID`. Create a GitHub App with repository Contents and Pull requests read/write access. Install it only on `XuZhirong/paperflow-library`, and require the library's Layer 1 check on `main`.

From `infra/gateway-worker` with Node.js 22.12 or later, create a local Wrangler config on first deployment.

```sh
cp wrangler.toml.example wrangler.toml
npm ci
npx wrangler login
npx wrangler kv namespace create SUBMISSION_LIMITS
```

Fill in the KV ID, GitHub App ID and installation ID, and the B2 S3 endpoint and region. Replace the `f000` placeholder in `B2_PUBLIC_BUCKET_BASE_URL` with the public bucket's Friendly host. The URL ends in `/file/nowlab-paperflow`. Keep the Worker custom domain at `paperflow-api.nowlab.app` with `workers_dev = false` and `preview_urls = false`. Set `ALLOWED_ORIGINS = "https://paperflow.nowlab.app"`. To enable the optional development frontend, append its exact HTTPS origin to the comma-separated list.

```sh
npx wrangler secret put B2_STAGING_KEY_ID
npx wrangler secret put B2_STAGING_APP_KEY
npx wrangler secret put PREVIEW_HMAC_SECRET
npx wrangler secret put INTERNAL_CI_SECRET
npx wrangler secret put GITHUB_APP_PRIVATE_KEY < /path/to/github-app-private-key.pem
npx wrangler deploy
```

Set `WORKER_ORIGIN=https://paperflow-api.nowlab.app` and `PUBLIC_SITE_ORIGIN=https://paperflow.nowlab.app` in the library repository. Set `STAGING_BUCKET=nowlab-paperflow-staging` and `PUBLIC_BUCKET=nowlab-paperflow` with the respective workflow credentials. Share the Worker’s `INTERNAL_CI_SECRET` with the library as `WORKER_INTERNAL_SECRET`, and configure the same `PREVIEW_HMAC_SECRET` in both places.

Presign defaults to three submissions per GitHub user, ten per Cloudflare client IP, and 1.5 GiB of allocated staging bytes per UTC day. The IP key stores a SHA-256 digest with a 24-hour TTL. Schema validation and GitHub account validation precede quota reads and writes. Presign returns 503 if `CF-Connecting-IP` is unavailable. The three KV writes are eventually consistent and non-transactional, so limits are best effort during concurrent requests.

## 4. Cloudflare Pages

Create the Pages project `paperflow-web` for production branch `main` in the NowLab account. Bind the custom domain `paperflow.nowlab.app` in that project.

Set the following GitHub repository variables for the existing `Public site` workflow:

| Variable | Value |
| --- | --- |
| `CLOUDFLARE_PAGES_PROJECT` | `paperflow-web` |
| `PUBLIC_DATA_URL` | `https://paperflow-cdn.nowlab.app/file/nowlab-paperflow/published` |
| `SUBMIT_GATEWAY_URL` | `https://paperflow-api.nowlab.app` |

Set the repository secrets `CLOUDFLARE_ACCOUNT_ID` to the NowLab account ID above and `CLOUDFLARE_API_TOKEN` to a token scoped for Pages deployment. The workflow builds `frontend/dist` with `VITE_APP_MODE=public`, maps the two URLs to `VITE_PUBLIC_DATA_URL` and `VITE_SUBMIT_GATEWAY_URL`, and sets `VITE_GITHUB_REPO` to the repository slug `XuZhirong/paperflow`. Run `Public site` on `main` and check the custom domain points to the production deployment.

## 5. Seed the public catalog

Use a seed directory with `published/catalog.json`, the versioned objects under `published/<slug>/<revision>/`, and `manifests/<slug>/manifest.json`. The manifest file list provides each object's relative path, size, SHA-256, and content type. Set `B2_S3_ENDPOINT`, `B2_S3_REGION`, `B2_PUBLIC_KEY_ID`, and `B2_PUBLIC_APP_KEY` for `nowlab-paperflow`.

```sh
.venv/bin/python infra/deploy/seed_upload.py /path/to/seed /path/to/paperflow-library --dry-run
.venv/bin/python infra/deploy/seed_upload.py /path/to/seed /path/to/paperflow-library --skip-existing
```

The seeder verifies each object, installs the manifests in the local library checkout, and uploads the catalog last. It sets catalog `Cache-Control` to `public, max-age=300, stale-while-revalidate=600` and versioned objects to `public, max-age=31536000, immutable`. Before enabling automated publication, verify that the library publisher sends the same catalog policy on subsequent uploads.

## 6. Live verification

Use a seeded catalog and substitute the slug and revision of a published PDF for `SLUG/REVISION`. Start command 5 in a second terminal before commands 1–3. Run command 4 after the public-read observation interval because preflights intentionally invoke the Worker.

1. Prime or inspect the catalog at the CDN.

   ```sh
   curl -fsSI 'https://paperflow-cdn.nowlab.app/file/nowlab-paperflow/published/catalog.json'
   ```

2. Repeat immediately from the same client. Look for `cf-cache-status: HIT` and `cache-control: public, max-age=300, stale-while-revalidate=600`.

   ```sh
   curl -fsSI 'https://paperflow-cdn.nowlab.app/file/nowlab-paperflow/published/catalog.json'
   ```

3. Confirm a published PDF returns `206` and `Content-Range: bytes 0-1023/<size>`.

   ```sh
   curl -fsS -D - -o /dev/null -H 'Origin: https://paperflow.nowlab.app' -H 'Range: bytes=0-1023' \
     'https://paperflow-cdn.nowlab.app/file/nowlab-paperflow/published/SLUG/REVISION/origin.pdf'
   ```

4. Confirm both endpoints return `204`, the Pages origin, `POST, OPTIONS`, `Authorization, Content-Type`, and max age `86400`.

   ```sh
   for endpoint in presign pr; do
     curl -fsSi -X OPTIONS "https://paperflow-api.nowlab.app/api/submit/${endpoint}" \
       -H 'Origin: https://paperflow.nowlab.app' \
       -H 'Access-Control-Request-Method: POST' \
       -H 'Access-Control-Request-Headers: authorization,content-type'
   done
   ```

5. Watch `paperflow-api` while running commands 1–3 and opening a paper on Pages. Check the Worker request count in Workers & Pages → `paperflow-api` → Metrics for that interval. Expect zero Worker requests attributable to public reads. The command 4 preflights should appear in the tail after the interval.

   ```sh
   (cd infra/gateway-worker && npx wrangler tail paperflow-api --format pretty)
   ```

## 7. Rollback

1. Roll back `paperflow-web` to the previous compliant production deployment in Pages. For an API regression, roll back `paperflow-api` to a compliant prior version in Worker Deployments. Keep their custom domains fixed.
2. To restore the previous CDN origin, rerun the setup script with the previous PaperFlow B2 Friendly host. To withdraw the CDN, remove only the Cache Rule whose ref is `paperflow_cache_json` and the `paperflow-cdn.nowlab.app` CNAME tagged `app:paperflow`. Leave other apps' records, rules, and all zone-wide settings under platform control. Keep the PaperFlow Transform Rule count at zero.
3. To roll back publication, republish the previous catalog payload with the current 300-second cache policy. Keep versioned objects required by that catalog. If needed, purge only `https://paperflow-cdn.nowlab.app/file/nowlab-paperflow/published/catalog.json`. Repeat the live checks for the services still active.
