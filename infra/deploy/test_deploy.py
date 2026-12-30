"""Offline Cloudflare reconciliation and S3 publication checks."""

from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import hmac
from io import StringIO
import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import httpx

from seed_upload import PUBLIC_BUCKET, S3Publisher, copy_manifest, parse_endpoint, plan
from setup_cloudflare_zone import (
    CACHE_PHASE, CDN_HOST, TRANSFORM_PHASES, ZONE_DOMAIN, ZoneAPI, desired_state, main, reconcile,
)

HERE = Path(__file__).resolve().parent
RUNBOOK = HERE.parents[1] / "docs" / "deploy.md"
ACCOUNT_ID = "0123456789abcdef0123456789abcdef"
ZONE_ID = "fedcba9876543210fedcba9876543210"
S3_ENDPOINT = f"https://{ACCOUNT_ID}.r2.cloudflarestorage.com"
SLUG = "arxiv_2512.12345"
REVISION = "012345abcdef"


class DeploymentDocsTests(unittest.TestCase):
    def test_pages_documents_the_nowlab_endpoints(self):
        docs = RUNBOOK.read_text()
        self.assertIn("https://paperflow-cdn.nowlab.app/published", docs)
        self.assertIn("https://paperflow-api.nowlab.app", docs)
        self.assertIn("paperflow.nowlab.app", docs)
        self.assertIn("paperflow-web", docs)
        self.assertNotIn("VITE_LIBRARY_REPO", docs)
        self.assertFalse((HERE / "DEPLOY.md").exists())

    def test_worker_uses_an_ignored_local_copy_of_the_template(self):
        worker = HERE.parent / "gateway-worker"
        template = tomllib.loads((worker / "wrangler.toml.example").read_text())
        self.assertEqual(template["name"], "paperflow-api")
        self.assertEqual(template["account_id"], "<cloudflare-account-id>")
        self.assertFalse(template["workers_dev"])
        self.assertFalse(template["preview_urls"])
        self.assertEqual(template["routes"], [{"pattern": "paperflow-api.nowlab.app", "custom_domain": True}])
        self.assertEqual(template["vars"]["ALLOWED_ORIGINS"], "https://paperflow.nowlab.app")
        self.assertEqual(template["vars"]["PUBLIC_BUCKET_BASE_URL"], "https://paperflow-cdn.nowlab.app")
        self.assertEqual(template["vars"]["S3_ENDPOINT"], "https://<cloudflare-account-id>.r2.cloudflarestorage.com")
        self.assertEqual(template["vars"]["S3_REGION"], "auto")
        self.assertEqual(template["vars"]["STAGING_BUCKET"], "nowlab-paperflow-staging")
        self.assertEqual(template["vars"]["LIBRARY_REPO_OWNER"], "chiron-xu")
        self.assertEqual(template["vars"]["LIBRARY_REPO_NAME"], "paperflow-library")
        self.assertEqual(template["vars"]["MAX_SUBMISSIONS_PER_USER_DAY"], "30")
        self.assertEqual(template["vars"]["MAX_SUBMISSIONS_PER_IP_DAY"], "60")
        self.assertEqual(template["vars"]["MAX_GLOBAL_DAILY_BYTES"], "1610612736")
        self.assertIn("wrangler.toml", (worker / ".gitignore").read_text().splitlines())
        docs = RUNBOOK.read_text()
        self.assertLess(docs.index("cp wrangler.toml.example wrangler.toml"), docs.index("npx wrangler deploy"))


class ZoneTests(unittest.TestCase):
    def setUp(self):
        self.state = self.desired()
        self.zone = {"id": ZONE_ID, "name": ZONE_DOMAIN, "account": {"id": ACCOUNT_ID}}
        self.ssl = "strict"
        self.rulesets = {}
        self.writes = []

    def desired(self, domain=ZONE_DOMAIN, host=CDN_HOST):
        return desired_state(domain, host, zone_id=ZONE_ID, account_id=ACCOUNT_ID)

    def serve(self, request):
        prefix = f"/client/v4/zones/{ZONE_ID}"
        self.assertTrue(request.url.path.startswith(prefix))
        path = request.url.path.removeprefix(prefix)
        method = request.method
        body = json.loads(request.content) if request.content else None
        if method != "GET":
            self.writes.append((method, path, body))

        if path == "" and method == "GET":
            result = self.zone
        elif path == "/settings/ssl" and method == "GET":
            result = {"value": self.ssl}
        elif path.startswith("/rulesets/phases/") and method == "GET":
            result = self.rulesets.get(path.split("/")[-2])
            if result is None:
                return httpx.Response(404, json={"success": False})
        elif path == "/rulesets" and method == "POST":
            phase = body["phase"]
            self.assertEqual(phase, CACHE_PHASE)
            self.assertNotIn(phase, self.rulesets)
            result = {"id": "cache-entrypoint", "rules": [{"id": "new-cache", **rule} for rule in body["rules"]]}
            self.rulesets[phase] = result
        elif path.startswith("/rulesets/"):
            _, _, ruleset_id, _, *rule_id = path.split("/")
            result = next(entry for entry in self.rulesets.values() if entry["id"] == ruleset_id)
            if method == "POST" and not rule_id:
                result["rules"].append({"id": "new-cache", **body})
            elif method in {"PATCH", "DELETE"} and len(rule_id) == 1:
                target = next(rule for rule in result["rules"] if rule["id"] == rule_id[0])
                if method == "PATCH":
                    target.update(body)
                else:
                    result["rules"].remove(target)
            else:
                self.fail(f"unexpected rule operation {method} {path}")
        else:
            self.fail(f"unexpected API operation {method} {path}")

        return httpx.Response(200, json={"success": True, "result": result})

    def apply(self):
        with httpx.Client(transport=httpx.MockTransport(self.serve), base_url="https://cloud.test/client/v4") as client:
            return reconcile(ZoneAPI(client, self.state["zone_id"]), self.state)

    def test_exact_governance_state(self):
        self.assertEqual(self.state["ssl"], {"required": "strict", "read_only": True})
        self.assertNotIn("dns", self.state)
        self.assertEqual(self.state["rulesets"], {
            **{phase: [] for phase in TRANSFORM_PHASES},
            CACHE_PHASE: [{
                "ref": "paperflow_cache_json", "description": "[paperflow] Cache JSON on paperflow-cdn",
                "enabled": True, "action": "set_cache_settings",
                "expression": '(http.host eq "paperflow-cdn.nowlab.app" and http.request.uri.path.extension eq "json")',
                "action_parameters": {
                    "cache": True, "edge_ttl": {"mode": "respect_origin"},
                    "browser_ttl": {"mode": "respect_origin"},
                },
            }],
        })

    def test_rejects_apex_reserved_and_other_apps_hosts(self):
        hosts = [ZONE_DOMAIN, *(f"{name}.{ZONE_DOMAIN}" for name in ("www", "api", "cdn", "auth", "docs", "status"))]
        for host in hosts:
            with self.subTest(host=host), self.assertRaisesRegex(ValueError, "reserved hostname"):
                self.desired(host=host)
        for host in ("paperflow-cdn.example.com", "a.paperflow-cdn.nowlab.app", "another-app.nowlab.app",
                     "paperflow.nowlab.app", "paperflow-api.nowlab.app"):
            with self.subTest(host=host), self.assertRaisesRegex(ValueError, "the CDN host must"):
                self.desired(host=host)
        with self.assertRaisesRegex(ValueError, "zone domain"):
            self.desired("example.com", "paperflow-cdn.example.com")

    def test_parameterizes_the_optional_development_host(self):
        state = self.desired(host="paperflow-dev.nowlab.app")
        rule, = state["rulesets"][CACHE_PHASE]
        self.assertIn('http.host eq "paperflow-dev.nowlab.app"', rule["expression"])
        self.assertEqual(rule["description"], "[paperflow] Cache JSON on paperflow-dev")

    def test_dry_run_reads_ids_from_env_and_accepts_cli_overrides(self):
        env = {"CLOUDFLARE_ZONE_ID": ZONE_ID, "CLOUDFLARE_ACCOUNT_ID": ACCOUNT_ID}
        for options, expected in (
            ([], (ZONE_ID, ACCOUNT_ID)),
            (["--zone-id", ACCOUNT_ID, "--account-id", ZONE_ID], (ACCOUNT_ID, ZONE_ID)),
        ):
            with self.subTest(options=options), patch.dict("os.environ", env, clear=True), \
                    patch("sys.argv", ["setup_cloudflare_zone.py", "--dry-run", *options]), \
                    redirect_stdout(StringIO()) as output:
                main()
                state = json.loads(output.getvalue())
                self.assertEqual((state["zone_id"], state["account_id"]), expected)

    def test_rejects_malformed_ids(self):
        with self.assertRaisesRegex(ValueError, "zone ID must be 32 hexadecimal characters"):
            desired_state(ZONE_DOMAIN, CDN_HOST, zone_id="../example", account_id=ACCOUNT_ID)
        with self.assertRaisesRegex(ValueError, "account ID must be 32 hexadecimal characters"):
            desired_state(ZONE_DOMAIN, CDN_HOST, zone_id=ZONE_ID, account_id="<cloudflare-account-id>")

    def test_ssl_and_account_mismatch_abort_before_writes(self):
        self.ssl = "flexible"
        with self.assertRaisesRegex(RuntimeError, "must already be Full"):
            self.apply()
        self.assertEqual(self.writes, [])
        self.ssl = "strict"
        self.zone["account"] = {"id": "another-account"}
        with self.assertRaisesRegex(RuntimeError, "does not match NowLab"):
            self.apply()
        self.assertEqual(self.writes, [])

    def test_creates_one_cache_rule_without_accessing_dns(self):
        self.assertEqual(self.apply(), ["Created paperflow_cache_json"])
        self.assertEqual([(method, path) for method, path, _ in self.writes], [("POST", "/rulesets")])
        self.assertEqual(self.writes[0][2]["rules"], self.state["rulesets"][CACHE_PHASE])
        self.assertEqual(self.apply(), [])

    def test_reconciles_only_owned_rules_in_the_shared_zone(self):
        other = {"id": "another-rule", "ref": "other_paperflow_cache", "enabled": True}
        for phase in TRANSFORM_PHASES:
            self.rulesets[phase] = {"id": phase, "rules": [
                deepcopy(other), {"id": "old-transform", "ref": "paperflow_old_transform"},
            ]}
        self.rulesets[CACHE_PHASE] = {"id": CACHE_PHASE, "rules": [
            deepcopy(other), {"id": "old-cache", "ref": "paperflow_catalog_cache"},
            {**self.state["rulesets"][CACHE_PHASE][0], "id": "current-cache", "enabled": False},
        ]}

        self.assertEqual(len(self.apply()), 5)
        self.assertEqual([(method, path) for method, path, _ in self.writes], [
            ("DELETE", f"/rulesets/{CACHE_PHASE}/rules/old-cache"),
            ("PATCH", f"/rulesets/{CACHE_PHASE}/rules/current-cache"),
            *(("DELETE", f"/rulesets/{phase}/rules/old-transform") for phase in TRANSFORM_PHASES),
        ])
        for phase in TRANSFORM_PHASES:
            self.assertEqual(self.rulesets[phase]["rules"], [other])
        self.assertEqual(self.rulesets[CACHE_PHASE]["rules"], [
            other, {**self.state["rulesets"][CACHE_PHASE][0], "id": "current-cache"},
        ])
        self.assertEqual(self.apply(), [])
        self.assertEqual(len(self.writes), 5)

    def test_appends_cache_rule_after_removing_owned_obsolete_rule(self):
        other = {"id": "another-rule", "ref": "another_cache"}
        self.rulesets[CACHE_PHASE] = {"id": "cache", "rules": [
            other, {"id": "obsolete", "ref": "paperflow_published_cache"},
        ]}
        self.apply()
        self.assertEqual([(method, path) for method, path, _ in self.writes[:2]], [
            ("DELETE", "/rulesets/cache/rules/obsolete"), ("POST", "/rulesets/cache/rules"),
        ])
        self.assertEqual(self.rulesets[CACHE_PHASE]["rules"][0], other)

    def test_r2_cors_policy(self):
        policy = json.loads((HERE / "r2-public-cors.json").read_text())
        self.assertEqual(policy, [{
            "AllowedOrigins": ["*"],
            "AllowedMethods": ["GET", "HEAD"],
            "AllowedHeaders": ["Range", "If-None-Match", "Origin"],
            "ExposeHeaders": ["Accept-Ranges", "Content-Length", "Content-Range", "ETag"],
            "MaxAgeSeconds": 3600,
        }])


class EndpointTests(unittest.TestCase):
    def test_rejects_unsafe_s3_endpoints(self):
        for endpoint in (
            "", "http://storage.example", "https://", "https://storage.example:99999",
            "https://user:password@storage.example", "https://@storage.example",
            "https://storage.example/?token=example", "https://storage.example/?",
            "https://storage.example/#object", "https://storage.example/#",
            "https://storage example", "https://storage.example\\other",
        ):
            with self.subTest(endpoint=endpoint), self.assertRaisesRegex(ValueError, "S3_ENDPOINT"):
                parse_endpoint(endpoint)


class SeedTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.seed, self.library = root / "seed", root / "library"
        self.library.mkdir()
        self.bundle = b'{"schema_version":1}'
        self.key = f"published/{SLUG}/{REVISION}/bundle.json"
        self.local = self.seed / self.key
        self.local.parent.mkdir(parents=True)
        self.local.write_bytes(self.bundle)
        self.catalog = self.seed / "published/catalog.json"
        self.catalog.write_text(json.dumps({"papers": [{"slug": SLUG, "revision": REVISION}]}))
        self.manifest = self.seed / f"manifests/{SLUG}/manifest.json"
        self.manifest.parent.mkdir(parents=True)
        self.manifest.write_text(json.dumps({
            "slug": SLUG,
            "revision": REVISION,
            "files": [{
                "path": "bundle.json",
                "size": len(self.bundle),
                "sha256": hashlib.sha256(self.bundle).hexdigest(),
                "content_type": "application/json",
            }],
        }))

    def test_plan_and_repeat_publish_with_verified_s3_signatures(self):
        uploads, manifests, catalog = plan(self.seed, self.library)
        self.assertEqual([upload.key for upload in uploads], [self.key])
        catalog_path = "/nowlab-paperflow/published/catalog.json"
        expected_cache = {
            catalog_path: "public, max-age=300, stale-while-revalidate=600",
            f"/nowlab-paperflow/{self.key}": "public, max-age=31536000, immutable",
        }
        remote = {}
        calls = []

        def serve(request):
            self.assertEqual(request.url.host, httpx.URL(S3_ENDPOINT).host)
            calls.append((request.method, request.url.path))
            body = request.read()
            digest = hashlib.sha256(body).hexdigest()
            self.assertEqual(request.headers["x-amz-content-sha256"], digest)
            auth = request.headers["authorization"]
            key, scope = auth.split("Credential=")[1].split(",")[0].split("/", maxsplit=1)
            self.assertEqual(key, "test-id")
            self.assertTrue(scope.endswith("/auto/s3/aws4_request"))
            signed = auth.split("SignedHeaders=")[1].split(",")[0]
            canonical = f"{request.method}\n{request.url.path}\n\n"
            canonical += "".join(f"{name}:{request.headers[name]}\n" for name in signed.split(";"))
            canonical += f"\n{signed}\n{digest}"
            to_sign = "\n".join(("AWS4-HMAC-SHA256", request.headers["x-amz-date"], scope,
                                 hashlib.sha256(canonical.encode()).hexdigest()))
            signing_key = b"AWS4test-key"
            for part in scope.split("/"):
                signing_key = hmac.digest(signing_key, part.encode(), "sha256")
            self.assertTrue(auth.endswith(hmac.digest(signing_key, to_sign.encode(), "sha256").hex()))
            if request.method == "HEAD":
                headers = remote.get(request.url.path)
                return httpx.Response(200, headers=headers) if headers else httpx.Response(404)
            self.assertEqual(request.headers["content-length"], str(len(body)))
            self.assertNotIn("transfer-encoding", request.headers)
            self.assertEqual(request.headers["cache-control"], expected_cache[request.url.path])
            remote[request.url.path] = {
                "etag": f'"{hashlib.md5(body, usedforsecurity=False).hexdigest()}"',
                "content-length": str(len(body)),
                "cache-control": request.headers["cache-control"],
            }
            return httpx.Response(200)

        with httpx.Client(transport=httpx.MockTransport(serve)) as client:
            publisher = S3Publisher(client, S3_ENDPOINT, "auto", PUBLIC_BUCKET, "test-id", "test-key")
            self.assertTrue(publisher.upload(uploads[0], True))
            copy_manifest(manifests[0])
            self.assertTrue(publisher.upload(catalog, True))
            self.assertFalse(publisher.upload(uploads[0], True))
            copy_manifest(manifests[0])
            self.assertFalse(publisher.upload(catalog, True))
            remote[catalog_path]["cache-control"] = "public, max-age=60, stale-while-revalidate=300"
            self.assertTrue(publisher.upload(catalog, True))
        self.assertEqual([method for method, _ in calls], ["HEAD", "PUT", "HEAD", "PUT", "HEAD", "HEAD", "HEAD", "PUT"])
        self.assertEqual(manifests[0].target.read_bytes(), self.manifest.read_bytes())

    def test_seed_head_errors_do_not_overwrite_objects(self):
        uploads, _, _ = plan(self.seed, self.library)

        def serve(request):
            self.assertEqual(request.method, "HEAD")
            return httpx.Response(403)

        with httpx.Client(transport=httpx.MockTransport(serve)) as client:
            publisher = S3Publisher(client, S3_ENDPOINT, "auto", PUBLIC_BUCKET, "test-id", "test-key")
            with self.assertRaisesRegex(RuntimeError, "S3 HEAD .*HTTP 403"):
                publisher.upload(uploads[0], True)

    def test_signs_the_port_and_base_path_of_a_custom_https_endpoint(self):
        uploads, _, _ = plan(self.seed, self.library)
        upload = uploads[0]
        endpoint = "https://objects.example:9443/s3%20api/tenant%2Fone/"

        def serve(request):
            self.assertEqual(request.headers["host"], "objects.example:9443")
            self.assertEqual(request.url.raw_path, f"/s3%20api/tenant%2Fone/nowlab-paperflow/{upload.key}".encode())
            self.assertIn("/eu-test-1/s3/aws4_request", request.headers["authorization"])
            self.assertEqual(request.read(), self.bundle)
            return httpx.Response(200)

        with httpx.Client(transport=httpx.MockTransport(serve)) as client:
            publisher = S3Publisher(client, endpoint, "eu-test-1", PUBLIC_BUCKET, "test-id", "test-key")
            self.assertTrue(publisher.upload(upload, skip_existing=False))

    def test_rejects_corruption_catalog_mismatch_and_symlinks(self):
        self.local.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "size or SHA-256 mismatch"):
            plan(self.seed, self.library)
        self.local.write_bytes(self.bundle)
        catalog = self.catalog.read_bytes()
        self.catalog.write_text('{"papers":[]}')
        with self.assertRaisesRegex(ValueError, "catalog and manifest editions differ"):
            plan(self.seed, self.library)
        self.catalog.write_bytes(catalog)
        (self.library / "papers").symlink_to(self.seed / "manifests", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "unsafe path"):
            plan(self.seed, self.library)

    def test_rejects_unlisted_path_types(self):
        manifest = json.loads(self.manifest.read_text())
        manifest["files"][0]["path"] = "assets/../origin.pdf"
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "invalid seed object path"):
            plan(self.seed, self.library)


if __name__ == "__main__":
    unittest.main()
