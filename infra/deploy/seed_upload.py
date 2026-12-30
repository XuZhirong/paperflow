#!/usr/bin/env python3
"""Publish an exported PaperFlow seed tree and install its library manifests."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import quote, quote_from_bytes, unquote_to_bytes, urlsplit

import httpx

PUBLIC_BUCKET = "nowlab-paperflow"
CATALOG_CACHE_CONTROL = "public, max-age=300, stale-while-revalidate=600"
EDITION_CACHE_CONTROL = "public, max-age=31536000, immutable"
SLUG = re.compile(r"(?:arxiv_[a-z0-9._-]+|doi_[a-f0-9]{16})")
REVISION = re.compile(r"[a-f0-9]{12}")
SHA256 = re.compile(r"[a-f0-9]{64}")
ASSET = re.compile(r"assets/[A-Za-z0-9_][A-Za-z0-9._-]*\.(webp|png|jpg|jpeg|svg)")
TYPES = {
    "bundle.json": "application/json",
    "origin.pdf": "application/pdf",
    "dual.pdf": "application/pdf",
    "webp": "image/webp",
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "svg": "image/svg+xml",
}
MAX_FILE_BYTES = 150 * 1024 * 1024
MAX_BUNDLE_BYTES = 250 * 1024 * 1024


@dataclass(frozen=True)
class Upload:
    path: Path
    key: str
    size: int
    sha256: str
    md5: str
    content_type: str
    cache_control: str


@dataclass(frozen=True)
class Manifest:
    target: Path
    body: bytes


def child(root: Path, relative: str) -> Path:
    target = root / relative
    # Refuse symlinks anywhere under either root, including dangling links.
    if target.resolve() != target:
        raise ValueError(f"unsafe path under {root}: {relative}")
    return target


def reject_json_constant(value: str):
    raise ValueError(f"invalid JSON constant: {value}")


def read_json(path: Path, limit: int):
    if not path.is_file():
        raise ValueError(f"missing seed file: {path}")
    with path.open("rb") as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"JSON exceeds the size limit: {path}")
    return json.loads(data, parse_constant=reject_json_constant), data


def media_type(path: str) -> str:
    if path in ("bundle.json", "origin.pdf", "dual.pdf"):
        return TYPES[path]
    match = ASSET.fullmatch(path)
    if match is None or ".." in path or len(path) > 262:
        raise ValueError(f"invalid seed object path: {path}")
    return TYPES[match[1]]


def describe(path: Path, key: str, content_type: str, cache_control: str) -> Upload:
    if not path.is_file():
        raise ValueError(f"missing seed file: {path}")
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_FILE_BYTES:
                raise ValueError(f"seed file exceeds 150 MiB: {path}")
            sha.update(chunk)
            md5.update(chunk)
    if not size:
        raise ValueError(f"empty seed file: {path}")
    return Upload(path, key, size, sha.hexdigest(), md5.hexdigest(), content_type, cache_control)


def plan(seed: Path, library: Path) -> tuple[list[Upload], list[Manifest], Upload]:
    seed, library = seed.resolve(strict=True), library.resolve(strict=True)
    if not library.is_dir() or seed == library or seed in library.parents or library in seed.parents:
        raise ValueError("seed and library must be separate directories")
    catalog_path = child(seed, "published/catalog.json")
    catalog_json, _ = read_json(catalog_path, 10 * 1024 * 1024)
    if isinstance(catalog_json, dict) and catalog_json.get("schema_version", 1) == 1:
        catalog_json = catalog_json.get("papers", catalog_json.get("items"))
    if not isinstance(catalog_json, list):
        raise ValueError("invalid published/catalog.json")
    editions = {}
    for entry in catalog_json:
        if not isinstance(entry, dict):
            raise ValueError("invalid seed catalog entry")
        slug, revision = entry.get("slug"), entry.get("revision")
        if (not isinstance(slug, str) or not SLUG.fullmatch(slug) or slug in editions
                or not isinstance(revision, str) or not REVISION.fullmatch(revision)):
            raise ValueError("invalid or duplicate seed catalog edition")
        editions[slug] = revision

    uploads, manifests = [], []
    for directory in sorted(child(seed, "manifests").iterdir()):
        slug = directory.name
        if not SLUG.fullmatch(slug) or ".." in slug or len(slug) > 200:
            raise ValueError(f"invalid seed slug: {slug}")
        manifest_path = child(seed, f"manifests/{slug}/manifest.json")
        manifest, body = read_json(manifest_path, 256 * 1024)
        if not isinstance(manifest, dict) or manifest.get("slug") != slug:
            raise ValueError(f"manifest slug mismatch: {manifest_path}")
        revision = manifest.get("revision")
        files = manifest.get("files")
        if not isinstance(revision, str) or editions.pop(slug, None) != revision:
            raise ValueError(f"catalog and manifest editions differ: {manifest_path}")
        if not isinstance(files, list) or not 1 <= len(files) <= 300:
            raise ValueError(f"invalid manifest files: {manifest_path}")
        keys = set()
        total_bytes = 0
        for file in files:
            if not isinstance(file, dict) or not isinstance(file.get("path"), str):
                raise ValueError(f"invalid manifest file entry: {manifest_path}")
            relative = file["path"]
            content_type = media_type(relative)
            size, sha256 = file.get("size"), file.get("sha256")
            if (relative in keys or type(size) is not int or not 1 <= size <= MAX_FILE_BYTES
                    or not isinstance(sha256, str) or not SHA256.fullmatch(sha256)
                    or file.get("content_type") != content_type):
                raise ValueError(f"invalid manifest metadata: {slug}/{relative}")
            keys.add(relative)
            total_bytes += size
            if total_bytes > MAX_BUNDLE_BYTES:
                raise ValueError(f"seed bundle exceeds 250 MiB: {slug}")
            key = f"published/{slug}/{revision}/{relative}"
            upload = describe(child(seed, key), key, content_type, EDITION_CACHE_CONTROL)
            if (size, sha256) != (upload.size, upload.sha256):
                raise ValueError(f"seed size or SHA-256 mismatch: {key}")
            uploads.append(upload)
        if "bundle.json" not in keys:
            raise ValueError(f"seed bundle is missing bundle.json: {slug}")
        manifests.append(Manifest(child(library, f"papers/{slug}/manifest.json"), body))

    if not manifests or editions:
        raise ValueError("seed catalog must list exactly the seeded editions")
    catalog = describe(catalog_path, "published/catalog.json", "application/json", CATALOG_CACHE_CONTROL)
    return uploads, manifests, catalog


def parse_endpoint(value: str) -> httpx.URL:
    error = "S3_ENDPOINT must be an HTTPS URL without credentials, query, or fragment"
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value) or any(ch in value for ch in "?#\\"):
        raise ValueError(error)
    try:
        parsed = urlsplit(value)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                or parsed.password is not None or parsed.port == 0):
            raise ValueError(error)
        return httpx.URL(value)
    except (ValueError, httpx.InvalidURL):
        raise ValueError(error) from None


class S3Publisher:
    def __init__(self, client: httpx.Client, endpoint: str, region: str, bucket: str,
                 access_key_id: str, secret_access_key: str):
        self.client = client
        self.endpoint = parse_endpoint(endpoint)
        self.host = self.endpoint.netloc.decode("ascii")
        # Preserve escaped separators in an endpoint's path prefix while signing its canonical URI.
        self.path_prefix = "/".join(quote_from_bytes(unquote_to_bytes(segment), safe="-_.~")
                                    for segment in self.endpoint.raw_path.rstrip(b"/").split(b"/"))
        self.region = region
        self.bucket = bucket
        self.access_key_id = access_key_id
        self.secret_access_key = secret_access_key

    def _request(self, method: str, upload: Upload, content=None):
        now = datetime.now(timezone.utc)
        stamp = now.strftime("%Y%m%dT%H%M%SZ")
        date = stamp[:8]
        path = self.path_prefix + quote(f"/{self.bucket}/{upload.key}", safe="/-_.~")
        digest = upload.sha256 if method == "PUT" else hashlib.sha256(b"").hexdigest()
        headers = {"host": self.host, "x-amz-content-sha256": digest, "x-amz-date": stamp}
        if method == "HEAD":
            headers["accept-encoding"] = "identity"
        if method == "PUT":
            headers.update({
                "cache-control": upload.cache_control,
                "content-length": str(upload.size),
                "content-type": upload.content_type,
            })
        names = sorted(headers)
        signed_headers = ";".join(names)
        canonical_headers = "".join(f"{name}:{headers[name]}\n" for name in names)
        canonical = "\n".join((method, path, "", canonical_headers, signed_headers, digest))
        scope = f"{date}/{self.region}/s3/aws4_request"
        to_sign = "\n".join(("AWS4-HMAC-SHA256", stamp, scope, hashlib.sha256(canonical.encode()).hexdigest()))
        key = f"AWS4{self.secret_access_key}".encode()
        for part in (date, self.region, "s3", "aws4_request"):
            key = hmac.digest(key, part.encode(), "sha256")
        signature = hmac.new(key, to_sign.encode(), "sha256").hexdigest()
        headers["authorization"] = (
            f"AWS4-HMAC-SHA256 Credential={self.access_key_id}/{scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        )
        url = self.endpoint.copy_with(raw_path=path.encode("ascii"))
        return self.client.request(method, url, headers=headers, content=content, follow_redirects=False)

    def upload(self, upload: Upload, skip_existing: bool) -> bool:
        if skip_existing:
            remote = self._request("HEAD", upload)
            if remote.status_code == 200:
                cache_control = remote.headers.get("cache-control", "").replace(" ", "")
                if (remote.headers.get("etag", "").strip('"').lower() == upload.md5
                        and remote.headers.get("content-length") == str(upload.size)
                        and cache_control == upload.cache_control.replace(" ", "")):
                    return False
            elif remote.status_code != 404:
                raise RuntimeError(f"S3 HEAD {upload.key}: HTTP {remote.status_code}")

        with upload.path.open("rb") as source:
            response = self._request("PUT", upload, iter(lambda: source.read(1024 * 1024), b""))
        if response.status_code != 200:
            raise RuntimeError(f"S3 PUT {upload.key}: HTTP {response.status_code}")
        return True


def copy_manifest(manifest: Manifest) -> None:
    target = manifest.target
    if target.is_file() and target.read_bytes() == manifest.body:
        print(f"Unchanged {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(manifest.body)
            output.close()
            temporary.chmod(0o644)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Copied {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed_dir", type=Path)
    parser.add_argument("library_dir", type=Path)
    parser.add_argument("--skip-existing", action="store_true", help="Skip matching S3 objects and metadata")
    parser.add_argument("--dry-run", action="store_true", help="Verify all seed hashes and print the upload plan")
    args = parser.parse_args()
    try:
        uploads, manifests, catalog = plan(args.seed_dir, args.library_dir)
        if args.dry_run:
            for upload in uploads:
                print(f"Would upload {upload.key} ({upload.size} bytes)")
            for manifest in manifests:
                print(f"Would copy {manifest.target}")
            print(f"Would upload {catalog.key} ({catalog.size} bytes)")
            return

        endpoint = os.environ.get("S3_ENDPOINT", "")
        region = os.environ.get("S3_REGION", "")
        bucket = os.environ.get("PUBLIC_BUCKET", PUBLIC_BUCKET)
        access_key_id = os.environ.get("PUBLIC_S3_ACCESS_KEY_ID", "")
        secret_access_key = os.environ.get("PUBLIC_S3_SECRET_ACCESS_KEY", "")
        if not endpoint or not region or not access_key_id or not secret_access_key:
            parser.error("set S3_ENDPOINT, S3_REGION, PUBLIC_S3_ACCESS_KEY_ID, and PUBLIC_S3_SECRET_ACCESS_KEY")
        if (not re.fullmatch(r"[a-z0-9-]+", region) or ".." in bucket
                or not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket)):
            parser.error("invalid S3_REGION or PUBLIC_BUCKET")
        with httpx.Client(timeout=httpx.Timeout(120, connect=10), follow_redirects=False) as client:
            publisher = S3Publisher(client, endpoint, region, bucket, access_key_id, secret_access_key)
            for upload in uploads:
                action = "Uploaded" if publisher.upload(upload, args.skip_existing) else "Skipped"
                print(f"{action} {upload.key}")
            for manifest in manifests:
                copy_manifest(manifest)
            action = "Uploaded" if publisher.upload(catalog, args.skip_existing) else "Skipped"
            print(f"{action} {catalog.key}")
    except (httpx.HTTPError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Seed upload failed: {exc}\n")


if __name__ == "__main__":
    main()
