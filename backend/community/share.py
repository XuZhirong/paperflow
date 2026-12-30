"""Share a portable edition through the authenticated submission gateway."""

from __future__ import annotations

import asyncio
import base64
import re
import tempfile
from collections.abc import AsyncIterator, Iterable
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field, ValidationError

from .. import config, security
from ..db import Database
from ..paper_domains import PAPER_DOMAIN_LABELS
from ..schemas import PaperBlock, PaperSummary
from .bundle import BundleFile, CommunityError, GitHubLogin, Revision, Slug, paper_keys
from .export import eligible_key, export_paper_bundle
from .github_auth import Credential

_STAGING = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*/[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}")


class GatewayApprovalRequired(CommunityError):
    """The configured gateway needs the user's explicit authorization."""


class SubmissionIneligible(CommunityError):
    """The exported edition is missing a mandatory submission field."""


class _Upload(BaseModel):
    path: str
    url: str
    headers: dict[str, str]


class _Presign(BaseModel):
    staging_id: str
    github_login: GitHubLogin
    uploads: list[_Upload]


class _PullRequest(BaseModel):
    pr_number: int = Field(gt=0)
    pr_url: str
    branch: str


class ShareResult(_PullRequest):
    slug: Slug
    revision: Revision


def _quality_issue(paper: PaperSummary, blocks: Iterable[PaperBlock]) -> str | None:
    if not paper.title.strip():
        return "The paper needs a title"
    if not paper.authors or any(not author.strip() for author in paper.authors):
        return "The paper needs a non-empty authors list with valid names"
    if not (paper.one_line_summary or "").strip():
        return "The paper needs a one-line summary"
    if not PAPER_DOMAIN_LABELS.keys() & set(paper.tags):
        return "The paper needs at least one canonical domain tag"

    for block in blocks:
        if not block.translatable or not (markup := block.active_zh_html()):
            continue
        soup = BeautifulSoup(markup, "lxml")
        for tag in soup.find_all(("svg", "math", "pre", "code", "ph", "style")):
            if tag.parent is not None:
                tag.decompose()
        if soup.get_text(strip=True):
            return None
    return "The paper needs at least one non-empty translated block"


async def submission_preflight(db: Database, paper: PaperSummary) -> tuple[str | None, str | None]:
    key = eligible_key(paper.arxiv_id, paper.doi, paper.pipeline_state, paper.canonical_key)
    if key is None:
        if not paper_keys(paper.arxiv_id, paper.doi):
            return None, "The paper needs an arXiv ID or DOI"
        return None, "Only completed or partial papers can be shared"
    return key, _quality_issue(paper, await db.list_blocks(paper.id))


def check_gateway(gateway: str, allow_custom_gateway: bool) -> str:
    target = config.validate_community_url(gateway)
    if not target:
        raise CommunityError("Community gateway is not configured")
    official = config.validate_community_url(config.OFFICIAL_COMMUNITY_GATEWAY_URL)
    if target != official and not allow_custom_gateway:
        raise GatewayApprovalRequired("Confirm this custom gateway before sharing your GitHub credential")
    if urlsplit(target).scheme != "https":
        raise CommunityError("The community gateway must use HTTPS")
    return target


async def _gateway_post(gateway: str, route: str, token: str, data: dict) -> bytes:
    try:
        response = await security.safe_fetch(
            f"{gateway}/api/submit/{route}", method="POST", json_body=data,
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            strict_public=True, max_bytes=512 * 1024,
        )
    except (httpx.HTTPError, httpx.InvalidURL, OSError, TimeoutError, ValueError):
        raise CommunityError("Community gateway request failed") from None
    if response.status_code not in {200, 201}:
        raise CommunityError(f"Community gateway returned HTTP {response.status_code}")
    return response.content


def _upload_headers(upload: _Upload, spec: BundleFile) -> dict[str, str]:
    headers = {
        "Content-Type": spec.content_type,
        "Content-Length": str(spec.size),
        "x-amz-checksum-sha256": base64.b64encode(bytes.fromhex(spec.sha256)).decode("ascii"),
    }
    if {k.lower(): v for k, v in upload.headers.items()} != {k.lower(): v for k, v in headers.items()}:
        raise CommunityError("Gateway upload headers do not match the bundle")
    try:
        url = urlsplit(upload.url)
        if (
            url.scheme != "https" or not url.hostname or url.username is not None or url.password is not None
            or url.fragment or re.search(r"[\x00-\x20\x7f\\]", upload.url)
        ):
            raise ValueError
    except ValueError:
        raise CommunityError("Gateway returned an unsafe upload URL") from None
    return headers


async def _file_chunks(path: Path) -> AsyncIterator[bytes]:
    with path.open("rb") as stream:
        while chunk := await asyncio.to_thread(stream.read, 256 * 1024):
            yield chunk


async def _put_file(upload: _Upload, headers: dict[str, str], output: Path, limit: asyncio.Semaphore) -> None:
    async with limit:
        try:
            response = await security.safe_fetch(
                upload.url, method="PUT", headers=headers, upload=_file_chunks(output / upload.path),
                max_redirects=0, strict_public=True, timeout=180, max_bytes=64 * 1024,
            )
        except (httpx.HTTPError, httpx.InvalidURL, OSError, TimeoutError, ValueError):
            raise CommunityError("Community upload failed") from None
        if not 200 <= response.status_code < 300:
            raise CommunityError(f"Community upload returned HTTP {response.status_code}")


async def share_paper(
    db: Database, paper_id: str, gateway: str, credential: Credential, *, allow_custom_gateway: bool = False,
) -> ShareResult:
    gateway = check_gateway(gateway, allow_custom_gateway)
    token = credential.token.get_secret_value()
    with tempfile.TemporaryDirectory(prefix="paperflow-share-") as tmp:
        output = Path(tmp)
        export = await export_paper_bundle(db, paper_id, output, contributor=credential.login)
        bundle = export.bundle
        # Recheck the exact snapshot being uploaded in case it changed after preflight.
        if reason := _quality_issue(bundle.paper, bundle.blocks):
            raise SubmissionIneligible(reason)
        raw = await _gateway_post(gateway, "presign", token, {
            "canonical_key": bundle.canonical_key, "slug": bundle.slug, "files": export.manifest["files"],
        })
        try:
            presign = _Presign.model_validate_json(raw)
        except ValidationError:
            raise CommunityError("Invalid gateway upload response") from None
        if (
            presign.github_login.casefold() != credential.login.casefold()
            or not _STAGING.fullmatch(presign.staging_id)
            or presign.staging_id.split("/")[0] != credential.login.lower()
        ):
            raise CommunityError("Gateway upload identity does not match GitHub login")
        specs = {file.path: file for file in export.files}
        if len(presign.uploads) != len(specs) or {upload.path for upload in presign.uploads} != specs.keys():
            raise CommunityError("Gateway upload URLs do not match the bundle")
        requests = [(upload, _upload_headers(upload, specs[upload.path])) for upload in presign.uploads]
        limit = asyncio.Semaphore(4)
        # All upload tasks must settle before the temporary files are removed.
        uploads = await asyncio.gather(
            *(_put_file(upload, headers, output, limit) for upload, headers in requests), return_exceptions=True,
        )
        for result in uploads:
            if isinstance(result, BaseException):
                raise result
        raw = await _gateway_post(gateway, "pr", token, {
            "staging_id": presign.staging_id, "manifest": {**export.manifest, "staging_id": presign.staging_id},
        })
        try:
            pr = _PullRequest.model_validate_json(raw)
        except ValidationError:
            raise CommunityError("Invalid gateway pull request response") from None
        parsed = ShareResult(**pr.model_dump(), slug=bundle.slug, revision=bundle.revision)
        branch = f"submit/{bundle.slug}-{bundle.revision}"
        if (
            not re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/pull/[0-9]+", parsed.pr_url)
            or parsed.branch not in {branch, f"{branch}-{presign.staging_id[-12:]}"}
            or parsed.pr_url.rsplit("/", 1)[1] != str(parsed.pr_number)
        ):
            raise CommunityError("Gateway pull request does not match the uploaded bundle")
        await db.set_community_pr_url(paper_id, parsed.pr_url)
        return parsed
