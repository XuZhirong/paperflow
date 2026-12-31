"""Share a portable edition through the community submission gateway."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import aclosing
from http.cookiejar import CookieJar, DefaultCookiePolicy
from inspect import isawaitable
from itertools import count
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Any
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

_STAGING = re.compile(r"(?:_anon|[a-z0-9]+(?:-[a-z0-9]+)*)/[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}")
_CHALLENGE = re.compile(r"[0-9]{1,15}\.([0-9]{2})\.[a-f0-9]{32}\.[a-f0-9]{64}")
_ANONYMOUS_DISABLED = "anonymous submissions are disabled"
_ANONYMOUS_IP_LIMIT = "daily anonymous IP submission limit reached"

type ProgressCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


class GatewayApprovalRequired(CommunityError):
    """The configured gateway needs the user's explicit authorization."""


class GatewayAuthExpired(CommunityError):
    """The submission gateway rejected the GitHub access token."""


class GatewayRateLimited(CommunityError):
    """The gateway exhausted a submission quota."""


class GatewayAnonymousDisabled(CommunityError):
    """The gateway does not accept anonymous submissions."""


class SubmissionIneligible(CommunityError):
    """The exported edition is missing a mandatory submission field."""


class _Upload(BaseModel):
    path: str
    url: str
    headers: dict[str, str]


class _Presign(BaseModel):
    staging_id: str
    github_login: GitHubLogin | None
    submission_token: str | None = Field(default=None, min_length=1, max_length=80)
    uploads: list[_Upload]


class _Challenge(BaseModel):
    challenge: str = Field(max_length=116)
    difficulty: int = Field(ge=12, le=24, strict=True)


class _PullRequest(BaseModel):
    pr_number: int = Field(gt=0)
    pr_url: str
    branch: str


class ShareResult(_PullRequest):
    slug: Slug
    revision: Revision


def _has_translated_prose(markup: str | None) -> bool:
    if not markup:
        return False
    soup = BeautifulSoup(markup, "lxml")
    for tag in soup.find_all(("svg", "math", "pre", "code", "ph", "style")):
        if tag.parent is not None:
            tag.decompose()
    return bool(soup.get_text(strip=True))


def _quality_issue(paper: PaperSummary, blocks: Iterable[PaperBlock]) -> str | None:
    if not paper.title.strip():
        return "The paper needs a title"
    if not paper.authors or any(not author.strip() for author in paper.authors):
        return "The paper needs a non-empty authors list with valid names"
    if not (paper.one_line_summary or "").strip():
        return "The paper needs a one-line summary"
    if not PAPER_DOMAIN_LABELS.keys() & set(paper.tags):
        return "The paper needs at least one canonical domain tag"

    translatable_total = 0
    translated_nonempty = 0
    for block in blocks:
        if not block.translatable:
            continue
        translatable_total += 1
        if _has_translated_prose(block.active_zh_html()):
            translated_nonempty += 1

    if translated_nonempty == 0:
        return "The paper needs at least one non-empty translated block"
    if translatable_total > 0 and translated_nonempty * 10 < translatable_total * 9:
        pct = int((translated_nonempty / translatable_total) * 100)
        return f"论文翻译完成度不足（当前 {pct}%，至少需要 90% 才可分享至社区）"
    return None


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
    if urlsplit(target).scheme != "https":
        raise CommunityError("The community gateway must use HTTPS")
    if not allow_custom_gateway and httpx.URL(target) != httpx.URL(official):
        raise GatewayApprovalRequired("请确认使用自定义社区提交网关")
    return target


def _gateway_error(response: security.SafeFetchResult, *, attributed: bool) -> CommunityError:
    status = response.status_code
    try:
        payload = json.loads(response.content)
        error = payload.get("error") if isinstance(payload, dict) else None
    except (ValueError, RecursionError):
        error = None
    err_lower = error.lower() if isinstance(error, str) else ""
    if status == 401 and attributed:
        return GatewayAuthExpired("Community gateway rejected GitHub authorization")
    if status == 403:
        if error == _ANONYMOUS_DISABLED:
            return GatewayAnonymousDisabled("社区暂未开放匿名分享，请勾选 GitHub 署名后提交")
        if "too new" in err_lower or "account is too new" in err_lower:
            return CommunityError("GitHub 账号注册时间过短，暂不支持署名提交，可取消勾选署名改用匿名分享")
    if status == 429:
        if error == _ANONYMOUS_IP_LIMIT:
            return GatewayRateLimited("当前 IP 今日匿名分享次数已达上限，勾选 GitHub 署名可继续提交")
        if error == "daily global staging limit reached":
            return GatewayRateLimited("社区今日上传容量已达上限，请明天再试")
        return GatewayRateLimited("社区今日提交次数已达上限，请明天再试")
    if (status, error) in (
        (400, "invalid or expired proof-of-work challenge"),
        (409, "challenge already used"),
        (401, "invalid or expired submission token"),
    ):
        return CommunityError("本次匿名分享凭证已失效，请重新提交")
    if status == 409 and ("already exist" in err_lower or "submission branch" in err_lower):
        return CommunityError("该论文已有正在处理中的提交分支，请稍后再试或前往仓库查看现有 PR")
    return CommunityError(f"Community gateway returned HTTP {status}")


async def _gateway_request(
    client: httpx.AsyncClient, gateway: str, route: str, *, headers: dict[str, str], data: dict | None = None,
) -> bytes:
    try:
        response = await security.safe_fetch(
            f"{gateway}/api/submit/{route}", method="GET" if data is None else "POST", json_body=data,
            client=client, headers={"Accept": "application/json", **headers}, max_redirects=0,
            https_only=True, max_bytes=512 * 1024,
        )
    except (httpx.HTTPError, httpx.InvalidURL, OSError, TimeoutError, ValueError):
        raise CommunityError("Community gateway request failed") from None
    if response.status_code not in {200, 201}:
        raise _gateway_error(response, attributed="Authorization" in headers)
    return response.content


def _solve_pow(challenge: str, difficulty: int, stop: Event) -> str:
    whole_bytes, remaining_bits = divmod(difficulty, 8)
    zero_prefix = bytes(whole_bytes)
    limit = 1 << (8 - remaining_bits)
    prefix = f"{challenge}:".encode("ascii")
    for nonce in count():
        if nonce % 4096 == 0 and stop.is_set():
            raise asyncio.CancelledError
        solution = str(nonce)
        digest = hashlib.sha256(prefix + solution.encode("ascii")).digest()
        if digest.startswith(zero_prefix) and digest[whole_bytes] < limit:
            return solution


async def _anonymous_proof(client: httpx.AsyncClient, gateway: str) -> dict[str, str]:
    raw = await _gateway_request(client, gateway, "challenge", headers={})
    try:
        proof = _Challenge.model_validate_json(raw)
    except ValidationError:
        raise CommunityError("社区网关返回了无效的匿名分享挑战") from None
    match = _CHALLENGE.fullmatch(proof.challenge)
    if not match or int(match[1]) != proof.difficulty:
        raise CommunityError("社区网关返回了无效的匿名分享挑战")
    stop = Event()
    try:
        solution = await asyncio.to_thread(_solve_pow, proof.challenge, proof.difficulty, stop)
    finally:
        stop.set()
    return {"challenge": proof.challenge, "solution": solution}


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


async def _emit_progress(callback: ProgressCallback | None, **event: Any) -> None:
    if callback is not None:
        result = callback(event)
        if isawaitable(result):
            await result


class _UploadProgress:
    def __init__(self, callback: ProgressCallback, files: list[BundleFile]) -> None:
        self.callback = callback
        self.total_bytes = sum(file.size for file in files)
        self.total_files = len(files)
        self.uploaded_bytes = 0
        self.uploaded_files = 0
        self.last_update = 0.0

    async def emit(self) -> None:
        self.last_update = monotonic()
        fraction = self.uploaded_bytes / self.total_bytes if self.total_bytes else 1.0
        await _emit_progress(
            self.callback, phase="upload", label=f"正在上传 {self.uploaded_files}/{self.total_files} 个文件",
            progress=0.30 + 0.62 * fraction,
            uploaded_bytes=self.uploaded_bytes, total_bytes=self.total_bytes,
            uploaded_files=self.uploaded_files, total_files=self.total_files,
        )

    async def add_bytes(self, size: int) -> None:
        self.uploaded_bytes += size
        if monotonic() - self.last_update >= 0.1:
            await self.emit()

    async def file_uploaded(self) -> None:
        self.uploaded_files += 1
        await self.emit()


async def _file_chunks(path: Path, progress: _UploadProgress | None) -> AsyncIterator[bytes]:
    with path.open("rb") as stream:
        while chunk := await asyncio.to_thread(stream.read, 256 * 1024):
            if progress is not None:
                await progress.add_bytes(len(chunk))
            yield chunk


async def _put_file(
    client: httpx.AsyncClient, upload: _Upload, headers: dict[str, str],
    output: Path, limit: asyncio.Semaphore, progress: _UploadProgress | None,
) -> None:
    async with limit, aclosing(_file_chunks(output / upload.path, progress)) as chunks:
        try:
            response = await security.safe_fetch(
                upload.url, client=client, method="PUT", headers=headers, upload=chunks,
                max_redirects=0, https_only=True, timeout=180, max_bytes=64 * 1024,
            )
        except (httpx.HTTPError, httpx.InvalidURL, OSError, TimeoutError, ValueError):
            raise CommunityError("Community upload failed") from None
        if not 200 <= response.status_code < 300:
            raise CommunityError(f"Community upload returned HTTP {response.status_code}")
        if progress is not None:
            await progress.file_uploaded()


async def share_paper(
    db: Database, paper_id: str, gateway: str, credential: Credential | None = None, *, allow_custom_gateway: bool = False,
    on_progress: ProgressCallback | None = None,
) -> ShareResult:
    gateway = check_gateway(gateway, allow_custom_gateway)
    headers = {"Authorization": f"Bearer {credential.token.get_secret_value()}"} if credential else {}
    # Pool connections across gateway and R2 calls while keeping each request cookie-free.
    async with httpx.AsyncClient(
        follow_redirects=False, timeout=httpx.Timeout(180), trust_env=True,
        limits=httpx.Limits(max_connections=8, max_keepalive_connections=8),
        cookies=CookieJar(DefaultCookiePolicy(allowed_domains=())),
    ) as client:
        with tempfile.TemporaryDirectory(prefix="paperflow-share-") as tmp:
            output = Path(tmp)
            await _emit_progress(on_progress, phase="export", label="正在打包正文、图表与 PDF…", progress=0.08)
            export = await export_paper_bundle(db, paper_id, output, contributor=credential.login if credential else None)
            await _emit_progress(on_progress, phase="export", label="打包完成，准备上传…", progress=0.24)
            bundle = export.bundle
            # Recheck the exact snapshot being uploaded in case it changed after preflight.
            if reason := _quality_issue(bundle.paper, bundle.blocks):
                raise SubmissionIneligible(reason)
            data = {
                "canonical_key": bundle.canonical_key, "slug": bundle.slug, "files": export.manifest["files"],
            }
            await _emit_progress(on_progress, phase="presign", label="正在申请上传通道…", progress=0.28)
            if credential is None:
                data["pow"] = await _anonymous_proof(client, gateway)
            raw = await _gateway_request(client, gateway, "presign", headers=headers, data=data)
            try:
                presign = _Presign.model_validate_json(raw)
            except ValidationError:
                raise CommunityError("Invalid gateway upload response") from None
            if not _STAGING.fullmatch(presign.staging_id):
                raise CommunityError("Gateway returned an invalid staging ID")
            if credential is None:
                if presign.github_login is not None or not presign.staging_id.startswith("_anon/") or not presign.submission_token:
                    raise CommunityError("Gateway returned an invalid anonymous submission identity")
                headers = {"X-Submission-Token": presign.submission_token}
            elif (
                presign.github_login is None or presign.github_login.casefold() != credential.login.casefold()
                or not presign.staging_id.startswith(f"{credential.login.lower()}/")
            ):
                raise CommunityError("Gateway upload identity does not match GitHub login")
            specs = {file.path: file for file in export.files}
            if len(presign.uploads) != len(specs) or {upload.path for upload in presign.uploads} != specs.keys():
                raise CommunityError("Gateway upload URLs do not match the bundle")
            requests = [(upload, _upload_headers(upload, specs[upload.path])) for upload in presign.uploads]
            progress = _UploadProgress(on_progress, export.files) if on_progress is not None else None
            if progress is not None:
                await progress.emit()
            limit = asyncio.Semaphore(8)
            try:
                async with asyncio.TaskGroup() as uploads:
                    for upload, upload_headers in requests:
                        uploads.create_task(_put_file(client, upload, upload_headers, output, limit, progress))
            except* Exception as errors:
                raise errors.exceptions[0] from None
            await _emit_progress(on_progress, phase="pr", label="正在创建社区审核 PR…", progress=0.96)
            raw = await _gateway_request(client, gateway, "pr", headers=headers, data={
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
