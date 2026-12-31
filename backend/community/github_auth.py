"""GitHub read:user Device Flow and local credential storage."""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import stat
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

import httpx
from pydantic import (
    AfterValidator,
    BaseModel,
    Field,
    FiniteFloat,
    SecretStr,
    ValidationError,
    field_validator,
)

from .. import config, security
from .bundle import CommunityError, GitHubLogin

_GITHUB_DEVICE = "https://github.com/login/device/code"
_GITHUB_TOKEN = "https://github.com/login/oauth/access_token"
_GITHUB_USER = "https://api.github.com/user"
_ACCEPT_JSON = {"Accept": "application/json"}
_REFRESH_LEEWAY = 60  # seconds
_PERMANENT_REFRESH_ERRORS = frozenset({"bad_refresh_token", "invalid_grant", "expired_token", "access_denied"})


class GitHubAuthError(CommunityError):
    """A safe-to-report GitHub login failure."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _validate_token(token: SecretStr) -> SecretStr:
    if not re.fullmatch(r"[A-Za-z0-9_]{8,512}", token.get_secret_value()):
        raise ValueError("Invalid GitHub token format")
    return token


_GitHubToken = Annotated[SecretStr, AfterValidator(_validate_token)]


class GitHubStatus(BaseModel):
    connected: bool
    login: GitHubLogin | None = None
    avatar_url: str | None = None
    oauth_configured: bool


class Credential(BaseModel):
    token: _GitHubToken
    login: GitHubLogin
    avatar_url: str | None = None
    refresh_token: _GitHubToken | None = None
    expires_at: FiniteFloat | None = None
    refresh_token_expires_at: FiniteFloat | None = None

    def expires_by(self, deadline: float) -> bool:
        return self.expires_at is not None and self.expires_at <= deadline

    def usable_refresh_token(self, now: float) -> SecretStr | None:
        if self.refresh_token_expires_at is not None and self.refresh_token_expires_at <= now:
            return None
        return self.refresh_token


class DeviceStart(BaseModel):
    device_code: str
    user_code: str
    verification_uri: str
    expires_in: int
    interval: int


class DevicePoll(BaseModel):
    status: Literal["authorization_pending", "slow_down", "expired_token", "access_denied", "connected"]
    interval: int | None = None
    connected: bool = False
    login: GitHubLogin | None = None
    avatar_url: str | None = None


class _DeviceResponse(BaseModel):
    device_code: str = Field(min_length=1, max_length=256)
    user_code: str = Field(min_length=1, max_length=40)
    verification_uri: Literal["https://github.com/login/device"]
    expires_in: int = Field(gt=0, le=1800)
    interval: int = Field(gt=0, le=60)


class _User(BaseModel):
    login: GitHubLogin
    avatar_url: str | None = None


class _TokenResponse(BaseModel):
    access_token: _GitHubToken
    scope: str | None = ""
    expires_in: FiniteFloat | None = Field(default=None, gt=0)
    refresh_token: _GitHubToken | None = None
    refresh_token_expires_in: FiniteFloat | None = Field(default=None, gt=0)

    @field_validator("scope")
    @classmethod
    def normalize_scope(cls, scope: str | None) -> str:
        return scope if scope is not None else ""

    def credential(self, login: str, avatar_url: str | None, now: float) -> Credential:
        return Credential(
            token=self.access_token, login=login, avatar_url=avatar_url, refresh_token=self.refresh_token,
            expires_at=now + self.expires_in if self.expires_in is not None else None,
            refresh_token_expires_at=(
                now + self.refresh_token_expires_in if self.refresh_token_expires_in is not None else None
            ),
        )


@dataclass(slots=True)
class _Pending:
    handle: str
    device_code: str = field(repr=False)
    client_id: str
    expires_at: float
    next_poll: float
    interval: int


async def _github_request(
    url: str, *, form: dict[str, str] | None = None, token: str | None = None,
) -> security.SafeFetchResult:
    headers = dict(_ACCEPT_JSON)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        return await security.safe_fetch(
            url, method="POST" if form else "GET", form_body=form, headers=headers,
            max_redirects=0, strict_public=True, max_bytes=64 * 1024, timeout=10,
        )
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, TimeoutError, OSError):
        raise GitHubAuthError("GitHub authorization is temporarily unavailable") from None


def _github_http_error(status: int) -> GitHubAuthError:
    return GitHubAuthError(f"GitHub authorization returned HTTP {status}", status_code=status)


async def _github_json(
    url: str, *, form: dict[str, str] | None = None, token: str | None = None,
) -> bytes:
    response = await _github_request(url, form=form, token=token)
    if response.status_code != 200:
        raise _github_http_error(response.status_code)
    return response.content


def _token_json(raw: bytes) -> dict:
    try:
        response = json.loads(raw)
    except (ValueError, RecursionError):
        raise GitHubAuthError("GitHub returned an invalid token response") from None
    if not isinstance(response, dict):
        raise GitHubAuthError("GitHub returned an invalid token response")
    return response


def _parse_token(response: dict, *, allow_empty_scope: bool = False) -> _TokenResponse:
    try:
        token = _TokenResponse.model_validate(response)
    except ValidationError:
        raise GitHubAuthError("GitHub returned an invalid token response") from None
    scope = (token.scope or "").strip()
    if (not scope and not allow_empty_scope) or (scope and set(re.split(r"[,\s]+", scope)) != {"read:user"}):
        raise GitHubAuthError("GitHub did not provide a read:user token")
    return token


class GitHubAuth:
    def __init__(self, data_dir: Path) -> None:
        self._path = data_dir / ".github_token"
        self._pending: _Pending | None = None
        self._lock = asyncio.Lock()
        self._refresh_tasks: set[asyncio.Task[Credential | None]] = set()

    @staticmethod
    def client_id() -> str:
        value = os.environ.get("PAPERFLOW_GITHUB_OAUTH_CLIENT_ID", config.GITHUB_OAUTH_CLIENT_ID).strip()
        return value if re.fullmatch(r"[A-Za-z0-9_-]{1,100}", value) else ""

    def credential(self) -> Credential | None:
        try:
            fd = os.open(self._path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                mode = os.fstat(stream.fileno()).st_mode
                if not stat.S_ISREG(mode) or stat.S_IMODE(mode) != 0o600:
                    return None
                return Credential.model_validate_json(stream.read(16 * 1024))
        except (OSError, ValidationError):
            return None

    def status(self) -> GitHubStatus:
        credential = self.credential()
        now = time.time()
        configured = bool(self.client_id())
        if credential and credential.expires_by(now) and not (configured and credential.usable_refresh_token(now)):
            credential = None
        return GitHubStatus(
            connected=credential is not None, login=credential.login if credential else None,
            avatar_url=credential.avatar_url if credential else None, oauth_configured=configured,
        )

    def _save(self, credential: Credential) -> None:
        payload = credential.model_dump(exclude_none=True, exclude={"token", "refresh_token"})
        payload["token"] = credential.token.get_secret_value()
        if credential.refresh_token is not None:
            payload["refresh_token"] = credential.refresh_token.get_secret_value()
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self._path.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                os.fchmod(stream.fileno(), 0o600)
                json.dump(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
                os.replace(temp, self._path)
            finally:
                temp.unlink(missing_ok=True)

    async def valid_credential(self) -> Credential | None:
        return await self.refresh()

    async def refresh(self, force: bool = False, *, expected_token: str | None = None) -> Credential | None:
        if force and expected_token is None:
            previous = self.credential()
            if previous is None:
                return None
            expected_token = previous.token.get_secret_value()

        # The task owns the lock so cancellation of the caller cannot interrupt
        # writing a rotated refresh token or let another exchange use the old one.
        task = asyncio.create_task(self._refresh(force, expected_token))
        self._refresh_tasks.add(task)
        task.add_done_callback(self._refresh_finished)
        return await asyncio.shield(task)

    def _refresh_finished(self, task: asyncio.Task[Credential | None]) -> None:
        self._refresh_tasks.discard(task)
        if not task.cancelled():
            task.exception()  # Retrieve errors even if the original caller disconnected.

    async def _refresh(self, force: bool, expected_token: str | None) -> Credential | None:
        async with self._lock:
            credential = self.credential()
            if credential is None:
                return None
            now = time.time()
            expired = credential.expires_by(now)
            if force and not expired and expected_token != credential.token.get_secret_value():
                return credential
            if not force and not credential.expires_by(now + _REFRESH_LEEWAY):
                return credential

            client_id = self.client_id()
            refresh_token = credential.usable_refresh_token(now)
            if not client_id or refresh_token is None:
                return None if force or expired else credential

            result = await _github_request(_GITHUB_TOKEN, form={
                "client_id": client_id, "grant_type": "refresh_token",
                "refresh_token": refresh_token.get_secret_value(),
            })
            if result.status_code not in {200, 400, 401}:
                raise _github_http_error(result.status_code)
            try:
                response = _token_json(result.content)
            except GitHubAuthError:
                if result.status_code == 200:
                    raise
                if result.status_code != 401:
                    raise _github_http_error(result.status_code) from None
                response = {}

            if result.status_code == 200 and "error" not in response:
                token = _parse_token(response, allow_empty_scope=True)
                updated = token.credential(credential.login, credential.avatar_url, time.time())
                self._save(updated)
                return updated

            error = response.get("error")
            permanent = isinstance(error, str) and error in _PERMANENT_REFRESH_ERRORS
            rejected = (
                result.status_code == 401 and "error" not in response
                and (not response or response.get("message") == "Bad credentials")
            )
            if permanent or rejected:
                self._path.unlink(missing_ok=True)
                return None
            raise GitHubAuthError("GitHub could not refresh authorization")

    async def invalidate(self, *, expected_token: str) -> None:
        async with self._lock:
            credential = self.credential()
            if credential and credential.token.get_secret_value() == expected_token:
                self._path.unlink(missing_ok=True)

    async def start(self) -> DeviceStart:
        client_id = self.client_id()
        if not client_id:
            raise GitHubAuthError("GitHub OAuth client ID is not configured")
        async with self._lock:
            raw = await _github_json(_GITHUB_DEVICE, form={"client_id": client_id, "scope": "read:user"})
            try:
                response = _DeviceResponse.model_validate_json(raw)
            except ValidationError:
                raise GitHubAuthError("GitHub returned an invalid device authorization response") from None
            handle = secrets.token_urlsafe(24)
            now = time.monotonic()
            self._pending = _Pending(
                handle, response.device_code, client_id, now + response.expires_in, now + response.interval,
                response.interval,
            )
            return DeviceStart(
                device_code=handle, user_code=response.user_code, verification_uri=response.verification_uri,
                expires_in=response.expires_in, interval=response.interval,
            )

    async def poll(self, device_code: str) -> DevicePoll:
        async with self._lock:
            pending = self._pending
            now = time.monotonic()
            if not pending or not secrets.compare_digest(pending.handle.encode(), device_code.encode()):
                return DevicePoll(status="expired_token")
            if pending.expires_at <= now:
                self._pending = None
                return DevicePoll(status="expired_token")
            if pending.next_poll > now:
                return DevicePoll(status="authorization_pending", interval=pending.interval)
            pending.next_poll = now + pending.interval

            raw = await _github_json(_GITHUB_TOKEN, form={
                "client_id": pending.client_id, "device_code": pending.device_code,
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            })
            response = _token_json(raw)
            error = response.get("error")
            if error == "slow_down":
                pending.interval += 5
                pending.next_poll = time.monotonic() + pending.interval
                return DevicePoll(status="slow_down", interval=pending.interval)
            if error == "authorization_pending":
                return DevicePoll(status="authorization_pending", interval=pending.interval)
            if error == "expired_token" or error == "access_denied":
                self._pending = None
                return DevicePoll(status=error)
            if "error" in response:
                raise GitHubAuthError("GitHub denied authorization")
            token = _parse_token(response)
            received_at = time.time()
            try:
                raw_user = await _github_json(_GITHUB_USER, token=token.access_token.get_secret_value())
                user = _User.model_validate_json(raw_user)
            except ValidationError:
                raise GitHubAuthError("GitHub returned an invalid user profile") from None
            self._save(token.credential(user.login, user.avatar_url, received_at))
            self._pending = None
            return DevicePoll(status="connected", connected=True, login=user.login, avatar_url=user.avatar_url)

    async def disconnect(self) -> None:
        async with self._lock:
            self._pending = None
            self._path.unlink(missing_ok=True)
