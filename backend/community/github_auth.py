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
from typing import Literal

import httpx
from pydantic import BaseModel, Field, SecretStr, ValidationError

from .. import config, security
from .bundle import CommunityError, GitHubLogin

_GITHUB_DEVICE = "https://github.com/login/device/code"
_GITHUB_TOKEN = "https://github.com/login/oauth/access_token"
_GITHUB_USER = "https://api.github.com/user"
_ACCEPT_JSON = {"Accept": "application/json"}


class GitHubAuthError(CommunityError):
    """A safe-to-report GitHub login failure."""


class GitHubStatus(BaseModel):
    connected: bool
    login: GitHubLogin | None = None
    avatar_url: str | None = None
    oauth_configured: bool


class Credential(BaseModel):
    token: SecretStr
    login: GitHubLogin
    avatar_url: str | None = None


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


@dataclass(slots=True)
class _Pending:
    handle: str
    device_code: str = field(repr=False)
    client_id: str
    expires_at: float
    next_poll: float
    interval: int


async def _github_json(
    url: str, *, form: dict[str, str] | None = None, token: str | None = None,
) -> bytes:
    headers = dict(_ACCEPT_JSON)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        response = await security.safe_fetch(
            url, method="POST" if form else "GET", form_body=form, headers=headers,
            max_redirects=0, strict_public=True, max_bytes=64 * 1024, timeout=10,
        )
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, TimeoutError, OSError):
        raise GitHubAuthError("GitHub authorization is temporarily unavailable") from None
    if response.status_code != 200:
        raise GitHubAuthError(f"GitHub authorization returned HTTP {response.status_code}")
    return response.content


class GitHubAuth:
    def __init__(self, data_dir: Path) -> None:
        self._path = data_dir / ".github_token"
        self._pending: _Pending | None = None
        self._lock = asyncio.Lock()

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
        return GitHubStatus(
            connected=credential is not None, login=credential.login if credential else None,
            avatar_url=credential.avatar_url if credential else None, oauth_configured=bool(self.client_id()),
        )

    def _save(self, credential: Credential) -> None:
        payload = {
            "token": credential.token.get_secret_value(),
            "login": credential.login,
            "avatar_url": credential.avatar_url,
        }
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
            try:
                response = json.loads(raw)
            except (ValueError, RecursionError):
                raise GitHubAuthError("GitHub returned an invalid token response") from None
            if not isinstance(response, dict):
                raise GitHubAuthError("GitHub returned an invalid token response")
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
            token = response.get("access_token")
            scope = response.get("scope")
            if (
                not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_]{8,512}", token)
                or not isinstance(scope, str) or set(re.split(r"[,\s]+", scope.strip())) != {"read:user"}
            ):
                raise GitHubAuthError("GitHub did not provide a read:user token")
            try:
                user = _User.model_validate_json(await _github_json(_GITHUB_USER, token=token))
            except ValidationError:
                raise GitHubAuthError("GitHub returned an invalid user profile") from None
            self._save(Credential(token=SecretStr(token), login=user.login, avatar_url=user.avatar_url))
            self._pending = None
            return DevicePoll(status="connected", connected=True, login=user.login, avatar_url=user.avatar_url)

    async def disconnect(self) -> None:
        async with self._lock:
            self._pending = None
            self._path.unlink(missing_ok=True)
