"""Security guards, SSRF-safe remote fetcher, and HTML/CSS sanitizers for PaperFlow."""

from __future__ import annotations

import asyncio
import hmac
import html
import ipaddress
import os
import re
import secrets
import socket
from collections.abc import AsyncIterable, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup, Comment, Tag
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from .config import (
    ALLOWED_HOSTS,
    ARXIV_USER_AGENT,
    CLIENT_TOKEN_PATH,
    SAFE_FETCH_MAX_HTML_BYTES,
    SAFE_FETCH_MAX_REDIRECTS,
    SAFE_FETCH_TIMEOUT_SEC,
)
from .schemas import PlaceholderItem

# ---------------------------------------------------------------------------
# Client Token & Request Security Guards
# ---------------------------------------------------------------------------

MUTATING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
TOKEN_HEADER_NAME: str = "X-PF-Token"


def get_or_create_client_token(token_path: Path | None = None) -> str:
    """Load or atomically generate a 256-bit local client token with 0600 permissions."""
    path = (token_path or CLIENT_TOKEN_PATH).resolve()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.exists():
        existing = path.read_text(encoding="utf-8").strip()
        if len(existing) >= 24:
            os.chmod(path, 0o600)
            return existing

    token = secrets.token_urlsafe(32)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(token + "\n")
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    os.replace(tmp_path, path)
    os.chmod(path, 0o600)
    return token


def verify_client_token(provided: str | None, expected: str) -> bool:
    """Constant-time token comparison."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.strip(), expected.strip())


def _extract_host_and_port(host_header: str | None) -> tuple[str | None, int | None]:
    if not host_header:
        return None, None
    raw = host_header.strip()
    if not raw or "/" in raw or "\\" in raw or "@" in raw:
        return None, None
    parsed = urlparse(f"http://{raw}")
    try:
        port = parsed.port
    except ValueError:
        return None, None
    hostname = parsed.hostname.lower() if parsed.hostname else None
    return hostname, port


def is_allowed_host(host_header: str | None) -> bool:
    """Allow only loopback hostnames (`127.0.0.1` and `localhost`) to block DNS rebinding."""
    hostname, _ = _extract_host_and_port(host_header)
    return hostname in ALLOWED_HOSTS


def is_allowed_origin(
    origin_header: str | None,
    host_header: str | None = None,
    *,
    request_scheme: str = "http",
) -> bool:
    """Validate optional Origin header against loopback host allowlist and normalized port."""
    if origin_header is None:
        return True
    origin = origin_header.strip()
    if not origin or origin.lower() == "null":
        return False
    parsed = urlparse(origin)
    if parsed.scheme not in {"http", "https"}:
        return False
    if not parsed.hostname or parsed.hostname.lower() not in ALLOWED_HOSTS:
        return False
    try:
        raw_origin_port = parsed.port
    except ValueError:
        return False
    origin_port = raw_origin_port if raw_origin_port is not None else (
        443 if parsed.scheme == "https" else 80
    )
    if host_header:
        _, raw_host_port = _extract_host_and_port(host_header)
        host_default_port = 443 if request_scheme.lower() == "https" else 80
        host_port = raw_host_port if raw_host_port is not None else host_default_port
        if origin_port != host_port:
            return False
    return True


def validate_request_security(
    *,
    method: str,
    path: str,
    host_header: str | None,
    origin_header: str | None,
    token_header: str | None,
    expected_token: str,
    request_scheme: str = "http",
) -> tuple[bool, int, str]:
    """Pure request security verifier used by middleware and tests.

    Returns `(allowed, status_code, reason)`.
    """
    if not is_allowed_host(host_header):
        return False, 403, f"Disallowed Host header: {host_header!r}"

    upper_method = method.upper()
    if upper_method in MUTATING_METHODS and path.startswith("/api/"):
        if not is_allowed_origin(
            origin_header, host_header=host_header, request_scheme=request_scheme
        ):
            return False, 403, f"Disallowed Origin header: {origin_header!r}"
        if not verify_client_token(token_header, expected_token):
            return False, 403, f"Missing or invalid {TOKEN_HEADER_NAME} header"

    return True, 200, "ok"


class PaperFlowSecurityMiddleware(BaseHTTPMiddleware):
    """Enforces Host allowlist, Origin checks, and X-PF-Token on mutating API calls."""

    def __init__(self, app: Any, client_token: str) -> None:
        super().__init__(app)
        self.client_token = client_token

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        allowed, status_code, reason = validate_request_security(
            method=request.method,
            path=request.url.path,
            host_header=request.headers.get("host"),
            origin_header=request.headers.get("origin"),
            token_header=request.headers.get(TOKEN_HEADER_NAME),
            expected_token=self.client_token,
            request_scheme=request.url.scheme,
        )
        if not allowed:
            return JSONResponse({"detail": reason}, status_code=status_code)

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response


# ---------------------------------------------------------------------------
# SSRF-Safe Remote Fetcher
# ---------------------------------------------------------------------------


class SSRFBlockedError(ValueError):
    """Raised when a URL or any redirect hop resolves to a non-public/unsafe address."""


class FetchSizeLimitError(ValueError):
    """Raised when a remote payload exceeds the configured byte cap."""


class RedirectLimitError(ValueError):
    """Raised when a remote URL exceeds the maximum redirect hop count."""


ResolverFn = Callable[[str, int], Awaitable[list[str]]]


@dataclass(slots=True)
class SafeFetchResult:
    url: str
    initial_url: str
    status_code: int
    headers: dict[str, str]
    content_type: str
    content: bytes
    redirect_chain: list[str] = field(default_factory=list)


_TUN_FAKE_IP_NET = ipaddress.ip_network("198.18.0.0/15")
_LAN_NETWORKS = tuple(map(ipaddress.ip_network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")))
_LOCAL_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home", ".corp", ".arpa")
_REDIRECT_PRIVATE_HEADERS = frozenset({
    "authorization", "proxy-authorization", "cookie", "cookie2", "host",
    "referer", "x-api-key", "api-key", "x-auth-token", "x-pf-token", "x-goog-api-key",
    "x-amz-security-token", "x-csrf-token",
})


def _is_tun_fake_ip(ip_str: str) -> bool:
    """Detect RFC 2544 198.18.0.0/15 Fake-IP addresses assigned by desktop TUN VPN/proxies."""
    try:
        addr = ipaddress.ip_address(ip_str.strip())
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return isinstance(addr, ipaddress.IPv4Address) and addr in _TUN_FAKE_IP_NET


def _host_allows_tun_fake_ip(hostname: str, *, strict_public: bool = False) -> bool:
    """Allow RFC 2544 TUN Fake-IPs only for public FQDNs (never IP literals or local suffixes)."""
    if strict_public:
        return False
    host = hostname.strip().rstrip(".").lower()
    if not host or host in {"localhost", "ip6-localhost", "ip6-loopback"} or host.endswith(_LOCAL_HOST_SUFFIXES):
        return False
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return False
    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    return len(tld) >= 2 and tld.isalpha()


def is_ip_public(ip_str: str) -> bool:
    """Return True strictly for globally routable public IPs; block private/loopback/mapped IPs."""
    try:
        addr = ipaddress.ip_address(ip_str.strip())
    except ValueError:
        return False

    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return is_ip_public(str(addr.ipv4_mapped))
        if addr.sixtofour is not None and not is_ip_public(str(addr.sixtofour)):
            return False
        if addr.teredo is not None:
            server_ip, client_ip = addr.teredo
            if not is_ip_public(str(server_ip)) or not is_ip_public(str(client_ip)):
                return False

    return not (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
        or not addr.is_global
    )


async def _default_resolve_host(hostname: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SSRFBlockedError(f"DNS resolution failed for {hostname!r}: {exc}") from exc
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr and isinstance(sockaddr[0], str):
            ip_val = sockaddr[0].split("%", 1)[0]
            if ip_val not in ips:
                ips.append(ip_val)
    return ips


async def validate_url_target(
    url: str,
    *,
    resolver: ResolverFn | None = None,
    allow_private: bool = False,
    strict_public: bool = False,
    https_only: bool = False,
) -> list[str]:
    """Validate URL scheme, hostname, and every DNS-resolved IP against SSRF blocklists."""
    parsed = urlparse(url)
    allowed_schemes = {"https"} if https_only else {"http", "https"}
    if parsed.scheme not in allowed_schemes:
        raise SSRFBlockedError(f"Disallowed URL scheme: {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise SSRFBlockedError("Embedded URL credentials are not allowed")

    hostname = (parsed.hostname or "").strip().rstrip(".").lower()
    if not hostname:
        raise SSRFBlockedError("URL has no hostname")
    if not allow_private and (
        hostname in {"localhost", "ip6-localhost", "ip6-loopback"} or hostname.endswith(_LOCAL_HOST_SUFFIXES)
    ):
        raise SSRFBlockedError(f"Blocked local hostname: {hostname!r}")

    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise SSRFBlockedError(f"Invalid port in URL: {url!r}") from exc

    # Direct IP literal check before DNS lookup
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        resolve_fn = resolver or _default_resolve_host
        resolved_ips = await resolve_fn(hostname, port)
    else:
        resolved_ips = [hostname]

    if not resolved_ips:
        raise SSRFBlockedError(f"No IP addresses resolved for {hostname!r}")

    allow_tun_fake_ip = _host_allows_tun_fake_ip(hostname, strict_public=strict_public)

    for ip_str in resolved_ips:
        if is_ip_public(ip_str):
            continue
        if allow_private and _is_lan_ip(ip_str):
            continue
        if allow_tun_fake_ip and _is_tun_fake_ip(ip_str):
            continue
        raise SSRFBlockedError(f"Blocked non-public IP {ip_str!r} resolved for {hostname!r}")
    return resolved_ips


def _is_lan_ip(ip: str) -> bool:
    address = ipaddress.ip_address(ip)
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return address.is_loopback or any(address in network for network in _LAN_NETWORKS)


def _is_peer_ip_allowed(
    address: str,
    *,
    lan_peers: tuple[str, ...] = (),
    allow_tun_fake_ip: bool = False,
) -> bool:
    if not address:
        return False
    return (
        is_ip_public(address)
        or address in lan_peers
        or (allow_tun_fake_ip and _is_tun_fake_ip(address))
    )


def _check_direct_connection(
    url: httpx.URL,
    *,
    lan_peers: tuple[str, ...] = (),
    allow_tun_fake_ip: bool | None = None,
) -> Callable[..., Awaitable[None]]:
    """Verify a direct TCP peer before TLS/HTTP without changing the hostname or SNI."""
    host = url.raw_host.decode("ascii").rstrip(".").lower()
    port = url.port or (443 if url.scheme == "https" else 80)
    tun_allowed = _host_allows_tun_fake_ip(host) if allow_tun_fake_ip is None else allow_tun_fake_ip
    direct = False

    async def trace(name: str, info: dict[str, Any]) -> None:
        nonlocal direct
        if name == "connection.connect_tcp.started":
            direct = str(info.get("host", "")).rstrip(".").lower() == host and info.get("port") == port
        elif direct and name == "connection.connect_tcp.complete":
            stream = info["return_value"]
            peer = stream.get_extra_info("server_addr")
            # CDN DNS answers can rotate between validation and the actual connection.
            address = peer[0].split("%", 1)[0] if peer else ""
            if not _is_peer_ip_allowed(address, lan_peers=lan_peers, allow_tun_fake_ip=tun_allowed):
                await stream.aclose()
                raise SSRFBlockedError(f"Could not verify a public connection peer for {host!r}")

    return trace


async def safe_fetch(
    url: str,
    *,
    client: httpx.AsyncClient | None = None,
    max_bytes: int = SAFE_FETCH_MAX_HTML_BYTES,
    timeout: float = SAFE_FETCH_TIMEOUT_SEC,
    max_redirects: int = SAFE_FETCH_MAX_REDIRECTS,
    headers: dict[str, str] | None = None,
    resolver: ResolverFn | None = None,
    method: Literal["GET", "POST", "PUT"] = "GET",
    json_body: dict[str, Any] | None = None,
    form_body: dict[str, str] | None = None,
    upload: AsyncIterable[bytes] | None = None,
    allow_private: bool = False,
    strict_public: bool = False,
    https_only: bool = False,
) -> SafeFetchResult:
    """Fetch a remote HTTP(S) resource with hop-by-hop DNS SSRF validation and byte/timeout caps."""
    if method != "GET":
        max_redirects = 0
    req_headers = {"User-Agent": ARXIV_USER_AGENT}
    if headers:
        req_headers.update(headers)

    owns_client = client is None
    active_client = client or httpx.AsyncClient(
        follow_redirects=False,
        timeout=httpx.Timeout(timeout),
        trust_env=not (strict_public or allow_private),
    )

    async def fetch() -> SafeFetchResult:
        current_url = url
        redirect_chain: list[str] = []
        forward_credentials = True
        for hop in range(max_redirects + 1):
            peers = await validate_url_target(
                current_url,
                resolver=resolver,
                allow_private=allow_private,
                strict_public=strict_public,
                https_only=https_only,
            )
            target = httpx.URL(current_url)
            allow_tun_fake_ip = _host_allows_tun_fake_ip(
                target.raw_host.decode("ascii"),
                strict_public=strict_public,
            )
            request = active_client.build_request(
                method,
                target,
                json=json_body if method == "POST" else None,
                data=form_body,
                content=upload,
                headers=req_headers,
                timeout=timeout,
                extensions={
                    "trace": _check_direct_connection(
                        target,
                        lan_peers=tuple(peers) if allow_private else (),
                        allow_tun_fake_ip=allow_tun_fake_ip,
                    )
                },
            )
            if forward_credentials:
                response = await active_client.send(request, stream=True, follow_redirects=False)
            else:
                for name in _REDIRECT_PRIVATE_HEADERS:
                    request.headers.pop(name, None)
                request.headers["Host"] = target.netloc.decode("ascii")
                response = await active_client.send(request, stream=True, follow_redirects=False, auth=None)
            try:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        raise SSRFBlockedError(
                            f"Redirect HTTP {response.status_code} missing Location header"
                        )
                    if hop >= max_redirects:
                        raise RedirectLimitError(
                            f"Exceeded max redirects ({max_redirects}) for {url}"
                        )
                    next_url = urljoin(current_url, location.strip())
                    next_target = httpx.URL(next_url)
                    if (target.scheme, target.host, target.port) != (next_target.scheme, next_target.host, next_target.port):
                        forward_credentials = False
                    redirect_chain.append(current_url)
                    current_url = next_url
                    continue

                content_length_raw = response.headers.get("content-length")
                if content_length_raw and content_length_raw.isdigit() and int(content_length_raw) > max_bytes:
                    raise FetchSizeLimitError(
                        f"Content-Length {content_length_raw} exceeds cap {max_bytes} bytes"
                    )

                chunks: list[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise FetchSizeLimitError(
                            f"Response body exceeded cap of {max_bytes} bytes for {current_url}"
                        )
                    chunks.append(chunk)

                return SafeFetchResult(
                    url=str(response.url),
                    initial_url=url,
                    status_code=response.status_code,
                    headers={k.lower(): v for k, v in response.headers.items()},
                    content_type=response.headers.get("content-type", ""),
                    content=b"".join(chunks),
                    redirect_chain=redirect_chain,
                )
            finally:
                await response.aclose()

        raise RedirectLimitError(f"Exceeded max redirects ({max_redirects}) for {url}")

    try:
        async with asyncio.timeout(timeout):
            return await fetch()
    finally:
        if owns_client:
            await active_client.aclose()


# ---------------------------------------------------------------------------
# HTML / CSS Sanitization & Safe Translation Placeholder Rendering
# ---------------------------------------------------------------------------

_FORBIDDEN_TAGS: frozenset[str] = frozenset(
    {
        "script",
        "iframe",
        "object",
        "embed",
        "base",
        "meta",
        "applet",
        "link",
        "style",
        "form",
        "input",
        "button",
        "textarea",
        "select",
        "foreignobject",
        "animate",
        "animatemotion",
        "animatetransform",
        "set",
        "handler",
        "listener",
    }
)

_URL_ATTRS: frozenset[str] = frozenset(
    {"href", "xlink:href", "src", "action", "formaction", "poster", "data"}
)
_SVG_HREF_ATTRS = {"href", "xlink:href"}
_SVG_IMAGE_TAGS = {"image", "feimage"}
_SVG_FRAGMENT_HREF_TAGS = {
    "use", "mask", "pattern", "marker", "symbol", "lineargradient", "radialgradient",
    "filter", "textpath", "mpath", "tref", "altglyph", "glyphref",
}
_SVG_PRESENTATION_URL_ATTRS = {
    "fill", "stroke", "filter", "mask", "clip-path", "marker", "marker-start", "marker-mid", "marker-end",
    "cursor", "color-profile",
}
_SVG_FRAGMENT_RE = re.compile(r"""#[^\s"'()\\\x00-\x1f\x7f]+""")
_SVG_LOCAL_CSS_URL_RE = re.compile(r"""url\(\s*(['"]?)#([^\s"'()\\\x00-\x1f\x7f]+)\1\s*\)""", re.IGNORECASE)
# Escapes and comments can disguise URL tokens, so reject them in presentation attributes.
_SVG_UNSAFE_CSS_URL_RE = re.compile(r"url\s*\(|\\|/\*", re.IGNORECASE)

_SAFE_DATA_IMAGE_PREFIXES: tuple[str, ...] = (
    "data:image/png;",
    "data:image/jpeg;",
    "data:image/jpg;",
    "data:image/webp;",
    "data:image/gif;",
)

PAPER_ASSET_PATH_RE = re.compile(
    r"/api/papers/(?P<paper_id>[\w-]+)/assets/"
    r"(?P<asset>(?:[a-zA-Z0-9_-][a-zA-Z0-9_.-]*/)*[a-zA-Z0-9_-][a-zA-Z0-9_.-]*)"
    r"(?:\?v=[a-zA-Z0-9_-]+)?",
    re.ASCII,
)
RASTER_DATA_URL_RE = re.compile(
    r"data:image/(?:png|jpe?g|webp|gif);base64,[a-z0-9+/\t\n\f\r ]+={0,2}",
    re.IGNORECASE | re.ASCII,
)

_DANGEROUS_STYLE_RE = re.compile(
    r"(?:expression\s*\(|javascript\s*:|vbscript\s*:|@import|-moz-binding|behavior\s*:|url\s*\()",
    re.IGNORECASE,
)

_SVG_CAMEL_ATTRS: dict[str, str] = {
    "viewbox": "viewBox",
    "preserveaspectratio": "preserveAspectRatio",
    "gradientunits": "gradientUnits",
    "gradienttransform": "gradientTransform",
    "patternunits": "patternUnits",
    "patterntransform": "patternTransform",
    "clippathunits": "clipPathUnits",
    "markerwidth": "markerWidth",
    "markerheight": "markerHeight",
    "markerunits": "markerUnits",
    "refx": "refX",
    "refy": "refY",
    "stddeviation": "stdDeviation",
}


def _is_safe_url_attr(value: str, attr_name: str, tag_name: str, *, is_svg: bool = False) -> bool:
    if tag_name in _SVG_IMAGE_TAGS:
        if attr_name in {"src", "srcset"}:
            return False
        if attr_name in _SVG_HREF_ATTRS:
            cleaned = value.strip()
            return bool(PAPER_ASSET_PATH_RE.fullmatch(cleaned) or RASTER_DATA_URL_RE.fullmatch(cleaned))
    if attr_name in _SVG_HREF_ATTRS and tag_name != "a" and (is_svg or tag_name in _SVG_FRAGMENT_HREF_TAGS):
        return bool(_SVG_FRAGMENT_RE.fullmatch(value.strip()))
    normalized = re.sub(r"[\x00-\x20\x7f]+", "", value).lower()
    if not normalized:
        return True
    if normalized.startswith(("javascript:", "vbscript:", "file:")):
        return False
    if normalized.startswith("data:"):
        return attr_name == "src" and tag_name == "img" and normalized.startswith(
            _SAFE_DATA_IMAGE_PREFIXES
        )
    return True


def sanitize_html(raw_html: str) -> str:
    """Strip executable tags, SVG script/foreignObject, event handlers, and unsafe URLs.

    Preserves MathML, sanitized inline SVG geometry, tables, images, and LaTeXML structure.
    """
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "lxml")

    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()

    for tag in list(soup.find_all(True)):
        if (
            not isinstance(tag, Tag)
            or getattr(tag, "decomposed", False)
            or tag.attrs is None
            or not tag.name
        ):
            continue
        tag_name = tag.name.lower()
        if tag_name in _FORBIDDEN_TAGS:
            tag.decompose()
            continue

        # Clean attributes on surviving tags
        for attr in list(tag.attrs.keys()):
            attr_lower = attr.lower()
            raw_val = tag.attrs.get(attr)
            val_str = " ".join(raw_val) if isinstance(raw_val, list) else str(raw_val or "")

            if attr_lower.startswith("on") or attr_lower in {"srcdoc", "formaction", "xml:base"}:
                del tag.attrs[attr]
                continue

            if attr_lower in _URL_ATTRS:
                is_svg = attr_lower in _SVG_HREF_ATTRS and tag_name != "a" and (
                    tag_name == "svg" or tag.find_parent("svg") is not None
                )
                if not _is_safe_url_attr(val_str, attr_lower, tag_name, is_svg=is_svg):
                    del tag.attrs[attr]
                    continue

            if attr_lower in _SVG_PRESENTATION_URL_ATTRS and _SVG_UNSAFE_CSS_URL_RE.search(
                _SVG_LOCAL_CSS_URL_RE.sub("", val_str)
            ):
                del tag.attrs[attr]
                continue

            if attr_lower == "srcset":
                # Keep only safe non-javascript/non-data URLs in srcset
                safe_entries: list[str] = []
                for entry in val_str.split(","):
                    part = entry.strip()
                    if not part:
                        continue
                    candidate_url = part.split()[0]
                    if _is_safe_url_attr(candidate_url, "src", tag_name):
                        safe_entries.append(part)
                if safe_entries:
                    tag.attrs[attr] = ", ".join(safe_entries)
                else:
                    del tag.attrs[attr]
                continue

            if attr_lower == "style" and _DANGEROUS_STYLE_RE.search(val_str):
                del tag.attrs[attr]
                continue

            if attr_lower in _SVG_CAMEL_ATTRS and attr != _SVG_CAMEL_ATTRS[attr_lower]:
                preserved = tag.attrs.pop(attr)
                tag.attrs[_SVG_CAMEL_ATTRS[attr_lower]] = preserved

    # BeautifulSoup("...", "lxml") wraps fragments in <html><body>...</body></html>
    if soup.body is not None:
        return soup.body.decode_contents()
    if soup.html is not None:
        return soup.html.decode_contents()
    return str(soup)


# ---------------------------------------------------------------------------
# CSS Sanitization & `.paper-canvas` Scoping
# ---------------------------------------------------------------------------

_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CSS_DANGEROUS_DECL_RE = re.compile(
    r"(?:expression\s*\(|javascript\s*:|vbscript\s*:|-moz-binding|behavior\s*:)",
    re.IGNORECASE,
)
_CSS_URL_RE = re.compile(r"url\(\s*(['\"]?)(.*?)\1\s*\)", re.IGNORECASE)
_ROOT_SELECTOR_RE = re.compile(r"^(?:html|body|:root)(?=$|[\s>+~.#:\[])", re.IGNORECASE)
_ROOT_LEAK_PROPS: frozenset[str] = frozenset(
    {"position", "overflow", "overflow-x", "overflow-y", "height", "min-height", "width"}
)


def _is_safe_css_url(url_value: str) -> bool:
    cleaned = re.sub(r"[\x00-\x20\x7f]+", "", url_value).lower()
    if not cleaned:
        return True
    if cleaned.startswith(("http://", "https://", "//", "javascript:", "vbscript:", "file:")):
        return False
    if cleaned.startswith("data:"):
        return cleaned.startswith(
            ("data:font/", "data:application/font", "data:image/png;", "data:image/webp;")
        )
    return True


def _skip_css_string(text: str, pos: int) -> int:
    """Advance past a single- or double-quoted CSS string literal, respecting escapes."""
    quote = text[pos]
    pos += 1
    n = len(text)
    while pos < n:
        ch = text[pos]
        if ch == "\\":
            pos += 2
            continue
        if ch == quote:
            return pos + 1
        pos += 1
    return n


def _split_top_level(text: str, delimiter: str) -> list[str]:
    """Split CSS text on `delimiter` outside strings, parentheses, and square brackets."""
    parts: list[str] = []
    start = 0
    i = 0
    n = len(text)
    paren_depth = 0
    bracket_depth = 0

    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            i = _skip_css_string(text, i)
            continue
        if ch == "\\":
            i += 2
            continue
        if ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif ch == delimiter and paren_depth == 0 and bracket_depth == 0:
            parts.append(text[start:i])
            start = i + 1
        i += 1

    parts.append(text[start:])
    return parts


def _sanitize_declarations(body: str, *, is_root_rule: bool = False) -> str:
    safe_decls: list[str] = []
    for raw_decl in _split_top_level(body, ";"):
        decl = raw_decl.strip()
        if not decl or ":" not in decl:
            continue
        if _CSS_DANGEROUS_DECL_RE.search(decl):
            continue
        prop, val = decl.split(":", 1)
        prop_clean = prop.strip().lower()
        if is_root_rule and prop_clean in _ROOT_LEAK_PROPS:
            continue
        urls_ok = True
        for match in _CSS_URL_RE.finditer(val):
            if not _is_safe_css_url(match.group(2)):
                urls_ok = False
                break
        if not urls_ok:
            continue
        safe_decls.append(f"{prop.strip()}: {val.strip()}")
    return "; ".join(safe_decls)


def _sanitize_keyframes_body(body: str) -> str:
    """Sanitize every keyframe stop block (checking dangerous decls and unsafe `url(...)`)."""
    out: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        while i < n and body[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        while i < n and body[i] != "{":
            if body[i] in ('"', "'"):
                i = _skip_css_string(body, i)
                continue
            if body[i] == "\\":
                i += 2
                continue
            i += 1
        if i >= n:
            break
        stop_sel = body[start:i].strip()
        depth = 1
        stop_start = i + 1
        i += 1
        while i < n and depth > 0:
            ch = body[i]
            if ch in ('"', "'"):
                i = _skip_css_string(body, i)
                continue
            if ch == "\\":
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        stop_body = body[stop_start : i - 1]
        decls = _sanitize_declarations(stop_body, is_root_rule=False)
        if stop_sel and decls:
            out.append(f"{stop_sel} {{ {decls}; }}")
    return "\n".join(out)


def _scope_selector_list(selector_list: str, scope_selector: str) -> tuple[str, bool]:
    scoped: list[str] = []
    touches_root = False
    for raw_sel in _split_top_level(selector_list, ","):
        sel = " ".join(raw_sel.strip().split())
        if not sel:
            continue
        if sel.startswith(scope_selector):
            candidate = sel
        elif _ROOT_SELECTOR_RE.match(sel):
            touches_root = True
            replaced = _ROOT_SELECTOR_RE.sub(scope_selector, sel, count=1)
            # Collapse chains like `.paper-canvas body` -> `.paper-canvas`
            candidate = re.sub(
                rf"^{re.escape(scope_selector)}\s+(?:html|body|:root)(?=$|[\s>+~.#:\[])",
                scope_selector,
                replaced,
                flags=re.IGNORECASE,
            )
        else:
            candidate = f"{scope_selector} {sel}"
        if candidate not in scoped:
            scoped.append(candidate)
    return ", ".join(scoped), touches_root


def _transform_css_block(css_text: str, scope_selector: str) -> str:
    out: list[str] = []
    i = 0
    n = len(css_text)

    while i < n:
        while i < n and css_text[i].isspace():
            i += 1
        if i >= n:
            break

        # Find next top-level `{` or `;` while skipping string literals
        start = i
        while i < n and css_text[i] not in "{;":
            if css_text[i] in ('"', "'"):
                i = _skip_css_string(css_text, i)
                continue
            if css_text[i] == "\\":
                i += 2
                continue
            i += 1
        if i >= n:
            break

        header = css_text[start:i].strip()
        if css_text[i] == ";":
            # Drop @import / @charset / @namespace statements outright
            i += 1
            continue

        # Matched `{`; find matching `}` with quote-aware brace depth tracking
        depth = 1
        body_start = i + 1
        i += 1
        while i < n and depth > 0:
            ch = css_text[i]
            if ch in ('"', "'"):
                i = _skip_css_string(css_text, i)
                continue
            if ch == "\\":
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        body = css_text[body_start : i - 1]

        header_lower = header.lower()
        if header_lower.startswith(("@media", "@supports", "@layer", "@container")):
            inner = _transform_css_block(body, scope_selector)
            if inner:
                out.append(f"{header} {{\n{inner}\n}}")
        elif header_lower.startswith(("@keyframes", "@-webkit-keyframes")):
            sanitized_kf = _sanitize_keyframes_body(body)
            if sanitized_kf:
                out.append(f"{header} {{\n{sanitized_kf}\n}}")
        elif header_lower.startswith("@font-face"):
            decls = _sanitize_declarations(body, is_root_rule=False)
            if decls:
                out.append(f"@font-face {{ {decls}; }}")
        elif header_lower.startswith("@"):
            # Skip unknown / unsafe at-rules such as @page, @document
            continue
        else:
            scoped_sel, touches_root = _scope_selector_list(header, scope_selector)
            if not scoped_sel:
                continue
            decls = _sanitize_declarations(body, is_root_rule=touches_root)
            if decls:
                out.append(f"{scoped_sel} {{ {decls}; }}")

    return "\n".join(out)


def sanitize_and_scope_css(raw_css: str, scope_selector: str = ".paper-canvas") -> str:
    """Sanitize LaTeXML/paper CSS and scope all selectors strictly inside `.paper-canvas`."""
    if not raw_css:
        return ""
    stripped = _CSS_COMMENT_RE.sub("", raw_css)
    return _transform_css_block(stripped, scope_selector=scope_selector)


# ---------------------------------------------------------------------------
# Safe Placeholder Restoration (`html.escape` before restoring `<ph id="..."/>`)
# ---------------------------------------------------------------------------


class PlaceholderRestoreError(ValueError):
    """Raised when translated text has missing, duplicated, or unknown `<ph>` placeholders."""


_EMPTY_PH_PAIR_RE = re.compile(r"""(<ph\s+id=(?:"[A-Za-z0-9_-]+"|'[A-Za-z0-9_-]+'))\s*>\s*</ph\s*>""")


def normalize_translation_placeholders(text: str) -> str:
    return _EMPTY_PH_PAIR_RE.sub(r"\1/>", text)


_ESCAPED_PH_RE = re.compile(
    r"&lt;ph\s+id=(?:&quot;|&#x27;)([A-Za-z0-9_-]+)(?:&quot;|&#x27;)\s*/?&gt;"
)
_WRAPPED_PH_RE = re.compile(
    rf"(?<![\\`])(?P<fence>`+)[ \t]*(?P<placeholder>{_ESCAPED_PH_RE.pattern})[ \t]*(?P=fence)(?!`)"
)
_HTML_ID_ATTR_RE = re.compile(r"\s(?:xml:)?id\s*=", re.IGNORECASE)
_INLINE_LITERAL_RE = re.compile(
    r"""(?P<code>(?<![\\`])`[^`\r\n]+`(?!`))"""
    r"""|(?:\\\(.+?\\\)|\\\[.+?\\\]|\$\$.+?\$\$|(?<![\\$])\$(?![$\s])[^$\r\n]+?(?<!\s)\$(?!\d))"""
    r"""|(?:(?:https?://|www\.)[^\s<>"']+)"""
    r"""|(?:<!--.*?-->|</?(?!ph\s+id=)[A-Za-z](?:[^<>"']|"[^"]*"|'[^']*')*>)""",
    re.DOTALL | re.IGNORECASE,
)
_BOLD_ITALIC_RE = re.compile(r"(?<![\\*])\*\*\*(?![\s*])([^*\r\n]+?)(?<!\s)\*\*\*(?!\*)")
_BOLD_RE = re.compile(r"(?<![\\*])\*\*(?![\s*])(.+?)(?<![\s*])\*\*(?!\*)")
_ITALIC_RE = re.compile(r"(?<![\\*A-Za-z0-9])\*(?![\s*])([^*\r\n]+?)(?<!\s)\*(?![*A-Za-z0-9])")


def _render_inline_translation(text: str) -> str:
    literals: list[str] = []

    def _stash_literal(match: re.Match[str]) -> str:
        literal = html.escape(match[0], quote=True)
        if match.lastgroup == "code" and literal[1:-1].strip() and not _ESCAPED_PH_RE.search(literal):
            literal = f"<code>{literal[1:-1]}</code>"
        token = f"\x00LIT{len(literals)}\x00"
        literals.append(literal)
        return token

    stashed = _INLINE_LITERAL_RE.sub(_stash_literal, text)
    escaped = html.escape(stashed, quote=True)
    escaped = _BOLD_ITALIC_RE.sub(r"<strong><em>\1</em></strong>", escaped)
    rendered = _ITALIC_RE.sub(r"<em>\1</em>", _BOLD_RE.sub(r"<strong>\1</strong>", escaped))
    for idx, literal in enumerate(literals):
        rendered = rendered.replace(f"\x00LIT{idx}\x00", literal)
    return rendered


def translation_emphasis_counts(text: str) -> tuple[int, int]:
    rendered = _render_inline_translation(text)
    return rendered.count("<strong>"), rendered.count("<em>")


def _translated_placeholder_html(raw_html: str) -> str:
    """Keep document anchors in EN and give each translated inline SVG independent IDs."""
    if not _HTML_ID_ATTR_RE.search(raw_html):
        return raw_html
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup.find_all(True):
        tag.attrs.pop("xml:id", None)
        if tag.name != "svg" and tag.find_parent("svg") is None:
            tag.attrs.pop("id", None)

    for svg in soup.find_all("svg"):
        if svg.find_parent("svg") is not None:
            continue
        elements = [svg, *svg.find_all(True)]
        prefix = f"zh-{secrets.token_hex(12)}"
        references: dict[str, str] = {}
        for index, tag in enumerate(elements):
            if original_id := tag.attrs.pop("id", None):
                new_id = f"{prefix}-{index}"
                references.setdefault(str(original_id), new_id)
                tag["id"] = new_id

        def rewrite_url(match: re.Match[str]) -> str:
            quote, target = match.groups()
            return f"url({quote}#{references[target]}{quote})" if target in references else match[0]

        for tag in elements:
            for attr, value in list(tag.attrs.items()):
                if not isinstance(value, str):
                    continue
                if attr in _SVG_HREF_ATTRS and value.strip().startswith("#"):
                    target = value.strip()[1:]
                    if target in references:
                        value = f"#{references[target]}"
                elif attr in {"aria-labelledby", "aria-describedby"}:
                    value = " ".join(references.get(ref, ref) for ref in value.split())
                elif "url" in value.lower():
                    value = _SVG_LOCAL_CSS_URL_RE.sub(rewrite_url, value)
                if attr in _SVG_CAMEL_ATTRS:
                    del tag.attrs[attr]
                tag[_SVG_CAMEL_ATTRS.get(attr, attr)] = value
    return str(soup)


def render_translated_html(
    zh_text: str,
    placeholders: list[PlaceholderItem],
    *,
    strict: bool = True,
) -> str:
    """Escape translation text, render inline code, and restore source HTML placeholders."""
    lookup: dict[str, str] = {item.id: item.raw_html for item in placeholders}
    escaped = _render_inline_translation(normalize_translation_placeholders(zh_text))
    seen: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        ph_id = match.group(1)
        if ph_id not in lookup:
            if strict:
                raise PlaceholderRestoreError(f"Unknown placeholder id={ph_id!r}")
            return ""
        seen.append(ph_id)
        return _translated_placeholder_html(lookup[ph_id])

    # Source HTML comes from placeholders, so its text and attributes bypass code rendering.
    escaped = _WRAPPED_PH_RE.sub(r"\g<placeholder>", escaped)
    rendered = _ESCAPED_PH_RE.sub(_replace, escaped)

    if strict:
        expected_ids = [item.id for item in placeholders]
        if sorted(seen) != sorted(expected_ids):
            missing = sorted(set(expected_ids) - set(seen))
            extra = sorted(set(seen) - set(expected_ids))
            duplicates = sorted({pid for pid in seen if seen.count(pid) > expected_ids.count(pid)})
            raise PlaceholderRestoreError(
                f"Placeholder mismatch: missing={missing}, extra={extra}, duplicates={duplicates}"
            )

    return rendered
